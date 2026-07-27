import json
from pathlib import Path

import torch
from torch import nn
from PIL import Image
import numpy as np


MODEL_VERSION = "full-invoice-vlm-v3"
PAD = "<PAD>"
BOS = "<BOS>"
EOS = "<EOS>"
SPECIAL_TOKENS = (PAD, BOS, EOS)


FIELDS = (
    "invoice_number",
    "invoice_date",
    "seller_name",
    "client_name",
    "tax_amount",
    "total_amount",
)


def canonical_invoice_json(annotation):
    invoice = annotation.get("invoice", {})
    subtotal = annotation.get("subtotal", {})
    payload = {
        "invoice_number": str(invoice.get("invoice_number") or ""),
        "invoice_date": str(invoice.get("invoice_date") or ""),
        "seller_name": str(invoice.get("seller_name") or "").replace(";", ","),
        "client_name": str(invoice.get("client_name") or "").replace(";", ","),
        "tax_amount": str(subtotal.get("tax") or ""),
        "total_amount": str(subtotal.get("total") or ""),
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


class CharTokenizer:
    def __init__(self, chars):
        ordered = list(SPECIAL_TOKENS)
        ordered.extend(char for char in chars if char not in ordered)
        self.tokens = ordered
        self.token_to_id = {token: index for index, token in enumerate(self.tokens)}
        self.id_to_token = {index: token for token, index in self.token_to_id.items()}

    @property
    def pad_id(self):
        return self.token_to_id[PAD]

    @property
    def bos_id(self):
        return self.token_to_id[BOS]

    @property
    def eos_id(self):
        return self.token_to_id[EOS]

    def encode(self, text, max_length):
        ids = [self.bos_id]
        ids.extend(self.token_to_id[char] for char in text[: max_length - 2])
        ids.append(self.eos_id)
        ids.extend([self.pad_id] * (max_length - len(ids)))
        return ids

    def decode(self, ids):
        chars = []
        for token_id in ids:
            token = self.id_to_token[int(token_id)]
            if token == EOS:
                break
            if token not in SPECIAL_TOKENS:
                chars.append(token)
        return "".join(chars)

    def to_dict(self):
        return {"tokens": self.tokens}

    @classmethod
    def from_dict(cls, payload):
        tokenizer = cls([])
        tokenizer.tokens = payload["tokens"]
        tokenizer.token_to_id = {token: index for index, token in enumerate(tokenizer.tokens)}
        tokenizer.id_to_token = {index: token for token, index in tokenizer.token_to_id.items()}
        return tokenizer


def image_to_tensor(image, image_size=(128, 128)):
    gray = image.convert("L").resize(image_size, Image.Resampling.BILINEAR)
    arr = np.asarray(gray, dtype=np.float32) / 255.0
    arr = (arr - 0.5) / 0.5
    return torch.from_numpy(arr).unsqueeze(0)


class FullInvoiceVLMNet(nn.Module):
    def __init__(self, vocab_size, hidden_size=256, image_size=(128, 128)):
        super().__init__()
        self.hidden_size = hidden_size
        self.image_size = tuple(image_size)
        self.visual_feature_size = 258
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
        )
        self.visual_to_hidden = nn.Linear(self.visual_feature_size, hidden_size)
        self.embedding = nn.Embedding(vocab_size, hidden_size)
        self.attention = nn.Linear(hidden_size + self.visual_feature_size, 1)
        self.decoder = nn.GRU(hidden_size + self.visual_feature_size, hidden_size, batch_first=True)
        self.output = nn.Linear(hidden_size, vocab_size)

    def encode_image(self, images):
        feature_map = self.encoder(images)
        batch_size, channels, height, width = feature_map.shape
        spatial_features = feature_map.view(batch_size, channels, height * width).transpose(1, 2)
        y_coords = torch.linspace(-1.0, 1.0, height, device=images.device, dtype=spatial_features.dtype)
        x_coords = torch.linspace(-1.0, 1.0, width, device=images.device, dtype=spatial_features.dtype)
        grid_y, grid_x = torch.meshgrid(y_coords, x_coords, indexing="ij")
        coords = torch.stack([grid_x.reshape(-1), grid_y.reshape(-1)], dim=-1)
        coords = coords.unsqueeze(0).expand(batch_size, -1, -1)
        spatial_features = torch.cat([spatial_features, coords], dim=-1)
        pooled = spatial_features.mean(dim=1)
        hidden = torch.tanh(self.visual_to_hidden(pooled)).unsqueeze(0)
        return spatial_features, hidden

    def attend(self, spatial_features, hidden):
        hidden_expanded = hidden[-1].unsqueeze(1).expand(-1, spatial_features.size(1), -1)
        attention_input = torch.cat([spatial_features, hidden_expanded], dim=-1)
        weights = torch.softmax(self.attention(attention_input).squeeze(-1), dim=-1)
        context = torch.bmm(weights.unsqueeze(1), spatial_features)
        return context

    def forward(self, images, input_ids):
        spatial_features, hidden = self.encode_image(images)
        embeddings = self.embedding(input_ids)
        outputs = []
        for step in range(embeddings.size(1)):
            context = self.attend(spatial_features, hidden)
            decoder_input = torch.cat([embeddings[:, step : step + 1, :], context], dim=-1)
            output, hidden = self.decoder(decoder_input, hidden)
            outputs.append(output)
        return self.output(torch.cat(outputs, dim=1))


class FullInvoiceVLM:
    def __init__(self, model, tokenizer, image_size=(128, 128), max_length=256, metadata=None, device=None):
        self.model = model
        self.tokenizer = tokenizer
        self.image_size = tuple(image_size)
        self.max_length = max_length
        self.metadata = metadata or {}
        self.device = torch.device(device or ("mps" if torch.backends.mps.is_available() else "cpu"))
        self.model.to(self.device)
        self.model.eval()

    def generate(self, image, max_length=None):
        max_length = max_length or self.max_length
        tensor = image_to_tensor(image.convert("RGB"), self.image_size).unsqueeze(0).to(self.device)
        ids = [self.tokenizer.bos_id]
        confidences = []
        with torch.no_grad():
            spatial_features, hidden = self.model.encode_image(tensor)
            for _ in range(max_length - 1):
                current = torch.tensor([[ids[-1]]], dtype=torch.long, device=self.device)
                embedded = self.model.embedding(current)
                context = self.model.attend(spatial_features, hidden)
                decoder_input = torch.cat([embedded, context], dim=-1)
                output, hidden = self.model.decoder(decoder_input, hidden)
                logits = self.model.output(output[:, -1, :])
                probs = torch.softmax(logits, dim=-1)
                next_id = int(torch.argmax(probs, dim=-1).item())
                confidences.append(float(probs[0, next_id].item()))
                if next_id == self.tokenizer.eos_id:
                    break
                ids.append(next_id)
        text = self.tokenizer.decode(ids[1:])
        return {
            "text": text,
            "average_char_confidence": round(sum(confidences) / len(confidences), 6) if confidences else 0.0,
            "model_version": self.metadata.get("version", MODEL_VERSION),
        }

    def extract(self, image):
        result = self.generate(image)
        try:
            fields = json.loads(result["text"])
        except json.JSONDecodeError:
            fields = {}
        return {**result, "fields": fields}

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "version": MODEL_VERSION,
            "state_dict": self.model.state_dict(),
            "tokenizer": self.tokenizer.to_dict(),
            "image_size": self.image_size,
            "max_length": self.max_length,
            "hidden_size": self.model.hidden_size,
            "metadata": self.metadata,
        }, path)

    @classmethod
    def load(cls, path, device=None):
        payload = torch.load(path, map_location=device or "cpu", weights_only=False)
        tokenizer = CharTokenizer.from_dict(payload["tokenizer"])
        model = FullInvoiceVLMNet(
            vocab_size=len(tokenizer.tokens),
            hidden_size=payload.get("hidden_size", 256),
            image_size=payload.get("image_size", (128, 128)),
        )
        model.load_state_dict(payload["state_dict"])
        return cls(
            model=model,
            tokenizer=tokenizer,
            image_size=payload.get("image_size", (128, 128)),
            max_length=payload.get("max_length", 256),
            metadata=payload.get("metadata", {}),
            device=device,
        )


def build_tokenizer(targets):
    return CharTokenizer(sorted({char for target in targets for char in target}))
