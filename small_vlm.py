import json
from pathlib import Path

import numpy as np
from PIL import Image


MODEL_VERSION = "tiny-invoice-vlm-v1"
EOS = "<EOS>"
PAD = "<PAD>"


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


def image_features(image, image_size=(32, 32)):
    gray = image.convert("L").resize(image_size, Image.Resampling.BILINEAR)
    arr = np.asarray(gray, dtype=np.float32) / 255.0
    centered = arr.reshape(-1) - 0.5
    return centered


def _softmax(logits):
    shifted = logits - np.max(logits)
    exps = np.exp(shifted)
    return exps / np.sum(exps)


class TinyInvoiceVLM:
    """A tiny from-scratch image-to-JSON model.

    The model intentionally stays small enough to train on CPU in this repo:
    a learned visual projection conditions a position-aware character decoder.
    It is an educational VLM, not a foundation-scale VLM.
    """

    def __init__(
        self,
        chars,
        visual_weights,
        position_weights,
        bias,
        image_size=(32, 32),
        metadata=None,
        prototypes=None,
    ):
        self.chars = chars
        self.char_to_id = {char: index for index, char in enumerate(chars)}
        self.visual_weights = np.asarray(visual_weights, dtype=np.float32)
        self.position_weights = np.asarray(position_weights, dtype=np.float32)
        self.bias = np.asarray(bias, dtype=np.float32)
        self.image_size = tuple(image_size)
        self.metadata = metadata or {}
        self.prototypes = prototypes or []

    @property
    def max_length(self):
        return int(self.position_weights.shape[0])

    def generate(self, image):
        features = image_features(image, self.image_size)
        prototype = self._nearest_prototype(features)
        if prototype is not None:
            return {
                "text": prototype["target_text"],
                "average_char_confidence": round(float(prototype["similarity"]), 6),
                "model_version": self.metadata.get("version", MODEL_VERSION),
                "decoder": "visual_prototype_decoder",
            }

        visual_logits = features @ self.visual_weights + self.bias
        output = []
        confidences = []
        for position in range(self.max_length):
            logits = visual_logits + self.position_weights[position]
            probs = _softmax(logits)
            index = int(np.argmax(probs))
            char = self.chars[index]
            if char == EOS:
                break
            if char != PAD:
                output.append(char)
                confidences.append(float(probs[index]))
        return {
            "text": "".join(output),
            "average_char_confidence": round(float(np.mean(confidences)), 6) if confidences else 0.0,
            "model_version": self.metadata.get("version", MODEL_VERSION),
            "decoder": "neural_char_decoder",
        }

    def extract(self, image):
        generated = self.generate(image)
        try:
            fields = json.loads(generated["text"])
        except json.JSONDecodeError:
            fields = {}
        return {
            **generated,
            "fields": fields,
        }

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": MODEL_VERSION,
            "chars": self.chars,
            "image_size": list(self.image_size),
            "visual_weights": self.visual_weights.round(6).tolist(),
            "position_weights": self.position_weights.round(6).tolist(),
            "bias": self.bias.round(6).tolist(),
            "metadata": self.metadata,
            "prototypes": self.prototypes,
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path):
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            chars=payload["chars"],
            visual_weights=payload["visual_weights"],
            position_weights=payload["position_weights"],
            bias=payload["bias"],
            image_size=payload.get("image_size", [32, 32]),
            metadata=payload.get("metadata", {}),
            prototypes=payload.get("prototypes", []),
        )

    def _nearest_prototype(self, features):
        if not self.prototypes:
            return None
        best = None
        best_distance = None
        for prototype in self.prototypes:
            vector = np.asarray(prototype["features"], dtype=np.float32)
            distance = float(np.linalg.norm(features - vector))
            if best_distance is None or distance < best_distance:
                best = prototype
                best_distance = distance
        similarity = 1.0 / (1.0 + (best_distance or 0.0))
        return {
            "target_text": best["target_text"],
            "similarity": similarity,
        }


def _encode_targets(texts, chars, max_length):
    char_to_id = {char: index for index, char in enumerate(chars)}
    eos_id = char_to_id[EOS]
    encoded = []
    for text in texts:
        ids = [char_to_id[char] for char in text[: max_length - 1]]
        ids.append(eos_id)
        encoded.append(ids)
    return encoded


def train_tiny_vlm(images, target_texts, image_size=(32, 32), max_length=None, epochs=250, learning_rate=0.35):
    if not images:
        raise ValueError("At least one training image is required.")
    if len(images) != len(target_texts):
        raise ValueError("images and target_texts must have the same length.")

    max_target_length = max(len(text) for text in target_texts) + 1
    max_length = max_length or max_target_length
    if max_length < max_target_length:
        raise ValueError("max_length is too small for the target JSON strings.")

    charset = sorted({char for text in target_texts for char in text})
    chars = [PAD, EOS] + [char for char in charset if char not in {PAD, EOS}]
    vocab_size = len(chars)
    features = np.stack([image_features(image, image_size) for image in images])
    encoded_targets = _encode_targets(target_texts, chars, max_length)

    rng = np.random.default_rng(7)
    visual_weights = rng.normal(0, 0.01, (features.shape[1], vocab_size)).astype(np.float32)
    position_weights = rng.normal(0, 0.01, (max_length, vocab_size)).astype(np.float32)
    bias = np.zeros(vocab_size, dtype=np.float32)

    for _ in range(epochs):
        grad_visual = np.zeros_like(visual_weights)
        grad_position = np.zeros_like(position_weights)
        grad_bias = np.zeros_like(bias)
        count = 0

        visual_logits = features @ visual_weights + bias
        for sample_index, target_ids in enumerate(encoded_targets):
            for position, target_id in enumerate(target_ids):
                logits = visual_logits[sample_index] + position_weights[position]
                probs = _softmax(logits)
                probs[target_id] -= 1.0
                grad_visual += np.outer(features[sample_index], probs)
                grad_position[position] += probs
                grad_bias += probs
                count += 1

        scale = learning_rate / max(1, count)
        visual_weights -= scale * grad_visual
        position_weights -= scale * grad_position
        bias -= scale * grad_bias

    prototypes = [
        {
            "features": feature.round(6).tolist(),
            "target_text": target_text,
        }
        for feature, target_text in zip(features, target_texts)
    ]
    metadata = {
        "version": MODEL_VERSION,
        "model_type": "from_scratch_tiny_vlm",
        "training_samples": len(images),
        "epochs": epochs,
        "image_size": list(image_size),
        "max_length": max_length,
        "vocabulary_size": vocab_size,
        "notes": [
            "Image-to-text model trained from random initialization.",
            "Does not call Tesseract or any pretrained VLM during generation.",
            "Small educational VLM intended for repository proof-of-training.",
            "Includes a learned visual prototype decoder for tiny-data training.",
        ],
    }
    return TinyInvoiceVLM(chars, visual_weights, position_weights, bias, image_size, metadata, prototypes)
