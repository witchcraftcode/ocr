import argparse
import csv
import json
from pathlib import Path
import random
import sys
import time

import torch
from PIL import Image
from rapidfuzz import fuzz
from torch import nn
from torch.utils.data import DataLoader, Dataset

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from full_invoice_vlm import (
    FIELDS,
    FullInvoiceVLM,
    FullInvoiceVLMNet,
    build_tokenizer,
    canonical_invoice_json,
    image_to_tensor,
)


KAGGLE_DATASET = "osamahosamabdellatif/high-quality-invoice-images-for-ocr"


def download_kaggle_dataset(handle=KAGGLE_DATASET):
    import kagglehub

    return Path(kagglehub.dataset_download(handle))


def _read_json_annotation(raw):
    if raw in (None, ""):
        return None
    if isinstance(raw, dict):
        return raw
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return None


def _csv_examples(dataset_root):
    image_by_name = {
        path.name: path
        for path in dataset_root.rglob("*")
        if path.suffix.lower() in {".jpg", ".jpeg", ".png"}
    }
    examples = []
    for csv_path in dataset_root.rglob("*.csv"):
        with csv_path.open("r", encoding="utf-8", errors="ignore", newline="") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                file_name = row.get("File Name") or row.get("file_name") or row.get("filename")
                raw_annotation = row.get("Json Data") or row.get("json_annotation") or row.get("annotation")
                annotation = _read_json_annotation(raw_annotation)
                image_path = image_by_name.get(Path(file_name or "").name)
                if annotation and image_path:
                    examples.append({
                        "image_path": image_path,
                        "annotation": annotation,
                        "target_text": canonical_invoice_json(annotation),
                    })
    return examples


def _samples_json_examples(samples_path, image_root):
    samples = json.loads(samples_path.read_text(encoding="utf-8"))["samples"]
    examples = []
    image_by_name = {
        path.name: path
        for path in image_root.rglob("*")
        if path.suffix.lower() in {".jpg", ".jpeg", ".png"}
    }
    for sample in samples:
        annotation = _read_json_annotation(sample.get("json_annotation"))
        image_path = image_by_name.get(Path(sample.get("filepath", "")).name)
        if annotation and image_path:
            examples.append({
                "image_path": image_path,
                "annotation": annotation,
                "target_text": canonical_invoice_json(annotation),
            })
    return examples


def discover_examples(dataset_root=None, samples_path=None, image_root=None, limit=None, seed=7):
    if samples_path:
        examples = _samples_json_examples(samples_path, image_root or samples_path.parent)
    else:
        examples = _csv_examples(dataset_root)
    random.Random(seed).shuffle(examples)
    return examples[:limit] if limit else examples


def _split_examples(examples, train_ratio):
    split_at = int(len(examples) * train_ratio)
    split_at = min(max(split_at, 1), max(1, len(examples) - 1))
    return examples[:split_at], examples[split_at:]


class InvoiceVLMDataset(Dataset):
    def __init__(self, examples, tokenizer, image_size, max_length):
        self.examples = examples
        self.tokenizer = tokenizer
        self.image_size = tuple(image_size)
        self.max_length = max_length

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        example = self.examples[index]
        image = Image.open(example["image_path"]).convert("RGB")
        image_tensor = image_to_tensor(image, self.image_size)
        token_ids = torch.tensor(
            self.tokenizer.encode(example["target_text"], self.max_length),
            dtype=torch.long,
        )
        return image_tensor, token_ids


def _amount(value):
    if value in (None, ""):
        return None
    cleaned = str(value).replace(",", ".").replace("$", "").strip()
    try:
        return round(float(cleaned), 2)
    except ValueError:
        return cleaned


def _expected_fields(annotation):
    invoice = annotation.get("invoice", {})
    subtotal = annotation.get("subtotal", {})
    return {
        "invoice_number": str(invoice.get("invoice_number") or ""),
        "invoice_date": str(invoice.get("invoice_date") or ""),
        "seller_name": str(invoice.get("seller_name") or "").replace(";", ","),
        "client_name": str(invoice.get("client_name") or "").replace(";", ","),
        "tax_amount": str(subtotal.get("tax") or ""),
        "total_amount": str(subtotal.get("total") or ""),
    }


def _field_match(field, actual, expected, name_threshold=85.0, amount_tolerance=0.01):
    if field in {"seller_name", "client_name"}:
        return fuzz.ratio(str(actual or "").casefold(), str(expected or "").casefold()) >= name_threshold
    if field in {"tax_amount", "total_amount"}:
        actual_amount = _amount(actual)
        expected_amount = _amount(expected)
        if isinstance(actual_amount, float) and isinstance(expected_amount, float):
            return abs(actual_amount - expected_amount) <= amount_tolerance
        return actual_amount == expected_amount
    return str(actual or "") == str(expected or "")


def evaluate_vlm(vlm, examples, max_samples=None):
    selected = examples[:max_samples] if max_samples else examples
    correct = 0
    total = 0
    valid_json = 0
    exact_text = 0
    by_field = {field: {"correct": 0, "total": 0} for field in FIELDS}
    failures = []
    started = time.perf_counter()

    for example in selected:
        result = vlm.extract(Image.open(example["image_path"]).convert("RGB"))
        fields = result["fields"]
        expected = _expected_fields(example["annotation"])
        valid_json += int(bool(fields))
        exact_text += int(result["text"] == example["target_text"])
        for field in FIELDS:
            total += 1
            by_field[field]["total"] += 1
            ok = _field_match(field, fields.get(field), expected[field])
            if ok:
                correct += 1
                by_field[field]["correct"] += 1
            elif len(failures) < 25:
                failures.append({
                    "image": str(example["image_path"]),
                    "field": field,
                    "expected": expected[field],
                    "actual": fields.get(field),
                    "generated_text": result["text"][:500],
                })

    for metrics in by_field.values():
        metrics["accuracy"] = round(metrics["correct"] / metrics["total"], 6) if metrics["total"] else 0.0

    return {
        "samples": len(selected),
        "field_accuracy": round(correct / total, 6) if total else 0.0,
        "correct_fields": correct,
        "total_fields": total,
        "valid_json_rate": round(valid_json / len(selected), 6) if selected else 0.0,
        "exact_text_match_rate": round(exact_text / len(selected), 6) if selected else 0.0,
        "latency_seconds": round(time.perf_counter() - started, 4),
        "by_field": by_field,
        "failures": failures,
    }


def train_full_vlm(
    examples,
    output,
    metrics_output,
    train_ratio=0.9,
    image_size=(128, 128),
    hidden_size=256,
    batch_size=8,
    epochs=3,
    learning_rate=1e-3,
    max_length=None,
    eval_limit=100,
    seed=7,
):
    if len(examples) < 2:
        raise ValueError("Need at least two image/annotation examples to train and evaluate.")

    train_examples, test_examples = _split_examples(examples, train_ratio)
    max_target_length = max(len(example["target_text"]) for example in examples) + 2
    max_length = max_length or max_target_length
    tokenizer = build_tokenizer(example["target_text"] for example in examples)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    torch.manual_seed(seed)
    model = FullInvoiceVLMNet(
        vocab_size=len(tokenizer.tokens),
        hidden_size=hidden_size,
        image_size=image_size,
    ).to(device)
    dataset = InvoiceVLMDataset(train_examples, tokenizer, image_size, max_length)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    criterion = nn.CrossEntropyLoss(ignore_index=tokenizer.pad_id)
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        batches = 0
        started = time.perf_counter()
        for images, token_ids in loader:
            images = images.to(device)
            token_ids = token_ids.to(device)
            decoder_input = token_ids[:, :-1]
            target = token_ids[:, 1:]
            logits = model(images, decoder_input)
            loss = criterion(logits.reshape(-1, logits.shape[-1]), target.reshape(-1))
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += float(loss.item())
            batches += 1
        history.append({
            "epoch": epoch,
            "loss": round(total_loss / max(1, batches), 6),
            "seconds": round(time.perf_counter() - started, 4),
        })

    metadata = {
        "version": "full-invoice-vlm-v3",
        "model_type": "from_scratch_coord_cnn_attention_gru_vlm",
        "uses_tesseract": False,
        "uses_pretrained_vlm": False,
        "training_samples": len(train_examples),
        "evaluation_samples": len(test_examples),
        "epochs": epochs,
        "image_size": list(image_size),
        "hidden_size": hidden_size,
        "max_length": max_length,
    }
    vlm = FullInvoiceVLM(model, tokenizer, image_size=image_size, max_length=max_length, metadata=metadata, device=device)
    vlm.save(output)
    metrics = {
        "model_artifact": str(output),
        "model_version": metadata["version"],
        "model_type": metadata["model_type"],
        "uses_tesseract": False,
        "uses_pretrained_vlm": False,
        "training_samples": len(train_examples),
        "evaluation_samples": len(test_examples),
        "history": history,
        "train": evaluate_vlm(vlm, train_examples, max_samples=eval_limit),
        "test": evaluate_vlm(vlm, test_examples, max_samples=eval_limit),
        "replacement_status": "not_enabled_until_eval_matches_or_beats_tesseract",
        "notes": [
            "This is a full image-to-text VLM architecture trained from random initialization.",
            "It uses a CNN visual encoder, explicit page coordinates, learned spatial attention, and autoregressive GRU character decoder.",
            "It does not use Tesseract or pretrained VLM weights during generation.",
            "Do not replace production OCR until held-out metrics match the current Tesseract pipeline.",
        ],
    }
    metrics_output.parent.mkdir(parents=True, exist_ok=True)
    metrics_output.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def main():
    parser = argparse.ArgumentParser(description="Train a full from-scratch invoice VLM.")
    parser.add_argument("--download-kaggle", action="store_true")
    parser.add_argument("--dataset-handle", default=KAGGLE_DATASET)
    parser.add_argument("--dataset-root", type=Path)
    parser.add_argument("--samples", type=Path)
    parser.add_argument("--image-root", type=Path)
    parser.add_argument("--output", type=Path, default=Path("models/full_invoice_vlm.pt"))
    parser.add_argument("--metrics-output", type=Path, default=Path("docs/full_vlm_metrics.json"))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--train-ratio", type=float, default=0.9)
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--hidden-size", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--eval-limit", type=int, default=100)
    args = parser.parse_args()

    dataset_root = args.dataset_root
    if args.download_kaggle:
        dataset_root = download_kaggle_dataset(args.dataset_handle)

    examples = discover_examples(
        dataset_root=dataset_root,
        samples_path=args.samples,
        image_root=args.image_root,
        limit=args.limit,
    )
    metrics = train_full_vlm(
        examples=examples,
        output=args.output,
        metrics_output=args.metrics_output,
        train_ratio=args.train_ratio,
        image_size=(args.image_size, args.image_size),
        hidden_size=args.hidden_size,
        batch_size=args.batch_size,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        eval_limit=args.eval_limit,
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
