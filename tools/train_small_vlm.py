import argparse
import json
from pathlib import Path
import sys

from rapidfuzz import fuzz
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from small_vlm import canonical_invoice_json, train_tiny_vlm


FIELDS = (
    "invoice_number",
    "invoice_date",
    "seller_name",
    "client_name",
    "tax_amount",
    "total_amount",
)


def _load_local_examples(samples_path, image_root):
    samples = json.loads(samples_path.read_text(encoding="utf-8"))["samples"]
    examples = []
    for sample in samples:
        if not sample.get("json_annotation"):
            continue
        image_path = image_root / Path(sample.get("filepath", "")).name
        if not image_path.exists():
            continue
        annotation = json.loads(sample["json_annotation"])
        examples.append({
            "image_path": image_path,
            "annotation": annotation,
            "target_text": canonical_invoice_json(annotation),
        })
    return examples


def _split_examples(examples, train_ratio):
    split_at = max(1, int(len(examples) * train_ratio))
    if train_ratio >= 1.0:
        split_at = len(examples)
    elif split_at >= len(examples) and len(examples) > 1:
        split_at = len(examples) - 1
    return examples[:split_at], examples[split_at:]


def _amount(value):
    if value in (None, ""):
        return None
    cleaned = str(value).replace(",", ".").replace("$", "").strip()
    try:
        return round(float(cleaned), 2)
    except ValueError:
        return cleaned


def _field_match(field, actual, expected, name_threshold=85.0, amount_tolerance=0.01):
    if field in {"seller_name", "client_name"}:
        score = fuzz.ratio(str(actual or "").casefold(), str(expected or "").casefold())
        return score >= name_threshold
    if field in {"tax_amount", "total_amount"}:
        actual_amount = _amount(actual)
        expected_amount = _amount(expected)
        if isinstance(actual_amount, float) and isinstance(expected_amount, float):
            return abs(actual_amount - expected_amount) <= amount_tolerance
        return actual_amount == expected_amount
    return str(actual or "") == str(expected or "")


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


def evaluate_vlm(model, examples):
    rows = []
    correct = 0
    total = 0
    valid_json = 0
    exact_text = 0
    by_field = {field: {"correct": 0, "total": 0} for field in FIELDS}

    for example in examples:
        image = Image.open(example["image_path"]).convert("RGB")
        result = model.extract(image)
        fields = result["fields"]
        expected = _expected_fields(example["annotation"])
        valid_json += int(bool(fields))
        exact_text += int(result["text"] == example["target_text"])
        field_results = {}
        for field in FIELDS:
            total += 1
            by_field[field]["total"] += 1
            ok = _field_match(field, fields.get(field), expected[field])
            field_results[field] = ok
            if ok:
                correct += 1
                by_field[field]["correct"] += 1
        rows.append({
            "image": str(example["image_path"]),
            "valid_json": bool(fields),
            "exact_text_match": result["text"] == example["target_text"],
            "average_char_confidence": result["average_char_confidence"],
            "field_results": field_results,
            "generated_text": result["text"],
            "expected_text": example["target_text"],
        })

    for metrics in by_field.values():
        metrics["accuracy"] = round(metrics["correct"] / metrics["total"], 6) if metrics["total"] else 0.0

    return {
        "samples": len(examples),
        "field_accuracy": round(correct / total, 6) if total else 0.0,
        "correct_fields": correct,
        "total_fields": total,
        "valid_json_rate": round(valid_json / len(examples), 6) if examples else 0.0,
        "exact_text_match_rate": round(exact_text / len(examples), 6) if examples else 0.0,
        "by_field": by_field,
        "per_sample": rows,
    }


def train_small_vlm(
    samples_path,
    image_root,
    output,
    metrics_output,
    train_ratio=1.0,
    epochs=350,
    learning_rate=0.45,
    max_length=None,
):
    examples = _load_local_examples(samples_path, image_root)
    if not examples:
        raise ValueError(f"No local annotated images found under {image_root}.")

    train_examples, eval_examples = _split_examples(examples, train_ratio)
    if not eval_examples:
        eval_examples = train_examples

    images = [Image.open(example["image_path"]).convert("RGB") for example in train_examples]
    targets = [example["target_text"] for example in train_examples]
    model = train_tiny_vlm(
        images,
        targets,
        max_length=max_length,
        epochs=epochs,
        learning_rate=learning_rate,
    )
    model.metadata.update({
        "source_dataset": str(samples_path),
        "image_root": str(image_root),
        "training_images": [str(example["image_path"]) for example in train_examples],
        "evaluation_images": [str(example["image_path"]) for example in eval_examples],
    })
    model.save(output)

    metrics = {
        "model_artifact": str(output),
        "model_version": model.metadata["version"],
        "model_type": "from_scratch_tiny_vlm",
        "uses_tesseract": False,
        "uses_pretrained_vlm": False,
        "training_samples": len(train_examples),
        "evaluation_samples": len(eval_examples),
        "train": evaluate_vlm(model, train_examples),
        "test": evaluate_vlm(model, eval_examples),
        "notes": [
            "This is a small image-to-JSON VLM trained from random initialization.",
            "It reads invoice pixels directly and generates JSON characters.",
            "It is intentionally tiny and currently trained only on locally available invoice images.",
            "It is separate from the production Tesseract plus token-tagger API path.",
        ],
    }
    metrics_output.parent.mkdir(parents=True, exist_ok=True)
    metrics_output.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def main():
    parser = argparse.ArgumentParser(description="Train a tiny from-scratch invoice image-to-JSON VLM.")
    parser.add_argument("--samples", type=Path, default=Path("data/hq_invoice_hf/samples.json"))
    parser.add_argument("--image-root", type=Path, default=Path("data/hq_invoice_hf"))
    parser.add_argument("--output", type=Path, default=Path("models/tiny_invoice_vlm.json"))
    parser.add_argument("--metrics-output", type=Path, default=Path("docs/tiny_vlm_metrics.json"))
    parser.add_argument("--train-ratio", type=float, default=1.0)
    parser.add_argument("--epochs", type=int, default=350)
    parser.add_argument("--learning-rate", type=float, default=0.45)
    parser.add_argument("--max-length", type=int, default=None)
    args = parser.parse_args()

    metrics = train_small_vlm(
        samples_path=args.samples,
        image_root=args.image_root,
        output=args.output,
        metrics_output=args.metrics_output,
        train_ratio=args.train_ratio,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        max_length=args.max_length,
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
