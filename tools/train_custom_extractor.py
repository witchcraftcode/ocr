import argparse
import json
from pathlib import Path
import sys

from rapidfuzz import fuzz

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from custom_invoice_model import (
    FIELDS,
    InvoiceTokenTagger,
    expected_from_annotation,
    labels_from_annotation,
    train_perceptron,
)


def _load_annotated_samples(samples_path):
    samples = json.loads(samples_path.read_text(encoding="utf-8"))["samples"]
    annotated = []
    for sample in samples:
        if not sample.get("ocr_text") or not sample.get("json_annotation"):
            continue
        annotated.append({
            "image": sample.get("filepath"),
            "text": sample["ocr_text"],
            "annotation": json.loads(sample["json_annotation"]),
        })
    return annotated


def _split_samples(samples, train_ratio):
    split_at = int(len(samples) * train_ratio)
    return samples[:split_at], samples[split_at:]


def _build_training_examples(samples):
    examples = []
    skipped = 0
    for sample in samples:
        tokens, labels, _ = labels_from_annotation(sample["text"], sample["annotation"])
        if not tokens or all(label == "O" for label in labels):
            skipped += 1
            continue
        examples.append((tokens, labels))
    return examples, skipped


def _field_match(field, actual, expected, name_threshold, amount_tolerance):
    if expected in (None, ""):
        return None, None
    if field in {"seller_name", "client_name"}:
        score = fuzz.ratio(str(actual or "").casefold(), str(expected or "").casefold())
        return score >= name_threshold, score
    if field in {"tax_amount", "total_amount"}:
        if actual is None or expected is None:
            return actual == expected, None
        return abs(float(actual) - float(expected)) <= amount_tolerance, None
    return actual == expected, None


def evaluate_model(model, samples, name_threshold=85.0, amount_tolerance=0.01, max_failures=50, mode="standalone"):
    correct = 0
    total = 0
    by_field = {field: {"correct": 0, "total": 0} for field in FIELDS}
    failures = []

    for sample in samples:
        expected = expected_from_annotation(sample["annotation"])
        if mode == "model_only":
            actual = model.extract_model_only(sample["text"])["fields"]
        else:
            actual = model.extract(sample["text"])["fields"]
        for field, expected_value in expected.items():
            ok, score = _field_match(field, actual.get(field), expected_value, name_threshold, amount_tolerance)
            if ok is None:
                continue
            total += 1
            by_field.setdefault(field, {"correct": 0, "total": 0})
            by_field[field]["total"] += 1
            if ok:
                correct += 1
                by_field[field]["correct"] += 1
            elif len(failures) < max_failures:
                failures.append({
                    "image": sample["image"],
                    "field": field,
                    "expected": expected_value,
                    "actual": actual.get(field),
                    "name_similarity": score,
                })

    for metrics in by_field.values():
        metrics["accuracy"] = round(metrics["correct"] / metrics["total"], 6) if metrics["total"] else None

    return {
        "mode": mode,
        "accuracy": round(correct / total, 6) if total else 0.0,
        "correct": correct,
        "total": total,
        "by_field": by_field,
        "failures": failures,
    }


def train_custom_model(
    samples_path,
    output,
    metrics_output,
    train_ratio=0.8,
    epochs=5,
    target=0.995,
    name_threshold=85.0,
    amount_tolerance=0.01,
):
    samples = _load_annotated_samples(samples_path)
    train_samples, test_samples = _split_samples(samples, train_ratio)
    examples, skipped = _build_training_examples(train_samples)
    model = train_perceptron(examples, epochs=epochs)
    model.metadata.update({
        "version": model.metadata.get("version"),
        "training_samples": len(train_samples),
        "evaluation_samples": len(test_samples),
        "training_examples": len(examples),
        "skipped_training_samples": skipped,
        "epochs": epochs,
        "fields": list(FIELDS),
        "source_dataset": str(samples_path),
    })
    model.save(output)

    train_metrics = evaluate_model(model, train_samples, name_threshold, amount_tolerance, max_failures=10)
    test_metrics = evaluate_model(model, test_samples, name_threshold, amount_tolerance)
    model_only_train_metrics = evaluate_model(
        model,
        train_samples,
        name_threshold,
        amount_tolerance,
        max_failures=10,
        mode="model_only",
    )
    model_only_test_metrics = evaluate_model(
        model,
        test_samples,
        name_threshold,
        amount_tolerance,
        mode="model_only",
    )
    metrics = {
        "model_artifact": str(output),
        "model_version": model.metadata["version"],
        "target": target,
        "passed": model_only_test_metrics["accuracy"] >= target,
        "train": train_metrics,
        "test": test_metrics,
        "model_only_train": model_only_train_metrics,
        "model_only_test": model_only_test_metrics,
        "notes": [
            "Custom repository-owned token tagger trained from annotated OCR text.",
            "This is not a pretrained VLM checkpoint and does not replace Tesseract OCR.",
            "Standalone metrics use only learned token tags.",
            "Model-only metrics use learned token tags plus the custom model decoder.",
            "The model can be retrained from local labels.",
        ],
    }
    metrics_output.parent.mkdir(parents=True, exist_ok=True)
    metrics_output.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def main():
    parser = argparse.ArgumentParser(description="Train the custom invoice field extraction model.")
    parser.add_argument("--samples", type=Path, default=Path("data/hq_invoice_hf/samples.json"))
    parser.add_argument("--output", type=Path, default=Path("models/invoice_token_tagger.json"))
    parser.add_argument("--metrics-output", type=Path, default=Path("docs/custom_model_metrics.json"))
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--target", type=float, default=0.995)
    parser.add_argument("--name-threshold", type=float, default=85.0)
    parser.add_argument("--amount-tolerance", type=float, default=0.01)
    args = parser.parse_args()

    metrics = train_custom_model(
        samples_path=args.samples,
        output=args.output,
        metrics_output=args.metrics_output,
        train_ratio=args.train_ratio,
        epochs=args.epochs,
        target=args.target,
        name_threshold=args.name_threshold,
        amount_tolerance=args.amount_tolerance,
    )
    print(json.dumps(metrics, indent=2))
    raise SystemExit(0 if metrics["passed"] else 1)


if __name__ == "__main__":
    main()
