import argparse
import json
from pathlib import Path
import sys

from PIL import Image

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from custom_invoice_model import InvoiceTokenTagger, _normalize_date, _parse_amount
from model import run_ocr


DEFAULT_FIELDS = (
    "invoice_number",
    "invoice_date",
    "seller_name",
    "client_name",
    "tax_percentage",
    "net_worth",
    "tax_amount",
    "gross_worth",
)
CUSTOM_MODEL_PATH = Path("models/invoice_token_tagger.json")


def _load_labels(path: Path):
    if path.suffix.lower() == ".jsonl":
        with path.open("r", encoding="utf-8") as handle:
            return [json.loads(line) for line in handle if line.strip()]
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    return data["samples"] if isinstance(data, dict) and "samples" in data else data


def _normalize_value(field, value):
    if value is None:
        return None
    if field in {"net_worth", "tax_amount", "gross_worth"}:
        amount = _parse_amount(str(value))
        return round(amount, 2) if amount is not None else value
    if field == "tax_percentage":
        amount = _parse_amount(str(value))
        return int(amount) if amount is not None else value
    if field == "invoice_date":
        return _normalize_date(value)
    return str(value).strip().casefold()


def _matches(field, actual, expected, amount_tolerance):
    actual_norm = _normalize_value(field, actual)
    expected_norm = _normalize_value(field, expected)
    if field in {"net_worth", "tax_amount", "gross_worth"}:
        if actual_norm is None or expected_norm is None:
            return actual_norm == expected_norm
        return abs(float(actual_norm) - float(expected_norm)) <= amount_tolerance
    return actual_norm == expected_norm


def evaluate(labels_path: Path, image_root: Path, fields, target, amount_tolerance):
    samples = _load_labels(labels_path)
    custom_model = InvoiceTokenTagger.load(CUSTOM_MODEL_PATH)
    total = 0
    correct = 0
    failures = []

    for index, sample in enumerate(samples, start=1):
        image_path = image_root / sample["image"]
        expected = sample.get("expected", sample.get("fields", {}))
        ocr_text = run_ocr(Image.open(image_path).convert("RGB"))["text"]
        model_fields = custom_model.extract_model_only(ocr_text)["fields"]
        actual = {
            "invoice_number": model_fields.get("invoice_number"),
            "invoice_date": model_fields.get("invoice_date"),
            "seller_name": model_fields.get("seller_name"),
            "client_name": model_fields.get("client_name"),
            "tax_percentage": model_fields.get("tax_percentage"),
            "tax_amount": model_fields.get("tax_amount"),
            "gross_worth": model_fields.get("total_amount"),
        }

        for field in fields:
            if field not in expected:
                continue
            total += 1
            if _matches(field, actual.get(field), expected[field], amount_tolerance):
                correct += 1
            else:
                failures.append({
                    "sample": index,
                    "image": str(image_path),
                    "field": field,
                    "expected": expected[field],
                    "actual": actual.get(field),
                })

    accuracy = correct / total if total else 0.0
    return {
        "accuracy": round(accuracy, 6),
        "correct": correct,
        "total": total,
        "target": target,
        "passed": accuracy >= target,
        "failures": failures,
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate invoice OCR field accuracy against labeled data.")
    parser.add_argument("labels", type=Path, help="JSON or JSONL labels file.")
    parser.add_argument("--image-root", type=Path, default=Path("."), help="Directory containing labeled images.")
    parser.add_argument("--target", type=float, default=0.995, help="Required field accuracy.")
    parser.add_argument("--amount-tolerance", type=float, default=0.01, help="Allowed absolute amount difference.")
    parser.add_argument("--fields", nargs="*", default=DEFAULT_FIELDS, help="Fields to score.")
    args = parser.parse_args()

    result = evaluate(args.labels, args.image_root, tuple(args.fields), args.target, args.amount_tolerance)
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["passed"] else 1)


if __name__ == "__main__":
    main()
