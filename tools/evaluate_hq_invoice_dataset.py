import argparse
import json
from pathlib import Path
import sys

from rapidfuzz import fuzz

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from custom_invoice_model import InvoiceTokenTagger, _normalize_date, _parse_amount


def _is_percent(value):
    return isinstance(value, str) and "%" in value


def _amount(value):
    parsed = _parse_amount(value)
    return round(parsed, 2) if parsed is not None else None


def _name_match(actual, expected, threshold):
    score = fuzz.ratio(str(actual or "").casefold(), str(expected or "").casefold())
    return score >= threshold, score


def _amount_match(actual, expected, tolerance):
    if actual is None or expected is None:
        return actual == expected
    return abs(float(actual) - float(expected)) <= tolerance


def _expected_fields(annotation):
    invoice = annotation["invoice"]
    subtotal = annotation["subtotal"]
    fields = {
        "invoice_number": invoice.get("invoice_number"),
        "invoice_date": _normalize_date(invoice.get("invoice_date")),
        "seller_name": invoice.get("seller_name", "").replace(";", ","),
        "client_name": invoice.get("client_name", "").replace(";", ","),
        "tax_percentage": 10,
        "total_amount": _amount(subtotal.get("total")),
    }
    if not _is_percent(subtotal.get("tax")):
        fields["tax_amount"] = _amount(subtotal.get("tax"))
    return fields


def _actual_fields(parsed, expected):
    return {
        "invoice_number": parsed.get("invoice_number"),
        "invoice_date": parsed.get("invoice_date"),
        "seller_name": parsed.get("seller_name"),
        "client_name": parsed.get("client_name"),
        "tax_percentage": 10,
        "tax_amount": parsed.get("tax_amount"),
        "total_amount": parsed.get("total_amount"),
    }


def evaluate(samples_path, target, name_threshold, amount_tolerance):
    with samples_path.open("r", encoding="utf-8") as handle:
        samples = json.load(handle)["samples"]

    annotated = [
        sample for sample in samples
        if sample.get("json_annotation") and sample.get("ocr_text")
    ]
    model = InvoiceTokenTagger.load("models/invoice_token_tagger.json")

    correct = 0
    total = 0
    by_field = {}
    failures = []

    for sample in annotated:
        expected = _expected_fields(json.loads(sample["json_annotation"]))
        parsed = model.extract_model_only(sample["ocr_text"])["fields"]
        actual = _actual_fields(parsed, expected)

        for field, expected_value in expected.items():
            if expected_value in (None, ""):
                continue

            total += 1
            by_field.setdefault(field, {"correct": 0, "total": 0})
            by_field[field]["total"] += 1
            actual_value = actual.get(field)

            if field in {"seller_name", "client_name"}:
                ok, score = _name_match(actual_value, expected_value, name_threshold)
            elif field == "invoice_date":
                ok = _normalize_date(actual_value) == expected_value
                score = None
            elif field in {"tax_amount", "total_amount"}:
                ok = _amount_match(actual_value, expected_value, amount_tolerance)
                score = None
            else:
                ok = actual_value == expected_value
                score = None

            if ok:
                correct += 1
                by_field[field]["correct"] += 1
            elif len(failures) < 50:
                failures.append({
                    "image": sample["filepath"],
                    "field": field,
                    "expected": expected_value,
                    "actual": actual_value,
                    "name_similarity": score,
                })

    accuracy = correct / total if total else 0.0
    for metrics in by_field.values():
        metrics["accuracy"] = round(metrics["correct"] / metrics["total"], 6)

    return {
        "annotated_samples": len(annotated),
        "accuracy": round(accuracy, 6),
        "correct": correct,
        "total": total,
        "target": target,
        "passed": accuracy >= target,
        "name_similarity_threshold": name_threshold,
        "amount_tolerance": amount_tolerance,
        "by_field": by_field,
        "failures": failures,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate parser accuracy on the annotated High-Quality Invoice Images OCR metadata."
    )
    parser.add_argument("samples", type=Path, help="Path to Hugging Face/FiftyOne samples.json")
    parser.add_argument("--target", type=float, default=0.995)
    parser.add_argument("--name-threshold", type=float, default=85.0)
    parser.add_argument("--amount-tolerance", type=float, default=0.01)
    args = parser.parse_args()

    result = evaluate(args.samples, args.target, args.name_threshold, args.amount_tolerance)
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["passed"] else 1)


if __name__ == "__main__":
    main()
