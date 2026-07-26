import argparse
import json
from pathlib import Path
import sys

from PIL import Image

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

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


REQUIRED_FIELDS = (
    "invoice_number",
    "invoice_date",
    "seller_name",
    "client_name",
    "tax_percentage",
    "tax_amount",
    "gross_worth",
)


def _field_completeness(parsed):
    filled = sum(parsed.get(field) not in (None, "", []) for field in REQUIRED_FIELDS)
    return filled / len(REQUIRED_FIELDS)


def _load_jsonl(path):
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _append_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=True) + "\n")


def queue_low_confidence(image_paths, queue_path, confidence_threshold, completeness_threshold):
    from custom_invoice_model import InvoiceTokenTagger
    from model import run_ocr

    custom_model = InvoiceTokenTagger.load("models/invoice_token_tagger.json")

    queued = []
    for image_path in image_paths:
        ocr_result = run_ocr(Image.open(image_path).convert("RGB"))
        extraction = custom_model.extract_model_only(ocr_result["text"])
        fields = extraction["fields"]
        parsed_invoice = {
            "invoice_number": fields.get("invoice_number"),
            "invoice_date": fields.get("invoice_date"),
            "seller_name": fields.get("seller_name"),
            "client_name": fields.get("client_name"),
            "tax_percentage": fields.get("tax_percentage"),
            "tax_amount": fields.get("tax_amount"),
            "gross_worth": fields.get("total_amount"),
        }
        completeness = _field_completeness(parsed_invoice)
        needs_review = (
            ocr_result["confidence"] < confidence_threshold
            or completeness < completeness_threshold
        )
        if needs_review:
            queued.append({
                "image": str(image_path),
                "ocr_confidence": ocr_result["confidence"],
                "field_completeness": round(completeness, 4),
                "parsed_invoice": parsed_invoice,
                "status": "needs_human_review",
            })
    _append_jsonl(queue_path, queued)
    return queued


def correction_template(queue_path, output_path):
    rows = _load_jsonl(queue_path)
    templates = []
    for row in rows:
        templates.append({
            "image": row["image"],
            "corrected_fields": row["parsed_invoice"],
            "reviewer": "",
            "notes": "",
        })
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(templates, indent=2), encoding="utf-8")
    return templates


def merge_corrections(corrections_path, training_output):
    corrections = json.loads(corrections_path.read_text(encoding="utf-8"))
    rows = []
    for item in corrections:
        rows.append({
            "image": item["image"],
            "expected": item["corrected_fields"],
            "source": "human_correction",
            "reviewer": item.get("reviewer", ""),
            "notes": item.get("notes", ""),
        })
    _append_jsonl(training_output, rows)
    return rows


def evaluate_corrections(
    training_labels_path,
    image_root,
    queue_path=None,
    target=0.995,
    amount_tolerance=0.01,
    fields=DEFAULT_FIELDS,
):
    queue_rows = _load_jsonl(queue_path) if queue_path else []
    if not training_labels_path.exists():
        return {
            "status": "ready",
            "human_corrected_samples": 0,
            "queued_for_review": len(queue_rows),
            "scored_fields": 0,
            "correct_fields": 0,
            "field_accuracy_on_corrected_samples": None,
            "target": target,
            "passed": None,
            "message": "No merged corrections yet; active-learning workflow is implemented.",
        }

    labels = _load_jsonl(training_labels_path)
    if not labels:
        return {
            "status": "ready",
            "human_corrected_samples": 0,
            "queued_for_review": len(queue_rows),
            "scored_fields": 0,
            "correct_fields": 0,
            "field_accuracy_on_corrected_samples": None,
            "target": target,
            "passed": None,
            "message": "Training labels file is empty.",
        }

    from tools.evaluate_accuracy import evaluate as evaluate_labeled_images

    evaluation = evaluate_labeled_images(
        training_labels_path,
        image_root,
        tuple(fields),
        target,
        amount_tolerance,
    )
    return {
        "status": "measured",
        "human_corrected_samples": len(labels),
        "queued_for_review": len(queue_rows),
        "scored_fields": evaluation["total"],
        "correct_fields": evaluation["correct"],
        "field_accuracy_on_corrected_samples": evaluation["accuracy"],
        "target": target,
        "passed": evaluation["passed"],
        "failures": evaluation["failures"],
    }


def main():
    parser = argparse.ArgumentParser(description="Active-learning queue and correction utilities.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    queue_parser = subparsers.add_parser("queue", help="Queue low-confidence invoices for human review.")
    queue_parser.add_argument("images", nargs="+", type=Path)
    queue_parser.add_argument("--queue", type=Path, default=Path("data/active_learning/review_queue.jsonl"))
    queue_parser.add_argument("--confidence-threshold", type=float, default=85.0)
    queue_parser.add_argument("--completeness-threshold", type=float, default=0.9)

    template_parser = subparsers.add_parser("template", help="Create correction template from review queue.")
    template_parser.add_argument("--queue", type=Path, default=Path("data/active_learning/review_queue.jsonl"))
    template_parser.add_argument("--output", type=Path, default=Path("data/active_learning/correction_template.json"))

    merge_parser = subparsers.add_parser("merge", help="Merge human corrections into training labels JSONL.")
    merge_parser.add_argument("corrections", type=Path)
    merge_parser.add_argument("--output", type=Path, default=Path("data/active_learning/training_labels.jsonl"))
    merge_parser.add_argument("--rerun-metrics", action="store_true")
    merge_parser.add_argument("--metrics-output", type=Path, default=Path("docs/METRICS.md"))
    merge_parser.add_argument("--metrics-json-output", type=Path, default=Path("docs/metrics.json"))

    evaluate_parser = subparsers.add_parser("evaluate", help="Evaluate merged human corrections.")
    evaluate_parser.add_argument(
        "--training-labels",
        type=Path,
        default=Path("data/active_learning/training_labels.jsonl"),
    )
    evaluate_parser.add_argument("--image-root", type=Path, default=Path("."))
    evaluate_parser.add_argument("--queue", type=Path, default=Path("data/active_learning/review_queue.jsonl"))
    evaluate_parser.add_argument("--target", type=float, default=0.995)
    evaluate_parser.add_argument("--amount-tolerance", type=float, default=0.01)

    args = parser.parse_args()
    if args.command == "queue":
        rows = queue_low_confidence(args.images, args.queue, args.confidence_threshold, args.completeness_threshold)
        result = {"records": len(rows)}
    elif args.command == "template":
        rows = correction_template(args.queue, args.output)
        result = {"records": len(rows)}
    elif args.command == "evaluate":
        result = evaluate_corrections(
            args.training_labels,
            args.image_root,
            queue_path=args.queue,
            target=args.target,
            amount_tolerance=args.amount_tolerance,
        )
    else:
        rows = merge_corrections(args.corrections, args.output)
        result = {"records": len(rows)}
        if args.rerun_metrics:
            from tools.collect_metrics import run_collect_metrics

            metrics = run_collect_metrics(
                output=args.metrics_output,
                json_output=args.metrics_json_output,
                training_labels=args.output,
            )
            result["metrics_regenerated"] = True
            result["active_learning"] = metrics.get("active_learning", {})
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
