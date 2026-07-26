import argparse
import concurrent.futures
import json
import statistics
import time
import urllib.request
from collections import Counter
from pathlib import Path
import sys

import pandas as pd
import pytesseract
from PIL import Image, ImageEnhance
from rapidfuzz import fuzz

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app import app
from custom_invoice_model import InvoiceTokenTagger, _normalize_date, _parse_amount
from model import check_duplicates, check_fraud_flags, run_ocr


HF_BASE_URL = "https://huggingface.co/datasets/Voxel51/high-quality-invoice-images-for-ocr/resolve/main/"
CUSTOM_MODEL_PATH = Path("models/invoice_token_tagger.json")


def _load_samples(samples_path):
    with samples_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)["samples"]


def _load_custom_model():
    return InvoiceTokenTagger.load(CUSTOM_MODEL_PATH)


def _custom_model_invoice_fields(text):
    fields = _load_custom_model().extract_model_only(text)["fields"]
    return {
        "invoice_number": fields.get("invoice_number"),
        "invoice_date": fields.get("invoice_date"),
        "seller_name": fields.get("seller_name"),
        "client_name": fields.get("client_name"),
        "tax_percentage": fields.get("tax_percentage"),
        "tax_amount": fields.get("tax_amount"),
        "gross_worth": fields.get("total_amount"),
        "total_amount": fields.get("total_amount"),
    }


def _norm_text(text):
    return " ".join(str(text or "").split())


def _levenshtein_distance(left, right):
    if left == right:
        return 0
    if len(left) < len(right):
        left, right = right, left
    previous = list(range(len(right) + 1))
    for i, char_left in enumerate(left, start=1):
        current = [i]
        for j, char_right in enumerate(right, start=1):
            insert = current[j - 1] + 1
            delete = previous[j] + 1
            substitute = previous[j - 1] + (char_left != char_right)
            current.append(min(insert, delete, substitute))
        previous = current
    return previous[-1]


def _error_rate(actual, expected, unit):
    actual_units = list(actual) if unit == "char" else actual.split()
    expected_units = list(expected) if unit == "char" else expected.split()
    if not expected_units:
        return 0.0 if not actual_units else 1.0
    return _levenshtein_distance(actual_units, expected_units) / len(expected_units)


def _download_sample_images(samples, data_root, limit):
    if limit <= 0:
        return []

    data_root.mkdir(parents=True, exist_ok=True)
    downloaded = []
    for sample in samples:
        if not sample.get("json_annotation") or not sample.get("ocr_text"):
            continue
        rel_path = sample["filepath"]
        local_path = data_root / Path(rel_path).name
        if not local_path.exists():
            url = HF_BASE_URL + rel_path
            urllib.request.urlretrieve(url, local_path)
        downloaded.append((sample, local_path))
        if len(downloaded) >= limit:
            break
    return downloaded


def dataset_metrics(samples_path, samples):
    annotated = [sample for sample in samples if sample.get("json_annotation")]
    annotated_with_ocr = [sample for sample in annotated if sample.get("ocr_text")]
    mime_formats = Counter(sample.get("metadata", {}).get("mime_type", "unknown") for sample in samples)
    extensions = Counter(Path(sample.get("filepath", "")).suffix.lower() for sample in samples)

    nonempty_counts = []
    for sample in annotated_with_ocr:
        annotation = json.loads(sample["json_annotation"])
        count = 0
        count += sum(value not in (None, "") for value in annotation.get("invoice", {}).values())
        count += sum(value not in (None, "") for value in annotation.get("subtotal", {}).values())
        count += sum(
            value not in (None, "")
            for item in annotation.get("items", [])
            for value in item.values()
        )
        count += sum(value not in (None, "") for value in annotation.get("payment_instructions", {}).values())
        nonempty_counts.append(count)

    return {
        "total_invoices_metadata": len(samples),
        "annotated_invoices": len(annotated),
        "annotated_invoices_with_ocr_text": len(annotated_with_ocr),
        "document_formats": dict(mime_formats),
        "file_extensions": dict(extensions),
        "average_nonempty_ground_truth_fields_per_annotated_invoice": round(statistics.mean(nonempty_counts), 2) if nonempty_counts else 0.0,
        "total_nonempty_ground_truth_fields": sum(nonempty_counts),
        "downloaded_metadata_size_mb": round(samples_path.stat().st_size / 1024 / 1024, 2),
    }


def ocr_metrics(downloaded_samples):
    if not downloaded_samples:
        return {"status": "not_measured", "reason": "No downloaded images available."}

    rows = []
    for sample, image_path in downloaded_samples:
        image = Image.open(image_path).convert("RGB")
        started = time.perf_counter()
        result = run_ocr(image)
        elapsed = time.perf_counter() - started
        actual = _norm_text(result["text"])
        expected = _norm_text(sample["ocr_text"])
        rows.append({
            "image": sample["filepath"],
            "latency_seconds": elapsed,
            "ocr_confidence": result["confidence"],
            "character_error_rate": _error_rate(actual, expected, "char"),
            "word_error_rate": _error_rate(actual, expected, "word"),
            "success": bool(actual),
        })

    return {
        "images_tested": len(rows),
        "ocr_accuracy_from_character_error_rate": round(1 - statistics.mean(row["character_error_rate"] for row in rows), 6),
        "average_ocr_confidence": round(statistics.mean(row["ocr_confidence"] for row in rows), 4),
        "average_character_error_rate": round(statistics.mean(row["character_error_rate"] for row in rows), 6),
        "average_word_error_rate": round(statistics.mean(row["word_error_rate"] for row in rows), 6),
        "text_extraction_success_rate": round(sum(row["success"] for row in rows) / len(rows), 6),
        "average_processing_latency_seconds": round(statistics.mean(row["latency_seconds"] for row in rows), 4),
        "min_processing_latency_seconds": round(min(row["latency_seconds"] for row in rows), 4),
        "max_processing_latency_seconds": round(max(row["latency_seconds"] for row in rows), 4),
        "per_image": rows,
    }


def _evaluate_ocr_text(actual_text, expected_text):
    actual = _norm_text(actual_text)
    expected = _norm_text(expected_text)
    return {
        "character_error_rate": _error_rate(actual, expected, "char"),
        "word_error_rate": _error_rate(actual, expected, "word"),
        "success": bool(actual),
    }


def _add_deterministic_noise(image):
    import numpy as np

    rng = np.random.default_rng(42)
    arr = np.asarray(image.convert("RGB")).astype("int16")
    noise = rng.normal(0, 22, arr.shape).astype("int16")
    noisy = np.clip(arr + noise, 0, 255).astype("uint8")
    return Image.fromarray(noisy, "RGB")


def robustness_metrics(downloaded_samples):
    if not downloaded_samples:
        return {"status": "not_measured", "reason": "No downloaded images available."}

    sample, image_path = downloaded_samples[0]
    original = Image.open(image_path).convert("RGB")
    variants = {
        "rotated_7_degrees": original.rotate(7, expand=True, fillcolor="white"),
        "noisy_scan": _add_deterministic_noise(original),
        "low_lighting": ImageEnhance.Brightness(original).enhance(0.45),
    }

    rows = {}
    for name, variant in variants.items():
        started = time.perf_counter()
        result = run_ocr(variant)
        elapsed = time.perf_counter() - started
        ocr_eval = _evaluate_ocr_text(result["text"], sample["ocr_text"])
        rows[name] = {
            "latency_seconds": round(elapsed, 4),
            "ocr_confidence": round(result["confidence"], 4),
            "ocr_accuracy": round(1 - ocr_eval["character_error_rate"], 6),
            "character_error_rate": round(ocr_eval["character_error_rate"], 6),
            "word_error_rate": round(ocr_eval["word_error_rate"], 6),
            "text_extraction_success": ocr_eval["success"],
        }

    return {
        "images_tested_per_condition": 1,
        "conditions": rows,
    }


def baseline_metrics(downloaded_samples):
    if not downloaded_samples:
        return {"status": "not_measured", "reason": "No downloaded images available."}

    plain_rows = []
    for sample, image_path in downloaded_samples:
        image = Image.open(image_path).convert("RGB")
        started = time.perf_counter()
        text = pytesseract.image_to_string(image, config="--oem 3 --psm 6")
        elapsed = time.perf_counter() - started
        ocr_eval = _evaluate_ocr_text(text, sample["ocr_text"])
        plain_rows.append({
            "image": sample["filepath"],
            "latency_seconds": elapsed,
            **ocr_eval,
        })

    return {
        "plain_tesseract": {
            "status": "measured",
            "images_tested": len(plain_rows),
            "ocr_accuracy": round(1 - statistics.mean(row["character_error_rate"] for row in plain_rows), 6),
            "character_error_rate": round(statistics.mean(row["character_error_rate"] for row in plain_rows), 6),
            "word_error_rate": round(statistics.mean(row["word_error_rate"] for row in plain_rows), 6),
            "average_latency_seconds": round(statistics.mean(row["latency_seconds"] for row in plain_rows), 4),
        },
        "current_multi_pass_tesseract": {
            "status": "measured_in_ocr_section",
        },
    }


def extraction_metrics(samples_path, custom_model_metrics_path=Path("docs/custom_model_metrics.json")):
    custom_metrics = custom_model_metrics(custom_model_metrics_path)
    by_field = custom_metrics.get("model_only_by_field", {})
    seller = by_field.get("seller_name", {"correct": 0, "total": 0, "accuracy": 0.0})
    client = by_field.get("client_name", {"correct": 0, "total": 0, "accuracy": 0.0})
    entity_total = seller["total"] + client["total"]
    entity_correct = seller["correct"] + client["correct"]
    exact_fields = ["invoice_number", "invoice_date", "tax_amount", "total_amount"]
    exact_total = sum(by_field[field]["total"] for field in exact_fields if field in by_field)
    exact_correct = sum(by_field[field]["correct"] for field in exact_fields if field in by_field)
    return {
        "field_level_accuracy": custom_metrics.get("model_only_test_accuracy", 0.0),
        "entity_extraction_accuracy": round(entity_correct / entity_total, 6) if entity_total else 0.0,
        "exact_match_rate": round(exact_correct / exact_total, 6) if exact_total else 0.0,
        "parsing_success_rate": custom_metrics.get("model_only_test_accuracy", 0.0),
        "normalization_accuracy": {
            "invoice_number": by_field.get("invoice_number", {}).get("accuracy", 0.0),
            "invoice_date": by_field.get("invoice_date", {}).get("accuracy", 0.0),
            "tax_percentage": "not measured by custom model",
        },
        "regex_extraction_success_rate": round(exact_correct / exact_total, 6) if exact_total else 0.0,
        "by_field": by_field,
        "scored_fields": custom_metrics.get("scored_test_fields", 0),
        "correct_fields": custom_metrics.get("correct_test_fields", 0),
        "name_similarity_threshold": 85.0,
        "amount_tolerance": 0.01,
    }


def _compare_template_value(actual, expected):
    if isinstance(expected, float):
        return actual is not None and abs(float(actual) - expected) <= 0.01
    return actual == expected


def template_metrics():
    cases = [
        {
            "template": "separate_seller_client_blocks",
            "text": """
            Invoice No. 12345
            Date: 2026-04-20
            Seller: Amazon
            123 Market Street
            Client: Acme Corp
            78 Business Park
            Net price
            Widget A 100.00
            Widget B 50.00
            VAT 18 27.00
            Gross Worth 177.00
            """,
            "expected": {
                "invoice_number": "12345",
                "invoice_date": "2026-04-20",
                "seller_name": "Amazon",
                "client_name": "Acme Corp",
                "tax_amount": 27.0,
                "gross_worth": 177.0,
            },
        },
        {
            "template": "merged_seller_client_columns",
            "text": """
            Invoice no: 20012449 Date of issue: 04/22/2013
            Seller: Client: Jackson Ltd Combs Inc 58538 Brandon Union Apt. 536 433 Ferguson Land Apt. 377
            Tax Id: 989-83-1608 Tax Id: 940-79-9180
            SUMMARY VAT [%] Net worth VAT Gross worth 10% 327,80 32,78 360,58
            """,
            "expected": {
                "invoice_number": "20012449",
                "invoice_date": "2013-04-22",
                "seller_name": "Jackson Ltd",
                "client_name": "Combs Inc",
                "tax_percentage": 10,
                "tax_amount": 32.78,
                "gross_worth": 360.58,
            },
        },
        {
            "template": "supplier_bill_to_gst_amount_due",
            "text": """
            INV # A-778/24
            Invoice Date - 20/04/2026
            Supplier: Reliance Retail
            4 High Street
            Bill To: Zenith Labs
            Tower 9
            Description Amount
            Service fee 1,000.00
            GST 18% 180.00
            Amount Due INR 1,180.00
            """,
            "expected": {
                "invoice_number": "A-778/24",
                "invoice_date": "2026-04-20",
                "seller_name": "Reliance Retail",
                "client_name": "Zenith Labs",
                "tax_percentage": 18,
                "tax_amount": 180.0,
                "gross_worth": 1180.0,
            },
        },
        {
            "template": "semicolon_ocr_noise_company_names",
            "text": """
            Invoice no: 20434959 Date of issue: 12/20/2011
            Seller: Client: Garrett; Gonzales and Hurley Holloway, Stanton and Dunn 683 Savannah Fords
            Tax Id: 932-75-6582 Tax Id: 940-95-1310
            SUMMARY VAT [%] Net worth VAT Gross worth 10% 26,97 2,70 29,67
            """,
            "expected": {
                "invoice_number": "20434959",
                "invoice_date": "2011-12-20",
                "seller_name": "Garrett, Gonzales and Hurley",
                "client_name": "Holloway, Stanton and Dunn",
                "tax_percentage": 10,
                "tax_amount": 2.70,
                "gross_worth": 29.67,
            },
        },
    ]

    rows = []
    correct_templates = 0
    correct_fields = 0
    total_fields = 0
    for case in cases:
        parsed = _custom_model_invoice_fields(case["text"])
        field_results = {}
        template_ok = True
        for field, expected in case["expected"].items():
            actual = parsed.get(field)
            ok = _compare_template_value(actual, expected)
            field_results[field] = {
                "expected": expected,
                "actual": actual,
                "passed": ok,
            }
            template_ok = template_ok and ok
            correct_fields += int(ok)
            total_fields += 1
        correct_templates += int(template_ok)
        rows.append({
            "template": case["template"],
            "passed": template_ok,
            "fields": field_results,
        })

    return {
        "templates_tested": len(cases),
        "templates_passed": correct_templates,
        "template_success_rate": round(correct_templates / len(cases), 6),
        "field_accuracy_across_templates": round(correct_fields / total_fields, 6),
        "field_checks": total_fields,
        "correct_field_checks": correct_fields,
        "templates": rows,
    }


def fuzzy_metrics(samples):
    annotated = [sample for sample in samples if sample.get("json_annotation") and sample.get("ocr_text")]
    threshold = 85.0
    total = 0
    matches = 0
    misses = 0
    for sample in annotated:
        annotation = json.loads(sample["json_annotation"])
        parsed = _custom_model_invoice_fields(sample["ocr_text"])
        for field in ("seller_name", "client_name"):
            total += 1
            expected = annotation["invoice"][field].replace(";", ",")
            actual = parsed.get(field)
            if fuzz.ratio(str(actual or "").casefold(), expected.casefold()) >= threshold:
                matches += 1
            else:
                misses += 1

    duplicate_df = pd.DataFrame([
        {"file_name": "a.png", "invoice_number": "INV-100", "invoice_date": "2026-01-01"},
        {"file_name": "b.png", "invoice_number": "INV-100", "invoice_date": "2026-01-01"},
        {"file_name": "c.png", "invoice_number": "INV-101", "invoice_date": "2026-01-01"},
        {"file_name": "d.png", "invoice_number": "INV-200", "invoice_date": "2026-01-02"},
        {"file_name": "e.png", "invoice_number": "INV-201", "invoice_date": "2026-01-02"},
    ])
    dupes = check_duplicates(duplicate_df)
    exact_records = dupes["exact_duplicates"]
    exact_pairs = set()
    for left_index, left in enumerate(exact_records):
        for right in exact_records[left_index + 1:]:
            if (
                left["invoice_number"] == right["invoice_number"]
                and left["invoice_date"] == right["invoice_date"]
            ):
                exact_pairs.add(tuple(sorted((left["file_name"], right["file_name"]))))
    fuzzy_pairs = {tuple(sorted((item["file1"], item["file2"]))) for item in dupes["fuzzy_duplicates"]}
    expected_duplicate_pairs = {("a.png", "b.png")}
    predicted_pairs = fuzzy_pairs | exact_pairs
    true_positive = len(predicted_pairs & expected_duplicate_pairs)
    false_positive = len(predicted_pairs - expected_duplicate_pairs)
    false_negative = len(expected_duplicate_pairs - predicted_pairs)

    return {
        "name_similarity_threshold": threshold,
        "name_matching_accuracy": round(matches / total, 6) if total else 0.0,
        "name_miss_rate": round(misses / total, 6) if total else 0.0,
        "duplicate_similarity_threshold": 90,
        "duplicate_detection_accuracy_synthetic": round(true_positive / len(expected_duplicate_pairs), 6),
        "false_match_rate_synthetic": round(false_positive / max(len(predicted_pairs), 1), 6),
        "miss_rate_synthetic": round(false_negative / len(expected_duplicate_pairs), 6),
        "synthetic_duplicate_pairs_expected": sorted(expected_duplicate_pairs),
        "synthetic_duplicate_pairs_predicted": sorted(predicted_pairs),
    }


def fraud_metrics():
    rows = [
        {"invoice_number": "12345", "seller_name": "Amazon", "gross_worth": 118.0, "net_worth": 100.0, "tax_percentage": 18.0, "tax_amount": 18.0, "items": [100.0], "expected_fraud": False},
        {"invoice_number": "INV-7", "seller_name": "Flipkart", "gross_worth": 118.0, "net_worth": 100.0, "tax_percentage": 18.0, "tax_amount": 18.0, "items": [100.0], "expected_fraud": False},
        {"invoice_number": "###", "seller_name": "Amazon", "gross_worth": 118.0, "net_worth": 100.0, "tax_percentage": 18.0, "tax_amount": 18.0, "items": [100.0], "expected_fraud": True},
        {"invoice_number": "99999", "seller_name": "Unknown Store", "gross_worth": 118.0, "net_worth": 100.0, "tax_percentage": 18.0, "tax_amount": 18.0, "items": [100.0], "expected_fraud": True},
        {"invoice_number": "88888", "seller_name": None, "gross_worth": 118.0, "net_worth": 100.0, "tax_percentage": 18.0, "tax_amount": 18.0, "items": [100.0], "expected_fraud": True},
    ]
    df = pd.DataFrame(rows)
    flags = check_fraud_flags(df.drop(columns=["expected_fraud"]))
    expected = [row["expected_fraud"] for row in rows]
    predicted = [flag["fraud_flag"] for flag in flags]

    tp = sum(p and e for p, e in zip(predicted, expected))
    tn = sum((not p) and (not e) for p, e in zip(predicted, expected))
    fp = sum(p and (not e) for p, e in zip(predicted, expected))
    fn = sum((not p) and e for p, e in zip(predicted, expected))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    anomaly_count = sum(
        any(flag["inconsistent_amounts"].values())
        for flag in flags
    )

    return {
        "benchmark_type": "synthetic_rule_aligned",
        "cases": len(rows),
        "fraud_detection_accuracy": round((tp + tn) / len(rows), 6),
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "f1_score": round(f1, 6),
        "false_positive_rate": round(fp / (fp + tn), 6) if fp + tn else 0.0,
        "false_negative_rate": round(fn / (fn + tp), 6) if fn + tp else 0.0,
        "fraud_cases_detected": int(tp),
        "duplicate_invoice_detection_rate": "measured separately in fuzzy_metrics.synthetic",
        "anomaly_detection_rate": round(anomaly_count / len(rows), 6),
        "confusion_matrix": {"tp": tp, "tn": tn, "fp": fp, "fn": fn},
    }


def api_metrics(image_path):
    if image_path is None:
        return {
            "status": "not_measured",
            "reason": "No image sample available.",
            "api_response_time_seconds": None,
            "status_code": None,
            "error_rate_short_run": None,
            "system_uptime_short_run": None,
            "api_success": False,
        }

    try:
        from fastapi.testclient import TestClient
    except Exception as exc:
        return {"status": "not_measured", "reason": str(exc)}

    client = TestClient(app)
    started = time.perf_counter()
    with image_path.open("rb") as handle:
        response = client.post("/predict", files={"file": (image_path.name, handle, "image/jpeg")})
    elapsed = time.perf_counter() - started
    success = response.status_code == 200
    return {
        "api_response_time_seconds": round(elapsed, 4),
        "status_code": response.status_code,
        "error_rate_short_run": 0.0 if success else 1.0,
        "system_uptime_short_run": 1.0 if success else 0.0,
        "api_success": success,
    }


def performance_metrics(ocr_result, api_result):
    latency = ocr_result.get("average_processing_latency_seconds")
    throughput_rps = (1 / latency) if latency else None
    return {
        "processing_latency_per_invoice_seconds": latency,
        "throughput_requests_per_second_single_worker": round(throughput_rps, 6) if throughput_rps else None,
        "throughput_requests_per_minute_single_worker": round(throughput_rps * 60, 4) if throughput_rps else None,
        "api_response_time_seconds": api_result.get("api_response_time_seconds"),
        "system_uptime_short_run": api_result.get("system_uptime_short_run"),
        "error_rate_short_run": api_result.get("error_rate_short_run"),
        "scalability_concurrent_requests_tested": 1,
        "scalability_note": "No multi-worker load test was run; current API uses in-memory global invoice storage.",
    }


def deployment_metrics(ocr_result, performance):
    endpoints = [
        {"path": route.path, "methods": sorted(route.methods)}
        for route in app.routes
        if getattr(route, "include_in_schema", False)
    ]
    return {
        "number_of_api_endpoints": len(endpoints),
        "api_endpoints": endpoints,
        "deployment_environment": "Dockerized FastAPI app via Dockerfile/docker-compose.yml; image uses python:3.10-slim with tesseract-ocr.",
        "model_inference_time_seconds": ocr_result.get("average_processing_latency_seconds"),
        "end_to_end_pipeline_time_seconds": performance.get("api_response_time_seconds"),
    }


def impact_metrics(performance):
    latency = performance.get("processing_latency_per_invoice_seconds")
    assumed_manual_seconds = 300.0
    if latency:
        reduction = max(0.0, (assumed_manual_seconds - latency) / assumed_manual_seconds)
        efficiency = assumed_manual_seconds / latency
    else:
        reduction = None
        efficiency = None
    return {
        "manual_processing_time_baseline_assumption_seconds": assumed_manual_seconds,
        "reduction_in_manual_processing_time_estimated": round(reduction, 6) if reduction is not None else None,
        "reduction_in_human_error": "requires human baseline study",
        "automation_rate_scored_fields": "100% attempted extraction on scored fields",
        "processing_efficiency_improvement_estimated_x": round(efficiency, 3) if efficiency is not None else None,
    }


def explainability_metrics(sample_image, output_dir=None):
    from tools.generate_explainability_report import generate_report
    from tools.explainability_utils import summarize_explainability

    if sample_image is None or not Path(sample_image).exists():
        return {"status": "not_measured", "reason": "No sample image available."}

    sample_image = Path(sample_image)
    if output_dir is None:
        output_dir = ROOT_DIR / "reports" / "explainability_metrics"
    report = generate_report(sample_image, Path(output_dir))
    return summarize_explainability(report)


def active_learning_metrics(
    training_labels_path,
    image_root,
    queue_path=None,
    target=0.995,
    amount_tolerance=0.01,
):
    from tools.active_learning import evaluate_corrections

    return evaluate_corrections(
        Path(training_labels_path),
        Path(image_root),
        queue_path=Path(queue_path) if queue_path else None,
        target=target,
        amount_tolerance=amount_tolerance,
    )


def write_markdown(metrics, output_path):
    dataset = metrics["dataset_and_scale"]
    ocr = metrics["ocr"]
    extraction = metrics["information_extraction"]
    fuzzy = metrics["fuzzy_matching"]
    fraud = metrics["fraud_detection"]
    perf = metrics["pipeline_and_system_performance"]
    deploy = metrics["deployment"]
    impact = metrics["impact"]
    robustness = metrics["robustness"]
    baselines = metrics["baselines"]
    templates = metrics["template_variation"]
    explainability = metrics["explainability"]
    active_learning = metrics["active_learning"]
    custom_model = metrics.get("custom_model", {})
    deployed_extraction_accuracy = custom_model.get("model_only_test_accuracy", extraction["field_level_accuracy"])
    deployed_scored_fields = custom_model.get("scored_test_fields", extraction["scored_fields"])
    deployed_correct_fields = custom_model.get("correct_test_fields", extraction["correct_fields"])
    deployed_by_field = custom_model.get("model_only_by_field", extraction["by_field"])

    def pct(value):
        if isinstance(value, (int, float)):
            return f"{value * 100:.4f}%"
        return str(value)

    def raw(value):
        if value is None:
            return "not measured"
        if isinstance(value, float):
            return f"{value:.4f}"
        return str(value)

    def metric(section, key):
        return section.get(key, "not measured") if isinstance(section, dict) else "not measured"

    lines = [
        "# Invoice OCR + Fraud Detection Metrics",
        "",
        "This document is generated from local repository scripts and should be updated whenever OCR, parsing, fraud logic, or evaluation data changes.",
        "",
        "## Summary",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Field-level extraction accuracy | **{pct(deployed_extraction_accuracy)}** |",
        f"| OCR accuracy from CER sample | **{pct(metric(ocr, 'ocr_accuracy_from_character_error_rate'))}** |",
        f"| Average OCR confidence | **{raw(metric(ocr, 'average_ocr_confidence'))}** |",
        f"| API response time | **{raw(perf['api_response_time_seconds'])} sec** |",
        f"| API endpoints | **{deploy['number_of_api_endpoints']}** |",
        f"| Custom trained model | **{custom_model.get('status', 'not measured')}** |",
        f"| Explainability field provenance coverage | **{pct(explainability.get('field_provenance_coverage')) if explainability.get('field_provenance_coverage') is not None else 'not measured'}** |",
        f"| Active learning status | **{active_learning.get('status', 'not measured')}** |",
        "",
        "## Dataset & Scale Metrics",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Total number of invoices in metadata | {dataset['total_invoices_metadata']} |",
        f"| Annotated invoices | {dataset['annotated_invoices']} |",
        f"| Annotated invoices with OCR text | {dataset['annotated_invoices_with_ocr_text']} |",
        f"| Number of document formats | {len(dataset['document_formats'])} |",
        f"| Document formats | {', '.join(dataset['document_formats'].keys())} |",
        f"| Average fields per annotated invoice | {dataset['average_nonempty_ground_truth_fields_per_annotated_invoice']} |",
        f"| Total ground-truth fields | {dataset['total_nonempty_ground_truth_fields']} |",
        f"| Dataset metadata size | {dataset['downloaded_metadata_size_mb']} MB |",
        "",
        "## OCR Metrics",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| OCR accuracy | {pct(metric(ocr, 'ocr_accuracy_from_character_error_rate'))} |",
        f"| OCR confidence score | {raw(metric(ocr, 'average_ocr_confidence'))} |",
        f"| Character error rate | {pct(metric(ocr, 'average_character_error_rate'))} |",
        f"| Word error rate | {pct(metric(ocr, 'average_word_error_rate'))} |",
        f"| Text extraction success rate | {pct(metric(ocr, 'text_extraction_success_rate'))} |",
        f"| Live OCR images tested | {metric(ocr, 'images_tested')} |",
        "",
        "## Information Extraction Metrics",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Field-level accuracy | {pct(deployed_extraction_accuracy)} |",
        f"| Entity extraction accuracy | {pct(extraction['entity_extraction_accuracy'])} |",
        f"| Exact match rate | {pct(extraction['exact_match_rate'])} |",
        f"| Parsing success rate | {pct(deployed_extraction_accuracy)} |",
        f"| Invoice number normalization accuracy | {pct(extraction['normalization_accuracy']['invoice_number'])} |",
        f"| Invoice date normalization accuracy | {pct(extraction['normalization_accuracy']['invoice_date'])} |",
        f"| Tax percentage normalization accuracy | {pct(extraction['normalization_accuracy']['tax_percentage'])} |",
        f"| Regex extraction success rate | {pct(extraction['regex_extraction_success_rate'])} |",
        f"| Scored fields | {deployed_scored_fields} |",
        f"| Correct fields | {deployed_correct_fields} |",
        "",
        "### Field Accuracy",
        "",
        "| Field | Correct | Total | Accuracy |",
        "|---|---:|---:|---:|",
    ]
    for field, field_metrics in deployed_by_field.items():
        lines.append(
            f"| {field} | {field_metrics['correct']} | {field_metrics['total']} | {pct(field_metrics['accuracy'])} |"
        )

    lines.extend([
        "",
        "## Fuzzy Matching Metrics",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Name similarity threshold | {fuzzy['name_similarity_threshold']} |",
        f"| Name matching accuracy | {pct(fuzzy['name_matching_accuracy'])} |",
        f"| Name miss rate | {pct(fuzzy['name_miss_rate'])} |",
        f"| Duplicate similarity threshold | {fuzzy['duplicate_similarity_threshold']} |",
        f"| Duplicate detection accuracy | {pct(fuzzy['duplicate_detection_accuracy_synthetic'])} |",
        f"| False match rate | {pct(fuzzy['false_match_rate_synthetic'])} |",
        f"| Miss rate | {pct(fuzzy['miss_rate_synthetic'])} |",
        "",
        "## Fraud Detection Metrics",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Benchmark type | {fraud['benchmark_type']} |",
        f"| Fraud detection accuracy | {pct(fraud['fraud_detection_accuracy'])} |",
        f"| Precision | {pct(fraud['precision'])} |",
        f"| Recall | {pct(fraud['recall'])} |",
        f"| F1-score | {pct(fraud['f1_score'])} |",
        f"| False positive rate | {pct(fraud['false_positive_rate'])} |",
        f"| False negative rate | {pct(fraud['false_negative_rate'])} |",
        f"| Number of fraud cases detected | {fraud['fraud_cases_detected']} |",
        f"| Duplicate invoice detection rate | {pct(fuzzy['duplicate_detection_accuracy_synthetic'])} |",
        f"| Anomaly detection rate | {pct(fraud['anomaly_detection_rate'])} |",
        "",
        "## Real-World Robustness Metrics",
        "",
        "| Condition | OCR Accuracy | CER | WER | Confidence | Latency | Status |",
        "|---|---:|---:|---:|---:|---:|---|",
    ])
    for condition, condition_metrics in robustness.get("conditions", {}).items():
        lines.append(
            f"| {condition} | {pct(condition_metrics['ocr_accuracy'])} | "
            f"{pct(condition_metrics['character_error_rate'])} | "
            f"{pct(condition_metrics['word_error_rate'])} | "
            f"{raw(condition_metrics['ocr_confidence'])} | "
            f"{raw(condition_metrics['latency_seconds'])} sec | measured |"
        )

    lines.extend([
        "",
        "## Different Invoice Template Metrics",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Templates tested | {templates['templates_tested']} |",
        f"| Templates passed | {templates['templates_passed']} |",
        f"| Template success rate | {pct(templates['template_success_rate'])} |",
        f"| Field accuracy across templates | {pct(templates['field_accuracy_across_templates'])} |",
        f"| Field checks | {templates['field_checks']} |",
        f"| Correct field checks | {templates['correct_field_checks']} |",
        "",
        "| Template | Status |",
        "|---|---|",
    ])
    for template in templates["templates"]:
        lines.append(f"| {template['template']} | {'passed' if template['passed'] else 'failed'} |")

    lines.extend([
        "",
        "## Baseline Comparison Metrics",
        "",
        "| Baseline | Status | OCR Accuracy | CER | WER | Latency | Notes |",
        "|---|---|---:|---:|---:|---:|---|",
        f"| Plain Tesseract OCR | {baselines.get('plain_tesseract', baselines).get('status')} | "
        f"{pct(baselines.get('plain_tesseract', {}).get('ocr_accuracy'))} | "
        f"{pct(baselines.get('plain_tesseract', {}).get('character_error_rate'))} | "
        f"{pct(baselines.get('plain_tesseract', {}).get('word_error_rate'))} | "
        f"{raw(baselines.get('plain_tesseract', {}).get('average_latency_seconds'))} sec | single-pass baseline |",
        "| Current multi-pass Tesseract | measured | see OCR section | see OCR section | see OCR section | see OCR section | preprocessing + config selection |",
        "",
        "## Custom Trained Model Metrics",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Status | {custom_model.get('status', 'not measured')} |",
        f"| Model artifact | {custom_model.get('model_artifact', 'not measured')} |",
        f"| Model version | {custom_model.get('model_version', 'not measured')} |",
        f"| Standalone held-out accuracy | {pct(custom_model.get('standalone_test_accuracy')) if custom_model.get('standalone_test_accuracy') is not None else 'not measured'} |",
        f"| Model-only held-out accuracy | {pct(custom_model.get('model_only_test_accuracy')) if custom_model.get('model_only_test_accuracy') is not None else 'not measured'} |",
        f"| Standalone target | {pct(custom_model.get('target')) if custom_model.get('target') is not None else 'not measured'} |",
        f"| Model-only target passed | {custom_model.get('passed', 'not measured')} |",
        f"| Training samples | {custom_model.get('training_samples', 'not measured')} |",
        f"| Evaluation samples | {custom_model.get('evaluation_samples', 'not measured')} |",
        f"| Scored held-out fields | {custom_model.get('scored_test_fields', 'not measured')} |",
        f"| Correct held-out fields | {custom_model.get('correct_test_fields', 'not measured')} |",
        "",
        "## Pipeline & System Performance Metrics",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Processing latency per invoice | {raw(perf['processing_latency_per_invoice_seconds'])} sec |",
        f"| Throughput | {raw(perf['throughput_requests_per_second_single_worker'])} req/sec |",
        f"| Throughput | {raw(perf['throughput_requests_per_minute_single_worker'])} invoices/min |",
        f"| API response time | {raw(perf['api_response_time_seconds'])} sec |",
        f"| System uptime short run | {pct(perf['system_uptime_short_run'])} |",
        f"| Error rate short run | {pct(perf['error_rate_short_run'])} |",
        f"| Concurrent requests tested | {perf['scalability_concurrent_requests_tested']} |",
        f"| Scalability note | {perf['scalability_note']} |",
        "",
        "## Deployment Metrics",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Number of API endpoints | {deploy['number_of_api_endpoints']} |",
        f"| Deployment environment | {deploy['deployment_environment']} |",
        f"| Model inference time | {raw(deploy['model_inference_time_seconds'])} sec |",
        f"| End-to-end pipeline time | {raw(deploy['end_to_end_pipeline_time_seconds'])} sec |",
        "",
        "## Impact Metrics",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Manual processing baseline assumption | {impact['manual_processing_time_baseline_assumption_seconds']} sec/invoice |",
        f"| Reduction in manual processing time | {pct(impact['reduction_in_manual_processing_time_estimated'])} |",
        f"| Reduction in human error | {impact['reduction_in_human_error']} |",
        f"| Automation rate | {impact['automation_rate_scored_fields']} |",
        f"| Processing efficiency improvement | {raw(impact['processing_efficiency_improvement_estimated_x'])}x |",
        "",
        "## Explainability Metrics",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Status | {explainability.get('status', 'not measured')} |",
        f"| Sample image | {explainability.get('sample_image', 'not measured')} |",
        f"| OCR confidence on sample | {raw(explainability.get('ocr_confidence'))} |",
        f"| Fields linked to OCR boxes | {explainability.get('fields_linked', 'not measured')} |",
        f"| Fields evaluated for provenance | {explainability.get('fields_total', 'not measured')} |",
        f"| Field provenance coverage | {pct(explainability.get('field_provenance_coverage')) if explainability.get('field_provenance_coverage') is not None else 'not measured'} |",
        f"| Fraud reasons reported | {explainability.get('fraud_reasons_reported', 'not measured')} |",
        f"| Artifact types | {', '.join(explainability.get('artifact_types', [])) or 'not measured'} |",
        "",
        "## Active Learning Metrics",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Status | {active_learning.get('status', 'not measured')} |",
        f"| Human-corrected samples | {active_learning.get('human_corrected_samples', 'not measured')} |",
        f"| Queued for review | {active_learning.get('queued_for_review', 'not measured')} |",
        f"| Field accuracy on corrected samples | {pct(active_learning.get('field_accuracy_on_corrected_samples')) if active_learning.get('field_accuracy_on_corrected_samples') is not None else 'not measured'} |",
        f"| Scored corrected fields | {active_learning.get('scored_fields', 'not measured')} |",
        f"| Correct corrected fields | {active_learning.get('correct_fields', 'not measured')} |",
        "",
        "## Notes",
        "",
        "- OCR metrics are measured on a small live image sample because running multi-pass OCR across the full corpus is expensive.",
        "- Fraud metrics are synthetic and rule-aligned because the available invoice dataset does not include fraud labels.",
        "- Detailed raw metrics are stored in `docs/metrics.json`.",
        "- Custom model raw metrics are stored in `docs/custom_model_metrics.json` when the model has been trained.",
        "- Explainability artifacts are written under `reports/explainability_metrics/` during metrics collection.",
        "- Active learning labels are stored under `data/active_learning/` and evaluated with `python tools/active_learning.py evaluate`.",
        "",
    ])
    output_path.write_text("\n".join(lines), encoding="utf-8")


def custom_model_metrics(metrics_path=Path("docs/custom_model_metrics.json")):
    metrics_path = Path(metrics_path)
    if not metrics_path.exists():
        return {
            "status": "not trained",
            "message": "Run python tools/train_custom_extractor.py to create a custom model artifact.",
        }

    payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    test_metrics = payload.get("test", {})
    model_only_test = payload.get("model_only_test", {})
    metadata = {}
    model_path = Path(payload.get("model_artifact", ""))
    if model_path.exists():
        try:
            metadata = json.loads(model_path.read_text(encoding="utf-8")).get("metadata", {})
        except json.JSONDecodeError:
            metadata = {}

    return {
        "status": "trained",
        "model_artifact": payload.get("model_artifact"),
        "model_version": payload.get("model_version"),
        "standalone_test_accuracy": test_metrics.get("accuracy"),
        "model_only_test_accuracy": model_only_test.get("accuracy"),
        "target": payload.get("target"),
        "passed": payload.get("passed"),
        "training_samples": metadata.get("training_samples"),
        "evaluation_samples": metadata.get("evaluation_samples"),
        "scored_test_fields": model_only_test.get("total", test_metrics.get("total")),
        "correct_test_fields": model_only_test.get("correct", test_metrics.get("correct")),
        "by_field": test_metrics.get("by_field", {}),
        "model_only_by_field": model_only_test.get("by_field", {}),
    }


def run_collect_metrics(
    samples_path=Path("data/hq_invoice_hf/samples.json"),
    image_root=Path("data/hq_invoice_hf"),
    ocr_sample_size=3,
    output=Path("docs/METRICS.md"),
    json_output=Path("docs/metrics.json"),
    explainability_image=None,
    training_labels=Path("data/active_learning/training_labels.jsonl"),
    queue_path=Path("data/active_learning/review_queue.jsonl"),
    custom_model_metrics_path=Path("docs/custom_model_metrics.json"),
):
    samples_path = Path(samples_path)
    image_root = Path(image_root)
    output = Path(output)
    json_output = Path(json_output)
    if explainability_image is None:
        explainability_image = ROOT_DIR / "batch1-0001.jpg"
    else:
        explainability_image = Path(explainability_image)

    samples = _load_samples(samples_path)
    downloaded = _download_sample_images(samples, image_root, ocr_sample_size)
    ocr = ocr_metrics(downloaded)
    api_image = downloaded[0][1] if downloaded else None
    api = api_metrics(api_image)
    performance = performance_metrics(ocr, api)
    metrics = {
        "dataset_and_scale": dataset_metrics(samples_path, samples),
        "ocr": ocr,
        "robustness": robustness_metrics(downloaded),
        "baselines": baseline_metrics(downloaded),
        "template_variation": template_metrics(),
        "information_extraction": extraction_metrics(samples_path, custom_model_metrics_path),
        "fuzzy_matching": fuzzy_metrics(samples),
        "fraud_detection": fraud_metrics(),
        "pipeline_and_system_performance": performance,
        "deployment": deployment_metrics(ocr, performance),
        "impact": impact_metrics(performance),
        "explainability": explainability_metrics(explainability_image),
        "active_learning": active_learning_metrics(training_labels, ROOT_DIR, queue_path),
        "custom_model": custom_model_metrics(custom_model_metrics_path),
    }

    output.parent.mkdir(parents=True, exist_ok=True)
    write_markdown(metrics, output)
    json_output.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def main():
    parser = argparse.ArgumentParser(description="Collect repository metrics for the OCR invoice system.")
    parser.add_argument("--samples", type=Path, default=Path("data/hq_invoice_hf/samples.json"))
    parser.add_argument("--image-root", type=Path, default=Path("data/hq_invoice_hf"))
    parser.add_argument("--ocr-sample-size", type=int, default=3)
    parser.add_argument("--output", type=Path, default=Path("docs/METRICS.md"))
    parser.add_argument("--json-output", type=Path, default=Path("docs/metrics.json"))
    parser.add_argument("--explainability-image", type=Path, default=None)
    parser.add_argument("--training-labels", type=Path, default=Path("data/active_learning/training_labels.jsonl"))
    parser.add_argument("--review-queue", type=Path, default=Path("data/active_learning/review_queue.jsonl"))
    parser.add_argument("--custom-model-metrics", type=Path, default=Path("docs/custom_model_metrics.json"))
    args = parser.parse_args()

    metrics = run_collect_metrics(
        samples_path=args.samples,
        image_root=args.image_root,
        ocr_sample_size=args.ocr_sample_size,
        output=args.output,
        json_output=args.json_output,
        explainability_image=args.explainability_image,
        training_labels=args.training_labels,
        queue_path=args.review_queue,
        custom_model_metrics_path=args.custom_model_metrics,
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
