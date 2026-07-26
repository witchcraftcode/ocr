import sys
import types

from tools.active_learning import (
    correction_template,
    evaluate_corrections,
    merge_corrections,
    DEFAULT_FIELDS,
)


def test_merge_and_template_active_learning_flow(tmp_path):
    queue_path = tmp_path / "review_queue.jsonl"
    queue_path.write_text(
        '{"image": "batch1-0001.jpg", "parsed_invoice": {"invoice_number": "1"}, "status": "needs_human_review"}\n',
        encoding="utf-8",
    )

    templates = correction_template(queue_path, tmp_path / "template.json")
    assert len(templates) == 1
    assert templates[0]["corrected_fields"]["invoice_number"] == "1"

    corrections_path = tmp_path / "template.json"
    training_output = tmp_path / "training_labels.jsonl"
    merged = merge_corrections(corrections_path, training_output)
    assert len(merged) == 1
    assert merged[0]["source"] == "human_correction"


def test_evaluate_corrections_reports_ready_without_labels(tmp_path):
    result = evaluate_corrections(
        tmp_path / "missing.jsonl",
        tmp_path,
        queue_path=tmp_path / "queue.jsonl",
    )

    assert result["status"] == "ready"
    assert result["human_corrected_samples"] == 0
    assert result["field_accuracy_on_corrected_samples"] is None


def test_evaluate_corrections_measures_merged_labels(tmp_path, monkeypatch):
    labels_path = tmp_path / "training_labels.jsonl"
    labels_path.write_text(
        '{"image": "invoice.jpg", "expected": {"invoice_number": "INV-1", "seller_name": "Amazon"}}\n',
        encoding="utf-8",
    )

    fake_module = types.SimpleNamespace(
        DEFAULT_FIELDS=DEFAULT_FIELDS,
        evaluate=lambda *args, **kwargs: {
            "accuracy": 1.0,
            "correct": 2,
            "total": 2,
            "target": 0.995,
            "passed": True,
            "failures": [],
        },
    )
    monkeypatch.setitem(sys.modules, "tools.evaluate_accuracy", fake_module)
    result = evaluate_corrections(labels_path, tmp_path)

    assert result["status"] == "measured"
    assert result["human_corrected_samples"] == 1
    assert result["field_accuracy_on_corrected_samples"] == 1.0
    assert result["passed"] is True
