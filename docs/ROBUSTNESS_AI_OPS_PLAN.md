# Robustness, Baselines, Explainability, and Active Learning Status

This document tracks implemented AI-ops capabilities for the OCR + parser pipeline.


## A. Difficult Real-World Conditions

| Condition | Status | Repository Hook | Measurement |
|---|---|---|---|
| Rotated invoices | Measured | Rotation augmentation in `tools/collect_metrics.py` | CER, WER, extraction accuracy by angle |
| Noisy scans | Measured | Deterministic noise augmentation in `tools/collect_metrics.py` | CER, WER, extraction accuracy by noise level |
| Low lighting | Measured | Brightness degradation in `tools/collect_metrics.py` | CER, WER, extraction accuracy by lighting level |
| Different invoice templates | Measured | Template variation checks in `tools/collect_metrics.py` | Template success rate and field accuracy across template styles |

## B. Baseline Comparison Matrix

| Baseline | Status | What To Compare | Notes |
|---|---|---|---|
| Plain Tesseract OCR | Measured | CER, WER, extraction accuracy, latency | Recorded in `docs/METRICS.md` |
| Current parser pipeline | Measured | Field-level accuracy, latency, API response time | Recorded in `docs/METRICS.md` |

## C. Explainability And Reporting

| Feature | Status | Output Artifact |
|---|---|---|
| Extracted text regions | Implemented | Invoice image with OCR boxes overlaid via `tools/generate_explainability_report.py` |
| Confidence heatmap | Implemented | Color-coded confidence image via `tools/generate_explainability_report.py` |
| Field provenance | Implemented | Field-to-OCR-box linking in `tools/generate_explainability_report.py`; recorded in `docs/metrics.json` |
| Fraud reasoning pipeline | Implemented | Report explains invalid invoice number, unknown seller, ghost bill, and amount mismatches |
| Per-invoice report | Implemented | Markdown and JSON report via `tools/generate_explainability_report.py` |
| Benchmark metrics | Measured | Explainability coverage recorded in `docs/METRICS.md` and `docs/metrics.json` |

## D. Active Learning / Human Correction Loop

| Step | Status | Repository Artifact |
|---|---|---|
| Low-confidence flagging | Implemented | `tools/active_learning.py queue ...` |
| Human correction form | Implemented | `tools/active_learning.py template ...` |
| Correction storage | Implemented | `data/active_learning/*.json*` ignored by git via `data/` |
| Retraining/evaluation set update | Implemented | `tools/active_learning.py merge ...` |
| Correction evaluation | Implemented | `tools/active_learning.py evaluate ...` |
| Metrics regeneration after merge | Implemented | `tools/active_learning.py merge ... --rerun-metrics` |
| Benchmark metrics | Measured | Active-learning status recorded in `docs/METRICS.md` and `docs/metrics.json` |

## Acceptance Criteria

| Area | Target |
|---|---|
| Robustness | Report extraction accuracy under rotation, noise, low light, and template variation |
| Baselines | Compare current pipeline against measured OCR baselines |
| Explainability | Produce an invoice-level visual report with boxes, confidence, and fraud reasoning |
| Active learning | Queue low-confidence invoices, save human corrections, evaluate corrected labels, and optionally regenerate metrics |

## Commands

Generate explainability artifacts:

```bash
python tools/generate_explainability_report.py batch1-0001.jpg --output-dir reports/explainability
```

Queue low-confidence invoices for review:

```bash
python tools/active_learning.py queue batch1-0001.jpg --queue data/active_learning/review_queue.jsonl
```

Create a correction template:

```bash
python tools/active_learning.py template --queue data/active_learning/review_queue.jsonl --output data/active_learning/correction_template.json
```

Merge reviewed corrections into training labels:

```bash
python tools/active_learning.py merge data/active_learning/correction_template.json --output data/active_learning/training_labels.jsonl
```

Evaluate merged corrections:

```bash
python tools/active_learning.py evaluate --training-labels data/active_learning/training_labels.jsonl --image-root .
```

Regenerate metrics after merging corrections:

```bash
python tools/active_learning.py merge data/active_learning/correction_template.json --rerun-metrics
```
