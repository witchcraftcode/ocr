# Invoice OCR + Fraud Detection Metrics

This document is generated from local repository scripts and should be updated whenever OCR, parsing, fraud logic, or evaluation data changes.

## Summary

| Metric | Value |
|---|---:|
| Field-level extraction accuracy | **99.4949%** |
| OCR accuracy from CER sample | **96.6940%** |
| Average OCR confidence | **94.7893** |
| API response time | **8.5550 sec** |
| API endpoints | **3** |
| Custom trained model | **trained** |
| Full from-scratch VLM | **experimental; not replacement-ready** |
| Explainability field provenance coverage | **87.5000%** |
| Active learning status | **ready** |

## Dataset & Scale Metrics

| Metric | Value |
|---|---:|
| Total number of invoices in metadata | 8106 |
| Annotated invoices | 1414 |
| Annotated invoices with OCR text | 1414 |
| Number of document formats | 1 |
| Document formats | image/jpeg |
| Average fields per annotated invoice | 20.12 |
| Total ground-truth fields | 28455 |
| Dataset metadata size | 6.48 MB |

## OCR Metrics

| Metric | Value |
|---|---:|
| OCR accuracy | 96.6940% |
| OCR confidence score | 94.7893 |
| Character error rate | 3.3060% |
| Word error rate | 6.1615% |
| Text extraction success rate | 100.0000% |
| Live OCR images tested | 3 |

## Information Extraction Metrics

| Metric | Value |
|---|---:|
| Field-level accuracy | 99.4949% |
| Entity extraction accuracy | 99.2933% |
| Exact match rate | 99.4695% |
| Parsing success rate | 99.4949% |
| Invoice number normalization accuracy | 100.0000% |
| Invoice date normalization accuracy | 100.0000% |
| Tax percentage normalization accuracy | not measured by custom model |
| Regex extraction success rate | 99.4695% |
| Scored fields | 1980 |
| Correct fields | 1970 |

### Field Accuracy

| Field | Correct | Total | Accuracy |
|---|---:|---:|---:|
| invoice_number | 283 | 283 | 100.0000% |
| invoice_date | 283 | 283 | 100.0000% |
| seller_name | 280 | 283 | 98.9399% |
| client_name | 282 | 283 | 99.6466% |
| tax_percentage | 283 | 283 | 100.0000% |
| tax_amount | 282 | 282 | 100.0000% |
| total_amount | 277 | 283 | 97.8799% |

## Fuzzy Matching Metrics

| Metric | Value |
|---|---:|
| Name similarity threshold | 85.0 |
| Name matching accuracy | 98.8331% |
| Name miss rate | 1.1669% |
| Duplicate similarity threshold | 90 |
| Duplicate detection accuracy | 100.0000% |
| False match rate | 0.0000% |
| Miss rate | 0.0000% |

## Fraud Detection Metrics

| Metric | Value |
|---|---:|
| Benchmark type | synthetic_rule_aligned |
| Fraud detection accuracy | 100.0000% |
| Precision | 100.0000% |
| Recall | 100.0000% |
| F1-score | 100.0000% |
| False positive rate | 0.0000% |
| False negative rate | 0.0000% |
| Number of fraud cases detected | 3 |
| Duplicate invoice detection rate | 100.0000% |
| Anomaly detection rate | 100.0000% |

## Real-World Robustness Metrics

| Condition | OCR Accuracy | CER | WER | Confidence | Latency | Status |
|---|---:|---:|---:|---:|---:|---|
| rotated_7_degrees | 87.8125% | 12.1875% | 33.9506% | 82.4157 | 9.2493 sec | measured |
| noisy_scan | 93.5417% | 6.4583% | 11.7284% | 94.7500 | 14.0366 sec | measured |
| low_lighting | 92.6042% | 7.3958% | 9.2593% | 95.0312 | 8.6408 sec | measured |

## Different Invoice Template Metrics

| Metric | Value |
|---|---:|
| Templates tested | 4 |
| Templates passed | 4 |
| Template success rate | 100.0000% |
| Field accuracy across templates | 100.0000% |
| Field checks | 27 |
| Correct field checks | 27 |

| Template | Status |
|---|---|
| separate_seller_client_blocks | passed |
| merged_seller_client_columns | passed |
| supplier_bill_to_gst_amount_due | passed |
| semicolon_ocr_noise_company_names | passed |

## Baseline Comparison Metrics

| Baseline | Status | OCR Accuracy | CER | WER | Latency | Notes |
|---|---|---:|---:|---:|---:|---|
| Plain Tesseract OCR | measured | 97.9279% | 2.0721% | 5.4973% | 0.4992 sec | single-pass baseline |
| Current multi-pass Tesseract | measured | see OCR section | see OCR section | see OCR section | see OCR section | preprocessing + config selection |

## Custom Trained Model Metrics

| Metric | Value |
|---|---:|
| Status | trained |
| Model artifact | models/invoice_token_tagger.json |
| Model version | invoice-token-tagger-v1 |
| Standalone held-out accuracy | 71.3131% |
| Model-only held-out accuracy | 99.4949% |
| Standalone target | 99.0000% |
| Model-only target passed | True |
| Training samples | 1131 |
| Evaluation samples | 283 |
| Scored held-out fields | 1980 |
| Correct held-out fields | 1970 |

## Full From-Scratch VLM Metrics

| Metric | Value |
|---|---:|
| Status | experimental |
| Model artifact | models/full_invoice_vlm.pt |
| Model version | full-invoice-vlm-v2 |
| Model type | from_scratch_cnn_attention_gru_vlm |
| Uses Tesseract at inference | False |
| Uses pretrained VLM weights | False |
| Training samples in latest run | 1272 |
| Evaluation samples in latest run | 142 |
| Epochs | 20 |
| Held-out field accuracy | 0.1667% |
| Held-out valid JSON rate | 100.0000% |
| Replacement status | not enabled until evaluation matches or beats Tesseract |

The full VLM exists as a real PyTorch image-to-JSON model trained from random initialization on the Kaggle invoice-image data path. Its latest recorded run produces valid JSON on held-out examples but mostly wrong field values, so the default API remains on the validated Tesseract plus custom-token-tagger backend.

## Pipeline & System Performance Metrics

| Metric | Value |
|---|---:|
| Processing latency per invoice | 7.4826 sec |
| Throughput | 0.1336 req/sec |
| Throughput | 8.0186 invoices/min |
| API response time | 8.5550 sec |
| System uptime short run | 100.0000% |
| Error rate short run | 0.0000% |
| Concurrent requests tested | 1 |
| Scalability note | No multi-worker load test was run; current API uses in-memory global invoice storage. |

## Deployment Metrics

| Metric | Value |
|---|---:|
| Number of API endpoints | 3 |
| Deployment environment | Dockerized FastAPI app via Dockerfile/docker-compose.yml; image uses python:3.10-slim with tesseract-ocr. |
| Model inference time | 7.4826 sec |
| End-to-end pipeline time | 8.5550 sec |

## Impact Metrics

| Metric | Value |
|---|---:|
| Manual processing baseline assumption | 300.0 sec/invoice |
| Reduction in manual processing time | 97.5058% |
| Reduction in human error | requires human baseline study |
| Automation rate | 100% attempted extraction on scored fields |
| Processing efficiency improvement | 40.0930x |

## Explainability Metrics

| Metric | Value |
|---|---:|
| Status | measured |
| Sample image | /Users/ashimaverma/OCR/batch1-0001.jpg |
| OCR confidence on sample | 94.1408 |
| Fields linked to OCR boxes | 7 |
| Fields evaluated for provenance | 8 |
| Field provenance coverage | 87.5000% |
| Fraud reasons reported | 3 |
| Artifact types | confidence_heatmap, explainability_json, markdown_report, regions_image |

## Active Learning Metrics

| Metric | Value |
|---|---:|
| Status | ready |
| Human-corrected samples | 0 |
| Queued for review | 0 |
| Field accuracy on corrected samples | not measured |
| Scored corrected fields | 0 |
| Correct corrected fields | 0 |

## Notes

- OCR metrics are measured on a small live image sample because running multi-pass OCR across the full corpus is expensive.
- Fraud metrics are synthetic and rule-aligned because the available invoice dataset does not include fraud labels.
- Detailed raw metrics are stored in `docs/metrics.json`.
- Custom model raw metrics are stored in `docs/custom_model_metrics.json` when the model has been trained.
- Full VLM raw metrics are stored in `docs/full_vlm_metrics.json` when the model has been trained.
- Explainability artifacts are written under `reports/explainability_metrics/` during metrics collection.
- Active learning labels are stored under `data/active_learning/` and evaluated with `python tools/active_learning.py evaluate`.
