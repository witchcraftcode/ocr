# Explainability Report: batch1-0001.jpg

- OCR confidence: **94.14**
- OCR config: `--oem 3 --psm 4 -c preserve_interword_spaces=1`

## Extracted Fields

| Field | Value |
|---|---|
| invoice_number | 51109338 |
| invoice_date | 2013-04-13 |
| seller_name | Andrews, Kirby and Valdez |
| client_name | Becker Ltd |
| tax_percentage | 10 |
| tax_amount | 564.02 |
| gross_worth | 6204.19 |

## Field Provenance

| Field | Matched Boxes | Avg Box Confidence |
|---|---:|---:|
| invoice_number | 1 | 96.0 |
| invoice_date | 3 | 93.3333 |
| seller_name | 4 | 95.75 |
| client_name | 2 | 96.0 |
| tax_percentage | 2 | 96.0 |
| net_worth | 0 | n/a |
| tax_amount | 2 | 94.0 |
| gross_worth | 2 | 96.0 |

## Fraud Reasoning

| Reason |
|---|
| Seller is outside the configured trusted-seller list. |
| Amount consistency check failed: tax_mismatch. |
| Amount consistency check failed: gross_mismatch. |

## Visual Artifacts

- Extracted regions: `/Users/ashimaverma/OCR/reports/explainability_metrics/batch1-0001_regions.jpg`
- Confidence heatmap: `/Users/ashimaverma/OCR/reports/explainability_metrics/batch1-0001_confidence_heatmap.jpg`
- Raw JSON: `/Users/ashimaverma/OCR/reports/explainability_metrics/batch1-0001_explainability.json`
