# OCR Invoice Fraud Detection

This repository contains one deployable invoice OCR and fraud-detection system, plus one related research notebook:

- A FastAPI service that accepts invoice images, extracts text with Tesseract OCR, parses key invoice fields, and runs simple fraud or duplicate checks.
- An optional research notebook, `infraguard-invoice.ipynb`, that explores structured invoice extraction with a pretrained vision-language model (VLM).

The production API now uses a custom trained token-tagger model plus its own model decoder for OCR text field extraction. The notebook is not used by the API, Docker image, CI workflow, active-learning loop, or generated metrics.

## Features

- Upload `jpg`, `jpeg`, or `png` invoice images to an API endpoint.
- Extract invoice details such as invoice number, seller, client, tax, net worth, and gross worth.
- Flag simple anomalies like invalid invoice numbers, unknown sellers, and ghost bills.
- Detect exact and fuzzy duplicate invoices.
- Experiment with a notebook-based VLM workflow for structured extraction benchmarking.
- Measure real-world robustness under rotation, noise, low lighting, and template variation.
- Compare the current pipeline against a plain Tesseract OCR baseline.
- Generate per-invoice explainability reports with OCR regions, confidence heatmaps, and fraud reasoning.
- Queue low-confidence invoices for human review and merge corrected labels.
- Train and evaluate a repository-owned custom invoice field extraction model.

## AI Ops Capability Status

| Area | Implemented | CLI / Hook | Documented | In metrics |
|---|---|---|---|---|
| A. Real-world conditions (rotation, noise, low light, templates) | Yes | `tools/collect_metrics.py` | `docs/ROBUSTNESS_AI_OPS_PLAN.md`, `docs/METRICS.md` | `docs/metrics.json` |
| B. Baseline comparison (plain Tesseract OCR) | Yes | `tools/collect_metrics.py` | `docs/ROBUSTNESS_AI_OPS_PLAN.md`, `docs/METRICS.md` | `docs/metrics.json` |
| C. Explainability (regions, heatmaps, fraud reasoning, field provenance) | Yes | `tools/generate_explainability_report.py`, `tools/collect_metrics.py` | `docs/ROBUSTNESS_AI_OPS_PLAN.md`, `docs/METRICS.md` | `docs/metrics.json` |
| D. Active learning / human correction loop | Yes | `tools/active_learning.py`, `tools/collect_metrics.py` | `docs/ROBUSTNESS_AI_OPS_PLAN.md`, `docs/METRICS.md` | `docs/metrics.json` |
| E. Custom trained extraction model | Yes | `tools/train_custom_extractor.py` | `docs/CUSTOM_MODEL.md`, `docs/METRICS.md` | `docs/custom_model_metrics.json` |


## Project Structure

- `app.py`: FastAPI app with upload and fraud report endpoints.
- `model.py`: OCR, duplicate detection, and fraud-checking support logic.
- `tests/test_model.py`: Unit tests for parser behavior, duplicate detection, and fraud flags.
- `tools/evaluate_accuracy.py`: Evaluates the full OCR pipeline against labeled invoice images.
- `tools/evaluate_hq_invoice_dataset.py`: Evaluates parser accuracy on annotated OCR text and structured invoice metadata.
- `tools/collect_metrics.py`: Collects dataset, OCR, extraction, fraud, API, deployment, and impact metrics.
- `tools/generate_explainability_report.py`: Generates OCR box overlays, confidence heatmaps, parsed fields, and fraud reasoning reports.
- `tools/active_learning.py`: Queues low-confidence invoices, creates human correction templates, and merges corrected labels.
- `tools/train_custom_extractor.py`: Trains the custom OCR-token field extraction model and writes a model artifact.
- `custom_invoice_model.py`: Loads, saves, and runs the custom trained token tagger.
- `docs/METRICS.md`: Human-readable metrics report generated from local evaluation scripts.
- `docs/metrics.json`: Machine-readable metrics generated from the same evaluation run.
- `docs/CUSTOM_MODEL.md`: Documents the custom trained model artifact and its standalone accuracy.
- `docs/custom_model_metrics.json`: Raw metrics from the latest custom model training run.
- `docs/ROBUSTNESS_AI_OPS_PLAN.md`: Tracks robustness, baseline, explainability, and active-learning capabilities.
- `models/invoice_token_tagger.json`: Custom trained invoice field extraction model artifact.
- `docker-compose.yml`: One-command Docker deployment for the custom-model FastAPI service.
- `data/hq_invoice_hf/`: Local sample metadata and downloaded invoice images used by the metrics scripts.
- `infraguard-invoice.ipynb`: Optional Kaggle-oriented research notebook for pretrained VLM invoice extraction experiments; not part of the production API or verified metric pipeline.
- `.github/workflows/ci.yml`: GitHub Actions workflow that installs dependencies and runs tests.
- `Dockerfile`: Container setup for the API.
- `requirements.txt`: Python dependencies for the API, evaluation scripts, and tests.
- `requirements-notebook.txt`: Optional heavyweight dependencies for the VLM research notebook only.
- `batch1-0001.jpg`: Sample invoice image.

## Requirements

- Python 3.10+
- Tesseract OCR installed locally if you want to run the API outside Docker

Runtime dependencies are listed in `requirements.txt`. Optional notebook-only dependencies are listed in `requirements-notebook.txt`.

## Local Setup

1. Create and activate a virtual environment.
2. Install Python dependencies:

```bash
pip install -r requirements.txt
```

3. Optional, only if you want to run the VLM research notebook:

```bash
pip install -r requirements-notebook.txt
```

4. Install Tesseract OCR.

On macOS with Homebrew:

```bash
brew install tesseract
```

On Ubuntu or Debian:

```bash
sudo apt-get update
sudo apt-get install -y tesseract-ocr libtesseract-dev
```

## Run The API

Start the FastAPI app locally:

```bash
uvicorn app:app --reload --host 0.0.0.0 --port 9000
```

Then open:

- API root docs: `http://127.0.0.1:9000/docs`
- Health check: `http://127.0.0.1:9000/health`

## API Endpoints

### `GET /health`

Returns deployment health plus the loaded custom model version.

### `POST /predict`

Upload an invoice image and receive:

- raw OCR text
- parsed invoice fields
- fraud check results
- duplicate detection results across uploaded invoices in memory

Example with `curl`:

```bash
curl -X POST "http://127.0.0.1:9000/predict" \
  -H "accept: application/json" \
  -H "Content-Type: multipart/form-data" \
  -F "file=@batch1-0001.jpg"
```

### `GET /fraud-report`

Returns an aggregate fraud and duplicate summary for invoices uploaded during the current process lifetime.

## Run With Docker

Build:

```bash
docker build -t invoice-custom-api:latest .
```

Run:

```bash
docker run --rm --name invoice-custom-api -p 9000:9000 invoice-custom-api:latest
```

Or use Docker Compose:

```bash
docker compose up --build -d
```

Verify the deployed custom model:

```bash
curl http://127.0.0.1:9000/health
curl -X POST "http://127.0.0.1:9000/predict" -F "file=@batch1-0001.jpg"
```

## Notebook Workflow

The notebook explores a separate pretrained VLM-based approach using `HuggingFaceTB/SmolVLM-Instruct` for structured extraction and evaluation.

It is a research artifact, not a production dependency. It contains Kaggle paths, exploratory outputs, and GPU-oriented batch inference code. Do not use its results as the official 99.5% project verification unless they are separately rerun and recorded through the repository metrics workflow.

Use the notebook if you want to:

- compare OCR-style parsing with a VLM approach
- evaluate extraction quality against labeled invoice data
- experiment with batch inference on a GPU-enabled environment such as Kaggle

The notebook performs prompt-based inference and analysis. It does not currently fine-tune `SmolVLM-Instruct`, save LoRA adapters, or produce a custom trained model checkpoint.

## Custom Trained Model

The project includes a custom trained token-tagger model for extracting invoice fields from OCR text. Train or retrain it with:

```bash
python tools/train_custom_extractor.py --samples data/hq_invoice_hf/samples.json --output models/invoice_token_tagger.json --metrics-output docs/custom_model_metrics.json
```

The generated artifact is `models/invoice_token_tagger.json`. Its latest standalone and model-only held-out metrics are recorded in `docs/custom_model_metrics.json` and summarized in `docs/CUSTOM_MODEL.md`.

Important: the current custom model is a real repository-owned trained artifact. The model-only custom pipeline reaches 99% held-out accuracy using its own decoder.

## Current Limitations

- Uploaded invoices are stored only in memory and are lost when the API restarts.
- Fraud rules are heuristic-based and intentionally simple.
- OCR quality depends heavily on image quality and Tesseract output.
- The notebook still contains Kaggle-oriented paths and exploratory code.
- The reported high extraction accuracy applies to the custom token-tagger model plus its model decoder, not to a custom-trained VLM.
- Amount inconsistency checks are returned in the response, but the final `fraud_flag` currently uses invoice number, seller whitelist, and missing seller checks.

## Development

Run the test suite:

```bash
pytest
```

The included CI workflow runs the tests on every push and pull request.

## Accuracy Evaluation

The latest generated metrics are stored in `docs/METRICS.md` and `docs/metrics.json`. The current custom model-only held-out accuracy is `99.4949%` on scored structured fields.

To evaluate a labeled image set against a 99.5% target, create a labeled JSON or JSONL file and run:

```bash
python tools/evaluate_accuracy.py labels.json --image-root ./invoices --target 0.995
```

Example label:

```json
{
  "image": "invoice-001.jpg",
  "expected": {
    "invoice_number": "INV-001",
    "invoice_date": "2026-04-20",
    "seller_name": "Amazon",
    "client_name": "Acme Corp",
    "tax_percentage": 18,
    "net_worth": 100.0,
    "tax_amount": 18.0,
    "gross_worth": 118.0
  }
}
```

The evaluator reports field-level accuracy and exits with a non-zero status if the target is missed.

For the annotated High-Quality Invoice Images OCR metadata, run:

```bash
python tools/evaluate_hq_invoice_dataset.py data/hq_invoice_hf/samples.json --target 0.995
```

This verifier uses the dataset's annotated OCR text and structured JSON fields. Because seller and client names can contain small OCR spelling or punctuation differences, name fields are scored with fuzzy similarity at the default threshold of `85`; numeric fields use exact value matching within `0.01`.

To regenerate the metrics documents, run:

```bash
python tools/collect_metrics.py --samples data/hq_invoice_hf/samples.json --image-root data/hq_invoice_hf
```

## Explainability And Active Learning

Generate a per-invoice explainability report with OCR regions, a confidence heatmap, parsed fields, and fraud reasoning:

```bash
python tools/generate_explainability_report.py batch1-0001.jpg --output-dir reports/explainability
```

Queue low-confidence invoices for human review:

```bash
python tools/active_learning.py queue batch1-0001.jpg --queue data/active_learning/review_queue.jsonl
```

Create and merge human correction labels:

```bash
python tools/active_learning.py template --queue data/active_learning/review_queue.jsonl --output data/active_learning/correction_template.json
python tools/active_learning.py merge data/active_learning/correction_template.json --output data/active_learning/training_labels.jsonl
```

Evaluate merged corrections and optionally regenerate metrics:

```bash
python tools/active_learning.py evaluate --training-labels data/active_learning/training_labels.jsonl --image-root .
python tools/active_learning.py merge data/active_learning/correction_template.json --rerun-metrics
```
