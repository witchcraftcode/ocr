# OCR Invoice Fraud Detection

This repository contains two related workflows for invoice understanding:

- A FastAPI service that accepts invoice images, extracts text with Tesseract OCR, parses key invoice fields, and runs simple fraud or duplicate checks.
- A research notebook, `infraguard-invoice.ipynb`, that explores structured invoice extraction with a vision-language model (VLM).

## Features

- Upload `jpg`, `jpeg`, or `png` invoice images to an API endpoint.
- Extract invoice details such as invoice number, seller, client, tax, net worth, and gross worth.
- Flag simple anomalies like invalid invoice numbers, unknown sellers, and ghost bills.
- Detect exact and fuzzy duplicate invoices.
- Experiment with a notebook-based VLM workflow for structured extraction benchmarking.

## Project Structure

- `app.py`: FastAPI app with upload and fraud report endpoints.
- `model.py`: OCR, parsing, duplicate detection, and fraud-checking logic.
- `infraguard-invoice.ipynb`: Notebook for VLM-based invoice extraction experiments.
- `Dockerfile`: Container setup for the API.
- `batch1-0001.jpg`: Sample invoice image.

## Requirements

- Python 3.10+
- Tesseract OCR installed locally if you want to run the API outside Docker

Python dependencies are listed in `requirements.txt`.

## Local Setup

1. Create and activate a virtual environment.
2. Install Python dependencies:

```bash
pip install -r requirements.txt
```

3. Install Tesseract OCR.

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

## API Endpoints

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
docker build -t ocr-invoice-api .
```

Run:

```bash
docker run --rm -p 9000:9000 ocr-invoice-api
```

## Notebook Workflow

The notebook explores a separate VLM-based approach using `HuggingFaceTB/SmolVLM-Instruct` for structured extraction and evaluation.

Use the notebook if you want to:

- compare OCR-style parsing with a VLM approach
- evaluate extraction quality against labeled invoice data
- experiment with batch inference on a GPU-enabled environment such as Kaggle

## Current Limitations

- Uploaded invoices are stored only in memory and are lost when the API restarts.
- Fraud rules are heuristic-based and intentionally simple.
- OCR quality depends heavily on image quality and Tesseract output.
- The notebook still contains Kaggle-oriented paths and exploratory code.

## Development

Run the test suite:

```bash
pytest
```

The included CI workflow runs the tests on every push and pull request.

## Accuracy Evaluation

To prove a 99.5% target, create a labeled JSON or JSONL file and run:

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
