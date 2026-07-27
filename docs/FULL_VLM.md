# Full From-Scratch Invoice VLM

This project now includes a repository-owned full invoice VLM path in `full_invoice_vlm.py` and `tools/train_full_vlm.py`.

## What Was Built

The model is an OCR-free image-to-text network trained from random initialization:

- A convolutional visual encoder reads invoice pixels directly.
- Explicit page coordinates are appended to each visual patch.
- Learned spatial attention lets each generated character attend to the visual feature map.
- A GRU character decoder generates a compact JSON object.
- The tokenizer is built from the training targets.
- The training script uses supervised image/annotation pairs from the invoice dataset.
- The inference path does not call Tesseract and does not load pretrained VLM weights.

The generated JSON fields are:

- `invoice_number`
- `invoice_date`
- `seller_name`
- `client_name`
- `tax_amount`
- `total_amount`

## Dataset

The intended dataset is downloaded with KaggleHub:

```python
import kagglehub

path = kagglehub.dataset_download("osamahosamabdellatif/high-quality-invoice-images-for-ocr")
print("Path to dataset files:", path)
```

The local training script can download it directly:

```bash
python tools/train_full_vlm.py --download-kaggle
```

Or use an already-downloaded dataset root:

```bash
python tools/train_full_vlm.py \
  --dataset-root /path/to/high-quality-invoice-images-for-ocr/versions/3 \
  --output models/full_invoice_vlm.pt \
  --metrics-output docs/full_vlm_metrics.json \
  --epochs 100 \
  --batch-size 16 \
  --hidden-size 128 \
  --image-size 96
```

The loader scans the Kaggle-style CSV files, matches each `File Name` to an image, reads the `Json Data` annotation, and converts the annotation into the canonical target JSON used for training.

## Current Metrics

The latest local run trained on all 1,414 matched Kaggle image/annotation pairs discovered by the loader:

- Training examples: 1,272
- Held-out examples: 142
- Epochs: 20
- Artifact: `models/full_invoice_vlm.pt`
- Metrics: `docs/full_vlm_metrics.json`
- Uses Tesseract: `false`
- Uses pretrained VLM: `false`
- Held-out field accuracy: `0.1667%`
- Held-out valid JSON rate: `100.0000%`

The attention decoder fixed the earlier invalid/repeating JSON failure mode, but the model still generates mostly wrong field values on unseen invoices. That means the model exists and is trained from scratch, but it is not yet good enough to replace the current Tesseract-backed production pipeline.

## API Backend

The FastAPI service supports two backends:

- `INVOICE_BACKEND=custom`: default validated pipeline, Tesseract OCR plus the trained custom token tagger.
- `INVOICE_BACKEND=full_vlm`: OCR-free full VLM inference from `models/full_invoice_vlm.pt`.

Run the experimental full VLM backend with:

```bash
INVOICE_BACKEND=full_vlm uvicorn app:app --reload --host 0.0.0.0 --port 9000
```

The full VLM backend is intentionally opt-in until its recorded held-out metrics match or beat the current OCR pipeline.

## Why It Is Not The Default Yet

Replacing Tesseract with a from-scratch VLM is a model-quality decision, not only a code switch. The current production path has measured high extraction accuracy from annotated OCR text. The full VLM has an implemented replacement path, but its current metric file says it fails the replacement gate.

To make it production-ready, the next training work should improve sequence generation and visual grounding, for example:

- increase image resolution and model capacity
- train for longer with validation-based checkpoint selection
- try a transformer decoder or CTC/segmentation-assisted OCR-free objective
- add validation-time constrained JSON decoding
- tune EOS handling so generation terminates cleanly
- compare against the existing Tesseract-backed pipeline on the same held-out split
