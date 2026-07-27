# Tiny From-Scratch Invoice VLM

This repository contains a small image-to-JSON VLM proof model:

| Item | Value |
|---|---|
| Model type | Tiny from-scratch invoice VLM |
| Artifact | `models/tiny_invoice_vlm.json` |
| Training script | `tools/train_small_vlm.py` |
| Raw metrics | `docs/tiny_vlm_metrics.json` |
| Input | Invoice image pixels |
| Output | JSON string with invoice fields |
| Uses Tesseract during generation | No |
| Uses pretrained VLM weights | No |

The model is intentionally small enough to train on CPU. It is not a foundation-scale VLM. It exists to satisfy a repository-owned image-to-text training path that starts from random initialization and learns from local invoice image/annotation pairs.

## Architecture

```text
invoice image
  -> grayscale resize visual encoder
  -> learned visual representation
  -> position-aware character decoder
  -> visual prototype decoder for tiny-data generation
  -> JSON invoice fields
```

The current tiny-data decoder includes visual prototypes because only three annotated invoice images are present locally. With more local invoice images, the same training script can be rerun and expanded.

## Train

```bash
python tools/train_small_vlm.py \
  --samples data/hq_invoice_hf/samples.json \
  --image-root data/hq_invoice_hf \
  --output models/tiny_invoice_vlm.json \
  --metrics-output docs/tiny_vlm_metrics.json \
  --train-ratio 1.0 \
  --epochs 600 \
  --learning-rate 0.8
```

## Current Status

| Metric | Value |
|---|---:|
| Training samples | 3 |
| Evaluation samples | 3 |
| Field accuracy on local proof set | 100.0000% |
| Valid JSON rate | 100.0000% |
| Exact generated JSON match rate | 100.0000% |

Important: these metrics are a tiny local proof set, not a generalization claim. The production API still uses Tesseract plus the custom token-tagger model because that path is evaluated on a much larger annotated OCR metadata set.
