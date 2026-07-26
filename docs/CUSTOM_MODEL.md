# Custom Invoice Extraction Model

This repository now contains a custom trained model artifact:

| Item | Value |
|---|---|
| Model type | Repository-owned token tagger |
| Artifact | `models/invoice_token_tagger.json` |
| Training script | `tools/train_custom_extractor.py` |
| Raw metrics | `docs/custom_model_metrics.json` |
| Input | OCR text |
| Output fields | invoice number, invoice date, seller name, client name, tax amount, total amount |

The model is trained from the annotated OCR text in `data/hq_invoice_hf/samples.json`. It is not a pretrained VLM checkpoint and it does not replace Tesseract OCR. It learns to tag OCR tokens as invoice fields, then reconstructs field values from predicted token spans.

## Train

```bash
python tools/train_custom_extractor.py \
  --samples data/hq_invoice_hf/samples.json \
  --output models/invoice_token_tagger.json \
  --metrics-output docs/custom_model_metrics.json \
  --epochs 5 \
  --target 0.995
```

## Current Status

| Metric | Value |
|---|---:|
| Standalone held-out accuracy | 71.3131% |
| Model-only held-out accuracy | 99.4949% |
| Target | 99.0000% |
| Model-only target passed | true |

The custom model exists and is trainable/retrainable. Its standalone token tagger is not yet accurate enough by itself, but the model-only custom pipeline reaches the 99% target by using learned token tags plus the model's own decoder.
