# Invoice OCR + Structured Extraction (VLM)

This project extracts structured invoice fields from invoice images using a vision-language model (VLM), then evaluates extraction quality and runs basic fraud/anomaly checks.

Primary artifact:
- `infraguard-invoice.ipynb`

## What This Project Does
- Loads invoice image metadata and JSON ground truth from a Kaggle dataset.
- Uses `HuggingFaceTB/SmolVLM-Instruct` for image-to-JSON extraction.
- Runs batch inference across 499 invoices.
- Compares predicted fields vs ground truth with exact/fuzzy/numeric matching.
- Performs simple fraud checks:
  - duplicate invoice detection
  - suspicious seller/invoice consistency checks
  - ghost bill checks (missing seller)

## Notebook Flow
1. Install and import dependencies.
2. Read CSV + parse `Json Data` field.
3. Visualize sample invoices.
4. Define extraction prompt.
5. Load VLM processor/model from Hugging Face.
6. Run single-sample and then batched inference.
7. Flatten/prepare ground truth fields.
8. Evaluate extraction performance.
9. Run fraud/anomaly heuristics.

## Model + Runtime Notes (from executed notebook outputs)
- Model: `HuggingFaceTB/SmolVLM-Instruct`
- Device: CUDA when available, else CPU.
- Approx single-invoice latency note in notebook: 7-11 sec.
- Batch note in notebook: ~1 hour for 499 invoices on Kaggle P100.
- Recorded aggregate extraction accuracy in notebook output: `0.41588576528335564`.

## How To Run

### Option A: Kaggle (recommended)
- Open `infraguard-invoice.ipynb` in a Kaggle Notebook.
- Ensure GPU is enabled for practical runtime.
- Verify dataset path references under `/kaggle/input/...`.
- Run cells top-to-bottom.

### Option B: Local Jupyter
1. Create a Python 3.10+ environment.
2. Install dependencies:
   - `pip install -r requirements.txt`
3. Update dataset/image paths in the notebook (currently Kaggle-specific).
4. Run `infraguard-invoice.ipynb` in JupyterLab/Notebook.

## Current Limitations
- Hardcoded Kaggle paths.
- Prompt-only extraction (no task-specific fine-tuning).
- Evaluation and fraud logic are notebook-centric (not packaged into reusable modules).
- Some heuristics are simplistic and can over-flag realistic vendor names.

## Recommended Next Improvements
- Parameterize config paths and thresholds in a YAML/JSON config.
- Split notebook logic into reusable Python modules (`src/`).
- Add deterministic evaluation script + saved metrics artifact.
- Improve numeric normalization for amount fields.
- Add schema validation and constrained decoding for JSON output.

## Repo Structure
- `infraguard-invoice.ipynb`: Main workflow notebook.
- `requirements.txt`: Python dependencies inferred from notebook imports.
