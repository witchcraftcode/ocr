import os
from pathlib import Path

from fastapi import FastAPI, UploadFile, File
from PIL import Image
import pandas as pd
from custom_invoice_model import InvoiceTokenTagger
from full_invoice_vlm import FullInvoiceVLM
from model import check_duplicates, check_fraud_flags, run_ocr

app = FastAPI(title="Invoice Fraud Detection API")
CUSTOM_MODEL_PATH = "models/invoice_token_tagger.json"
FULL_VLM_MODEL_PATH = os.getenv("FULL_VLM_MODEL_PATH", "models/full_invoice_vlm.pt")
INVOICE_BACKEND = os.getenv("INVOICE_BACKEND", "custom").strip().lower()

custom_model = None
full_vlm_model = None

if INVOICE_BACKEND == "full_vlm":
    if not Path(FULL_VLM_MODEL_PATH).exists():
        raise RuntimeError(
            f"INVOICE_BACKEND=full_vlm requires a trained model at {FULL_VLM_MODEL_PATH}. "
            "Run tools/train_full_vlm.py first."
        )
    full_vlm_model = FullInvoiceVLM.load(FULL_VLM_MODEL_PATH)
elif INVOICE_BACKEND == "custom":
    custom_model = InvoiceTokenTagger.load(CUSTOM_MODEL_PATH)
else:
    raise RuntimeError("INVOICE_BACKEND must be either 'custom' or 'full_vlm'.")

# In-memory invoice storage
invoices = []


@app.get("/health")
async def health():
    """
    Lightweight deployment health check for Docker and load balancers.
    """
    return {
        "status": "ok",
        "backend": INVOICE_BACKEND,
        "uses_tesseract": INVOICE_BACKEND == "custom",
        "model_version": (
            full_vlm_model.metadata.get("version", "full-invoice-vlm-v1")
            if full_vlm_model
            else custom_model.metadata.get("version", "invoice-token-tagger-v1")
        ),
        "model_path": FULL_VLM_MODEL_PATH if full_vlm_model else CUSTOM_MODEL_PATH,
    }


def _predict_with_custom_model(image: Image.Image):
    ocr_result = run_ocr(image)
    extraction = custom_model.extract_model_only(ocr_result["text"])
    fields = extraction["fields"]
    parsed_invoice = {
        "invoice_number": fields.get("invoice_number"),
        "invoice_date": fields.get("invoice_date"),
        "seller_name": fields.get("seller_name"),
        "seller_address": None,
        "client_name": fields.get("client_name"),
        "client_address": None,
        "tax_percentage": fields.get("tax_percentage"),
        "net_worth": None,
        "items": [],
        "tax_amount": fields.get("tax_amount"),
        "gross_worth": fields.get("total_amount"),
    }

    return {
        "ocr_text": ocr_result["text"],
        "ocr_confidence": ocr_result["confidence"],
        "ocr_engine_config": ocr_result["config"],
        "model_version": extraction["model_version"],
        "extraction_sources": extraction["sources"],
        "parsed_invoice": parsed_invoice,
    }


def _predict_with_full_vlm(image: Image.Image):
    extraction = full_vlm_model.extract(image)
    fields = extraction["fields"]
    parsed_invoice = {
        "invoice_number": fields.get("invoice_number"),
        "invoice_date": fields.get("invoice_date"),
        "seller_name": fields.get("seller_name"),
        "seller_address": None,
        "client_name": fields.get("client_name"),
        "client_address": None,
        "tax_percentage": None,
        "net_worth": None,
        "items": [],
        "tax_amount": fields.get("tax_amount"),
        "gross_worth": fields.get("total_amount"),
    }

    return {
        "ocr_text": extraction["text"],
        "ocr_confidence": extraction["average_char_confidence"],
        "ocr_engine_config": "full_vlm_no_tesseract",
        "model_version": extraction["model_version"],
        "extraction_sources": {field: "full_vlm_pixels" for field in parsed_invoice},
        "parsed_invoice": parsed_invoice,
    }


@app.post("/predict")
async def predict_invoice(file: UploadFile = File(...)):
    """
    Upload a JPG/PNG invoice image, extract invoice fields, and run fraud +
    duplicate checks.
    """
    global invoices

    # Open image
    image = Image.open(file.file).convert("RGB")

    if INVOICE_BACKEND == "full_vlm":
        ocr_result = _predict_with_full_vlm(image)
    else:
        ocr_result = _predict_with_custom_model(image)

    parsed_invoice = ocr_result["parsed_invoice"]
    parsed_invoice["file_name"] = file.filename
    invoices.append(parsed_invoice)

    # Create DataFrame for fraud/duplicate analysis
    df_resp = pd.DataFrame(invoices)
    fraud_checked = check_fraud_flags(df_resp)
    duplicate_results = check_duplicates(df_resp)

    return {
        "ocr_text": ocr_result["ocr_text"],
        "ocr_confidence": ocr_result["ocr_confidence"],
        "ocr_engine_config": ocr_result["ocr_engine_config"],
        "model_version": ocr_result["model_version"],
        "backend": INVOICE_BACKEND,
        "extraction_sources": ocr_result["extraction_sources"],
        "parsed_invoice": parsed_invoice,
        "fraud_checks": fraud_checked,
        "duplicates": duplicate_results,
    }



@app.get("/fraud-report")
async def fraud_report():
    """
    Generate fraud + duplicate report for all uploaded invoices.
    """
    global invoices
    if not invoices:
        return {"message": "No invoices uploaded yet."}

    df_resp = pd.DataFrame(invoices)
    fraud_checked = check_fraud_flags(df_resp)
    duplicate_results = check_duplicates(df_resp)

    return {
        "total_invoices": len(invoices),
        "fraud_summary": fraud_checked,
        "duplicates": duplicate_results,
    }
