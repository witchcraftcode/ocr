from fastapi import FastAPI, UploadFile, File
from PIL import Image
import pandas as pd
from custom_invoice_model import InvoiceTokenTagger
from model import check_duplicates, check_fraud_flags, run_ocr

app = FastAPI(title="Invoice Fraud Detection API")
CUSTOM_MODEL_PATH = "models/invoice_token_tagger.json"
custom_model = InvoiceTokenTagger.load(CUSTOM_MODEL_PATH)

# In-memory invoice storage
invoices = []


@app.get("/health")
async def health():
    """
    Lightweight deployment health check for Docker and load balancers.
    """
    return {
        "status": "ok",
        "model_version": custom_model.metadata.get("version", "invoice-token-tagger-v1"),
        "model_path": CUSTOM_MODEL_PATH,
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


@app.post("/predict")
async def predict_invoice(file: UploadFile = File(...)):
    """
    Upload a JPG/PNG invoice image, extract fields using the trained custom
    model, and run fraud + duplicate checks.
    """
    global invoices

    # Open image
    image = Image.open(file.file).convert("RGB")

    # Run OCR + custom model extraction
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
        "model_version": ocr_result["model_version"],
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
