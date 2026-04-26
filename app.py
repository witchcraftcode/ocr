from fastapi import FastAPI, UploadFile, File
from PIL import Image
import pandas as pd
from model import predict, check_duplicates, check_fraud_flags

app = FastAPI(title="Invoice Fraud Detection API")

# In-memory invoice storage
invoices = []


@app.post("/predict")
async def predict_invoice(file: UploadFile = File(...)):
    """
    Upload a JPG/PNG invoice image, extract fields using Tesseract OCR,
    and run fraud + duplicate checks.
    """
    global invoices

    # Open image
    image = Image.open(file.file).convert("RGB")

    # Run OCR + parsing
    ocr_result = predict(image)

    parsed_invoice = ocr_result["parsed_invoice"]
    parsed_invoice["file_name"] = file.filename
    invoices.append(parsed_invoice)

    # Create DataFrame for fraud/duplicate analysis
    df_resp = pd.DataFrame(invoices)
    fraud_checked = check_fraud_flags(df_resp)
    duplicate_results = check_duplicates(df_resp)

    return {
        "ocr_text": ocr_result["ocr_text"],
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
