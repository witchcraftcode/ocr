import pytesseract
from PIL import Image
import pandas as pd
from fuzzywuzzy import fuzz
import re
import json



# -------------------------
# OCR Parsing with Tesseract
# -------------------------
def ocr_with_tesseract(image: Image.Image) -> str:
    """Extract text from image using Tesseract OCR."""
    text = pytesseract.image_to_string(image)
    return text

# ---------- defensive helpers (paste under imports) ----------
def _ensure_df_columns(df: pd.DataFrame, defaults: dict):
    """Ensure required columns exist in the dataframe with safe defaults."""
    for col, default in defaults.items():
        if col not in df.columns:
            if isinstance(default, list):
                if len(default) == len(df):
                    df[col] = default
                else:
                    df[col] = [default[0] if default else None] * len(df)
            else:
                df[col] = [default] * len(df)
    return df


def _parse_amount(num_str: str):
    """Parse OCR numbers like '6 236,77', '6,236.77', '₹6,236.77' safely to float."""
    if not num_str:
        return None
    s = str(num_str).strip()
    s = re.sub(r"[^0-9\.,\-]", "", s)
    s = s.replace(" ", "")
    if "," in s and "." in s:
        s = s.replace(",", "")
    elif "," in s and "." not in s:
        s = s.replace(",", ".")
    try:
        return float(s)
    except Exception:
        return None
# -------------------------------------------------------------


def extract_seller_client(text: str):
    seller_name, seller_address = None, []
    client_name, client_address = None, []

    lines = [l.strip() for l in text.split("\n") if l.strip()]
    capture = None

    for line in lines:
        lower = line.lower()

        if "seller:" in lower and "client:" in lower:
            parts = re.split(r"client:", line, flags=re.IGNORECASE)
            seller_part = parts[0].replace("Seller:", "").strip()
            client_part = parts[1].strip() if len(parts) > 1 else None
            if seller_part:
                seller_name = seller_part
            if client_part:
                client_name = client_part
            capture = None

        elif lower.startswith("seller:"):
            capture = "seller"
            seller_name = line.replace("Seller:", "").strip()

        elif lower.startswith("client:"):
            capture = "client"
            client_name = line.replace("Client:", "").strip()

        elif lower.startswith("tax id") or lower.startswith("items") or lower.startswith("summary"):
            capture = None

        else:
            if capture == "seller":
                if not seller_name:
                    seller_name = line
                else:
                    seller_address.append(line)

            elif capture == "client":
                if not client_name:
                    client_name = line
                else:
                    client_address.append(line)

    return (
        seller_name,
        " ".join(seller_address) if seller_address else None,
        client_name,
        " ".join(client_address) if client_address else None,
    )


# -------------------------
# Item extraction (restricted to Net price column)
# -------------------------
def extract_item_prices(text: str):
    prices = []
    capture = False
    for line in text.splitlines():
        if "net price" in line.lower():
            capture = True
            continue
        if capture:
            # stop if we hit summary section
            if re.search(r"(summary|vat|total|gross)", line, re.IGNORECASE):
                break
            match = re.search(r"(\d[\d\s,\.]*)$", line)
            if match:
                val = _parse_amount(match.group(1))
                if val is not None:
                    prices.append(val)
    return prices


def parse_invoice_text(text: str) -> dict:
    """Parse OCR text into structured invoice fields."""

    # --- invoice number ---
    invoice_number = None
    match = re.search(r"Invoice\s*(?:no|number)[:\s]*([\w-]+)", text, re.IGNORECASE)
    if match:
        invoice_number = match.group(1)

    # --- invoice date ---
    invoice_date = None
    match = re.search(r"Date\s*of\s*issue[:\s]*([\d/-]+)", text, re.IGNORECASE)
    if match:
        invoice_date = match.group(1)

    # seller/client
    seller_name, seller_address, client_name, client_address = extract_seller_client(text)

    # tax percentage
    tax_percentage = None
    match = re.search(r"VAT\s*\[%\]\s*([\d]+)", text, re.IGNORECASE)
    if match:
        tax_percentage = int(match.group(1))

    # gross worth (3rd value in last row)
    gross_worth = None
    lines = [l for l in text.splitlines() if l.strip()]
    if lines:
        last_row = lines[-1].split()
        if len(last_row) >= 3:
            gross_worth = _parse_amount(last_row[2])

    # items → net worth
    item_prices = extract_item_prices(text)
    net_worth = sum(item_prices) if item_prices else None

    # tax amount (value right under VAT)
    tax_amount = None
    match = re.search(r"VAT\s*[\[%\]]*\s*[\d]+\s*([\d\.,]+)", text, re.IGNORECASE)
    if match:
        tax_amount = _parse_amount(match.group(1))

    return {
        "invoice_number": invoice_number,
        "invoice_date": invoice_date,
        "seller_name": seller_name,
        "seller_address": seller_address,
        "client_name": client_name,
        "client_address": client_address,
        "tax_percentage": tax_percentage,
        "net_worth": net_worth,
        "items": item_prices,
        "tax_amount": tax_amount,
        "gross_worth": gross_worth,
    }



# -------------------------
# Duplicate Checks
# -------------------------
def check_duplicates(df: pd.DataFrame):
    results = {}
    df = _ensure_df_columns(df, {"file_name": None, "invoice_number": None, "invoice_date": None})

    exact_dupes = df[df.duplicated(subset=["invoice_number", "invoice_date"], keep=False)]
    results["exact_duplicates"] = exact_dupes[["file_name", "invoice_number", "invoice_date"]].to_dict(orient="records")

    suspect_dupes = []
    for i, row1 in df.iterrows():
        for j, row2 in df.iterrows():
            if i < j:
                score = fuzz.ratio(str(row1['invoice_number']), str(row2['invoice_number']))
                if score > 90 and row1['invoice_date'] == row2['invoice_date']:
                    suspect_dupes.append({
                        "file1": row1.get("file_name"),
                        "file2": row2.get("file_name"),
                        "similarity": score
                    })
    results["fuzzy_duplicates"] = suspect_dupes
    return results


def check_fraud_flags(df: pd.DataFrame):
    df = _ensure_df_columns(df, {
        "invoice_number": None,
        "seller_name": None,
        "gross_worth": 0.0,
        "net_worth": 0.0,
        "tax_percentage": 0.0,
        "tax_amount": 0.0,
        "items": []
    })

    valid_sellers = set(["Amazon", "Flipkart", "Reliance Retail"])

    df["invalid_invoice_number"] = df["invoice_number"].apply(
        lambda x: not str(x).isdigit() if x else True
    )
    df["unknown_seller"] = ~df["seller_name"].isin(valid_sellers)
    df["ghost_bill"] = df["seller_name"].isna() | (df["seller_name"].astype(str).str.strip() == "")

    # calculate expected values
    df["expected_tax"] = df["net_worth"] * (df["tax_percentage"] / 100.0)
    df["expected_gross"] = df["net_worth"] + df["expected_tax"]

    # mismatches
    df["tax_mismatch"] = abs(df["expected_tax"] - df["tax_amount"]) > 1e-2
    df["gross_mismatch"] = abs(df["expected_gross"] - df["gross_worth"]) > 1e-2
    df["net_mismatch"] = abs(df["net_worth"] - sum(df["items"].apply(lambda x: sum(x) if isinstance(x, list) else 0))) > 1e-2

    # final fraud flag (only core booleans)
    df["fraud_flag"] = (
        df["invalid_invoice_number"] |
        df["unknown_seller"] |
        df["ghost_bill"]
    )

    # build custom output dict
    output = []
    for _, row in df.iterrows():
        output.append({
            "invalid_invoice_number": bool(row["invalid_invoice_number"]),
            "unknown_seller": bool(row["unknown_seller"]),
            "ghost_bill": bool(row["ghost_bill"]),
            "fraud_flag": bool(row["fraud_flag"]),
            "inconsistent_amounts": {
                "net_mismatch": bool(row["net_mismatch"]),
                "tax_mismatch": bool(row["tax_mismatch"]),
                "gross_mismatch": bool(row["gross_mismatch"])
            }
        })
    return output


# -------------------------
# Prediction Function
# -------------------------
def predict(image: Image.Image):
    ocr_text = ocr_with_tesseract(image)
    parsed_invoice = parse_invoice_text(ocr_text)

    df = pd.DataFrame([parsed_invoice])
    fraud_checks = check_fraud_flags(df)

    return {
        "ocr_text": ocr_text,
        "parsed_invoice": parsed_invoice,
        "fraud_checks": fraud_checks
    }
