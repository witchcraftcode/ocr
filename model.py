import pytesseract
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
import pandas as pd
try:
    from rapidfuzz import fuzz
except ImportError:
    from fuzzywuzzy import fuzz
import re
import json

try:
    from dateutil import parser as date_parser
except ImportError:
    date_parser = None


VALID_SELLERS = ("Amazon", "Flipkart", "Reliance Retail")
AMOUNT_TOKEN_PATTERN = r"(?<![\d\.,])-?(?:\d{1,3}(?:[ \t]\d{3})+|\d+)[\.,]\d{2}"



# -------------------------
# OCR Parsing with Tesseract
# -------------------------
def _prepare_ocr_variants(image: Image.Image):
    """Build OCR-friendly image variants without requiring OpenCV."""
    rgb = image.convert("RGB")
    gray = ImageOps.grayscale(rgb)

    scale = 2 if max(gray.size) < 3000 else 1
    if scale > 1:
        gray = gray.resize((gray.width * scale, gray.height * scale), Image.Resampling.LANCZOS)

    enhanced = ImageOps.autocontrast(gray)
    enhanced = ImageEnhance.Contrast(enhanced).enhance(1.8)
    sharpened = enhanced.filter(ImageFilter.SHARPEN)
    thresholded = sharpened.point(lambda px: 255 if px > 175 else 0, mode="1")

    return [rgb, enhanced, sharpened, thresholded.convert("L")]


def _ocr_confidence(data: dict) -> float:
    confidences = []
    for raw_conf in data.get("conf", []):
        try:
            conf = float(raw_conf)
        except (TypeError, ValueError):
            continue
        if conf >= 0:
            confidences.append(conf)
    return sum(confidences) / len(confidences) if confidences else 0.0


def _text_from_tesseract_data(data: dict) -> str:
    """Rebuild readable lines from Tesseract word boxes."""
    rows = []
    word_count = len(data.get("text", []))
    for idx in range(word_count):
        word = str(data["text"][idx]).strip()
        if not word:
            continue
        try:
            conf = float(data["conf"][idx])
        except (TypeError, ValueError):
            conf = -1
        if conf < 0:
            continue
        rows.append({
            "block": int(data["block_num"][idx]),
            "paragraph": int(data["par_num"][idx]),
            "line": int(data["line_num"][idx]),
            "left": int(data["left"][idx]),
            "word": word,
        })

    lines = []
    current_key = None
    current_words = []
    for row in sorted(rows, key=lambda item: (item["block"], item["paragraph"], item["line"], item["left"])):
        key = (row["block"], row["paragraph"], row["line"])
        if key != current_key and current_words:
            lines.append(" ".join(current_words))
            current_words = []
        current_key = key
        current_words.append(row["word"])
    if current_words:
        lines.append(" ".join(current_words))

    return "\n".join(lines)


def run_ocr(image: Image.Image) -> dict:
    """Run all OCR variants and return the best text plus confidence metadata."""
    configs = (
        "--oem 3 --psm 6 -c preserve_interword_spaces=1",
        "--oem 3 --psm 4 -c preserve_interword_spaces=1",
        "--oem 3 --psm 11 -c preserve_interword_spaces=1",
    )
    best = {"text": "", "confidence": 0.0, "config": None, "variant": None}

    for variant_index, variant in enumerate(_prepare_ocr_variants(image)):
        for config in configs:
            data = pytesseract.image_to_data(
                variant,
                config=config,
                output_type=pytesseract.Output.DICT,
            )
            text = _text_from_tesseract_data(data)
            score = _ocr_confidence(data)
            if score > best["confidence"] and text:
                best = {
                    "text": text,
                    "confidence": score,
                    "config": config,
                    "variant": variant_index,
                }

    if best["text"]:
        return best

    fallback_config = "--oem 3 --psm 6 -c preserve_interword_spaces=1"
    return {
        "text": pytesseract.image_to_string(image, config=fallback_config),
        "confidence": 0.0,
        "config": fallback_config,
        "variant": "fallback",
    }


def ocr_with_tesseract(image: Image.Image) -> str:
    """Extract text from image using Tesseract OCR with confidence-based preprocessing."""
    return run_ocr(image)["text"]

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


def _extract_amount_tokens(line: str):
    return [_parse_amount(value) for value in re.findall(AMOUNT_TOKEN_PATTERN, line)]


def _normalize_label(label: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", label.lower()).strip()


def _find_labeled_value(text: str, labels, value_pattern=r"(.+)"):
    label_pattern = "|".join(re.escape(label) for label in labels)
    pattern = rf"(?:{label_pattern})\s*[:#.\-]?\s*{value_pattern}"
    match = re.search(pattern, text, re.IGNORECASE)
    return match.group(1).strip() if match else None


def _normalize_invoice_number(value):
    if not value:
        return None
    value = re.sub(r"[^A-Z0-9\-\/]", "", str(value).upper())
    return value or None


def _normalize_date(value):
    if not value:
        return None
    value = str(value).strip()
    if date_parser is None:
        return value
    try:
        parsed = date_parser.parse(value, dayfirst=False, fuzzy=True)
    except (TypeError, ValueError, OverflowError):
        return value
    return parsed.date().isoformat()


def _extract_amount_after_labels(text: str, labels):
    label_pattern = "|".join(re.escape(label) for label in labels)
    pattern = rf"(?:{label_pattern})[^\d\-]*(-?\d[\d \t,\.]*)"
    for line in text.splitlines():
        matches = re.findall(pattern, line, re.IGNORECASE)
        for raw in reversed(matches):
            amount = _parse_amount(raw)
            if amount is not None:
                return amount
    return None


def _safe_round(value):
    return round(float(value), 2) if value is not None else None


def _reconcile_amounts(parsed: dict) -> dict:
    """Fill missing totals when two invoice amount fields agree mathematically."""
    net = parsed.get("net_worth")
    tax = parsed.get("tax_amount")
    gross = parsed.get("gross_worth")
    rate = parsed.get("tax_percentage")

    if net is None and gross is not None and tax is not None:
        net = gross - tax
    if tax is None and net is not None and rate is not None:
        tax = net * rate / 100.0
    if gross is None and net is not None and tax is not None:
        gross = net + tax
    if net is None and gross is not None and rate is not None:
        net = gross / (1 + rate / 100.0)
        tax = gross - net if tax is None else tax

    parsed["net_worth"] = _safe_round(net)
    parsed["tax_amount"] = _safe_round(tax)
    parsed["gross_worth"] = _safe_round(gross)
    return parsed


def _canonical_seller_name(value):
    if not value:
        return None
    cleaned = re.sub(r"\s+", " ", str(value)).strip()
    best_name = None
    best_score = 0
    for seller in VALID_SELLERS:
        score = fuzz.ratio(cleaned.lower(), seller.lower())
        if score > best_score:
            best_name = seller
            best_score = score
    return best_name if best_score >= 88 else cleaned


def _looks_like_section_break(line: str) -> bool:
    normalized = _normalize_label(line)
    return normalized.startswith((
        "tax id",
        "items",
        "summary",
        "invoice",
        "date",
        "vat",
        "total",
        "gross",
        "net",
    ))


def _split_two_column_party_line(line: str):
    parts = re.split(r"\s{2,}", line.strip(), maxsplit=1)
    if len(parts) == 2:
        return parts[0].strip(), parts[1].strip()

    tokens = line.strip().split()
    suffixes = {"ltd", "limited", "llc", "inc", "corp", "corporation", "company", "co"}
    if len(tokens) >= 4 and tokens[-1].rstrip(".").lower() in suffixes:
        return " ".join(tokens[:-2]).strip(), " ".join(tokens[-2:]).strip()
    return line.strip(), None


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
            capture = None if seller_name or client_name else "seller_client_columns"

        elif re.match(r"^(seller|vendor|supplier|from)\b", lower):
            capture = "seller"
            seller_name = re.sub(r"^(seller|vendor|supplier|from)\s*[:#.\-]?\s*", "", line, flags=re.IGNORECASE).strip()

        elif re.match(r"^(client|customer|bill to|buyer|to)\b", lower):
            capture = "client"
            client_name = re.sub(r"^(client|customer|bill to|buyer|to)\s*[:#.\-]?\s*", "", line, flags=re.IGNORECASE).strip()

        elif _looks_like_section_break(line):
            capture = None

        else:
            if capture == "seller_client_columns":
                seller_part, client_part = _split_two_column_party_line(line)
                seller_name = seller_name or seller_part
                client_name = client_name or client_part
                capture = "seller_client_addresses"

            elif capture == "seller_client_addresses":
                seller_part, client_part = _split_two_column_party_line(line)
                if seller_part:
                    seller_address.append(seller_part)
                if client_part:
                    client_address.append(client_part)

            elif capture == "seller":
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
        if re.search(r"\b(net\s*price|unit\s*price|amount|line\s*total)\b", line, re.IGNORECASE):
            capture = True
            continue
        if capture:
            # stop if we hit summary section
            if re.search(r"(summary|vat|gst|tax|total|gross)", line, re.IGNORECASE):
                break
            match = re.search(rf"({AMOUNT_TOKEN_PATTERN})\s+\d{{1,2}}\s*%", line)
            if not match:
                match = re.search(rf"({AMOUNT_TOKEN_PATTERN})$", line)
            if match:
                val = _parse_amount(match.group(1))
                if val is not None:
                    prices.append(val)
    return prices


def extract_summary_amounts(text: str):
    """Extract net, tax, and gross from summary/total rows when available."""
    summary_started = False
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if re.search(r"\b(summary|total)\b", line, re.IGNORECASE):
            summary_started = True
        if not summary_started:
            continue

        amounts = _extract_amount_tokens(line)
        amounts = [amount for amount in amounts if amount is not None]
        percent_match = re.search(r"(\d{1,2})\s*%", line)
        if percent_match and len(amounts) >= 3:
            return {
                "tax_percentage": int(percent_match.group(1)),
                "net_worth": amounts[0],
                "tax_amount": amounts[1],
                "gross_worth": amounts[2],
            }
        if re.search(r"\btotal\b", line, re.IGNORECASE) and len(amounts) >= 3:
            return {
                "net_worth": amounts[-3],
                "tax_amount": amounts[-2],
                "gross_worth": amounts[-1],
            }
    return {}


def parse_invoice_text(text: str) -> dict:
    """Parse OCR text into structured invoice fields."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # --- invoice number ---
    invoice_number = _find_labeled_value(
        text,
        ["invoice no", "invoice no.", "invoice number", "invoice #", "inv no", "inv #"],
        r"([A-Z0-9][A-Z0-9\-\/]*)",
    )
    invoice_number = _normalize_invoice_number(invoice_number)

    # --- invoice date ---
    invoice_date = _find_labeled_value(
        text,
        ["date of issue", "invoice date", "date"],
        r"([0-9]{1,4}[\/\-.][0-9]{1,2}[\/\-.][0-9]{1,4}|[A-Z][a-z]+\.?\s+\d{1,2},?\s+\d{4})",
    )
    invoice_date = _normalize_date(invoice_date)

    # seller/client
    seller_name, seller_address, client_name, client_address = extract_seller_client(text)
    seller_name = _canonical_seller_name(seller_name)

    # tax percentage
    summary_amounts = extract_summary_amounts(text)
    tax_percentage = summary_amounts.get("tax_percentage")
    match = re.search(r"(?:VAT|GST|Tax)\s*(?:\[%\]|\(?%\)?|rate)?\s*[:#.\-]?\s*(\d{1,2})(?:\s*%)?", text, re.IGNORECASE)
    if tax_percentage is None and match:
        tax_percentage = int(match.group(1))

    gross_worth = summary_amounts.get("gross_worth")
    if gross_worth is None:
        gross_worth = _extract_amount_after_labels(
        text,
        ["gross worth", "gross amount", "grand total", "total amount", "amount due", "total"],
        )
    if gross_worth is None:
        lines = [l for l in text.splitlines() if l.strip()]
        if lines:
            amounts = re.findall(r"-?\d[\d \t,\.]*", lines[-1])
            if amounts:
                gross_worth = _parse_amount(amounts[-1])

    # items → net worth
    item_prices = extract_item_prices(text)
    net_worth = summary_amounts.get("net_worth")
    if net_worth is None:
        net_worth = sum(item_prices) if item_prices else None

    # tax amount (value right under VAT)
    tax_amount = summary_amounts.get("tax_amount")
    match = re.search(r"(?:VAT|GST|Tax)\s*(?:\[%\]|\(?%\)?|rate)?\s*[:#.\-]?\s*\d{1,2}\s*%?[ \t]+(-?\d[\d \t,\.]*)", text, re.IGNORECASE)
    if tax_amount is None and match:
        tax_amount = _parse_amount(match.group(1))
    if tax_amount is None:
        tax_amount = _extract_amount_after_labels(text, ["tax amount", "vat amount", "gst amount"])

    parsed = {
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
    return _reconcile_amounts(parsed)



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

    df["invalid_invoice_number"] = df["invoice_number"].apply(
        lambda x: not bool(re.match(r"^[A-Z0-9][A-Z0-9\-\/]*$", str(x), re.IGNORECASE)) if x else True
    )
    df["seller_name"] = df["seller_name"].apply(_canonical_seller_name)
    df["unknown_seller"] = ~df["seller_name"].isin(set(VALID_SELLERS))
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
    ocr_result = run_ocr(image)
    ocr_text = ocr_result["text"]
    parsed_invoice = parse_invoice_text(ocr_text)

    df = pd.DataFrame([parsed_invoice])
    fraud_checks = check_fraud_flags(df)

    return {
        "ocr_text": ocr_text,
        "ocr_confidence": ocr_result["confidence"],
        "ocr_engine_config": ocr_result["config"],
        "parsed_invoice": parsed_invoice,
        "fraud_checks": fraud_checks
    }
