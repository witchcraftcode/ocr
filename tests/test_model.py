from model import check_duplicates, check_fraud_flags, parse_invoice_text
import pandas as pd


def test_parse_invoice_text_extracts_core_fields():
    text = """
    Invoice No. 12345
    Date: 2026-04-20
    Seller: Amazon
    123 Market Street
    Client: Acme Corp
    78 Business Park
    Net price
    Widget A 100.00
    Widget B 50.00
    VAT 18 27.00
    Gross Worth 177.00
    """

    parsed = parse_invoice_text(text)

    assert parsed["invoice_number"] == "12345"
    assert parsed["seller_name"] == "Amazon"
    assert parsed["client_name"] == "Acme Corp"
    assert parsed["net_worth"] == 150.0
    assert parsed["tax_amount"] == 27.0
    assert parsed["gross_worth"] == 177.0


def test_parse_invoice_text_handles_common_ocr_label_variants():
    text = """
    INV # A-778/24
    Invoice Date - 20/04/2026
    Supplier: Reliance Retail
    4 High Street
    Bill To: Zenith Labs
    Tower 9
    Description Amount
    Service fee 1,000.00
    GST 18% 180.00
    Amount Due INR 1,180.00
    """

    parsed = parse_invoice_text(text)

    assert parsed["invoice_number"] == "A-778/24"
    assert parsed["invoice_date"] == "2026-04-20"
    assert parsed["seller_name"] == "Reliance Retail"
    assert parsed["client_name"] == "Zenith Labs"
    assert parsed["tax_percentage"] == 18
    assert parsed["tax_amount"] == 180.0
    assert parsed["gross_worth"] == 1180.0


def test_parse_invoice_text_handles_merged_seller_client_columns():
    text = """
    Seller: Client:
    Andrews, Kirby and Valdez Becker Ltd
    58861 Gonzalez Prairie 8012 Stewart Summit Apt. 455
    Tax Id: 945-82-2137 Tax Id: 942-80-0517
    """

    parsed = parse_invoice_text(text)

    assert parsed["seller_name"] == "Andrews, Kirby and Valdez"
    assert parsed["client_name"] == "Becker Ltd"


def test_check_duplicates_reports_exact_and_fuzzy_matches():
    df = pd.DataFrame(
        [
            {"file_name": "a.png", "invoice_number": "12345", "invoice_date": "2026-04-20"},
            {"file_name": "b.png", "invoice_number": "12345", "invoice_date": "2026-04-20"},
            {"file_name": "c.png", "invoice_number": "12346", "invoice_date": "2026-04-20"},
        ]
    )

    results = check_duplicates(df)

    assert len(results["exact_duplicates"]) == 2
    assert any(item["similarity"] > 90 for item in results["fuzzy_duplicates"])


def test_check_fraud_flags_allows_alphanumeric_invoice_numbers():
    df = pd.DataFrame(
        [
            {
                "invoice_number": "INV-7",
                "seller_name": "Amazon",
                "gross_worth": 118.0,
                "net_worth": 100.0,
                "tax_percentage": 18.0,
                "tax_amount": 18.0,
                "items": [100.0],
            }
        ]
    )

    flags = check_fraud_flags(df)

    assert flags[0]["invalid_invoice_number"] is False
    assert flags[0]["unknown_seller"] is False
    assert flags[0]["fraud_flag"] is False


def test_check_fraud_flags_marks_unknown_and_invalid_invoices():
    df = pd.DataFrame(
        [
            {
                "invoice_number": "###",
                "seller_name": "Mystery Shop",
                "gross_worth": 118.0,
                "net_worth": 100.0,
                "tax_percentage": 18.0,
                "tax_amount": 18.0,
                "items": [100.0],
            }
        ]
    )

    flags = check_fraud_flags(df)

    assert flags[0]["invalid_invoice_number"] is True
    assert flags[0]["unknown_seller"] is True
    assert flags[0]["fraud_flag"] is True
