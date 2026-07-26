import pandas as pd

from model import check_duplicates, check_fraud_flags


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
