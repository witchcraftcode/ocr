from tools.explainability_utils import link_field_provenance


def test_link_field_provenance_matches_invoice_number_tokens():
    parsed = {"invoice_number": "12345", "seller_name": "Amazon"}
    boxes = [
        {"text": "Invoice", "confidence": 90.0, "left": 1, "top": 2, "width": 10, "height": 8},
        {"text": "12345", "confidence": 95.0, "left": 12, "top": 2, "width": 10, "height": 8},
        {"text": "Amazon", "confidence": 92.0, "left": 30, "top": 2, "width": 10, "height": 8},
    ]

    provenance = link_field_provenance(parsed, boxes)

    assert provenance["invoice_number"]["matched"] is True
    assert provenance["invoice_number"]["boxes"][0]["text"] == "12345"
    assert provenance["seller_name"]["matched"] is True
