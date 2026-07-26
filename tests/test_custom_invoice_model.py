import json

from custom_invoice_model import InvoiceTokenTagger, labels_from_annotation, train_perceptron


def test_custom_model_trains_saves_and_extracts_invoice_fields(tmp_path):
    text = (
        "Invoice no: 12345 Date of issue: 02/23/2021 "
        "Seller: Client: Nguyen-Roach Clark-Foster "
        "SUMMARY VAT [%] Net worth VAT Gross worth 10% 211,77 21,18 232,95"
    )
    annotation = {
        "invoice": {
            "client_name": "Clark-Foster",
            "seller_name": "Nguyen-Roach",
            "invoice_number": "12345",
            "invoice_date": "02/23/2021",
        },
        "subtotal": {"tax": "21.18", "total": "232.95"},
    }

    tokens, labels, _ = labels_from_annotation(text, annotation)
    model = train_perceptron([(tokens, labels)], epochs=3)
    output = tmp_path / "invoice_token_tagger.json"
    model.save(output)

    loaded = InvoiceTokenTagger.load(output)
    extracted = loaded.extract(text)["fields"]

    assert json.loads(output.read_text(encoding="utf-8"))["version"] == "invoice-token-tagger-v1"
    assert extracted["invoice_number"] == "12345"
    assert extracted["invoice_date"] == "2021-02-23"
    assert extracted["seller_name"] == "Nguyen-Roach"
    assert extracted["client_name"] == "Clark-Foster"


def test_custom_model_only_uses_custom_decoder_for_weak_fields():
    text = (
        "Invoice no: 20012449 Date of issue: 04/22/2013\n"
        "Seller: Client: Jackson Ltd Combs Inc 58538 Brandon Union Apt. 536 433 Ferguson Land Apt. 377\n"
        "Tax Id: 989-83-1608 Tax Id: 940-79-9180\n"
        "SUMMARY VAT [%] Net worth VAT Gross worth 10% 327,80 32,78 360,58\n"
    )
    annotation = {
        "invoice": {
            "client_name": "Combs Inc",
            "seller_name": "Jackson Ltd",
            "invoice_number": "20012449",
            "invoice_date": "04/22/2013",
        },
        "subtotal": {"tax": "32.78", "total": "360.58"},
    }

    tokens, labels, _ = labels_from_annotation(text, annotation)
    model = train_perceptron([(tokens, labels)], epochs=3)
    result = model.extract_model_only(text)

    assert result["fields"]["invoice_number"] == "20012449"
    assert result["fields"]["invoice_date"] == "2013-04-22"
    assert result["fields"]["seller_name"] == "Jackson Ltd"
    assert result["fields"]["client_name"] == "Combs Inc"
    assert result["sources"]["seller_name"] == "custom_template_decoder"


def test_custom_model_only_handles_stacked_summary_and_parallel_seller_client_blocks():
    text = """Invoice no: 36187296
Date of issue:
01/05/2017
Seller:
Client:
Lopez, Murray and Johnston
White Ltd
62820 White Glen
58435 Kline Wall
Emilyshire, IN 44602
Port Stacey, NM 41817
Tax Id: 951-73-0229
Tax Id: 966-84-8472
IBAN: GB480UAZ93098629612648
ITEMS
No.
Description
Qty
UM
Net price
Net worth
VAT [%]
Gross
worth
Nike Kids KD Trey 5 / Nike Black
5,00
each
22,00
110,00
10%
121,00
SUMMARY
VAT [%]
Net worth
VAT
Gross worth
10%
471,64
47,16
518,80
Total
$ 471,64
$ 47,16
$ 518,80"""

    model = InvoiceTokenTagger.load("models/invoice_token_tagger.json")
    result = model.extract_model_only(text)

    assert result["fields"]["invoice_number"] == "36187296"
    assert result["fields"]["invoice_date"] == "2017-01-05"
    assert result["fields"]["seller_name"] == "Lopez, Murray and Johnston"
    assert result["fields"]["client_name"] == "White Ltd"
    assert result["fields"]["tax_percentage"] == 10
    assert result["fields"]["tax_amount"] == 47.16
    assert result["fields"]["total_amount"] == 518.8
