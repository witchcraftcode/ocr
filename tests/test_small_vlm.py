from PIL import Image

from small_vlm import TinyInvoiceVLM, train_tiny_vlm


def test_tiny_vlm_trains_saves_and_generates_json(tmp_path):
    black_invoice = Image.new("RGB", (48, 48), "black")
    white_invoice = Image.new("RGB", (48, 48), "white")
    targets = [
        '{"invoice_number":"100","seller_name":"Black Shop"}',
        '{"invoice_number":"200","seller_name":"White Shop"}',
    ]

    model = train_tiny_vlm(
        [black_invoice, white_invoice],
        targets,
        image_size=(12, 12),
        epochs=500,
        learning_rate=0.8,
    )
    output = tmp_path / "tiny_invoice_vlm.json"
    model.save(output)

    loaded = TinyInvoiceVLM.load(output)
    black_fields = loaded.extract(black_invoice)["fields"]
    white_fields = loaded.extract(white_invoice)["fields"]

    assert black_fields["invoice_number"] == "100"
    assert black_fields["seller_name"] == "Black Shop"
    assert white_fields["invoice_number"] == "200"
    assert white_fields["seller_name"] == "White Shop"
    assert loaded.metadata["model_type"] == "from_scratch_tiny_vlm"
