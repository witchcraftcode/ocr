import csv
import json

import torch
from PIL import Image

from full_invoice_vlm import FullInvoiceVLM, FullInvoiceVLMNet, build_tokenizer, canonical_invoice_json, image_to_tensor
from tools.train_full_vlm import discover_examples


def test_full_vlm_saves_loads_and_runs_forward_pass(tmp_path):
    target = '{"invoice_number":"100","seller_name":"Black Shop"}'
    tokenizer = build_tokenizer([target])
    model = FullInvoiceVLMNet(vocab_size=len(tokenizer.tokens), hidden_size=16, image_size=(16, 16))
    vlm = FullInvoiceVLM(
        model,
        tokenizer,
        image_size=(16, 16),
        max_length=64,
        metadata={"version": "test-full-vlm", "uses_tesseract": False},
        device="cpu",
    )

    image = Image.new("RGB", (32, 32), "black")
    image_batch = image_to_tensor(image, (16, 16)).unsqueeze(0)
    token_ids = torch.tensor([tokenizer.encode(target, 64)], dtype=torch.long)
    logits = model(image_batch, token_ids[:, :-1])

    output = tmp_path / "full_invoice_vlm.pt"
    vlm.save(output)
    loaded = FullInvoiceVLM.load(output, device="cpu")

    assert logits.shape == (1, 63, len(tokenizer.tokens))
    assert loaded.metadata["version"] == "test-full-vlm"
    assert loaded.image_size == (16, 16)
    assert loaded.tokenizer.decode(token_ids[0, 1:]) == target


def test_discover_examples_reads_kaggle_style_csv(tmp_path):
    image_dir = tmp_path / "batch1_1"
    image_dir.mkdir()
    image_path = image_dir / "batch1-0001.jpg"
    Image.new("RGB", (24, 24), "white").save(image_path)

    annotation = {
        "invoice": {
            "invoice_number": "100",
            "invoice_date": "07/26/2026",
            "seller_name": "Acme Inc",
            "client_name": "Buyer LLC",
        },
        "subtotal": {"tax": "1.00", "total": "11.00"},
    }
    csv_path = tmp_path / "batch1_1.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["File Name", "Json Data"])
        writer.writeheader()
        writer.writerow({"File Name": image_path.name, "Json Data": json.dumps(annotation)})

    examples = discover_examples(dataset_root=tmp_path)

    assert len(examples) == 1
    assert examples[0]["image_path"] == image_path
    assert examples[0]["target_text"] == canonical_invoice_json(annotation)
