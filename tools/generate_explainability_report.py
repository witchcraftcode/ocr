import argparse
import json
from pathlib import Path
import sys

import pandas as pd
import pytesseract
from PIL import Image, ImageDraw

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from custom_invoice_model import InvoiceTokenTagger
from model import check_fraud_flags, run_ocr
from tools.explainability_utils import PROVENANCE_FIELDS, link_field_provenance, summarize_explainability


def _word_boxes(image):
    data = pytesseract.image_to_data(
        image,
        config="--oem 3 --psm 6 -c preserve_interword_spaces=1",
        output_type=pytesseract.Output.DICT,
    )
    boxes = []
    for idx, text in enumerate(data.get("text", [])):
        text = str(text).strip()
        if not text:
            continue
        try:
            confidence = float(data["conf"][idx])
        except (TypeError, ValueError):
            confidence = -1.0
        if confidence < 0:
            continue
        boxes.append({
            "text": text,
            "confidence": confidence,
            "left": int(data["left"][idx]),
            "top": int(data["top"][idx]),
            "width": int(data["width"][idx]),
            "height": int(data["height"][idx]),
        })
    return boxes


def _confidence_color(confidence):
    if confidence >= 85:
        return (35, 150, 75)
    if confidence >= 65:
        return (230, 170, 25)
    return (210, 55, 55)


def _draw_regions(image, boxes, output_path):
    annotated = image.convert("RGB").copy()
    draw = ImageDraw.Draw(annotated)
    for box in boxes:
        xy = [
            box["left"],
            box["top"],
            box["left"] + box["width"],
            box["top"] + box["height"],
        ]
        draw.rectangle(xy, outline=_confidence_color(box["confidence"]), width=2)
    annotated.save(output_path)


def _draw_heatmap(image, boxes, output_path):
    base = image.convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    for box in boxes:
        red = int(max(0, 100 - box["confidence"]) * 2.55)
        green = int(min(100, box["confidence"]) * 2.0)
        color = (red, green, 40, 90)
        xy = [
            box["left"],
            box["top"],
            box["left"] + box["width"],
            box["top"] + box["height"],
        ]
        draw.rectangle(xy, fill=color)
    Image.alpha_composite(base, overlay).convert("RGB").save(output_path)


def _fraud_reasoning(parsed_invoice):
    flags = check_fraud_flags(pd.DataFrame([parsed_invoice]))[0]
    reasons = []
    if flags["invalid_invoice_number"]:
        reasons.append("Invoice number is missing or malformed.")
    if flags["unknown_seller"]:
        reasons.append("Seller is outside the configured trusted-seller list.")
    if flags["ghost_bill"]:
        reasons.append("Seller name is missing after OCR and parsing.")
    for key, value in flags["inconsistent_amounts"].items():
        if value:
            reasons.append(f"Amount consistency check failed: {key}.")
    if not reasons:
        reasons.append("No configured fraud rule fired.")
    return {"flags": flags, "reasons": reasons}


def generate_report(image_path, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    image = Image.open(image_path).convert("RGB")
    ocr_result = run_ocr(image)
    extraction = InvoiceTokenTagger.load("models/invoice_token_tagger.json").extract_model_only(ocr_result["text"])
    fields = extraction["fields"]
    parsed = {
        "invoice_number": fields.get("invoice_number"),
        "invoice_date": fields.get("invoice_date"),
        "seller_name": fields.get("seller_name"),
        "client_name": fields.get("client_name"),
        "tax_percentage": fields.get("tax_percentage"),
        "tax_amount": fields.get("tax_amount"),
        "gross_worth": fields.get("total_amount"),
    }
    boxes = _word_boxes(image)
    field_provenance = link_field_provenance(parsed, boxes)

    regions_path = output_dir / f"{image_path.stem}_regions.jpg"
    heatmap_path = output_dir / f"{image_path.stem}_confidence_heatmap.jpg"
    json_path = output_dir / f"{image_path.stem}_explainability.json"
    md_path = output_dir / f"{image_path.stem}_report.md"

    _draw_regions(image, boxes, regions_path)
    _draw_heatmap(image, boxes, heatmap_path)

    report = {
        "image": str(image_path),
        "ocr_confidence": ocr_result["confidence"],
        "ocr_engine_config": ocr_result["config"],
        "model_version": extraction["model_version"],
        "extraction_sources": extraction["sources"],
        "parsed_invoice": parsed,
        "word_boxes": boxes,
        "field_provenance": field_provenance,
        "fraud_reasoning": _fraud_reasoning(parsed),
        "artifacts": {
            "regions_image": str(regions_path),
            "confidence_heatmap": str(heatmap_path),
            "markdown_report": str(md_path),
            "explainability_json": str(json_path),
        },
    }
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    md = [
        f"# Explainability Report: {image_path.name}",
        "",
        f"- OCR confidence: **{ocr_result['confidence']:.2f}**",
        f"- OCR config: `{ocr_result['config']}`",
        "",
        "## Extracted Fields",
        "",
        "| Field | Value |",
        "|---|---|",
    ]
    for key, value in parsed.items():
        md.append(f"| {key} | {value} |")
    md.extend([
        "",
        "## Field Provenance",
        "",
        "| Field | Matched Boxes | Avg Box Confidence |",
        "|---|---:|---:|",
    ])
    for field in PROVENANCE_FIELDS:
        item = field_provenance.get(field, {})
        md.append(
            f"| {field} | {len(item.get('boxes', []))} | "
            f"{item.get('average_box_confidence') if item.get('average_box_confidence') is not None else 'n/a'} |"
        )
    md.extend([
        "",
        "## Fraud Reasoning",
        "",
        "| Reason |",
        "|---|",
    ])
    for reason in report["fraud_reasoning"]["reasons"]:
        md.append(f"| {reason} |")
    md.extend([
        "",
        "## Visual Artifacts",
        "",
        f"- Extracted regions: `{regions_path}`",
        f"- Confidence heatmap: `{heatmap_path}`",
        f"- Raw JSON: `{json_path}`",
        "",
    ])
    md_path.write_text("\n".join(md), encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description="Generate OCR explainability artifacts for one invoice image.")
    parser.add_argument("image", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("reports/explainability"))
    args = parser.parse_args()
    report = generate_report(args.image, args.output_dir)
    print(json.dumps(report["artifacts"], indent=2))


if __name__ == "__main__":
    main()
