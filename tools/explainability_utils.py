import re
import statistics

PROVENANCE_FIELDS = (
    "invoice_number",
    "invoice_date",
    "seller_name",
    "client_name",
    "tax_percentage",
    "net_worth",
    "tax_amount",
    "gross_worth",
)


def _normalize_box_token(text):
    return re.sub(r"[^a-z0-9]", "", str(text).casefold())


def _field_search_tokens(value):
    if value is None or value == "":
        return []
    if isinstance(value, (int, float)):
        tokens = []
        for candidate in (value, f"{float(value):.2f}", f"{int(value)}" if float(value).is_integer() else None):
            if candidate is None:
                continue
            tokens.extend(re.findall(r"[a-z0-9]+", str(candidate).casefold()))
        return list(dict.fromkeys(tokens))
    return [token for token in re.findall(r"[a-z0-9]+", str(value).casefold()) if token]


def _box_snapshot(box):
    return {key: box[key] for key in ("text", "confidence", "left", "top", "width", "height")}


def _find_matching_boxes(tokens, boxes):
    if not tokens:
        return []

    indexed = [
        (index, _normalize_box_token(box["text"]))
        for index, box in enumerate(boxes)
        if _normalize_box_token(box["text"])
    ]
    if not indexed:
        return []

    box_tokens = [token for _, token in indexed]
    token_count = len(tokens)
    for start in range(len(box_tokens)):
        if start + token_count > len(box_tokens):
            break
        window = box_tokens[start:start + token_count]
        if all(
            window[offset] == tokens[offset]
            or tokens[offset] in window[offset]
            or window[offset] in tokens[offset]
            for offset in range(token_count)
        ):
            return [boxes[indexed[start + offset][0]] for offset in range(token_count)]

    matched = []
    seen = set()
    for token in tokens:
        for index, box_token in indexed:
            if index in seen:
                continue
            if token in box_token or box_token in token:
                matched.append(boxes[index])
                seen.add(index)
                break
    return matched


def link_field_provenance(parsed_invoice, boxes):
    provenance = {}
    for field in PROVENANCE_FIELDS:
        value = parsed_invoice.get(field)
        if value in (None, "", []):
            provenance[field] = {
                "value": value,
                "boxes": [],
                "matched": False,
                "average_box_confidence": None,
            }
            continue

        matched_boxes = _find_matching_boxes(_field_search_tokens(value), boxes)
        confidences = [box["confidence"] for box in matched_boxes]
        provenance[field] = {
            "value": value,
            "boxes": [_box_snapshot(box) for box in matched_boxes],
            "matched": bool(matched_boxes),
            "average_box_confidence": (
                round(statistics.mean(confidences), 4) if confidences else None
            ),
        }
    return provenance


def summarize_explainability(report):
    provenance = report.get("field_provenance", {})
    matched = sum(item.get("matched") for item in provenance.values())
    total = len(provenance)
    return {
        "status": "measured",
        "sample_image": report["image"],
        "ocr_confidence": report["ocr_confidence"],
        "artifact_types": sorted(report["artifacts"]),
        "fields_linked": matched,
        "fields_total": total,
        "field_provenance_coverage": round(matched / total, 6) if total else 0.0,
        "fraud_reasons_reported": len(report["fraud_reasoning"]["reasons"]),
        "artifacts": report["artifacts"],
        "field_provenance": provenance,
    }
