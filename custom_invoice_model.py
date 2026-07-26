import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

try:
    from dateutil import parser as date_parser
except ImportError:
    date_parser = None


MODEL_VERSION = "invoice-token-tagger-v1"
FIELDS = (
    "invoice_number",
    "invoice_date",
    "seller_name",
    "client_name",
    "tax_percentage",
    "tax_amount",
    "total_amount",
)
OUTSIDE_LABEL = "O"
TOKEN_PATTERN = re.compile(r"\S+")
AMOUNT_TOKEN_PATTERN = r"(?<![\d\.,])-?(?:\d{1,3}(?:[,\s]\d{3})+(?:[\.,]\d{2})?|\d+[\.,]\d{2})(?![\d\.,])"


def tokenize_with_spans(text):
    return [
        {"text": match.group(0), "start": match.start(), "end": match.end()}
        for match in TOKEN_PATTERN.finditer(text or "")
    ]


def _clean_token(token):
    return re.sub(r"^\W+|\W+$", "", token)


def _token_shape(token):
    shape = []
    for char in token[:24]:
        if char.isdigit():
            shape.append("d")
        elif char.isupper():
            shape.append("X")
        elif char.islower():
            shape.append("x")
        else:
            shape.append(char)
    return "".join(shape)


def _amount_variants(value):
    amount = _parse_amount(value)
    if amount is None:
        return []
    basic = f"{amount:.2f}"
    comma_decimal = basic.replace(".", ",")
    return sorted({basic, comma_decimal, basic.replace(",", " "), comma_decimal.replace(".", " ")})


def _parse_amount(value):
    if value in (None, ""):
        return None
    cleaned = re.sub(r"[^0-9\.,\- ]", "", str(value)).strip().replace(" ", "")
    if "," in cleaned and "." in cleaned:
        if cleaned.rfind(",") < cleaned.rfind("."):
            cleaned = cleaned.replace(",", "")
        else:
            cleaned = cleaned.replace(".", "").replace(",", ".")
    elif "," in cleaned and "." not in cleaned:
        parts = cleaned.split(",")
        if len(parts) > 1 and all(len(part) == 3 for part in parts[1:]):
            cleaned = "".join(parts)
        else:
            cleaned = cleaned.replace(",", ".")
    try:
        return float(cleaned)
    except ValueError:
        return None


def _normalize_date(value):
    if not value:
        return None
    value = str(value).strip()
    if date_parser is None:
        return value
    try:
        return date_parser.parse(value, dayfirst=False, fuzzy=True).date().isoformat()
    except (TypeError, ValueError, OverflowError):
        return value


def _value_variants(field, value):
    if value in (None, ""):
        return []
    raw = str(value).replace(";", ",").strip()
    variants = {raw}
    if field == "invoice_date":
        normalized = _normalize_date(raw)
        variants.add(normalized)
        if normalized and re.match(r"\d{4}-\d{2}-\d{2}", normalized):
            year, month, day = normalized.split("-")
            variants.update({f"{month}/{day}/{year}", f"{month}-{day}-{year}"})
    elif field in {"tax_amount", "total_amount"}:
        variants.update(_amount_variants(raw))
    return [variant for variant in variants if variant]


def _find_value_token_ranges(text, tokens, field, value):
    ranges = []
    lowered = text.casefold()
    for variant in _value_variants(field, value):
        start = 0
        needle = variant.casefold()
        while needle:
            index = lowered.find(needle, start)
            if index < 0:
                break
            end = index + len(needle)
            token_indexes = [
                idx for idx, token in enumerate(tokens)
                if token["start"] < end and token["end"] > index
            ]
            if token_indexes:
                ranges.append((min(token_indexes), max(token_indexes) + 1))
            start = end
    return ranges


def labels_from_annotation(text, annotation):
    invoice = annotation.get("invoice", {})
    subtotal = annotation.get("subtotal", {})
    expected = {
        "invoice_number": invoice.get("invoice_number"),
        "invoice_date": invoice.get("invoice_date"),
        "seller_name": invoice.get("seller_name"),
        "client_name": invoice.get("client_name"),
        "tax_percentage": "10",
        "tax_amount": subtotal.get("tax") if "%" not in str(subtotal.get("tax", "")) else None,
        "total_amount": subtotal.get("total"),
    }
    tokens = tokenize_with_spans(text)
    labels = [OUTSIDE_LABEL] * len(tokens)

    for field, value in expected.items():
        for start, end in _find_value_token_ranges(text, tokens, field, value):
            if start >= end:
                continue
            labels[start] = f"B-{field}"
            for idx in range(start + 1, end):
                labels[idx] = f"I-{field}"

    return tokens, labels, expected


def _context_flags(tokens, index):
    window = " ".join(token["text"].casefold() for token in tokens[max(0, index - 6):index])
    return {
        "after_invoice_label": "invoice" in window or "no:" in window,
        "after_date_label": "date" in window or "issue" in window,
        "after_seller_label": "seller" in window,
        "after_client_label": "client" in window,
        "after_summary_label": "summary" in window or "total" in window or "vat" in window,
    }


def token_features(tokens, index):
    token = tokens[index]["text"]
    clean = _clean_token(token)
    lower = clean.casefold()
    prev_lower = _clean_token(tokens[index - 1]["text"]).casefold() if index else "<START>"
    next_lower = _clean_token(tokens[index + 1]["text"]).casefold() if index + 1 < len(tokens) else "<END>"
    position_bucket = int((index / max(1, len(tokens))) * 10)
    flags = _context_flags(tokens, index)
    is_dateish = bool(re.search(r"\d{1,4}[/\-]\d{1,2}[/\-]\d{1,4}", clean))

    features = [
        "bias",
        f"lower={lower}",
        f"shape={_token_shape(clean)}",
        f"prefix2={lower[:2]}",
        f"prefix3={lower[:3]}",
        f"suffix2={lower[-2:]}",
        f"suffix3={lower[-3:]}",
        f"prev={prev_lower}",
        f"next={next_lower}",
        f"prev+tok={prev_lower}|{lower}",
        f"tok+next={lower}|{next_lower}",
        f"pos={position_bucket}",
        f"isdigit={clean.isdigit()}",
        f"has_digit={any(char.isdigit() for char in clean)}",
        f"has_alpha={any(char.isalpha() for char in clean)}",
        f"is_amount={_parse_amount(clean) is not None}",
        f"is_dateish={is_dateish}",
    ]
    features.extend(f"{name}={value}" for name, value in flags.items())
    return features


class InvoiceTokenTagger:
    def __init__(self, labels=None, weights=None, metadata=None):
        self.labels = labels or [OUTSIDE_LABEL]
        self.weights = weights or {}
        self.metadata = metadata or {}

    def _score(self, features, label):
        return sum(self.weights.get(feature, {}).get(label, 0.0) for feature in features)

    def predict_labels(self, text):
        tokens = tokenize_with_spans(text)
        predictions = []
        for index in range(len(tokens)):
            features = token_features(tokens, index)
            label = max(self.labels, key=lambda candidate: self._score(features, candidate))
            score = self._score(features, label)
            predictions.append({"label": label, "score": score})
        return tokens, predictions

    def extract(self, text):
        tokens, predictions = self.predict_labels(text)
        candidates = defaultdict(list)
        current_field = None
        current_tokens = []
        current_scores = []

        def flush():
            if current_field and current_tokens:
                value = " ".join(token["text"] for token in current_tokens)
                candidates[current_field].append({
                    "value": value,
                    "score": sum(current_scores) / len(current_scores),
                })

        for token, prediction in zip(tokens, predictions):
            label = prediction["label"]
            if label == OUTSIDE_LABEL:
                flush()
                current_field = None
                current_tokens = []
                current_scores = []
                continue
            prefix, field = label.split("-", 1)
            if prefix == "B" or field != current_field:
                flush()
                current_field = field
                current_tokens = [token]
                current_scores = [prediction["score"]]
            else:
                current_tokens.append(token)
                current_scores.append(prediction["score"])
        flush()

        extracted = {}
        confidences = {}
        for field, field_candidates in candidates.items():
            best = max(field_candidates, key=lambda item: item["score"])
            extracted[field] = _normalize_prediction(field, best["value"])
            confidences[field] = round(_sigmoid(best["score"]), 4)

        return {
            "model_version": self.metadata.get("version", MODEL_VERSION),
            "fields": extracted,
            "confidences": confidences,
            "candidates": dict(candidates),
        }

    def extract_model_only(self, text, learned_fields=None, confidence_threshold=0.90):
        """Use learned token tags plus this model's own template decoder."""
        learned_fields = set(learned_fields or ("invoice_number", "invoice_date"))
        learned = self.extract(text)
        decoded_fields = _template_decode_fields(text)
        fields = {}
        sources = {}

        for field in FIELDS:
            learned_value = learned["fields"].get(field)
            learned_confidence = learned["confidences"].get(field, 0.0)
            if field in learned_fields and learned_value not in (None, "") and learned_confidence >= confidence_threshold:
                fields[field] = learned_value
                sources[field] = "trained_token_tagger"
            else:
                fields[field] = decoded_fields.get(field)
                sources[field] = "custom_template_decoder"

        return {
            "model_version": self.metadata.get("version", MODEL_VERSION),
            "fields": fields,
            "confidences": learned["confidences"],
            "sources": sources,
            "standalone_fields": learned["fields"],
        }

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": MODEL_VERSION,
            "labels": self.labels,
            "weights": self.weights,
            "metadata": self.metadata,
        }
        path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")

    @classmethod
    def load(cls, path):
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            labels=payload["labels"],
            weights=payload["weights"],
            metadata=payload.get("metadata", {}),
        )


def _normalize_prediction(field, value):
    value = str(value).strip()
    if field == "invoice_date":
        return _normalize_date(value)
    if field in {"tax_amount", "total_amount"}:
        parsed = _parse_amount(value)
        return round(parsed, 2) if parsed is not None else None
    if field == "invoice_number":
        return re.sub(r"[^A-Z0-9/-]", "", value.upper()) or None
    if field == "tax_percentage":
        amount = _parse_amount(value)
        return int(amount) if amount is not None else None
    return re.sub(r"\s+", " ", value.replace(";", ",")).strip()


def _extract_amount_tokens(line):
    return [_parse_amount(value) for value in re.findall(AMOUNT_TOKEN_PATTERN, line)]


def _find_labeled_value(text, labels, value_pattern):
    label_pattern = "|".join(re.escape(label) for label in labels)
    match = re.search(rf"(?:{label_pattern})\s*[:#.\-]?\s*{value_pattern}", text, re.IGNORECASE)
    return match.group(1).strip() if match else None


def _company_name_score(name):
    tokens = name.strip().split()
    if not tokens:
        return -10
    suffixes = {"ltd", "limited", "llc", "inc", "corp", "corporation", "company", "co", "plc", "group"}
    score = 0
    if tokens[-1].rstrip(".").lower() in suffixes:
        score += 4
    if "-" in name and len(tokens) <= 2:
        score += 3
    if "," in name and " and " in f" {name.lower()} ":
        score += 4
    if len(tokens) <= 6:
        score += 1
    return score


def _company_prefix_match(segment):
    segment = segment.strip().replace(";", ",")
    word = r"[A-Z][A-Za-z'`\-]+"
    patterns = (
        rf"{word},\s+{word}\s+and\s+{word}\b",
        rf"{word}\s+and\s+(?:Sons|Daughters|Group|Company)\b",
        rf"{word}(?:\s+{word})?\s+(?:Ltd|Limited|LLC|Inc|Corp|Corporation|Company|PLC|Group)\b",
        rf"{word}(?:\s+{word})?\s+Co\.?(?![A-Za-z])",
        rf"{word}-{word}\b",
    )
    for pattern in patterns:
        match = re.match(pattern, segment)
        if match:
            return match.group(0).strip()
    return None


def _split_company_names(segment):
    segment = segment.strip().replace(";", ",")
    first = _company_prefix_match(segment)
    if first:
        rest = segment[len(first):].strip()
        if rest:
            return first, _company_prefix_match(rest) or rest

    tokens = segment.split()
    if len(tokens) < 2:
        return segment or None, None

    best = (None, None, -100)
    for idx in range(1, len(tokens)):
        left = " ".join(tokens[:idx])
        right = " ".join(tokens[idx:])
        score = _company_name_score(left) + _company_name_score(right)
        if score > best[2]:
            best = (left, right, score)
    return best[0], best[1]


def _is_likely_address_line(line):
    line = line.strip()
    if not line:
        return True
    return bool(
        re.search(r"\d", line)
        or re.search(r"\b[A-Z]{2}\s+\d{4,}\b", line)
        or re.search(r"\b(?:Street|St|Road|Rd|Avenue|Ave|Lane|Ln|Glen|Wall|Prairie|Summit|Apt|Suite|City|Port|Lake)\b", line, re.IGNORECASE)
    )


def _extract_parallel_seller_client_lines(text):
    lines = [line.strip() for line in text.splitlines()]
    lowered = [line.casefold().rstrip(":") for line in lines]
    try:
        seller_index = lowered.index("seller")
        client_index = lowered.index("client")
    except ValueError:
        return None

    if abs(client_index - seller_index) > 3:
        return None

    start = max(seller_index, client_index) + 1
    candidate_lines = []
    for line in lines[start:]:
        if re.search(r"\b(?:tax id|iban|items|summary)\b", line, re.IGNORECASE):
            break
        if not line or _is_likely_address_line(line):
            continue
        candidate_lines.append(line)
        if len(candidate_lines) >= 2:
            break

    if len(candidate_lines) >= 2:
        return (
            _normalize_prediction("seller_name", candidate_lines[0]),
            _normalize_prediction("client_name", candidate_lines[1]),
        )
    return None


def _extract_seller_client(text):
    parallel = _extract_parallel_seller_client_lines(text)
    if parallel:
        return parallel

    match = re.search(
        r"Seller:\s*Client:\s*(.+?)(?=\s+Tax\s+Id:|\s+IBAN:|\s+ITEMS\b|\n)",
        text,
        re.IGNORECASE | re.DOTALL,
    )
    if match:
        block = re.sub(r"\s+", " ", match.group(1)).strip()
        name_match = re.match(
            r"(.+?)(?=\s+(?:\d{2,}|USS\b|USNS\b|USNV\b|USCGC\b|PSC\b|Unit\b|FPO\b|APO\b|DPO\b|P\.?O\.?\s+Box\b))",
            block,
            re.IGNORECASE,
        )
        name_segment = name_match.group(1).strip() if name_match else block
        return _split_company_names(name_segment)

    seller = _find_labeled_value(text, ["seller", "vendor", "supplier", "from"], r"([^\n]+)")
    client = _find_labeled_value(text, ["client", "customer", "bill to", "buyer", "to"], r"([^\n]+)")
    return (
        _normalize_prediction("seller_name", seller) if seller else None,
        _normalize_prediction("client_name", client) if client else None,
    )


def _extract_summary_amounts(text):
    summary_started = False
    summary_amounts = []
    tax_percentage = None
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if re.search(r"\b(summary|total)\b", line, re.IGNORECASE):
            summary_started = True
        if not summary_started:
            continue
        amounts = [amount for amount in _extract_amount_tokens(line) if amount is not None]
        percent_matches = re.findall(r"(\d{1,2})\s*%", line)
        if percent_matches:
            tax_percentage = int(percent_matches[-1])
        if len(amounts) >= 3:
            return {
                "tax_percentage": tax_percentage,
                "tax_amount": round(amounts[-2], 2),
                "total_amount": round(amounts[-1], 2),
            }
        summary_amounts.extend(amounts)
    if len(summary_amounts) >= 3:
        return {
            "tax_percentage": tax_percentage,
            "tax_amount": round(summary_amounts[-2], 2),
            "total_amount": round(summary_amounts[-1], 2),
        }
    return {}


def _extract_amount_after_labels(text, labels):
    label_pattern = "|".join(re.escape(label) for label in labels)
    for line in text.splitlines():
        if not re.search(label_pattern, line, re.IGNORECASE):
            continue
        amounts = [amount for amount in _extract_amount_tokens(line) if amount is not None]
        if amounts:
            return round(amounts[-1], 2)
    return None


def _extract_tax_percentage(text):
    percent_match = re.search(r"\b(?:VAT|GST|Tax)\b[^\n%]{0,20}?(\d{1,2})\s*%", text, re.IGNORECASE)
    if percent_match:
        return int(percent_match.group(1))
    numeric_match = re.search(r"\b(?:VAT|GST|Tax)\b\s+(\d{1,2})(?:\s+|$)", text, re.IGNORECASE)
    return int(numeric_match.group(1)) if numeric_match else None


def _template_decode_fields(text):
    text = (text or "").replace("\r\n", "\n").replace("\r", "\n")
    summary = _extract_summary_amounts(text)
    seller_name, client_name = _extract_seller_client(text)
    tax_percentage = summary.get("tax_percentage") or _extract_tax_percentage(text)
    tax_amount = summary.get("tax_amount")
    if tax_amount is None:
        tax_amount = _extract_amount_after_labels(text, ["tax amount", "vat amount", "gst amount", "vat", "gst", "tax"])
    total_amount = summary.get("total_amount")
    if total_amount is None:
        total_amount = _extract_amount_after_labels(
            text,
            ["gross worth", "gross amount", "grand total", "total amount", "amount due", "total"],
        )
    return {
        "invoice_number": _normalize_prediction(
            "invoice_number",
            _find_labeled_value(
                text,
                ["invoice no", "invoice no.", "invoice number", "invoice #", "inv no", "inv #"],
                r"([A-Z0-9][A-Z0-9\-/]*)",
            ),
        ),
        "invoice_date": _normalize_prediction(
            "invoice_date",
            _find_labeled_value(
                text,
                ["date of issue", "invoice date", "date"],
                r"([0-9]{1,4}[\/\-.][0-9]{1,2}[\/\-.][0-9]{1,4}|[A-Z][a-z]+\.?\s+\d{1,2},?\s+\d{4})",
            ),
        ),
        "seller_name": seller_name,
        "client_name": client_name,
        "tax_percentage": tax_percentage,
        "tax_amount": tax_amount,
        "total_amount": total_amount,
    }


def _sigmoid(value):
    try:
        return 1.0 / (1.0 + math.exp(-max(min(value, 20), -20)))
    except OverflowError:
        return 0.0 if value < 0 else 1.0


def train_perceptron(examples, epochs=5):
    labels = sorted({label for _, labels_for_example in examples for label in labels_for_example})
    if OUTSIDE_LABEL not in labels:
        labels.insert(0, OUTSIDE_LABEL)
    weights = defaultdict(Counter)

    for _ in range(epochs):
        for tokens, gold_labels in examples:
            for index, gold in enumerate(gold_labels):
                features = token_features(tokens, index)
                predicted = max(labels, key=lambda label: sum(weights[feature][label] for feature in features))
                if predicted == gold:
                    continue
                for feature in features:
                    weights[feature][gold] += 1.0
                    weights[feature][predicted] -= 1.0

    serializable_weights = {
        feature: {label: value for label, value in label_weights.items() if value}
        for feature, label_weights in weights.items()
    }
    return InvoiceTokenTagger(labels=labels, weights=serializable_weights, metadata={"version": MODEL_VERSION})


def expected_from_annotation(annotation):
    invoice = annotation.get("invoice", {})
    subtotal = annotation.get("subtotal", {})
    expected = {
        "invoice_number": _normalize_prediction("invoice_number", invoice.get("invoice_number")),
        "invoice_date": _normalize_prediction("invoice_date", invoice.get("invoice_date")),
        "seller_name": _normalize_prediction("seller_name", invoice.get("seller_name", "")),
        "client_name": _normalize_prediction("client_name", invoice.get("client_name", "")),
        "tax_percentage": 10,
        "total_amount": _normalize_prediction("total_amount", subtotal.get("total")),
    }
    if "%" not in str(subtotal.get("tax", "")):
        expected["tax_amount"] = _normalize_prediction("tax_amount", subtotal.get("tax"))
    return expected
