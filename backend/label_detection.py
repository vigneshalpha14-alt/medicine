import re
from datetime import date, datetime
from difflib import SequenceMatcher
from typing import Any

import cv2
import numpy as np
import pytesseract

from . import config

_DATE_PATTERN = re.compile(
    r"\b(?:\d{1,2}[/.-]\d{1,2}[/.-]\d{2,4}|\d{1,2}[/.-]\d{4}|"
    r"\d{1,2}[- ](?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*[- ]\d{2,4})\b",
    re.IGNORECASE,
)
_BATCH_PATTERN = re.compile(
    r"\b(?:batch|b\.?\s*no\.?|lot|bno)\s*(?:number|no\.?)?\s*[:#-]?\s*([A-Z0-9][A-Z0-9./-]{2,})",
    re.IGNORECASE,
)
_FIELD_KEYWORDS = {
    "batch",
    "lot",
    "mfg",
    "manufactured",
    "manufacturing",
    "exp",
    "expiry",
    "expires",
    "best",
    "before",
    "use",
    "medicine",
    "drug",
    "name",
    "tablet",
    "capsule",
    "mg",
    "ml",
}


def _configure_tesseract() -> None:
    if config.TESSERACT_CMD:
        pytesseract.pytesseract.tesseract_cmd = config.TESSERACT_CMD


def ocr_available() -> tuple[bool, str | None]:
    _configure_tesseract()
    try:
        version = pytesseract.get_tesseract_version()
        return True, str(version)
    except Exception as exc:
        return False, str(exc)


def _normalize_text(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", value.lower())


def _date_keywords(line: str, kind: str) -> bool:
    lowered = line.lower()
    if kind == "expiry_date":
        return any(word in lowered for word in ("exp", "best before", "use before", "expires"))
    return any(word in lowered for word in ("mfg", "manufactured", "manufacturing", "packed", "made on"))


def _find_date(lines: list[dict[str, Any]], kind: str) -> str | None:
    for index, line in enumerate(lines):
        if _date_keywords(line["text"], kind):
            match = _DATE_PATTERN.search(line["text"])
            if match:
                return match.group(0)
            for next_line in lines[index + 1:index + 3]:
                match = _DATE_PATTERN.search(next_line["text"])
                if match:
                    return match.group(0)
    return None


def parse_date(value: str | None) -> date | None:
    if not value:
        return None
    cleaned = value.strip().replace(",", " ")
    formats = (
        "%Y-%m-%d",
        "%d/%m/%Y",
        "%d-%m-%Y",
        "%d.%m.%Y",
        "%d/%m/%y",
        "%d-%m-%y",
        "%m/%Y",
        "%m-%Y",
        "%d-%b-%Y",
        "%d %b %Y",
        "%d %B %Y",
        "%b %Y",
        "%B %Y",
    )
    for fmt in formats:
        try:
            return datetime.strptime(cleaned, fmt).date()
        except ValueError:
            continue
    return None


def _line_candidate_for_name(lines: list[dict[str, Any]]) -> str | None:
    for line in lines:
        lowered = line["text"].lower()
        if any(word in lowered for word in ("medicine name", "drug name", "product name")):
            candidate = re.split(r"(?:medicine|drug|product)\s*name\s*[:#-]?", line["text"], maxsplit=1, flags=re.IGNORECASE)[-1]
            candidate = candidate.strip(" :#-")
            if len(_normalize_text(candidate)) >= 3:
                return candidate
    candidates = []
    for line in lines:
        lowered = line["text"].lower()
        normalized = _normalize_text(line["text"])
        if len(normalized) < 4 or _DATE_PATTERN.search(line["text"]) or _BATCH_PATTERN.search(line["text"]):
            continue
        if any(keyword in lowered for keyword in _FIELD_KEYWORDS):
            continue
        letters = sum(character.isalpha() for character in line["text"])
        if letters >= 4:
            candidates.append(line["text"].strip())
    return max(candidates, key=len) if candidates else None


def _ocr_lines(image: np.ndarray, psm: int) -> tuple[list[dict[str, Any]], float]:
    data = pytesseract.image_to_data(
        image,
        config=f"--psm {psm}",
        output_type=pytesseract.Output.DICT,
    )
    grouped: dict[tuple[int, int, int], dict[str, Any]] = {}
    confidences = []
    for index, raw_text in enumerate(data["text"]):
        text = str(raw_text).strip()
        if not text:
            continue
        confidence = float(data["conf"][index])
        if confidence < 0:
            continue
        confidences.append(confidence)
        key = (data["block_num"][index], data["par_num"][index], data["line_num"][index])
        line = grouped.setdefault(key, {"text": "", "confidence": []})
        line["text"] = f"{line['text']} {text}".strip()
        line["confidence"].append(confidence)
    lines = [
        {"text": value["text"], "confidence": sum(value["confidence"]) / len(value["confidence"])}
        for value in grouped.values()
    ]
    lines.sort(key=lambda item: item["confidence"], reverse=True)
    return lines, (sum(confidences) / len(confidences) if confidences else 0.0)


def extract_label(image: np.ndarray) -> dict[str, Any]:
    available, detail = ocr_available()
    if not available:
        return {
            "available": False,
            "status": "UNAVAILABLE",
            "confidence": 0.0,
            "text": "",
            "fields": {},
            "issues": ["Tesseract OCR is not installed or could not be started."],
            "error": detail,
        }

    enhanced = cv2.resize(image, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
    gray = cv2.cvtColor(enhanced, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(gray)
    variants = [enhanced, cv2.cvtColor(clahe, cv2.COLOR_GRAY2BGR)]
    variants.append(cv2.cvtColor(cv2.adaptiveThreshold(clahe, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 9), cv2.COLOR_GRAY2BGR))

    collected: list[dict[str, Any]] = []
    confidences = []
    for variant in variants:
        for psm in (6, 11):
            try:
                lines, mean_confidence = _ocr_lines(variant, psm)
            except pytesseract.TesseractError:
                continue
            confidences.append(mean_confidence)
            collected.extend(lines)

    unique: dict[str, dict[str, Any]] = {}
    for line in collected:
        key = _normalize_text(line["text"])
        if key and (key not in unique or line["confidence"] > unique[key]["confidence"]):
            unique[key] = line
    lines = sorted(unique.values(), key=lambda item: (-item["confidence"], len(item["text"]), item["text"]))
    text = "\n".join(line["text"] for line in lines)
    confidence = sum(confidences) / len(confidences) if confidences else 0.0

    batch_match = _BATCH_PATTERN.search(text)
    fields = {
        "medicine_name": _line_candidate_for_name(lines),
        "batch_number": batch_match.group(1).upper() if batch_match else None,
        "manufacturing_date": _find_date(lines, "manufacturing_date"),
        "expiry_date": _find_date(lines, "expiry_date"),
    }
    issues = []
    if not text.strip():
        issues.append("No readable text was detected on the label.")
    if confidence < config.OCR_CONFIDENCE_THRESHOLD:
        issues.append("OCR confidence is too low for reliable verification.")
    for field_name, value in fields.items():
        if not value:
            issues.append(f"Missing {field_name.replace('_', ' ')}.")
    status = "RECHECK REQUIRED" if issues else "TEXT EXTRACTED"
    return {
        "available": True,
        "status": status,
        "confidence": round(confidence, 2),
        "text": text,
        "fields": fields,
        "issues": issues,
    }


def verify_label(ocr: dict[str, Any], expected: dict[str, Any] | None) -> dict[str, Any]:
    if not ocr.get("available"):
        return {
            "status": "RECHECK REQUIRED",
            "issues": ocr.get("issues", ["OCR is unavailable."]),
            "matched_fields": [],
            "reference": expected,
        }
    if not expected:
        return {
            "status": "RECHECK REQUIRED",
            "issues": ["No expected medicine reference is selected. Add or select a reference before inspection."],
            "matched_fields": [],
            "reference": None,
        }

    fields = ocr.get("fields", {})
    issues = list(ocr.get("issues", []))
    mismatches = []
    matched = []

    extracted_name = fields.get("medicine_name")
    expected_name = expected.get("medicine_name", "")
    if extracted_name and expected_name:
        similarity = SequenceMatcher(None, _normalize_text(extracted_name), _normalize_text(expected_name)).ratio()
        if similarity >= 0.82:
            matched.append("medicine_name")
        else:
            mismatches.append(f"Medicine name does not match the reference (similarity {similarity:.2f}).")

    extracted_batch = fields.get("batch_number")
    expected_batch = expected.get("batch_number", "")
    if extracted_batch and expected_batch:
        if _normalize_text(extracted_batch) == _normalize_text(expected_batch):
            matched.append("batch_number")
        else:
            mismatches.append("Batch number does not match the reference.")

    for field_name in ("manufacturing_date", "expiry_date"):
        extracted_value = fields.get(field_name)
        expected_value = expected.get(field_name)
        if extracted_value and expected_value:
            extracted_date = parse_date(extracted_value)
            expected_date = parse_date(expected_value)
            if extracted_date and expected_date and extracted_date == expected_date:
                matched.append(field_name)
            else:
                mismatches.append(f"{field_name.replace('_', ' ').title()} does not match the reference.")

    expiry = parse_date(fields.get("expiry_date"))
    if expiry and expiry < date.today():
        mismatches.append("The printed expiry date has passed.")

    issues.extend(mismatches)
    if mismatches:
        status = "LABEL MISMATCH"
    elif issues or ocr.get("confidence", 0.0) < config.OCR_CONFIDENCE_THRESHOLD:
        status = "RECHECK REQUIRED"
    elif len(matched) == 4:
        status = "PASS"
    else:
        status = "RECHECK REQUIRED"
        issues.append("Not all required label fields could be verified.")
    return {
        "status": status,
        "issues": list(dict.fromkeys(issues)),
        "matched_fields": matched,
        "reference": expected,
    }
