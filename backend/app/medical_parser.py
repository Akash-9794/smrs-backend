import re


REPORT_TYPES: dict[str, dict[str, int]] = {
    "cardio health blood test report": {
        "cardio health test report": 12,
        "hs-crp": 9,
        "c-reactive protein": 8,
        "hba1c": 8,
        "triglycerides": 7,
        "hdl": 7,
        "ldl": 7,
        "cholesterol": 6,
        "family history of heart disease": 8,
    },
    "cardiology / ambulatory blood pressure report": {
        "abpm": 9,
        "ambulatory blood pressure": 10,
        "blood pressure monitoring": 9,
        "white-coat hypertension": 8,
        "sustained hypertension": 8,
        "hypertension": 3,
        "systolic": 4,
        "diastolic": 4,
    },
    "cardiology report": {
        "ecg": 7,
        "ekg": 7,
        "echo": 7,
        "ejection fraction": 7,
        "sinus rhythm": 5,
        "ventricle": 4,
        "cardiology": 4,
    },
    "blood test / lab report": {
        "hemoglobin": 6,
        "wbc": 5,
        "rbc": 5,
        "platelet": 5,
        "glucose": 5,
        "cholesterol": 5,
        "creatinine": 5,
        "tsh": 5,
        "hba1c": 6,
        "reference range": 4,
    },
    "radiology report": {
        "x-ray": 8,
        "ct": 5,
        "mri": 7,
        "ultrasound": 7,
        "radiograph": 8,
        "contrast": 4,
        "radiology": 6,
    },
    "pathology report": {
        "biopsy": 8,
        "histopathology": 8,
        "cytology": 7,
        "specimen": 5,
        "malignant": 6,
        "benign": 5,
    },
    "prescription": {
        "tablet": 5,
        "capsule": 5,
        "dose": 4,
        "mg": 2,
        "prescribed": 5,
        "daily": 3,
        "twice": 3,
    },
    "discharge summary": {
        "admission": 5,
        "discharge": 8,
        "hospital course": 8,
        "diagnosis": 4,
        "follow up": 3,
    },
}

ABNORMAL_WORDS = (
    "high",
    "low",
    "elevated",
    "reduced",
    "abnormal",
    "positive",
    "detected",
    "deficient",
    "insufficient",
    "critical",
    "severe",
    "mild",
    "moderate",
)

RED_FLAG_TERMS = (
    "critical",
    "emergency",
    "malignant",
    "stroke",
    "infarct",
    "pulmonary embolism",
    "sepsis",
    "aneurysm",
    "severe",
)


def detect_report_type(text: str) -> str:
    return detect_report_type_with_confidence(text)[0]


def detect_report_type_with_confidence(text: str) -> tuple[str, float, dict[str, int]]:
    lowered = text.lower()
    scores = {
        report_type: sum(weight for keyword, weight in keywords.items() if keyword in lowered)
        for report_type, keywords in REPORT_TYPES.items()
    }
    best = max(scores, key=scores.get)
    best_score = scores[best]
    if best_score == 0:
        return "general medical report", 0.35, scores
    total = sum(scores.values()) or best_score
    confidence = min(0.98, max(0.45, best_score / total + min(best_score, 20) / 60))
    return best, round(confidence, 2), scores


def extract_patient_name(text: str) -> str | None:
    patterns = [
        r"(?:patient\s*name|name)\s*[:\-]\s*([A-Za-z][A-Za-z .'-]{1,80})",
        r"\bRe\s*:\s*(?:[A-Z]{2,8}\s+)?(?:for|of)\s+([A-Za-z][A-Za-z .'-]{1,80})(?:,|\n|MRN|$)",
        r"\bPatient\s*:\s*([A-Za-z][A-Za-z .'-]{1,80})(?:,|\n|$)",
    ]
    for pattern in patterns:
        match = re.search(pattern, text, re.I)
        if match:
            return clean_value(match.group(1))
    return None


def extract_report_date(text: str) -> str | None:
    patterns = [
        r"(?:report\s*date|date|collected\s*on|sample\s*date)\s*[:\-]\s*([0-9]{1,2}[/-][0-9]{1,2}[/-][0-9]{2,4})",
        r"\b([0-9]{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+[0-9]{2,4})\b",
        r"\b((?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+[0-9]{1,2},\s+[0-9]{4})\b",
    ]
    for pattern in patterns:
        match = re.search(pattern, text, re.I)
        if match:
            return clean_value(match.group(1))
    return None


def extract_possible_abnormal_lines(text: str, limit: int = 12) -> list[str]:
    lines = [clean_value(line) for line in re.split(r"[\n\r]+", text) if clean_value(line)]
    abnormal = [
        line
        for line in lines
        if any(word in line.lower() for word in ABNORMAL_WORDS)
        or bool(re.search(r"\b[<>]\s*\d", line))
        or bool(re.search(r"\b(?:H|L|High|Low)\b", line))
    ]
    return abnormal[:limit]


def extract_red_flags(text: str) -> list[str]:
    lowered = text.lower()
    return [term for term in RED_FLAG_TERMS if term in lowered]


def clean_value(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip(" :-|\t")


def section_after_heading(text: str, headings: tuple[str, ...], max_chars: int = 600) -> str | None:
    heading_pattern = "|".join(re.escape(heading) for heading in headings)
    match = re.search(rf"(?:{heading_pattern})\s*[:\-]?\s*(.+)", text, re.I | re.S)
    if not match:
        return None
    section = match.group(1)[:max_chars]
    section = re.split(r"\n\s*(?:[A-Z][A-Z /]{3,}|Reason|Recommendation|Conclusion)\s*[:\-]", section)[0]
    return clean_value(section)
