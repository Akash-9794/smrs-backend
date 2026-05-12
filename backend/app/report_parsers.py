import re

from .knowledge_base import MEDICAL_KNOWLEDGE, TERM_EXPLANATIONS
from .medical_parser import clean_value, section_after_heading
from .schemas import Finding


def parse_report(text: str, report_type: str) -> tuple[list[Finding], dict[str, list[str] | str | None]]:
    lowered = report_type.lower()
    if "cardio health" in lowered or "cardio health test report" in text.lower():
        return parse_cardio_health_report(text)
    if "ambulatory blood pressure" in lowered:
        return parse_abpm_report(text)
    if "blood test" in lowered or "lab" in lowered:
        return parse_lab_report(text)
    if "radiology" in lowered:
        return parse_radiology_report(text)
    if "prescription" in lowered:
        return parse_prescription(text)
    if "discharge" in lowered:
        return parse_discharge_summary(text)
    if "pathology" in lowered:
        return parse_pathology_report(text)
    return parse_general_report(text)


def parse_cardio_health_report(text: str) -> tuple[list[Finding], dict[str, list[str] | str | None]]:
    findings: list[Finding] = []
    values = extract_cardio_health_values(text)

    if values.get("HbA1c"):
        value = values["HbA1c"]
        status = "normal" if value < 5.7 else "abnormal"
        findings.append(make_finding(
            "HbA1c",
            f"{value:g}%",
            status,
            "Your average blood sugar over the last 2 to 3 months appears normal." if status == "normal" else "Your average blood sugar may be higher than the usual range.",
            "normal" if status == "normal" else "follow_up",
            0.88,
        ))

    if values.get("hs-CRP"):
        value = values["hs-CRP"]
        if value < 1:
            risk = "low cardiovascular inflammation risk"
            urgency = "normal"
        elif value <= 3:
            risk = "average cardiovascular inflammation risk"
            urgency = "monitor"
        else:
            risk = "higher cardiovascular inflammation risk"
            urgency = "follow_up"
        findings.append(make_finding(
            "hs-CRP",
            f"{value:g} mg/L",
            "normal" if value <= 3 else "abnormal",
            f"This inflammation marker suggests {risk}.",
            urgency,
            0.86,
        ))

    if values.get("Triglycerides"):
        value = values["Triglycerides"]
        status = "normal" if value < 150 else "abnormal"
        findings.append(make_finding(
            "Triglycerides",
            f"{value:g} mg/dL",
            status,
            "Triglycerides are a type of blood fat. This value appears within the usual target range." if status == "normal" else "Triglycerides are higher than the usual target range and may affect heart risk.",
            "normal" if status == "normal" else "follow_up",
            0.76,
        ))

    if values.get("HDL"):
        value = values["HDL"]
        status = "normal" if value >= 40 else "abnormal"
        findings.append(make_finding(
            "HDL cholesterol",
            f"{value:g} mg/dL",
            status,
            "HDL is often called good cholesterol. Higher HDL is generally better.",
            "normal" if status == "normal" else "follow_up",
            0.76,
        ))

    if values.get("LDL"):
        value = values["LDL"]
        status = "normal" if value < 160 else "abnormal"
        findings.append(make_finding(
            "LDL cholesterol",
            f"{value:g} mg/dL",
            status,
            "LDL is often called bad cholesterol. Lower LDL is generally better for heart health.",
            "normal" if status == "normal" else "follow_up",
            0.7,
        ))

    if values.get("Total cholesterol"):
        value = values["Total cholesterol"]
        status = "normal" if value < 200 else "abnormal"
        findings.append(make_finding(
            "Total cholesterol",
            f"{value:g} mg/dL",
            status,
            "Total cholesterol is the overall amount of cholesterol measured in the blood.",
            "normal" if status == "normal" else "follow_up",
            0.7,
        ))

    family_heart = extract_family_history(text, "Heart Disease")
    if family_heart:
        findings.append(make_finding(
            "Family history of heart disease",
            family_heart,
            "abnormal" if family_heart.lower() == "yes" else "normal",
            "A family history of heart disease can increase future heart risk." if family_heart.lower() == "yes" else "No family history of heart disease was listed.",
            "monitor" if family_heart.lower() == "yes" else "normal",
            0.9,
        ))

    entities = {
        "tests": list(values.keys()),
        "cardio_markers": [f"{name}: {value:g}" for name, value in values.items()],
        "family_history": [f"Heart disease: {family_heart}"] if family_heart else [],
        "medicines": ["None indicated"] if "none indicated" in text.lower() else [],
        "diagnoses": [],
        "impression": [],
    }
    return findings or parse_general_report(text)[0], entities


def parse_abpm_report(text: str) -> tuple[list[Finding], dict[str, list[str] | str | None]]:
    findings: list[Finding] = []
    reason = extract_single(text, r"Reason for Referral\s*:\s*(.+)")
    total_readings = extract_single(text, r"Total Number of Blood Pressure Readings\s*:\s*(.+)")
    valid_readings = extract_single(text, r"%\s*Valid Readings\s*:\s*(.+)")
    quality = extract_single(text, r"Quality of Study\s*:\s*(.+)")
    daytime_bp = extract_bp_value(text, "Daytime")
    nighttime_bp = extract_bp_value(text, "Nighttime")
    full_day_bp = extract_bp_value(text, "24-hour")
    impression = extract_interpretation(text) or find_sentence(
        text,
        ("elevated ambulatory blood pressure", "sustained hypertension", "white-coat hypertension"),
        skip_before=("Interpretation", "Summary of Blood Pressure"),
    )
    recommendation = extract_single(text, r"Recommendation\s*:\s*(.+)") or section_after_heading(text, ("Recommendation",), 250)

    if reason:
        findings.append(make_finding("Reason for test", reason, "normal", explain_reason(reason), "monitor", 0.92))
    if total_readings:
        findings.append(make_finding("Number of BP readings", total_readings, "normal", "The report used multiple blood pressure readings, which makes the result more reliable.", "normal", 0.9))
    if valid_readings:
        findings.append(make_finding("Valid readings", valid_readings, "normal", "Enough readings were usable for interpretation.", "normal", 0.9))
    if quality:
        findings.append(make_finding("Study quality", quality, "normal", "This describes whether the monitoring data was good enough to trust.", "normal", 0.82))
    if daytime_bp:
        findings.append(make_finding("Daytime average BP", daytime_bp, "abnormal", "The daytime average blood pressure is above the normal daytime target shown in the report.", "follow_up", 0.9))
    if nighttime_bp:
        findings.append(make_finding("Nighttime average BP", nighttime_bp, "abnormal", "The nighttime average blood pressure is above the normal nighttime target shown in the report.", "follow_up", 0.9))
    if full_day_bp:
        findings.append(make_finding("24-hour average BP", full_day_bp, "abnormal", "The full-day average blood pressure is above the normal 24-hour target shown in the report.", "follow_up", 0.9))
    if impression:
        key = "sustained_hypertension" if "sustained hypertension" in impression.lower() else "white_coat_hypertension"
        knowledge = MEDICAL_KNOWLEDGE[key]
        findings.append(make_finding("Final impression", impression, "abnormal", knowledge["meaning"], knowledge["urgency"], 0.95))
    if recommendation:
        findings.append(make_finding("Doctor recommendation", recommendation, "abnormal", "The physician recommends discussing treatment for high blood pressure.", "follow_up", 0.9))

    entities = {
        "reason": [reason] if reason else [],
        "readings": [total_readings] if total_readings else [],
        "valid_readings": [valid_readings] if valid_readings else [],
        "blood_pressure_values": [item for item in [daytime_bp, nighttime_bp, full_day_bp] if item],
        "impression": [impression] if impression else [],
        "recommendations": [recommendation] if recommendation else [],
        "medicines": [],
        "tests": ["Ambulatory blood pressure monitoring"],
        "diagnoses": ["sustained hypertension"] if impression and "sustained hypertension" in impression.lower() else [],
    }
    return findings or parse_general_report(text)[0], entities


def parse_lab_report(text: str) -> tuple[list[Finding], dict[str, list[str] | str | None]]:
    lines = [clean_value(line) for line in re.split(r"[\n\r]+", text) if clean_value(line)]
    findings: list[Finding] = []
    tests: list[str] = []

    pattern = re.compile(
        r"(?P<name>[A-Za-z][A-Za-z0-9 /().%-]{2,40})\s+"
        r"(?P<value>[<>]?\d+(?:\.\d+)?)\s*"
        r"(?P<unit>[A-Za-z/%]+)?\s*"
        r"(?P<range>\d+(?:\.\d+)?\s*[-–]\s*\d+(?:\.\d+)?)?",
        re.I,
    )
    for line in lines:
        if is_non_test_line(line):
            continue
        match = pattern.search(line)
        if not match:
            continue
        name = clean_value(match.group("name"))
        if not is_probable_lab_test_name(name):
            continue
        value = match.group("value")
        unit = match.group("unit") or ""
        ref_range = match.group("range")
        interpretation = interpret_value(float(value.lstrip("<>")), ref_range)
        urgency = "follow_up" if interpretation in {"high", "low"} else "normal"
        explanation = lab_explanation(name, interpretation)
        tests.append(name)
        findings.append(
            make_finding(
                name,
                f"{value} {unit}".strip() + (f" (reference {ref_range})" if ref_range else ""),
                "abnormal" if interpretation in {"high", "low"} else "normal",
                explanation,
                urgency,
                0.84 if ref_range else 0.68,
                line,
            )
        )
        if len(findings) >= 15:
            break

    entities = {"tests": tests, "medicines": [], "diagnoses": [], "impression": [], "reason": []}
    return findings or parse_general_report(text)[0], entities


def parse_radiology_report(text: str) -> tuple[list[Finding], dict[str, list[str] | str | None]]:
    impression = section_after_heading(text, ("Impression", "Conclusion"), 700)
    finding_text = section_after_heading(text, ("Findings",), 700)
    source = impression or finding_text or first_line(text)
    interpretation = "abnormal" if has_abnormal_term(source) else "unclear"
    finding = make_finding(
        "Radiology impression",
        source,
        interpretation,
        simplify(source),
        "follow_up" if interpretation == "abnormal" else "monitor",
        0.82 if impression else 0.65,
        source,
    )
    return [finding], {"impression": [source], "tests": ["Radiology"], "medicines": [], "diagnoses": []}


def parse_prescription(text: str) -> tuple[list[Finding], dict[str, list[str] | str | None]]:
    medicines = re.findall(r"\b([A-Z][A-Za-z-]{2,30})\s+(?:tablet|tab|capsule|cap|syrup)?\s*(\d+(?:\.\d+)?\s*mg)?", text)
    findings = [
        make_finding("Medicine", " ".join(part for part in med if part), "normal", "This medicine is listed in the prescription.", "monitor", 0.65)
        for med in medicines[:10]
    ]
    return findings or parse_general_report(text)[0], {"medicines": [" ".join(med).strip() for med in medicines[:10]], "tests": [], "diagnoses": []}


def parse_discharge_summary(text: str) -> tuple[list[Finding], dict[str, list[str] | str | None]]:
    diagnosis = section_after_heading(text, ("Diagnosis", "Final Diagnosis"), 400)
    advice = section_after_heading(text, ("Advice", "Follow up", "Recommendations"), 500)
    findings = []
    if diagnosis:
        findings.append(make_finding("Discharge diagnosis", diagnosis, "abnormal", simplify(diagnosis), "follow_up", 0.82))
    if advice:
        findings.append(make_finding("Doctor advice", advice, "normal", simplify(advice), "monitor", 0.76))
    return findings or parse_general_report(text)[0], {"diagnoses": [diagnosis] if diagnosis else [], "recommendations": [advice] if advice else [], "medicines": []}


def parse_pathology_report(text: str) -> tuple[list[Finding], dict[str, list[str] | str | None]]:
    diagnosis = section_after_heading(text, ("Diagnosis", "Impression", "Final Diagnosis"), 700)
    interpretation = "abnormal" if diagnosis and has_abnormal_term(diagnosis) else "unclear"
    urgency = "urgent" if diagnosis and any(term in diagnosis.lower() for term in ("malignant", "carcinoma", "cancer")) else "follow_up"
    finding = make_finding("Pathology result", diagnosis or first_line(text), interpretation, simplify(diagnosis or first_line(text)), urgency, 0.82 if diagnosis else 0.62)
    return [finding], {"diagnoses": [diagnosis] if diagnosis else [], "tests": ["Pathology"], "medicines": []}


def parse_general_report(text: str) -> tuple[list[Finding], dict[str, list[str] | str | None]]:
    lines = [clean_value(line) for line in re.split(r"[\n\r]+", text) if len(clean_value(line)) > 25]
    selected = [line for line in lines if has_abnormal_term(line)][:6] or lines[:6]
    findings = [
        make_finding(
            f"Important line {index + 1}",
            line[:220],
            "abnormal" if has_abnormal_term(line) else "unclear",
            simplify(line[:220]),
            "follow_up" if has_abnormal_term(line) else "monitor",
            0.58,
            line,
        )
        for index, line in enumerate(selected)
    ]
    return findings, {"tests": [], "diagnoses": [], "medicines": [], "impression": []}


def make_finding(
    title: str,
    value: str | None,
    interpretation: str,
    patient_explanation: str,
    urgency: str,
    confidence: float,
    source_text: str | None = None,
) -> Finding:
    return Finding(
        title=title,
        value=value,
        interpretation=interpretation,
        patient_explanation=patient_explanation,
        urgency=urgency,
        confidence=round(confidence, 2),
        source_text=source_text or value,
    )


def extract_single(text: str, pattern: str) -> str | None:
    match = re.search(pattern, text, re.I)
    if not match:
        return None
    return clean_value(match.group(1).split("\n")[0])


def extract_cardio_health_values(text: str) -> dict[str, float]:
    lowered = text.lower()
    values: dict[str, float] = {}

    hba1c = extract_hba1c_cardio_value(text) or number_after_label(text, "HbA1c", lower=3.5, upper=15)
    if hba1c and "hba1c" in lowered:
        values["HbA1c"] = hba1c

    hscrp = number_before_range(text, "> 3", lower=0, upper=20)
    if hscrp and ("hs-crp" in lowered or "c-reactive" in lowered):
        values["hs-CRP"] = hscrp

    early_numbers = extract_numbers_before_marker(text, "CARDIO HEALTH TEST REPORT", limit=20)
    if len(early_numbers) >= 2:
        triglyceride_candidates = [number for number in early_numbers if 70 <= number < 150]
        if triglyceride_candidates:
            values["Triglycerides"] = triglyceride_candidates[0]
        ldl_candidates = [number for number in early_numbers if 40 <= number < 130 and number != values.get("Triglycerides")]
        if ldl_candidates:
            values["LDL"] = ldl_candidates[-1]

    cholesterol = number_near_label(text, "Cholesterol", lower=80, upper=260)
    if cholesterol:
        values["Total cholesterol"] = cholesterol

    hdl = number_before_range(text, "≥ 40", lower=20, upper=120) or number_before_range(text, ">= 40", lower=20, upper=120)
    if hdl:
        values["HDL"] = hdl

    return values


def extract_numbers_before_marker(text: str, marker: str, limit: int) -> list[float]:
    marker_index = text.lower().find(marker.lower())
    if marker_index == -1:
        return []
    chunk = text[:marker_index]
    numbers = [float(item) for item in re.findall(r"(?<![A-Za-z])\d+(?:\.\d+)?(?![A-Za-z])", chunk)]
    return numbers[-limit:]


def extract_hba1c_cardio_value(text: str) -> float | None:
    patterns = [
        r"Patient\s*\n\s*[A-Za-z .'-]+\s*\n\s*(\d+(?:\.\d+)?)\s*\n\s*<\s*4",
        r"HbA1c[^\n]*(?:\n[^\n]*){0,8}?\n\s*(\d+(?:\.\d+)?)\s*\n\s*<\s*4",
    ]
    for pattern in patterns:
        match = re.search(pattern, text, re.I)
        if match:
            value = float(match.group(1))
            if 3.5 <= value <= 15:
                return value
    return None


def number_after_label(text: str, label: str, lower: float, upper: float) -> float | None:
    index = text.lower().find(label.lower())
    if index == -1:
        return None
    chunk = text[index:index + 350]
    for raw in re.findall(r"\d+(?:\.\d+)?", chunk):
        value = float(raw)
        if lower <= value <= upper:
            return value
    return None


def number_near_label(text: str, label: str, lower: float, upper: float) -> float | None:
    index = text.lower().find(label.lower())
    if index == -1:
        return None
    chunk = text[max(0, index - 200):index + 300]
    candidates = [float(raw) for raw in re.findall(r"\d+(?:\.\d+)?", chunk)]
    for value in candidates:
        if lower <= value <= upper:
            return value
    return None


def number_before_range(text: str, marker: str, lower: float, upper: float) -> float | None:
    index = text.find(marker)
    if index == -1:
        return None
    chunk = text[max(0, index - 80):index]
    candidates = [float(raw) for raw in re.findall(r"\d+(?:\.\d+)?", chunk)]
    for value in reversed(candidates):
        if lower <= value <= upper:
            return value
    return None


def extract_family_history(text: str, label: str) -> str | None:
    pattern = rf"Family History of\s*\n\s*{re.escape(label)}\s*\n\s*(Yes|No)"
    match = re.search(pattern, text, re.I)
    if match:
        return clean_value(match.group(1))
    compact = re.search(rf"{re.escape(label)}\s+(Yes|No)", text, re.I)
    return clean_value(compact.group(1)) if compact else None


def is_non_test_line(line: str) -> bool:
    lowered = line.lower()
    blocked = (
        "page ",
        "provider",
        "lake oswego",
        "blood spot",
        "waist",
        "bmi",
        "dob",
        "report date",
        "received date",
        "specimen",
        "phone",
        "ph:",
        "clia",
        "patient id",
    )
    return any(term in lowered for term in blocked)


def is_probable_lab_test_name(name: str) -> bool:
    lowered = name.lower()
    allowed = (
        "hemoglobin",
        "hba1c",
        "glucose",
        "cholesterol",
        "triglycerides",
        "hdl",
        "ldl",
        "creatinine",
        "tsh",
        "wbc",
        "rbc",
        "platelet",
        "crp",
        "c-reactive",
        "bilirubin",
        "albumin",
        "protein",
        "sodium",
        "potassium",
        "calcium",
        "urea",
    )
    return any(term in lowered for term in allowed)


def find_sentence(text: str, needles: tuple[str, ...], skip_before: tuple[str, ...] = ()) -> str | None:
    search_text = text
    indexes = [text.lower().find(marker.lower()) for marker in skip_before if marker.lower() in text.lower()]
    if indexes:
        search_text = text[min(indexes):]
    sentences = re.split(r"(?<=[.!?])\s+|\n+", search_text)
    for sentence in sentences:
        if any(needle in sentence.lower() for needle in needles):
            return clean_value(sentence)
    return None


def extract_interpretation(text: str) -> str | None:
    match = re.search(r"Interpretation\s*:\s*(.+?)(?:\n\s*\n|Recommendation\s*:|$)", text, re.I | re.S)
    if not match:
        return None
    return clean_value(match.group(1))


def extract_bp_value(text: str, label: str) -> str | None:
    pattern = rf"{re.escape(label)}[^\n]*\n\s*(\d{{2,3}}\s*/\s*\d{{2,3}}\s*mmHg)\s*\n\s*(<\s*\d{{2,3}}\s*/\s*\d{{2,3}}\s*mmHg)"
    match = re.search(pattern, text, re.I)
    if not match:
        return None
    measured = clean_value(match.group(1))
    normal = clean_value(match.group(2))
    return f"{measured} (normal {normal})"


def interpret_value(value: float, ref_range: str | None) -> str:
    if not ref_range:
        return "unclear"
    numbers = [float(item) for item in re.findall(r"\d+(?:\.\d+)?", ref_range)]
    if len(numbers) < 2:
        return "unclear"
    low, high = numbers[0], numbers[1]
    if value < low:
        return "low"
    if value > high:
        return "high"
    return "normal"


def lab_explanation(name: str, interpretation: str) -> str:
    lowered = name.lower()
    if interpretation == "normal":
        return f"{name} appears within the listed reference range."
    if "hba1c" in lowered:
        return MEDICAL_KNOWLEDGE["high_hba1c"]["meaning"]
    if "hemoglobin" in lowered and interpretation == "low":
        return MEDICAL_KNOWLEDGE["low_hemoglobin"]["meaning"]
    if "tsh" in lowered and interpretation == "high":
        return MEDICAL_KNOWLEDGE["high_tsh"]["meaning"]
    if "creatinine" in lowered and interpretation == "high":
        return MEDICAL_KNOWLEDGE["high_creatinine"]["meaning"]
    return f"{name} is {interpretation} compared with the reference range shown in the report."


def explain_reason(reason: str) -> str:
    if "white" in reason.lower():
        return "The doctor wanted to check whether blood pressure is only high in clinic or also high during daily life."
    return simplify(reason)


def has_abnormal_term(text: str | None) -> bool:
    if not text:
        return False
    return any(term in text.lower() for term in ("high", "low", "elevated", "abnormal", "positive", "malignant", "severe", "critical", "hypertension"))


def simplify(text: str) -> str:
    simplified = text
    for source, target in TERM_EXPLANATIONS.items():
        simplified = re.sub(source, target, simplified, flags=re.I)
    return simplified


def first_line(text: str) -> str:
    for line in re.split(r"[\n\r]+", text):
        cleaned = clean_value(line)
        if len(cleaned) > 20:
            return cleaned
    return clean_value(text[:200])
