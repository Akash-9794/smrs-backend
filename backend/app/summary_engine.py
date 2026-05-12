from statistics import mean
from functools import lru_cache

from .config import Settings
from .knowledge_base import MEDICAL_KNOWLEDGE
from .medical_parser import extract_patient_name, extract_red_flags, extract_report_date
from .ml_models import MedicalNERExtractor, MedicalReportClassifier, MedicalSummaryRewriter
from .report_parsers import parse_report
from .schemas import Finding, ReportSummary


SUMMARY_DISCLAIMER = (
    "This is a machine-generated explanation of a medical report, not a diagnosis. "
    "Please review it with a qualified clinician, especially before changing medicines or treatment."
)


def summarize_report_without_llm(text: str, settings: Settings) -> tuple[ReportSummary, str]:
    classifier = get_classifier(
        getattr(settings, "enable_transformer_classifier", False),
        getattr(settings, "transformer_classifier_model", None),
        getattr(settings, "transformer_device", -1),
    )
    classification = classifier.classify(text)
    findings, entities = parse_report(text, classification.label)
    ner = get_ner_extractor(
        getattr(settings, "enable_medical_ner", False),
        getattr(settings, "medical_ner_model", None),
        getattr(settings, "transformer_device", -1),
    ).extract(text)
    entities = merge_entities(entities, ner.entities)
    red_flags = build_red_flags(text, findings)
    abnormal = [finding for finding in findings if finding.interpretation == "abnormal"]

    one_line = build_one_line_summary(classification.label, findings, abnormal)
    technical_summary = build_technical_summary(classification.label, findings)
    patient_summary = build_patient_summary(classification.label, findings, abnormal)
    rewrite = get_summary_rewriter(
        getattr(settings, "enable_transformer_summary", False),
        getattr(settings, "transformer_summary_model", None),
        getattr(settings, "transformer_device", -1),
    ).rewrite(patient_summary)
    if rewrite:
        patient_summary = rewrite.bullets
    next_steps = build_next_steps(classification.label, findings, abnormal)
    confidence = calculate_summary_confidence(classification.confidence, findings, text, ner.confidence)
    engine_parts = [classification.engine, ner.engine]
    if rewrite:
        engine_parts.append(rewrite.engine)

    summary = ReportSummary(
        report_type=classification.label,
        report_type_confidence=classification.confidence,
        patient_name=extract_patient_name(text),
        report_date=extract_report_date(text),
        one_line_summary=one_line,
        technical_summary=technical_summary,
        patient_friendly_summary=patient_summary,
        key_findings=findings,
        abnormal_results=abnormal,
        likely_meaning=build_likely_meaning(classification.label, findings, abnormal),
        recommended_next_steps=next_steps,
        questions_for_doctor=build_questions(classification.label, abnormal),
        red_flags=red_flags,
        extracted_entities=entities,
        summary_confidence=confidence,
        estimated_accuracy=confidence,
        confidence_explanation=(
            "Estimated from report-type confidence, extracted finding confidence, medical entity extraction confidence, "
            "OCR text length, and whether findings came from report-specific parsers. True accuracy requires a labeled validation dataset."
        ),
        disclaimer=SUMMARY_DISCLAIMER,
    )
    return summary, " + ".join(engine_parts)


@lru_cache
def get_classifier(enable_transformer: bool, model_name: str | None, device: int) -> MedicalReportClassifier:
    return MedicalReportClassifier(enable_transformer=enable_transformer, model_name=model_name, device=device)


@lru_cache
def get_ner_extractor(enable_transformer: bool, model_name: str | None, device: int) -> MedicalNERExtractor:
    return MedicalNERExtractor(enable_transformer=enable_transformer, model_name=model_name, device=device)


@lru_cache
def get_summary_rewriter(enable_transformer: bool, model_name: str | None, device: int) -> MedicalSummaryRewriter:
    return MedicalSummaryRewriter(enable_transformer=enable_transformer, model_name=model_name, device=device)


def build_one_line_summary(report_type: str, findings: list[Finding], abnormal: list[Finding]) -> str:
    if "cardio health" in report_type.lower():
        if abnormal:
            return "This cardio health report has heart-risk marker(s) that should be reviewed with a doctor."
        return "This cardio health report shows no clearly abnormal extracted values, but overall heart risk should be reviewed with your doctor."
    if "ambulatory blood pressure" in report_type.lower():
        impression = find_by_title(findings, "Final impression")
        if impression and "sustained" in (impression.value or "").lower():
            return "This blood pressure monitoring report suggests sustained high blood pressure, meaning BP was high outside the clinic too."
        return "This report checks whether blood pressure is high during normal daily life."
    if abnormal:
        return f"This {report_type} has {len(abnormal)} result(s) that may need doctor review."
    return f"This {report_type} did not show clear abnormal findings in the extracted text."


def build_technical_summary(report_type: str, findings: list[Finding]) -> str:
    important = [finding.value for finding in findings if finding.value][:4]
    return f"{report_type}: " + "; ".join(important)


def build_patient_summary(report_type: str, findings: list[Finding], abnormal: list[Finding]) -> list[str]:
    bullets: list[str] = []
    if "cardio health" in report_type.lower():
        bullets.append("This report reviews blood sugar, inflammation, cholesterol-related markers, and heart-risk history.")
    if "ambulatory blood pressure" in report_type.lower():
        bullets.append("This test measures blood pressure during normal daily activities instead of only in the clinic.")
    for finding in findings[:6]:
        bullets.append(f"{finding.title}: {finding.patient_explanation}")
    if abnormal:
        bullets.append("At least one finding may need follow-up with your doctor.")
    else:
        bullets.append("No clearly abnormal item was detected from the extracted text, but your doctor should confirm this.")
    return dedupe(bullets)


def build_likely_meaning(report_type: str, findings: list[Finding], abnormal: list[Finding]) -> list[str]:
    lowered_values = " ".join(finding.value or "" for finding in findings).lower()
    meanings: list[str] = []
    if "sustained hypertension" in lowered_values:
        meanings.append(MEDICAL_KNOWLEDGE["sustained_hypertension"]["meaning"])
    if "white-coat hypertension" in lowered_values:
        meanings.append(MEDICAL_KNOWLEDGE["white_coat_hypertension"]["meaning"])
    meanings.extend(finding.patient_explanation for finding in abnormal[:4])
    if not meanings:
        meanings.append("The findings need to be interpreted with symptoms, history, medicines, and previous reports.")
    return dedupe(meanings)


def build_next_steps(report_type: str, findings: list[Finding], abnormal: list[Finding]) -> list[str]:
    values = " ".join(finding.value or "" for finding in findings).lower()
    steps = ["Review the original report and this summary with your doctor."]
    if "sustained hypertension" in values:
        steps.append(MEDICAL_KNOWLEDGE["sustained_hypertension"]["next_step"])
        steps.append("Ask whether home BP monitoring, lifestyle changes, or medication changes are needed.")
    elif abnormal:
        steps.append("Ask which abnormal findings need treatment, repeat testing, or specialist review.")
    else:
        steps.append("Ask if any routine follow-up is needed based on your symptoms and medical history.")
    steps.append("Do not start, stop, or change medicines based only on this machine summary.")
    return dedupe(steps)


def build_questions(report_type: str, abnormal: list[Finding]) -> list[str]:
    questions = [
        "Which findings are normal and which need action?",
        "Do I need repeat testing or follow-up?",
    ]
    if "blood pressure" in report_type.lower():
        questions.extend([
            "Does this mean I have sustained hypertension or white-coat hypertension?",
            "What blood pressure target should I aim for?",
        ])
    if "cardio health" in report_type.lower():
        questions.extend([
            "Are my cholesterol and inflammation markers healthy for my age?",
            "Does my family history change my heart-risk plan?",
        ])
    if abnormal:
        questions.append("How urgent are the abnormal findings in my personal situation?")
    return questions


def build_red_flags(text: str, findings: list[Finding]) -> list[str]:
    flags = extract_red_flags(text)
    if any(finding.urgency == "urgent" for finding in findings):
        flags.append("A finding was marked urgent by the analysis engine.")
    if flags:
        return dedupe(flags)
    return ["Seek urgent care for severe symptoms, chest pain, trouble breathing, fainting, stroke symptoms, or any result your doctor marked critical."]


def calculate_summary_confidence(report_type_confidence: float, findings: list[Finding], text: str, ner_confidence: float = 0.5) -> float:
    if not findings:
        return 0.35
    finding_confidence = mean(finding.confidence for finding in findings)
    text_score = min(1.0, max(0.45, len(text) / 2500))
    exact_fact_bonus = 0.08 if any(finding.source_text for finding in findings) else 0
    confidence = (
        (report_type_confidence * 0.3)
        + (finding_confidence * 0.4)
        + (ner_confidence * 0.12)
        + (text_score * 0.18)
        + exact_fact_bonus
    )
    return round(min(confidence, 0.97), 2)


def merge_entities(
    parser_entities: dict[str, list[str] | str | None],
    ner_entities: dict[str, list[str]],
) -> dict[str, list[str] | str | None]:
    merged: dict[str, list[str] | str | None] = {key: value for key, value in parser_entities.items()}
    for key, values in ner_entities.items():
        existing = merged.get(key)
        if existing is None:
            merged[key] = values
        elif isinstance(existing, list):
            merged[key] = dedupe(existing + values)
        else:
            merged[key] = dedupe([str(existing)] + values)
    return merged


def find_by_title(findings: list[Finding], title: str) -> Finding | None:
    for finding in findings:
        if finding.title.lower() == title.lower():
            return finding
    return None


def dedupe(items: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        cleaned = item.strip()
        key = cleaned.lower()
        if cleaned and key not in seen:
            result.append(cleaned)
            seen.add(key)
    return result
