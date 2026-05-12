import json
import re
from typing import Any

import httpx

from .config import Settings
from .medical_parser import (
    detect_report_type,
    extract_patient_name,
    extract_possible_abnormal_lines,
    extract_red_flags,
    extract_report_date,
)
from .schemas import Finding, ReportSummary


SUMMARY_DISCLAIMER = (
    "This is an AI-generated explanation of a medical report, not a diagnosis. "
    "Please review it with a qualified clinician, especially before changing medicines or treatment."
)


SYSTEM_PROMPT = """You are a careful medical summarization assistant.
Explain medical reports in plain patient-friendly language.
Do not diagnose beyond the report text. Preserve uncertainty. Highlight urgent red flags.
Return only valid JSON matching the requested schema."""


def build_user_prompt(report_text: str, report_type: str, abnormal_lines: list[str], red_flags: list[str]) -> str:
    schema = {
        "report_type": "string",
        "patient_name": "string or null",
        "report_date": "string or null",
        "one_line_summary": "string",
        "key_findings": [
            {
                "title": "string",
                "value": "string or null",
                "interpretation": "normal | abnormal | unclear",
                "patient_explanation": "string",
                "urgency": "normal | monitor | follow_up | urgent",
            }
        ],
        "abnormal_results": "same shape as key_findings, only abnormal or concerning items",
        "likely_meaning": ["short patient-friendly bullets"],
        "recommended_next_steps": ["safe next steps, no prescription changes"],
        "questions_for_doctor": ["questions patient can ask"],
        "red_flags": ["urgent symptoms or report findings that need prompt care"],
        "disclaimer": SUMMARY_DISCLAIMER,
    }
    return f"""Summarize this universal medical report for a patient.

Detected report type: {report_type}
Possible abnormal lines found by rules: {abnormal_lines}
Possible red-flag terms found by rules: {red_flags}

JSON schema to return:
{json.dumps(schema, indent=2)}

Report text:
{report_text[:12000]}"""


async def summarize_report(text: str, settings: Settings) -> tuple[ReportSummary, str | None]:
    report_type = detect_report_type(text)
    abnormal_lines = extract_possible_abnormal_lines(text)
    red_flags = extract_red_flags(text)
    prompt = build_user_prompt(text, report_type, abnormal_lines, red_flags)

    provider = settings.llm_provider.lower().strip()
    raw: str | None = None
    if provider == "openai" and settings.openai_api_key:
        raw = await summarize_with_openai(prompt, settings)
    elif provider in {"huggingface", "hf"} and settings.huggingface_api_key:
        raw = await summarize_with_huggingface(prompt, settings)
    elif provider in {"local", "transformers"}:
        raw = summarize_with_local_transformers(prompt, settings)

    if raw:
        parsed = parse_llm_json(raw)
        if parsed:
            try:
                return ReportSummary.model_validate(parsed), raw
            except Exception:
                pass

    return fallback_summary(text, report_type, abnormal_lines, red_flags), raw


async def summarize_with_openai(prompt: str, settings: Settings) -> str:
    async with httpx.AsyncClient(timeout=60) as client:
        response = await client.post(
            "https://api.openai.com/v1/chat/completions",
            headers={"Authorization": f"Bearer {settings.openai_api_key}"},
            json={
                "model": settings.openai_model,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                "temperature": 0.1,
                "response_format": {"type": "json_object"},
            },
        )
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"]


async def summarize_with_huggingface(prompt: str, settings: Settings) -> str:
    async with httpx.AsyncClient(timeout=90) as client:
        response = await client.post(
            f"https://api-inference.huggingface.co/models/{settings.huggingface_model}",
            headers={"Authorization": f"Bearer {settings.huggingface_api_key}"},
            json={
                "inputs": f"{SYSTEM_PROMPT}\n\n{prompt}",
                "parameters": {"max_new_tokens": 900, "temperature": 0.1, "return_full_text": False},
            },
        )
        response.raise_for_status()
        payload = response.json()
        if isinstance(payload, list) and payload:
            return payload[0].get("generated_text", "")
        if isinstance(payload, dict):
            return payload.get("generated_text", json.dumps(payload))
        return str(payload)


def summarize_with_local_transformers(prompt: str, settings: Settings) -> str | None:
    try:
        from transformers import pipeline
    except Exception:
        return None

    generator = pipeline("text2text-generation", model=settings.local_hf_model)
    result = generator(prompt[:4096], max_new_tokens=700, do_sample=False)
    return result[0].get("generated_text") or result[0].get("summary_text")


def parse_llm_json(raw: str) -> dict[str, Any] | None:
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", raw, re.S)
        if not match:
            return None
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            return None


def fallback_summary(
    text: str,
    report_type: str,
    abnormal_lines: list[str],
    red_flags: list[str],
) -> ReportSummary:
    patient_name = extract_patient_name(text)
    report_date = extract_report_date(text)
    snippets = abnormal_lines[:6] or first_informative_lines(text, 6)

    findings = [
        Finding(
            title=f"Finding {index + 1}",
            value=line[:180],
            interpretation="abnormal" if line in abnormal_lines else "unclear",
            patient_explanation=simplify_medical_language(line),
            urgency="urgent" if any(flag in line.lower() for flag in red_flags) else "follow_up",
        )
        for index, line in enumerate(snippets)
    ]

    return ReportSummary(
        report_type=report_type,
        patient_name=patient_name,
        report_date=report_date,
        one_line_summary=(
            f"This appears to be a {report_type}. I found {len(abnormal_lines)} possibly abnormal "
            "or important line(s) that should be reviewed with a clinician."
        ),
        key_findings=findings,
        abnormal_results=[finding for finding in findings if finding.interpretation == "abnormal"],
        likely_meaning=[
            "The report contains medical terms and measurements that need clinical context.",
            "Values marked high, low, positive, detected, or critical may need follow-up.",
        ],
        recommended_next_steps=[
            "Share this summary and the original report with your doctor.",
            "Do not start, stop, or change medicines based only on this AI summary.",
            "Seek prompt medical help if the report or your symptoms suggest an emergency.",
        ],
        questions_for_doctor=[
            "Which findings are normal and which need action?",
            "Do I need repeat testing, treatment, or a specialist referral?",
            "Are any findings urgent based on my symptoms and medical history?",
        ],
        red_flags=red_flags or ["Severe symptoms, worsening condition, or any critical result should be treated as urgent."],
        disclaimer=SUMMARY_DISCLAIMER,
    )


def first_informative_lines(text: str, limit: int) -> list[str]:
    lines = [line.strip() for line in re.split(r"[\n\r]+", text) if len(line.strip()) > 20]
    return lines[:limit]


def simplify_medical_language(text: str) -> str:
    replacements = {
        "hypertension": "high blood pressure",
        "diabetes mellitus": "diabetes",
        "hyperlipidemia": "high cholesterol",
        "elevated": "higher than normal",
        "reduced": "lower than normal",
        "impression": "doctor's conclusion",
        "recommendation": "doctor's advice",
        "positive": "found or detected",
        "negative": "not found or not detected",
    }
    simplified = text
    for source, target in replacements.items():
        simplified = re.sub(source, target, simplified, flags=re.I)
    return simplified
