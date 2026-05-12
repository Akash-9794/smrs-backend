from dataclasses import dataclass
from functools import lru_cache
import importlib.util
import re

from .medical_parser import detect_report_type_with_confidence


@dataclass
class ClassificationResult:
    label: str
    confidence: float
    engine: str
    scores: dict[str, float | int]


@dataclass
class NERResult:
    entities: dict[str, list[str]]
    confidence: float
    engine: str


@dataclass
class SummaryRewriteResult:
    bullets: list[str]
    confidence: float
    engine: str


class MedicalReportClassifier:
    """Transformer-ready classifier with a deterministic fallback.

    Set ENABLE_TRANSFORMER_CLASSIFIER=true later after installing torch and a
    fine-tuned local classifier. Until then, weighted medical features keep the
    system offline and predictable.
    """

    def __init__(self, enable_transformer: bool = False, model_name: str | None = None, device: int = -1) -> None:
        self.enable_transformer = enable_transformer
        self.model_name = model_name
        self.device = device
        self._pipeline = None

    def classify(self, text: str) -> ClassificationResult:
        if self.enable_transformer:
            transformer_result = self._classify_with_transformer(text)
            if transformer_result:
                return transformer_result

        label, confidence, scores = detect_report_type_with_confidence(text)
        return ClassificationResult(
            label=label,
            confidence=confidence,
            engine="weighted_medical_classifier",
            scores=scores,
        )

    def _classify_with_transformer(self, text: str) -> ClassificationResult | None:
        if not self.model_name or not is_torch_available():
            return None
        try:
            from transformers import pipeline
        except Exception:
            return None

        try:
            if self._pipeline is None:
                self._pipeline = pipeline("text-classification", model=self.model_name, device=self.device)
            result = self._pipeline(text[:4000], truncation=True)[0]
            return ClassificationResult(
                label=str(result["label"]),
                confidence=round(float(result["score"]), 2),
                engine=f"transformer:{self.model_name}",
                scores={str(result["label"]): float(result["score"])},
            )
        except Exception:
            return None


class MedicalNERExtractor:
    def __init__(self, enable_transformer: bool = False, model_name: str | None = None, device: int = -1) -> None:
        self.enable_transformer = enable_transformer
        self.model_name = model_name
        self.device = device
        self._pipeline = None

    def extract(self, text: str) -> NERResult:
        if self.enable_transformer:
            result = self._extract_with_transformer(text)
            if result:
                return result
        return self._extract_with_patterns(text)

    def _extract_with_transformer(self, text: str) -> NERResult | None:
        if not self.model_name or not is_torch_available():
            return None
        try:
            from transformers import pipeline
        except Exception:
            return None

        try:
            if self._pipeline is None:
                self._pipeline = pipeline(
                    "token-classification",
                    model=self.model_name,
                    aggregation_strategy="simple",
                    device=self.device,
                )
            raw_entities = self._pipeline(text[:6000])
        except Exception:
            return None

        grouped: dict[str, list[str]] = {}
        scores: list[float] = []
        for entity in raw_entities:
            label = normalize_entity_label(str(entity.get("entity_group") or entity.get("entity") or "medical_entity"))
            word = clean_entity(str(entity.get("word") or ""))
            if not word:
                continue
            grouped.setdefault(label, [])
            if word not in grouped[label]:
                grouped[label].append(word)
            if "score" in entity:
                scores.append(float(entity["score"]))

        confidence = round(sum(scores) / len(scores), 2) if scores else 0.7
        return NERResult(grouped, confidence, f"transformer_ner:{self.model_name}")

    def _extract_with_patterns(self, text: str) -> NERResult:
        entities = {
            "test_names": extract_test_names(text),
            "medicines": extract_medicines(text),
            "diagnoses": extract_diagnoses(text),
            "measurements": extract_measurements(text),
        }
        entities = {key: value for key, value in entities.items() if value}
        confidence = 0.65 if entities else 0.35
        return NERResult(entities, confidence, "pattern_medical_ner")


class MedicalSummaryRewriter:
    def __init__(self, enable_transformer: bool = False, model_name: str | None = None, device: int = -1) -> None:
        self.enable_transformer = enable_transformer
        self.model_name = model_name
        self.device = device
        self._pipeline = None

    def rewrite(self, source_bullets: list[str]) -> SummaryRewriteResult | None:
        if not self.enable_transformer or not self.model_name or not is_torch_available():
            return None
        try:
            from transformers import pipeline
        except Exception:
            return None

        prompt = " ".join(source_bullets)
        if len(prompt) < 80:
            return None

        task_candidates = ("summarization", "text2text-generation")
        for task in task_candidates:
            try:
                if self._pipeline is None:
                    self._pipeline = pipeline(task, model=self.model_name, device=self.device)
                result = self._pipeline(prompt[:3000], max_new_tokens=180, do_sample=False)
                text = result[0].get("summary_text") or result[0].get("generated_text") or ""
                bullets = split_summary_to_bullets(text)
                if bullets:
                    return SummaryRewriteResult(bullets, 0.72, f"transformer_summary:{self.model_name}")
            except Exception:
                self._pipeline = None
        return None


@lru_cache
def is_torch_available() -> bool:
    return importlib.util.find_spec("torch") is not None


def normalize_entity_label(label: str) -> str:
    label = label.lower().replace("-", "_").replace(" ", "_")
    aliases = {
        "disease_disorder": "diagnoses",
        "sign_symptom": "symptoms",
        "medication": "medicines",
        "chemical": "medicines",
        "lab_value": "measurements",
    }
    return aliases.get(label, label)


def clean_entity(value: str) -> str:
    return re.sub(r"\s+", " ", value.replace("##", "")).strip(" ,.;:")


def extract_test_names(text: str) -> list[str]:
    names = (
        "HbA1c", "Hemoglobin", "Glucose", "hs-CRP", "C-Reactive Protein",
        "Triglycerides", "HDL", "LDL", "Cholesterol", "Creatinine", "TSH",
        "WBC", "RBC", "Platelet", "ALT", "AST", "Bilirubin",
    )
    lowered = text.lower()
    return [name for name in names if name.lower() in lowered]


def extract_medicines(text: str) -> list[str]:
    if "none indicated" in text.lower():
        return ["None indicated"]
    pattern = r"\b([A-Z][A-Za-z-]{2,30})\s+(?:tablet|tab|capsule|cap|syrup|injection)?\s*(?:\d+(?:\.\d+)?\s*mg)?"
    blocked = {"Patient", "Report", "Page", "Doctor", "Laboratory", "Director"}
    return dedupe([match for match in re.findall(pattern, text) if match not in blocked][:12])


def extract_diagnoses(text: str) -> list[str]:
    diagnoses = []
    for term in ("hypertension", "diabetes", "stroke", "pneumonia", "fracture", "anemia", "hypothyroid", "malignant"):
        if term in text.lower():
            diagnoses.append(term)
    return diagnoses


def extract_measurements(text: str) -> list[str]:
    pattern = r"\b\d+(?:\.\d+)?\s*(?:mg/dL|mg/L|g/dL|mmHg|%|IU/L|mEq/L)\b"
    return dedupe(re.findall(pattern, text, flags=re.I)[:20])


def split_summary_to_bullets(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+|\n+", text.strip())
    return [part.strip(" -") for part in parts if len(part.strip()) > 20][:5]


def dedupe(items: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        key = item.lower()
        if key not in seen:
            result.append(item)
            seen.add(key)
    return result
