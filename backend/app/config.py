from functools import lru_cache
import os

from pydantic import Field
from pydantic import BaseModel


class Settings(BaseModel):
    app_name: str = "Smart Medical Record System API"
    app_version: str = "1.0.0"
    max_upload_mb: int = Field(default=25, ge=1, le=100)
    cors_origins: list[str] = ["*"]

    llm_provider: str = "fallback"
    openai_api_key: str | None = None
    openai_model: str = "gpt-4.1-mini"
    huggingface_api_key: str | None = None
    huggingface_model: str = "mistralai/Mistral-7B-Instruct-v0.3"
    local_hf_model: str = "Falconsai/medical_summarization"
    enable_transformer_classifier: bool = False
    transformer_classifier_model: str | None = None
    enable_medical_ner: bool = False
    medical_ner_model: str = "d4data/biomedical-ner-all"
    enable_transformer_summary: bool = False
    transformer_summary_model: str = "Falconsai/medical_summarization"
    transformer_device: int = -1

    tesseract_cmd: str | None = None
    ocr_languages: str = "eng"
    pdf_ocr_dpi: int = Field(default=220, ge=100, le=400)
    max_pages: int = Field(default=20, ge=1, le=100)
    environment: str = "development"


@lru_cache
def get_settings() -> Settings:
    load_dotenv()
    return Settings(
        app_name=os.getenv("APP_NAME", "Smart Medical Record System API"),
        app_version=os.getenv("APP_VERSION", "1.0.0"),
        max_upload_mb=int(os.getenv("MAX_UPLOAD_MB", "25")),
        cors_origins=parse_csv(os.getenv("CORS_ORIGINS", "*")),
        llm_provider=os.getenv("LLM_PROVIDER", "fallback"),
        openai_api_key=os.getenv("OPENAI_API_KEY") or None,
        openai_model=os.getenv("OPENAI_MODEL", "gpt-4.1-mini"),
        huggingface_api_key=os.getenv("HUGGINGFACE_API_KEY") or None,
        huggingface_model=os.getenv("HUGGINGFACE_MODEL", "mistralai/Mistral-7B-Instruct-v0.3"),
        local_hf_model=os.getenv("LOCAL_HF_MODEL", "Falconsai/medical_summarization"),
        enable_transformer_classifier=parse_bool(os.getenv("ENABLE_TRANSFORMER_CLASSIFIER", "false")),
        transformer_classifier_model=os.getenv("TRANSFORMER_CLASSIFIER_MODEL") or None,
        enable_medical_ner=parse_bool(os.getenv("ENABLE_MEDICAL_NER", "false")),
        medical_ner_model=os.getenv("MEDICAL_NER_MODEL", "d4data/biomedical-ner-all"),
        enable_transformer_summary=parse_bool(os.getenv("ENABLE_TRANSFORMER_SUMMARY", "false")),
        transformer_summary_model=os.getenv("TRANSFORMER_SUMMARY_MODEL", "Falconsai/medical_summarization"),
        transformer_device=int(os.getenv("TRANSFORMER_DEVICE", "-1")),
        tesseract_cmd=os.getenv("TESSERACT_CMD") or None,
        ocr_languages=os.getenv("OCR_LANGUAGES", "eng"),
        pdf_ocr_dpi=int(os.getenv("PDF_OCR_DPI", "220")),
        max_pages=int(os.getenv("MAX_PAGES", "20")),
        environment=os.getenv("ENVIRONMENT", "development"),
    )


def load_dotenv(path: str = ".env") -> None:
    if not os.path.exists(path):
        return
    with open(path, "r", encoding="utf-8") as env_file:
        for line in env_file:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def parse_csv(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def parse_bool(value: str) -> bool:
    return value.strip().lower() in {"1", "true", "yes", "on"}
