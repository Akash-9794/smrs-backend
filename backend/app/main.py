from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from .config import get_settings
from .ocr import OCRUnavailableError, UnsupportedFileError, extract_text_from_upload
from .schemas import AnalyzeResponse
from .summary_engine import summarize_report_without_llm
from .ml_models import is_torch_available


settings = get_settings()
STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description="Universal OCR and patient-friendly medical report summarization API.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=settings.cors_origins != ["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/", include_in_schema=False)
def frontend() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": settings.app_name, "environment": settings.environment}


@app.get("/model-status")
def model_status() -> dict[str, object]:
    torch_available = is_torch_available()
    return {
        "torch_available": torch_available,
        "transformer_classifier_enabled": settings.enable_transformer_classifier,
        "transformer_classifier_active": settings.enable_transformer_classifier and torch_available,
        "transformer_classifier_model": settings.transformer_classifier_model,
        "medical_ner_enabled": settings.enable_medical_ner,
        "medical_ner_active": settings.enable_medical_ner and torch_available,
        "medical_ner_model": settings.medical_ner_model,
        "transformer_summary_enabled": settings.enable_transformer_summary,
        "transformer_summary_active": settings.enable_transformer_summary and torch_available,
        "transformer_summary_model": settings.transformer_summary_model,
        "fallback_engine": "weighted classifier + pattern NER + report-specific parsers + medical rules",
    }


@app.post("/analyze-report", response_model=AnalyzeResponse)
async def analyze_report(file: UploadFile = File(...)) -> AnalyzeResponse:
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    max_bytes = settings.max_upload_mb * 1024 * 1024
    if len(data) > max_bytes:
        raise HTTPException(status_code=413, detail=f"File is larger than {settings.max_upload_mb} MB.")

    try:
        extracted_text, page_count, extraction_method = extract_text_from_upload(
            data=data,
            filename=file.filename or "uploaded-report",
            content_type=file.content_type,
            settings=settings,
        )
    except UnsupportedFileError as exc:
        raise HTTPException(status_code=415, detail=str(exc)) from exc
    except OCRUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Could not read this report: {exc}") from exc

    if len(extracted_text.strip()) < 40:
        raise HTTPException(
            status_code=422,
            detail="Could not read enough text from the report. Try a clearer scan or image.",
        )

    summary, analysis_engine = summarize_report_without_llm(extracted_text, settings)

    return AnalyzeResponse(
        status="success",
        file_name=file.filename or "uploaded-report",
        content_type=file.content_type or "application/octet-stream",
        page_count=page_count,
        extraction_method=extraction_method,
        analysis_engine=analysis_engine,
        extracted_text_preview=extracted_text[:700],
        summary=summary,
        raw_summary_text=None,
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)
