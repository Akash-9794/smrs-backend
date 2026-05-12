# Smart Medical Record System Backend

FastAPI backend that accepts PDF or image medical reports, extracts text with OCR, summarizes with a configurable medical LLM, and returns a patient-friendly structured summary.

## Features

- Upload endpoint for `PDF`, `PNG`, `JPG`, `JPEG`, `WEBP`, `BMP`, and `TIFF`
- Embedded PDF text extraction first, OCR fallback for scanned PDFs
- Tesseract OCR for image reports
- Universal report handling for lab, radiology, pathology, prescription, discharge, cardiology, and general reports
- Non-LLM medical analysis pipeline:
  - weighted medical report classifier
  - transformer-ready classifier hook
  - optional pretrained biomedical NER hook
  - optional transformer summary rewriter
  - report-specific parsers
  - abnormal value engine
  - medical knowledge mapping
  - patient-friendly template summary
- Confidence and estimated accuracy fields in every response
- Safe patient-friendly output with red flags, doctor questions, and disclaimer

## Setup

Install system Tesseract OCR first.

Windows:
Download and install Tesseract from the official UB Mannheim build, then set `TESSERACT_CMD` in `.env` if needed.

Then install Python dependencies:

```powershell
cd backend
.\venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
```

Optional transformer classifier:

```text
ENABLE_TRANSFORMER_CLASSIFIER=true
TRANSFORMER_CLASSIFIER_MODEL=your-fine-tuned-medical-report-classifier
ENABLE_MEDICAL_NER=true
MEDICAL_NER_MODEL=d4data/biomedical-ner-all
ENABLE_TRANSFORMER_SUMMARY=true
TRANSFORMER_SUMMARY_MODEL=Falconsai/medical_summarization
TRANSFORMER_DEVICE=-1
```

The default mode does not call an LLM. It uses deterministic medical rules,
pattern NER, report-specific extraction, and patient-friendly templates.
Transformer models are optional and lazy-loaded when enabled. Local transformer
models require `torch`; without it, the backend automatically falls back.
True measured accuracy requires a labeled validation dataset; the API returns
an estimated accuracy/confidence score based on classifier confidence and
extraction quality.

## Run

```powershell
cd backend
.\venv\Scripts\activate
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

API docs:

```text
http://localhost:8000/docs
```

Frontend:

```text
http://localhost:8000/
```

Model status:

```text
http://localhost:8000/model-status
```

## Deploy

Use Docker for deployment because OCR requires system Tesseract.

Deployment files included:

```text
Dockerfile
.dockerignore
Procfile
runtime.txt
../render.yaml
DEPLOYMENT.md
```

Read [DEPLOYMENT.md](DEPLOYMENT.md) for Render/Docker steps and frontend integration.

## Endpoint

`POST /analyze-report`

Form-data:

- `file`: PDF or image medical report

Example:

```powershell
curl.exe -X POST "http://localhost:8000/analyze-report" -F "file=@C:\path\to\report.pdf"
```

The response includes extracted text preview, report type, key findings, abnormal results, likely meaning, recommended next steps, questions for the doctor, red flags, and a medical disclaimer.
