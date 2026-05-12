# Deployment Guide

This backend is a REST API and can be used by any frontend with:

```http
POST /analyze-report
```

Use Docker deployment for OCR support because the API needs the system package `tesseract-ocr`.

## Recommended: Render Docker Deploy

1. Push this project to GitHub.
2. Open Render.
3. Create a new **Blueprint** from the repo, or create a new **Web Service**.
4. If using Blueprint, Render reads `render.yaml` from the repository root.
5. If creating manually:
   - Environment: `Docker`
   - Docker context: `backend`
   - Dockerfile path: `backend/Dockerfile`
   - Health check path: `/health`

The service will expose a public URL like:

```text
https://smart-medical-record-api.onrender.com
```

## Frontend Usage

```js
const formData = new FormData();
formData.append("file", fileInput.files[0]);

const response = await fetch("https://your-api-url.com/analyze-report", {
  method: "POST",
  body: formData,
});

const data = await response.json();
```

## Environment Variables

For production, set:

```text
ENVIRONMENT=production
CORS_ORIGINS=https://your-frontend-domain.com
MAX_UPLOAD_MB=25
MAX_PAGES=20
OCR_LANGUAGES=eng
ENABLE_TRANSFORMER_CLASSIFIER=false
ENABLE_MEDICAL_NER=false
ENABLE_TRANSFORMER_SUMMARY=false
```

For multiple frontend domains:

```text
CORS_ORIGINS=https://app1.com,https://app2.com
```

## Transformer Models

Do not enable transformer models on a free/low-memory server unless you add `torch` and enough RAM.

Default production mode is:

```text
weighted classifier + pattern medical NER + report-specific parsers + medical rules
```

This is faster and cheaper for deployment.

## Local Docker Test

From the `backend` folder:

```powershell
docker build -t smrs-api .
docker run --rm -p 8000:8000 smrs-api
```

Open:

```text
http://localhost:8000/
http://localhost:8000/docs
http://localhost:8000/model-status
```
