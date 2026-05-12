from io import BytesIO
from pathlib import Path
import re
import shutil

from PIL import Image, ImageOps
import pytesseract

from .config import Settings


class OCRUnavailableError(RuntimeError):
    pass


class UnsupportedFileError(ValueError):
    pass


def configure_tesseract(settings: Settings) -> None:
    if settings.tesseract_cmd:
        pytesseract.pytesseract.tesseract_cmd = settings.tesseract_cmd
        return

    discovered = find_tesseract_executable()
    if discovered:
        pytesseract.pytesseract.tesseract_cmd = discovered


def find_tesseract_executable() -> str | None:
    command_path = shutil.which("tesseract")
    if command_path:
        return command_path

    common_windows_paths = [
        Path("C:/Program Files/Tesseract-OCR/tesseract.exe"),
        Path("C:/Program Files (x86)/Tesseract-OCR/tesseract.exe"),
    ]
    for path in common_windows_paths:
        if path.exists():
            return str(path)
    return None


def normalize_text(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_text_from_upload(
    data: bytes,
    filename: str,
    content_type: str | None,
    settings: Settings,
) -> tuple[str, int, str]:
    configure_tesseract(settings)
    lower_name = (filename or "").lower()
    mime = (content_type or "").lower()

    if lower_name.endswith(".pdf") or mime == "application/pdf":
        return extract_text_from_pdf(data, settings)

    if mime.startswith("image/") or lower_name.endswith((".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff")):
        return extract_text_from_image(data, settings), 1, "image_ocr"

    raise UnsupportedFileError("Only PDF and common image files are supported.")


def extract_text_from_image(data: bytes, settings: Settings) -> str:
    try:
        image = Image.open(BytesIO(data))
    except Exception as exc:
        raise UnsupportedFileError("The uploaded image could not be opened.") from exc

    image = ImageOps.exif_transpose(image).convert("L")
    image = ImageOps.autocontrast(image)
    try:
        text = pytesseract.image_to_string(image, lang=settings.ocr_languages)
    except pytesseract.pytesseract.TesseractNotFoundError as exc:
        raise OCRUnavailableError(
            "Tesseract OCR is not installed or TESSERACT_CMD is not configured."
        ) from exc
    return normalize_text(text)


def extract_text_from_pdf(data: bytes, settings: Settings) -> tuple[str, int, str]:
    text, page_count = extract_embedded_pdf_text(data, settings.max_pages)
    if len(text) >= 80:
        return normalize_text(text), page_count, "pdf_text"

    ocr_text, ocr_pages = ocr_pdf_pages(data, settings)
    combined = normalize_text("\n\n".join(part for part in [text, ocr_text] if part))
    return combined, max(page_count, ocr_pages), "pdf_text_plus_ocr" if text else "pdf_ocr"


def extract_embedded_pdf_text(data: bytes, max_pages: int) -> tuple[str, int]:
    try:
        import fitz
    except Exception:
        return "", 0

    with fitz.open(stream=data, filetype="pdf") as document:
        page_count = min(document.page_count, max_pages)
        pages = [document.load_page(index).get_text("text") for index in range(page_count)]
    return normalize_text("\n\n".join(pages)), page_count


def ocr_pdf_pages(data: bytes, settings: Settings) -> tuple[str, int]:
    try:
        import fitz
    except Exception as exc:
        raise OCRUnavailableError(
            "PDF OCR requires PyMuPDF. Install requirements.txt and ensure Tesseract OCR is installed."
        ) from exc

    texts: list[str] = []
    with fitz.open(stream=data, filetype="pdf") as document:
        page_count = min(document.page_count, settings.max_pages)
        zoom = settings.pdf_ocr_dpi / 72
        matrix = fitz.Matrix(zoom, zoom)
        for index in range(page_count):
            page = document.load_page(index)
            pix = page.get_pixmap(matrix=matrix, alpha=False)
            image = Image.open(BytesIO(pix.tobytes("png"))).convert("L")
            image = ImageOps.autocontrast(image)
            try:
                texts.append(pytesseract.image_to_string(image, lang=settings.ocr_languages))
            except pytesseract.pytesseract.TesseractNotFoundError as exc:
                raise OCRUnavailableError(
                    "Tesseract OCR is not installed or TESSERACT_CMD is not configured."
                ) from exc
    return normalize_text("\n\n".join(texts)), page_count
