"""Offline parsers for text, Markdown, multi-page/scanned PDFs, and images."""
from dataclasses import dataclass
from functools import lru_cache
import io
from pathlib import Path

from .normalize import PageContent, normalize_text

TEXT_EXTENSIONS = frozenset({".txt", ".md"})
PDF_EXTENSIONS = frozenset({".pdf"})
IMAGE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".tif", ".webp"})
SUPPORTED_EXTENSIONS = TEXT_EXTENSIONS | PDF_EXTENSIONS | IMAGE_EXTENSIONS

CONTENT_TYPES = {
    ".txt": "text/plain",
    ".md": "text/markdown",
    ".pdf": "application/pdf",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".bmp": "image/bmp",
    ".tiff": "image/tiff",
    ".tif": "image/tiff",
    ".webp": "image/webp",
}


class IngestionError(Exception):
    """Base error for document parsing and ingestion failures."""


class UnsupportedFormatError(IngestionError):
    """Raised when a file extension is not supported for ingestion."""


class CorruptFileError(IngestionError):
    """Raised when a file is empty, malformed, unreadable, or has no text."""


@dataclass(frozen=True)
class ParsedDocument:
    """Result of parsing a single document into 1-indexed pages."""

    filename: str
    content_type: str
    pages: list[PageContent]
    ocr_used: bool


@lru_cache(maxsize=1)
def available_tesseract_langs() -> frozenset[str]:
    """Return the set of installed Tesseract language codes."""
    import pytesseract

    try:
        return frozenset(pytesseract.get_languages(config=""))
    except Exception:
        return frozenset({"eng"})


def resolve_ocr_langs(preferred: str | None = None) -> str:
    """Select installed Tesseract language packs, preferring amh+eng when available."""
    installed = available_tesseract_langs()
    if preferred:
        parts = [p.strip() for p in preferred.split("+") if p.strip()]
        valid = [p for p in parts if p in installed]
        if valid:
            return "+".join(valid)
    if "amh" in installed and "eng" in installed:
        return "amh+eng"
    if "eng" in installed:
        return "eng"
    return next(iter(installed), "eng")


def _preprocess_image_for_ocr(pil_image):
    """Convert a PIL image to a clean grayscale image via OpenCV for reliable OCR."""
    import cv2
    import numpy as np
    from PIL import Image

    rgb = pil_image.convert("RGB")
    arr = np.array(rgb)
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    return Image.fromarray(gray)


def _ocr_pil_image(pil_image, langs: str) -> str:
    import pytesseract

    processed = _preprocess_image_for_ocr(pil_image)
    return pytesseract.image_to_string(processed, lang=langs)


def _parse_text_bytes(filename: str, ext: str, data: bytes) -> ParsedDocument:
    if b"\x00" in data:
        raise CorruptFileError(f"Binary null bytes found in text file: {filename}")
    try:
        raw_text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise CorruptFileError(f"Invalid UTF-8 text in {filename}: {exc}") from exc

    cleaned = normalize_text(raw_text)
    if not cleaned:
        raise CorruptFileError(f"File contains no extractable text: {filename}")

    return ParsedDocument(
        filename=filename,
        content_type=CONTENT_TYPES[ext],
        pages=[PageContent(page_number=1, text=cleaned, ocr_used=False)],
        ocr_used=False,
    )


def _parse_pdf_bytes(
    filename: str,
    data: bytes,
    ocr_langs: str | None = None,
    min_text_chars_per_page: int = 15,
) -> ParsedDocument:
    import pypdfium2 as pdfium

    try:
        pdf = pdfium.PdfDocument(data)
    except Exception as exc:
        raise CorruptFileError(f"Could not open PDF {filename}: {exc}") from exc

    pages: list[PageContent] = []
    any_ocr = False
    langs = None

    try:
        num_pages = len(pdf)
        if num_pages == 0:
            raise CorruptFileError(f"PDF has zero pages: {filename}")

        for idx in range(num_pages):
            page = pdf[idx]
            try:
                tp = page.get_textpage()
                try:
                    raw = tp.get_text_range()
                finally:
                    tp.close()

                cleaned = normalize_text(raw)
                page_ocr = False
                if len(cleaned) < min_text_chars_per_page:
                    if langs is None:
                        langs = resolve_ocr_langs(ocr_langs)
                    pil_img = page.render(scale=2.0).to_pil()
                    ocr_raw = _ocr_pil_image(pil_img, langs=langs)
                    ocr_cleaned = normalize_text(ocr_raw)
                    if ocr_cleaned:
                        cleaned = ocr_cleaned
                        page_ocr = True
                        any_ocr = True

                pages.append(PageContent(page_number=idx + 1, text=cleaned, ocr_used=page_ocr))
            finally:
                page.close()
    except CorruptFileError:
        raise
    except Exception as exc:
        raise CorruptFileError(f"Failed reading PDF {filename}: {exc}") from exc
    finally:
        pdf.close()

    if not any(p.text for p in pages):
        raise CorruptFileError(f"No extractable text found in PDF: {filename}")

    return ParsedDocument(
        filename=filename,
        content_type="application/pdf",
        pages=pages,
        ocr_used=any_ocr,
    )


def _parse_image_bytes(
    filename: str,
    ext: str,
    data: bytes,
    ocr_langs: str | None = None,
) -> ParsedDocument:
    from PIL import Image

    try:
        img = Image.open(io.BytesIO(data))
        img.load()
    except Exception as exc:
        raise CorruptFileError(f"Could not decode image {filename}: {exc}") from exc

    langs = resolve_ocr_langs(ocr_langs)
    raw = _ocr_pil_image(img, langs=langs)
    cleaned = normalize_text(raw)
    if not cleaned:
        raise CorruptFileError(f"OCR extracted no text from image: {filename}")

    return ParsedDocument(
        filename=filename,
        content_type=CONTENT_TYPES[ext],
        pages=[PageContent(page_number=1, text=cleaned, ocr_used=True)],
        ocr_used=True,
    )


def parse_bytes(
    filename: str,
    data: bytes,
    ocr_langs: str | None = None,
    min_text_chars_per_page: int = 15,
) -> ParsedDocument:
    """Parse raw bytes of a supported document format into 1-indexed pages."""
    safe_name = Path(filename).name
    ext = Path(safe_name).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise UnsupportedFormatError(
            f"Unsupported file format '{ext or '(none)'}'. "
            f"Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )
    if not data:
        raise CorruptFileError(f"File is empty: {safe_name}")

    if ext in TEXT_EXTENSIONS:
        return _parse_text_bytes(safe_name, ext, data)
    if ext in PDF_EXTENSIONS:
        return _parse_pdf_bytes(
            safe_name,
            data,
            ocr_langs=ocr_langs,
            min_text_chars_per_page=min_text_chars_per_page,
        )
    return _parse_image_bytes(safe_name, ext, data, ocr_langs=ocr_langs)


def parse_file(
    path: Path | str,
    ocr_langs: str | None = None,
    min_text_chars_per_page: int = 15,
) -> ParsedDocument:
    """Read a file from disk and parse it."""
    p = Path(path)
    if not p.exists() or not p.is_file():
        raise CorruptFileError(f"File not found: {p}")
    return parse_bytes(
        p.name,
        p.read_bytes(),
        ocr_langs=ocr_langs,
        min_text_chars_per_page=min_text_chars_per_page,
    )
