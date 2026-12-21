# -*- coding: utf-8 -*-
"""PDF OCR test: a text-layer PDF and an image-only (scanned) PDF.

- samples/text_layer.pdf is written by hand (plain PDF syntax, Helvetica), so no
  extra PDF library is needed. Its text layer is extracted with pypdfium2.
- samples/scanned.pdf is a Pillow image (English + Amharic, FreeSerif or
  Unifont) saved as PDF, so it has no text layer. Each page is rendered with
  pypdfium2 and read with Tesseract (amh+eng).

Each expected line is its own test case.

Run from the project folder with the venv active:
    pytest test/test_ocr_pdf.py -v -s
"""
import pytest

from conftest import SAMPLES
from test_ocr_image import contains

TEXT_PDF = SAMPLES / "text_layer.pdf"
SCAN_PDF = SAMPLES / "scanned.pdf"

TEXT_PDF_LINES = [
    "Offline JARVIS PDF text-layer test",
    "This page has a real text layer.",
    "Extracted with pypdfium2.",
]
SCAN_ENGLISH = ["Offline JARVIS scanned PDF test", "Oracle of Aksum, Addis Ababa"]
SCAN_AMHARIC = ["ሰላም፣ እንደምን አደሩ?", "ዛሬ ስብሰባ አለ።"]
OCR_LANGS = "amh+eng"


def pdf_escape(s: str) -> str:
    return s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def write_text_pdf(path, lines) -> None:
    """Write a minimal one-page PDF with a Helvetica text layer."""
    ops = ["BT", "/F1 20 Tf", "72 740 Td", "30 TL"]
    for i, line in enumerate(lines):
        if i:
            ops.append("T*")
        ops.append(f"({pdf_escape(line)}) Tj")
    ops.append("ET")
    stream = "\n".join(ops).encode("latin-1")

    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
        b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream",
    ]

    out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = []
    for n, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{n} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n".encode()
    out += b"0000000000 65535 f \n"
    for off in offsets:
        out += f"{off:010d} 00000 n \n".encode()
    out += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    path.write_bytes(bytes(out))


def extract_text(pdfium, path):
    pdf = pdfium.PdfDocument(str(path))
    texts = []
    try:
        for i in range(len(pdf)):
            page = pdf[i]
            tp = page.get_textpage()
            texts.append(tp.get_text_range())
            tp.close()
            page.close()
    finally:
        pdf.close()
    return texts


def render_pages(pdfium, path, scale: float = 2.0):
    pdf = pdfium.PdfDocument(str(path))
    images = []
    try:
        for i in range(len(pdf)):
            page = pdf[i]
            images.append(page.render(scale=scale).to_pil())
            page.close()
    finally:
        pdf.close()
    return images


@pytest.fixture(scope="module")
def pdfium_mod():
    try:
        import pypdfium2
    except ImportError as exc:
        pytest.fail(f"missing Python package: {exc}")
    return pypdfium2


@pytest.fixture(scope="module")
def text_layer(pdfium_mod, samples_dir) -> str:
    write_text_pdf(TEXT_PDF, TEXT_PDF_LINES)
    print(f"\nText-layer PDF written: {TEXT_PDF}")
    layer = "\n".join(extract_text(pdfium_mod, TEXT_PDF))
    print("\n--- Text layer extracted with pypdfium2 ---")
    print(layer.strip())
    print("--- End ---")
    return layer


@pytest.fixture(scope="module")
def scanned(pdfium_mod, amharic_font, samples_dir):
    """Return (text layer of the scanned PDF, OCR text of its rendered pages)."""
    try:
        import pytesseract
    except ImportError as exc:
        pytest.fail(f"missing Python package: {exc}")
    from PIL import Image, ImageDraw, ImageFont

    font = ImageFont.truetype(str(amharic_font), 48)
    lines = SCAN_ENGLISH + SCAN_AMHARIC
    width, line_h, margin = 1400, 90, 60
    img = Image.new("RGB", (width, margin * 2 + line_h * len(lines)), "white")
    draw = ImageDraw.Draw(img)
    y = margin
    for line in lines:
        draw.text((margin, y), line, font=font, fill="black")
        y += line_h
    img.save(SAMPLES / "scanned_page.png")
    img.save(SCAN_PDF, "PDF", resolution=150.0)
    print(f"\nScanned PDF written: {SCAN_PDF} (font: {amharic_font})")

    scan_layer = "\n".join(extract_text(pdfium_mod, SCAN_PDF)).strip()
    print(f"Text layer of scanned PDF (expected empty): {scan_layer!r}")

    ocr_texts = []
    for i, page_img in enumerate(render_pages(pdfium_mod, SCAN_PDF)):
        page_img.save(SAMPLES / f"scanned_render_page{i + 1}.png")
        try:
            ocr_texts.append(pytesseract.image_to_string(page_img, lang=OCR_LANGS))
        except pytesseract.TesseractNotFoundError:
            pytest.fail("tesseract is not installed or not on PATH.")
        except pytesseract.TesseractError as exc:
            pytest.fail(f"tesseract error: {exc}")
    ocr = "\n".join(ocr_texts)
    (SAMPLES / "scanned_pdf_ocr_text.txt").write_text(ocr, encoding="utf-8")
    print(f"\n--- OCR of rendered scanned PDF (lang={OCR_LANGS}) ---")
    print(ocr.strip())
    print("--- End ---")
    return scan_layer, ocr


@pytest.mark.parametrize("line", TEXT_PDF_LINES)
def test_pdf_text_layer_line(text_layer, line):
    assert contains(text_layer, line, amharic=False), f"text-layer line not found: {line!r}"


def test_scanned_pdf_has_no_text_layer(scanned):
    scan_layer, _ = scanned
    assert scan_layer == "", f"scanned PDF unexpectedly has a text layer: {scan_layer!r}"


@pytest.mark.parametrize("line", SCAN_ENGLISH)
def test_scanned_pdf_english_line(scanned, line):
    _, ocr = scanned
    assert contains(ocr, line, amharic=False), f"scanned English line not found: {line!r}"


@pytest.mark.parametrize("line", SCAN_AMHARIC)
def test_scanned_pdf_amharic_line(scanned, line):
    _, ocr = scanned
    assert contains(ocr, line, amharic=True), f"scanned Amharic line not found: {line!r}"
