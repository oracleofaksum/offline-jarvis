# -*- coding: utf-8 -*-
"""OCR test for a generated image containing English and Amharic text.

Creates samples/ocr_sample.png with Pillow (FreeSerif or Unifont so Amharic
renders), runs Tesseract with languages amh+eng, and checks that each expected
line appears in the extracted text. Each expected line is its own test case.

Run from the project folder with the venv active:
    pytest test/test_ocr_image.py -v -s
"""
import re
import unicodedata

import pytest

from conftest import SAMPLES

IMAGE_PATH = SAMPLES / "ocr_sample.png"

ENGLISH_LINES = [
    "Offline JARVIS OCR test",
    "Oracle of Aksum, Addis Ababa",
]
AMHARIC_LINES = [
    "ሰላም፣ እንደምን አደሩ?",
    "ዛሬ ስብሰባ አለ።",
]
OCR_LANGS = "amh+eng"

def normalize(text: str) -> str:
    # Tesseract sometimes reads the Amharic full stop U+1362 as two U+1361.
    text = unicodedata.normalize("NFC", text).replace("\u1361\u1361", "\u1362")
    return re.sub(r"\s+", " ", text).strip()


def compact(text: str) -> str:
    return re.sub(r"\s+", "", normalize(text))


def contains(haystack: str, line: str, amharic: bool) -> bool:
    if amharic:
        return compact(line) in compact(haystack)
    return normalize(line).lower() in normalize(haystack).lower()


@pytest.fixture(scope="module")
def ocr_text(amharic_font, samples_dir) -> str:
    """Draw the sample image once and OCR it once."""
    try:
        import pytesseract
    except ImportError as exc:
        pytest.fail(f"missing Python package: {exc}")
    from PIL import Image, ImageDraw, ImageFont

    font = ImageFont.truetype(str(amharic_font), 48)
    lines = ENGLISH_LINES + AMHARIC_LINES
    width, line_h, margin = 1400, 90, 60
    img = Image.new("RGB", (width, margin * 2 + line_h * len(lines)), "white")
    draw = ImageDraw.Draw(img)
    y = margin
    for line in lines:
        draw.text((margin, y), line, font=font, fill="black")
        y += line_h
    img.save(IMAGE_PATH)
    print(f"\nFont used:   {amharic_font}")
    print(f"Image saved: {IMAGE_PATH}")

    try:
        text = pytesseract.image_to_string(Image.open(IMAGE_PATH), lang=OCR_LANGS)
    except pytesseract.TesseractNotFoundError:
        pytest.fail("tesseract is not installed or not on PATH.")
    except pytesseract.TesseractError as exc:
        pytest.fail(f"tesseract error: {exc}")

    (SAMPLES / "ocr_sample_image_text.txt").write_text(text, encoding="utf-8")
    print(f"\n--- Extracted text (lang={OCR_LANGS}) ---")
    print(text.strip())
    print("--- End of extracted text ---")
    return text


def test_ocr_image_not_empty(ocr_text):
    assert ocr_text.strip(), "Tesseract returned no text for the sample image"


@pytest.mark.parametrize("line", ENGLISH_LINES)
def test_ocr_image_english_line(ocr_text, line):
    assert contains(ocr_text, line, amharic=False), f"English line not found in OCR text: {line!r}"


@pytest.mark.parametrize("line", AMHARIC_LINES)
def test_ocr_image_amharic_line(ocr_text, line):
    assert contains(ocr_text, line, amharic=True), f"Amharic line not found in OCR text: {line!r}"
