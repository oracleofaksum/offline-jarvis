"""Text and Ethiopic punctuation normalization plus page-aware chunking."""
from dataclasses import dataclass
import re
from typing import Sequence

_ETHIOPIC_PUNCT = "።፣፤፥፧"
_SPACE_BEFORE_ETHIOPIC_PUNCT = re.compile(r"[ \t]+([" + _ETHIOPIC_PUNCT + r"])")
_MULTI_SPACE = re.compile(r"[ \t]+")
_MULTI_NEWLINE = re.compile(r"\n{3,}")


@dataclass(frozen=True)
class PageContent:
    """Extracted text for a single 1-indexed document page."""

    page_number: int
    text: str
    ocr_used: bool = False


@dataclass(frozen=True)
class DocumentChunk:
    """A single page-scoped text chunk with source metadata."""

    filename: str
    page_number: int
    chunk_index: int
    text: str
    char_start: int = 0
    char_end: int = 0


def normalize_text(text: str) -> str:
    """Clean whitespace and Ethiopic punctuation without altering Ethiopic letters."""
    if not text:
        return ""
    s = text.replace("\r\n", "\n").replace("\r", "\n")
    # Common OCR / keyboard variant: double Ethiopic wordspace -> Ethiopic full stop.
    s = s.replace("፡፡", "።")
    # Single Ethiopic wordspace -> standard space.
    s = s.replace("፡", " ")
    # Remove stray spaces directly before Ethiopic punctuation marks.
    s = _SPACE_BEFORE_ETHIOPIC_PUNCT.sub(r"\1", s)
    # Collapse horizontal whitespace per line and strip line edges.
    lines = [_MULTI_SPACE.sub(" ", line).strip() for line in s.split("\n")]
    s = "\n".join(lines)
    s = _MULTI_NEWLINE.sub("\n\n", s)
    return s.strip()


def _split_single_page(
    text: str,
    chunk_size: int,
    chunk_overlap: int,
) -> list[tuple[int, int, str]]:
    """Split one normalized page into overlapping slices, never crossing page boundaries."""
    length = len(text)
    if length <= chunk_size:
        return [(0, length, text)]

    slices: list[tuple[int, int, str]] = []
    start = 0
    step_floor = max(1, chunk_size - chunk_overlap)

    while start < length:
        end = min(start + chunk_size, length)
        if end < length:
            window = text[start:end]
            break_pos = max(window.rfind("\n"), window.rfind(" "))
            if break_pos > chunk_size // 2:
                end = start + break_pos

        segment = text[start:end].strip()
        if segment:
            slices.append((start, end, segment))

        if end >= length:
            break

        next_start = max(end - chunk_overlap, start + 1)
        if next_start > 0 and next_start < length and not text[next_start - 1].isspace():
            ws = text.find(" ", next_start, min(end, next_start + 32))
            if ws != -1 and ws + 1 < end:
                next_start = ws + 1
        if next_start <= start:
            next_start = start + step_floor
        start = next_start

    return slices


def chunk_pages(
    pages: Sequence[PageContent],
    filename: str,
    chunk_size: int = 800,
    chunk_overlap: int = 120,
) -> list[DocumentChunk]:
    """Chunk pages into overlapping DocumentChunk items, preserving exact 1-indexed page numbers."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and strictly less than chunk_size")

    chunks: list[DocumentChunk] = []
    idx = 0
    for page in pages:
        if page.page_number < 1:
            raise ValueError(f"page_number must be >= 1, got {page.page_number}")
        cleaned = normalize_text(page.text)
        if not cleaned:
            continue
        for char_start, char_end, seg in _split_single_page(cleaned, chunk_size, chunk_overlap):
            chunks.append(
                DocumentChunk(
                    filename=filename,
                    page_number=page.page_number,
                    chunk_index=idx,
                    text=seg,
                    char_start=char_start,
                    char_end=char_end,
                )
            )
            idx += 1
    return chunks
