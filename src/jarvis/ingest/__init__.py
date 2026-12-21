"""Offline document ingestion, OCR fallback, normalization, and SQLite registry."""
from .normalize import DocumentChunk, PageContent, chunk_pages, normalize_text
from .parsers import (
    IMAGE_EXTENSIONS,
    PDF_EXTENSIONS,
    SUPPORTED_EXTENSIONS,
    TEXT_EXTENSIONS,
    CorruptFileError,
    IngestionError,
    ParsedDocument,
    UnsupportedFormatError,
    available_tesseract_langs,
    parse_bytes,
    parse_file,
    resolve_ocr_langs,
)
from .pipeline import BatchReport, IngestionPipeline, IngestResult
from .store import DocumentRecord, DocumentStore, StoredChunk

__all__ = [
    "BatchReport",
    "CorruptFileError",
    "DocumentChunk",
    "DocumentRecord",
    "DocumentStore",
    "IMAGE_EXTENSIONS",
    "IngestResult",
    "IngestionError",
    "IngestionPipeline",
    "PDF_EXTENSIONS",
    "PageContent",
    "ParsedDocument",
    "SUPPORTED_EXTENSIONS",
    "StoredChunk",
    "TEXT_EXTENSIONS",
    "UnsupportedFormatError",
    "available_tesseract_langs",
    "chunk_pages",
    "normalize_text",
    "parse_bytes",
    "parse_file",
    "resolve_ocr_langs",
]
