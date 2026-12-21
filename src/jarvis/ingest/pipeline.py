"""Document ingestion pipeline supporting single files, raw bytes, and fault-tolerant batches."""
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import logging
from pathlib import Path
import time
from typing import Literal, Sequence
import uuid

from .normalize import chunk_pages
from .parsers import (
    SUPPORTED_EXTENSIONS,
    CorruptFileError,
    IngestionError,
    UnsupportedFormatError,
    parse_bytes,
)
from ..security.permissions import assert_safe_path, sanitize_filename
from .store import DocumentRecord, DocumentStore

log = logging.getLogger("jarvis.ingest")


@dataclass(frozen=True)
class IngestResult:
    """Outcome of ingesting a single file or byte payload."""

    status: Literal["ingested", "duplicate", "failed"]
    filename: str
    document: DocumentRecord | None = None
    error: str | None = None

    def to_dict(self) -> dict:
        return {
            "status": self.status,
            "duplicate": self.status == "duplicate",
            "filename": self.filename,
            "document": self.document.to_dict() if self.document else None,
            "error": self.error,
        }


@dataclass
class BatchReport:
    """Summary of a batch or directory ingestion run."""

    total: int
    ingested: int
    skipped_duplicates: int
    failed: int
    total_chunks: int
    elapsed_seconds: float
    results: list[IngestResult] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "total": self.total,
            "ingested": self.ingested,
            "skipped_duplicates": self.skipped_duplicates,
            "failed": self.failed,
            "total_chunks": self.total_chunks,
            "elapsed_seconds": round(self.elapsed_seconds, 4),
            "results": [r.to_dict() for r in self.results],
        }


class IngestionPipeline:
    """Parse, normalize, chunk, deduplicate, and persist documents into SQLite."""

    def __init__(
        self,
        store: DocumentStore,
        chunk_size: int = 800,
        chunk_overlap: int = 120,
        ocr_langs: str | None = None,
        vector_store=None,
        allowed_roots=None,
    ):
        self.store = store
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.ocr_langs = ocr_langs
        self.vector_store = vector_store
        self.allowed_roots = tuple(allowed_roots) if allowed_roots else None

    def ingest_bytes(self, filename: str, data: bytes) -> IngestResult:
        """Ingest one file payload; raises IngestionError on unsupported or corrupt input."""
        try:
            safe_name = sanitize_filename(filename)
        except ValueError as exc:
            raise CorruptFileError(str(exc)) from exc
        ext = Path(safe_name).suffix.lower()
        if ext not in SUPPORTED_EXTENSIONS:
            log.warning("rejected filename=%s reason=unsupported_format ext=%s", safe_name, ext or "(none)")
            raise UnsupportedFormatError(
                f"Unsupported file format '{ext or '(none)'}'. "
                f"Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
            )
        if not data:
            log.warning("rejected filename=%s reason=empty_file", safe_name)
            raise CorruptFileError(f"File is empty: {safe_name}")

        digest = hashlib.sha256(data).hexdigest()
        existing = self.store.get_by_sha256(digest)
        if existing is not None:
            log.info(
                "duplicate filename=%s size_bytes=%d existing_doc_id=%s existing_filename=%s",
                safe_name, len(data), existing.doc_id, existing.filename,
            )
            return IngestResult(status="duplicate", filename=safe_name, document=existing)

        parsed = parse_bytes(safe_name, data, ocr_langs=self.ocr_langs)
        chunks = chunk_pages(
            parsed.pages,
            filename=parsed.filename,
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
        )
        if not chunks:
            log.warning("rejected filename=%s reason=no_text_chunks", safe_name)
            raise CorruptFileError(f"No text chunks produced for: {safe_name}")

        record = DocumentRecord(
            doc_id=uuid.uuid4().hex[:16],
            filename=parsed.filename,
            content_type=parsed.content_type,
            sha256=digest,
            size_bytes=len(data),
            page_count=len(parsed.pages),
            chunk_count=len(chunks),
            ocr_used=parsed.ocr_used,
            ingested_at=datetime.now(timezone.utc).isoformat(),
        )
        self.store.add_document(record, chunks)
        if self.vector_store is not None:
            stored_chunks = self.store.get_chunks(record.doc_id)
            self.vector_store.index_chunks(stored_chunks)
        log.info(
            "ingested filename=%s doc_id=%s size_bytes=%d pages=%d chunks=%d ocr_used=%s content_type=%s",
            record.filename, record.doc_id, record.size_bytes, record.page_count,
            record.chunk_count, record.ocr_used, record.content_type,
        )
        return IngestResult(status="ingested", filename=parsed.filename, document=record)

    def ingest_file(self, path: Path | str) -> IngestResult:
        """Read a single file from disk and ingest it."""
        p = Path(path)
        if not p.exists() or not p.is_file():
            raise CorruptFileError(f"File not found: {p}")
        return self.ingest_bytes(p.name, p.read_bytes())

    def ingest_batch(self, paths: Sequence[Path | str]) -> BatchReport:
        """Ingest a sequence of file paths without aborting on individual failures."""
        t0 = time.perf_counter()
        results: list[IngestResult] = []
        ingested = 0
        skipped_duplicates = 0
        failed = 0
        total_chunks = 0

        log.info("batch start files=%d", len(paths))
        for path in paths:
            p = Path(path)
            try:
                res = self.ingest_file(p)
                results.append(res)
                if res.status == "ingested":
                    ingested += 1
                    if res.document is not None:
                        total_chunks += res.document.chunk_count
                elif res.status == "duplicate":
                    skipped_duplicates += 1
            except IngestionError as exc:
                failed += 1
                log.warning("failed filename=%s error=%s", p.name, exc)
                results.append(IngestResult(status="failed", filename=p.name, error=str(exc)))
            except Exception as exc:
                failed += 1
                log.error("failed filename=%s unexpected_error=%s", p.name, exc)
                results.append(IngestResult(status="failed", filename=p.name, error=str(exc)))

        report = BatchReport(
            total=len(paths),
            ingested=ingested,
            skipped_duplicates=skipped_duplicates,
            failed=failed,
            total_chunks=total_chunks,
            elapsed_seconds=time.perf_counter() - t0,
            results=results,
        )
        log.info(
            "batch done total=%d ingested=%d duplicates=%d failed=%d chunks=%d elapsed_ms=%.1f",
            report.total, report.ingested, report.skipped_duplicates, report.failed,
            report.total_chunks, report.elapsed_seconds * 1000.0,
        )
        return report

    def ingest_directory(self, directory: Path | str, recursive: bool = False) -> BatchReport:
        """Ingest all files in a directory."""
        root = Path(directory)
        if not root.exists() or not root.is_dir():
            raise CorruptFileError(f"Directory not found: {root}")
        iterator = root.rglob("*") if recursive else root.iterdir()
        files = sorted(p for p in iterator if p.is_file())
        return self.ingest_batch(files)
