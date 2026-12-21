"""Document and multi-page PDF summarization with verified page citations."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
import logging
import time

from ..audit import AuditLogger
from ..ingest.store import DocumentStore
from .citations import verify_citations
from .retriever import RetrievedChunk

log = logging.getLogger("jarvis.rag")


@dataclass(frozen=True)
class SummaryResult:
    """Structured result of summarizing an indexed document with page citations."""

    doc_id: str
    filename: str
    page_count: int
    summary: str
    citations: list[dict]
    elapsed_ms: float

    def to_dict(self) -> dict:
        return asdict(self)


def summarize_document(
    doc_id: str,
    store: DocumentStore,
    llm,
    audit_logger: AuditLogger | None = None,
) -> SummaryResult:
    """Summarize all pages of an indexed document with verified [filename, p. N] citations."""
    t0 = time.perf_counter()
    doc = store.get_document(doc_id)
    if doc is None:
        if audit_logger is not None:
            audit_logger.record(
                "rag.summarize",
                status="not_found",
                doc_id=doc_id,
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                status_code=404,
            )
        raise KeyError(f"Document not found: {doc_id}")

    chunks = store.get_chunks(doc_id)
    by_page: dict[int, list[str]] = defaultdict(list)
    for ch in chunks:
        by_page[int(ch.page_number)].append(ch.text)

    page_blocks: list[str] = []
    synthetic_chunks: list[RetrievedChunk] = []
    for page_num in sorted(by_page.keys()):
        page_text = "\n".join(by_page[page_num]).strip()
        page_blocks.append(f"[{doc.filename}, p. {page_num}]:\n{page_text}")
        synthetic_chunks.append(
            RetrievedChunk(
                chunk_id=page_num,
                doc_id=doc.doc_id,
                filename=doc.filename,
                page_number=page_num,
                chunk_index=page_num - 1,
                text=page_text,
                bm25_score=1.0,
                vector_score=1.0,
                rrf_score=1.0,
                relevance_score=1.0,
            )
        )

    system_prompt = (
        "You are JARVIS, a grounded offline assistant. "
        "Write a concise summary covering every page of the document below. "
        "Cite each page inline using the exact format [filename, p. N] "
        f"(for example: [{doc.filename}, p. 1]). "
        "Use only facts written in the document."
    )
    user_prompt = (
        f"Document: {doc.filename} ({doc.page_count} page(s))\n\n"
        + "\n\n".join(page_blocks)
        + "\n\nProvide a clear, concise summary with inline [filename, p. N] citations for each page:"
    )

    try:
        raw_summary = llm.chat(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.2,
        )
    except Exception as exc:
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        log.error("rag summarize failed doc_id=%s filename=%s error=%s", doc.doc_id, doc.filename, exc)
        if audit_logger is not None:
            audit_logger.record(
                "rag.summarize",
                status="error",
                doc_id=doc.doc_id,
                filename=doc.filename,
                page_count=doc.page_count,
                elapsed_ms=elapsed_ms,
                status_code=503,
                error=str(exc),
            )
        raise

    cleaned, verified = verify_citations(raw_summary, synthetic_chunks)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    citation_dicts = [c.to_dict() for c in verified]

    log.info(
        "rag summarize doc_id=%s filename=%s pages=%d citations=%d elapsed_ms=%.2f",
        doc.doc_id, doc.filename, doc.page_count, len(citation_dicts), elapsed_ms,
    )
    if audit_logger is not None:
        audit_logger.record(
            "rag.summarize",
            status="ok",
            doc_id=doc.doc_id,
            filename=doc.filename,
            page_count=doc.page_count,
            citation_count=len(citation_dicts),
            summary_chars=len(cleaned),
            elapsed_ms=elapsed_ms,
            status_code=200,
        )

    return SummaryResult(
        doc_id=doc.doc_id,
        filename=doc.filename,
        page_count=doc.page_count,
        summary=cleaned,
        citations=citation_dicts,
        elapsed_ms=elapsed_ms,
    )
