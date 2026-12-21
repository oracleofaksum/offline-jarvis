# -*- coding: utf-8 -*-
"""Document / PDF summarization tests with exact page citations and audit trail."""
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from jarvis.audit import AuditLogger
from jarvis.chat import ChatService
from jarvis.ingest import DocumentStore, IngestionPipeline
from jarvis.llm import LLMUnavailableError
from jarvis.rag.summarize import SummaryResult, summarize_document
from jarvis.server import create_app


SAMPLE_PDF = Path(__file__).resolve().parents[1] / "samples" / "corpus_200" / "pdf_001.pdf"


class FakeSummaryLLM:
    def __init__(self, reply: str | None = None, fail: bool = False):
        self.calls = []
        self.reply = reply
        self.fail = fail

    def chat(self, messages, temperature=0.2):
        self.calls.append([dict(m) for m in messages])
        if self.fail:
            raise LLMUnavailableError("Ollama offline")
        if self.reply is not None:
            return self.reply
        return (
            "Page 1 explains offline AI assistants that keep files local [pdf_001.pdf, p. 1]. "
            "Page 2 covers quantized 3B Local Language Models using 2 GB on CPU [pdf_001.pdf, p. 2]."
        )


class FakeTranslator:
    def to_english(self, text, lang):
        return text

    def from_english(self, text, lang):
        return text


@pytest.fixture
def pdf_env(tmp_path):
    store = DocumentStore(tmp_path / "jarvis.db")
    audit = AuditLogger(tmp_path / "audit.jsonl")
    pipeline = IngestionPipeline(store=store)
    res = pipeline.ingest_file(SAMPLE_PDF)
    assert res.document is not None
    return store, res.document, audit


def test_summarize_document_returns_verified_page_citations(pdf_env, caplog):
    store, doc, audit = pdf_env
    llm = FakeSummaryLLM()

    with caplog.at_level("INFO", logger="jarvis.rag"):
        result = summarize_document(doc.doc_id, store=store, llm=llm, audit_logger=audit)

    assert isinstance(result, SummaryResult)
    assert result.doc_id == doc.doc_id
    assert result.filename == "pdf_001.pdf"
    assert result.page_count == 2
    assert "[pdf_001.pdf, p. 1]" in result.summary
    assert "[pdf_001.pdf, p. 2]" in result.summary
    pages = sorted({c["page_number"] for c in result.citations})
    assert pages == [1, 2]
    assert result.elapsed_ms >= 0

    assert any("rag summarize" in r.message.lower() for r in caplog.records)
    events = [e for e in audit.recent(limit=20) if e["event"] == "rag.summarize"]
    assert events and events[-1]["status"] == "ok"
    assert events[-1]["details"]["citation_count"] == 2


def test_summarize_document_strips_hallucinated_pages(pdf_env):
    store, doc, audit = pdf_env
    llm = FakeSummaryLLM(
        reply="Summary of page 1 [pdf_001.pdf, p. 1] and invented page 9 [pdf_001.pdf, p. 9] and [fake.pdf, p. 1]."
    )
    result = summarize_document(doc.doc_id, store=store, llm=llm, audit_logger=audit)
    assert "[pdf_001.pdf, p. 1]" in result.summary
    assert "p. 9" not in result.summary
    assert "fake.pdf" not in result.summary
    assert [c["page_number"] for c in result.citations] == [1]


def test_summarize_document_missing_raises_key_error(pdf_env):
    store, _, audit = pdf_env
    with pytest.raises(KeyError):
        summarize_document("nonexistent-id", store=store, llm=FakeSummaryLLM(), audit_logger=audit)


def test_api_summarize_endpoint_200_404_503(pdf_env):
    store, doc, audit = pdf_env
    svc = ChatService(llm=FakeSummaryLLM(), translator=FakeTranslator())
    app = create_app(chat_service=svc, document_store=store, audit_logger=audit)
    client = TestClient(app)

    ok = client.post(f"/api/documents/{doc.doc_id}/summarize")
    assert ok.status_code == 200
    body = ok.json()
    assert body["doc_id"] == doc.doc_id
    assert body["filename"] == "pdf_001.pdf"
    assert body["page_count"] == 2
    assert len(body["citations"]) == 2

    missing = client.post("/api/documents/does-not-exist/summarize")
    assert missing.status_code == 404

    svc_down = ChatService(llm=FakeSummaryLLM(fail=True), translator=FakeTranslator())
    app_down = create_app(chat_service=svc_down, document_store=store, audit_logger=audit)
    down = TestClient(app_down).post(f"/api/documents/{doc.doc_id}/summarize")
    assert down.status_code == 503

    events = [e for e in audit.recent(limit=20) if e["event"] == "rag.summarize"]
    statuses = [e["status"] for e in events]
    assert "ok" in statuses
    assert "not_found" in statuses
    assert "error" in statuses
