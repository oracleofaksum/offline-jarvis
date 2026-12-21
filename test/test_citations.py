# -*- coding: utf-8 -*-
"""Grounded prompt, inline citation verification, ChatService RAG modes, and /api/chat citation tests."""
import pytest
from fastapi.testclient import TestClient

from jarvis.audit import AuditLogger
from jarvis.chat import ChatService
from jarvis.ingest import DocumentStore, IngestionPipeline
from jarvis.rag.citations import (
    NO_CONTEXT_REPLY,
    build_grounded_messages,
    enforce_grounding,
    extract_citation_tags,
    verify_citations,
)
from jarvis.rag.encoder import RetrievalEncoder
from jarvis.rag.retriever import HybridRetriever, RetrievedChunk
from jarvis.rag.vector_store import LanceVectorStore
from jarvis.server import create_app


class FakeRAGLLM:
    def __init__(self, reply_fn=None):
        self.calls = []
        self.reply_fn = reply_fn

    def chat(self, messages, temperature=0.2):
        self.calls.append([dict(m) for m in messages])
        if self.reply_fn is not None:
            return self.reply_fn(messages)
        return "Local Language Models have code DOC-001-P2 and value 103 units [pdf_001.pdf, p. 2]."


class FakeTranslator:
    def to_english(self, text, lang):
        return f"Local Language Models DOC-001-P2 ({text})"

    def from_english(self, text, lang):
        return f"{lang.upper()}:{text}"


def _make_chunk(filename="pdf_001.pdf", page=2, text="Reference code: DOC-001-P2. Value: 103 units. 2 GB weights.", score=0.75):
    return RetrievedChunk(
        chunk_id=1,
        doc_id="doc-001",
        filename=filename,
        page_number=page,
        chunk_index=0,
        text=text,
        bm25_score=4.2,
        vector_score=0.65,
        rrf_score=0.03,
        relevance_score=score,
    )


def test_extract_citation_tags_parses_standard_and_variant_formats():
    text = "First fact [pdf_001.pdf, p. 2] and second [md_010.md, page 1] and [txt_002.txt, p.1]."
    tags = extract_citation_tags(text)
    assert tags == [("pdf_001.pdf", 2), ("md_010.md", 1), ("txt_002.txt", 1)]


def test_build_grounded_messages_labels_excerpts_with_filename_and_page():
    msgs = build_grounded_messages("What is DOC-001-P2?", [_make_chunk()])
    assert msgs[0]["role"] == "system"
    assert "[filename, p. N]" in msgs[0]["content"]
    assert NO_CONTEXT_REPLY in msgs[0]["content"]
    assert "[pdf_001.pdf, p. 2]" in msgs[-1]["content"]
    assert "DOC-001-P2" in msgs[-1]["content"]


def test_verify_citations_accepts_valid_and_strips_hallucinated_tags():
    chunks = [_make_chunk("pdf_001.pdf", 2)]
    raw = "Code is DOC-001-P2 [pdf_001.pdf, p. 2] and fake [ghost.pdf, p. 9] and wrong page [pdf_001.pdf, p. 5]."
    cleaned, citations = verify_citations(raw, chunks)
    assert "[pdf_001.pdf, p. 2]" in cleaned
    assert "ghost.pdf" not in cleaned
    assert "p. 5" not in cleaned
    assert len(citations) == 1
    assert citations[0].filename == "pdf_001.pdf"
    assert citations[0].page_number == 2
    assert citations[0].doc_id == "doc-001"


def test_verify_citations_returns_empty_on_refusal():
    chunks = [_make_chunk("pdf_001.pdf", 2)]
    cleaned, citations = verify_citations(NO_CONTEXT_REPLY, chunks)
    assert cleaned == NO_CONTEXT_REPLY
    assert citations == []


def test_verify_citations_appends_verified_tag_when_model_omits_brackets():
    chunks = [_make_chunk("pdf_001.pdf", 2)]
    raw = "The reference code is DOC-001-P2 with value 103 units and 2 GB weights."
    cleaned, citations = verify_citations(raw, chunks)
    assert "[pdf_001.pdf, p. 2]" in cleaned
    assert len(citations) == 1
    assert citations[0].filename == "pdf_001.pdf"
    assert citations[0].page_number == 2


def test_enforce_grounding_checks_threshold():
    assert enforce_grounding([], 0.18) is False
    assert enforce_grounding([_make_chunk(score=0.10)], 0.18) is False
    assert enforce_grounding([_make_chunk(score=0.50)], 0.18) is True


@pytest.fixture
def rag_env(tmp_path):
    store = DocumentStore(tmp_path / "jarvis.db")
    enc = RetrievalEncoder(dim=256)
    vstore = LanceVectorStore(tmp_path / "lancedb", encoder=enc)
    audit = AuditLogger(tmp_path / "audit.jsonl")
    pipeline = IngestionPipeline(store=store, vector_store=vstore)
    pipeline.ingest_bytes(
        "manual.txt",
        b"Reference code: DOC-001-P2\nLocal Language Models need 2 GB weights on CPU.\nReference value: 103 units.",
    )
    retriever = HybridRetriever(
        document_store=store,
        vector_store=vstore,
        encoder=enc,
        audit_logger=audit,
    )
    return store, vstore, retriever, audit


def test_chat_service_rag_auto_grounds_document_question(rag_env):
    _, _, retriever, audit = rag_env
    llm = FakeRAGLLM(lambda m: "The code is DOC-001-P2 and value is 103 units [manual.txt, p. 1].")
    svc = ChatService(llm=llm, translator=FakeTranslator(), rag_retriever=retriever, audit_logger=audit)

    out = svc.ask("What is the reference code DOC-001-P2 and value for Local Language Models?")
    assert "[manual.txt, p. 1]" in out.reply
    assert len(out.citations) == 1
    assert out.citations[0]["filename"] == "manual.txt"
    assert out.citations[0]["page_number"] == 1
    assert "DOC-001-P2" in llm.calls[-1][-1]["content"]


def test_chat_service_rag_auto_keeps_casual_greeting_conversational(rag_env):
    _, _, retriever, audit = rag_env
    llm = FakeRAGLLM(lambda m: "Good day, sir. How may I assist you?")
    svc = ChatService(llm=llm, translator=FakeTranslator(), rag_retriever=retriever, audit_logger=audit)

    out = svc.ask("Hello there!")
    assert out.citations == []
    assert "Good day" in out.reply


def test_chat_service_rag_always_refuses_when_no_matching_context(rag_env):
    _, _, retriever, audit = rag_env
    llm = FakeRAGLLM(lambda m: "Should never be called for unmatched strict query")
    svc = ChatService(llm=llm, translator=FakeTranslator(), rag_retriever=retriever, audit_logger=audit)

    out = svc.ask("Who won the 1998 world cup in Paris?", use_rag="always")
    assert out.reply == NO_CONTEXT_REPLY
    assert out.citations == []
    assert len(llm.calls) == 0


def test_chat_service_rag_never_bypasses_retrieval(rag_env):
    _, _, retriever, audit = rag_env
    llm = FakeRAGLLM(lambda m: "Plain chat reply.")
    svc = ChatService(llm=llm, translator=FakeTranslator(), rag_retriever=retriever, audit_logger=audit)

    out = svc.ask("What is DOC-001-P2?", use_rag="never")
    assert out.reply.endswith("Plain chat reply.")
    assert out.knowledge_source == "offline_model"
    assert out.citations == []


def test_chat_service_rejects_invalid_use_rag_mode(rag_env):
    _, _, retriever, audit = rag_env
    svc = ChatService(llm=FakeRAGLLM(), translator=FakeTranslator(), rag_retriever=retriever, audit_logger=audit)
    with pytest.raises(ValueError):
        svc.ask("Hello", use_rag="invalid-mode")


def test_chat_service_preserves_citation_tags_across_translation(rag_env):
    _, _, retriever, audit = rag_env
    llm = FakeRAGLLM(lambda m: "Code is DOC-001-P2 [manual.txt, p. 1].")
    svc = ChatService(llm=llm, translator=FakeTranslator(), rag_retriever=retriever, audit_logger=audit)

    out = svc.ask("DOC-001-P2 ምንድን ነው?", language="amh")
    assert "[manual.txt, p. 1]" in out.reply
    assert len(out.citations) == 1
    assert out.citations[0]["filename"] == "manual.txt"


def test_api_chat_returns_verified_citations_and_audits_count(rag_env):
    store, vstore, retriever, audit = rag_env
    llm = FakeRAGLLM(lambda m: "Value is 103 units [manual.txt, p. 1].")
    svc = ChatService(llm=llm, translator=FakeTranslator(), rag_retriever=retriever, audit_logger=audit)
    app = create_app(
        chat_service=svc,
        document_store=store,
        vector_store=vstore,
        rag_retriever=retriever,
        audit_logger=audit,
    )
    client = TestClient(app)

    res = client.post("/api/chat", json={"message": "What is the reference value for DOC-001-P2?", "language": "eng"})
    assert res.status_code == 200
    body = res.json()
    assert len(body["citations"]) == 1
    assert body["citations"][0]["filename"] == "manual.txt"
    assert body["citations"][0]["page_number"] == 1

    bad = client.post("/api/chat", json={"message": "Hi", "language": "eng", "use_rag": "bogus"})
    assert bad.status_code == 400

    chat_events = [e for e in audit.recent(limit=20) if e["event"] == "chat.message"]
    assert chat_events
    assert any(e["details"].get("citation_count") == 1 for e in chat_events)


def test_api_upload_and_delete_keep_lancedb_in_sync(tmp_path):
    store = DocumentStore(tmp_path / "jarvis.db")
    enc = RetrievalEncoder(dim=128)
    vstore = LanceVectorStore(tmp_path / "lancedb", encoder=enc)
    audit = AuditLogger(tmp_path / "audit.jsonl")
    svc = ChatService(llm=FakeRAGLLM(), translator=FakeTranslator())
    app = create_app(chat_service=svc, document_store=store, vector_store=vstore, audit_logger=audit)
    client = TestClient(app)

    up = client.post(
        "/api/documents/upload",
        files={"file": ("battery.txt", b"Lithium iron phosphate batteries last thousands of cycles.", "text/plain")},
    )
    assert up.status_code == 201
    doc_id = up.json()["document"]["doc_id"]
    assert vstore.count_rows() == 1
    assert doc_id in vstore.indexed_doc_ids()

    dl = client.delete(f"/api/documents/{doc_id}")
    assert dl.status_code == 200
    assert vstore.count_rows() == 0


def test_ui_has_sources_drawer_and_summarize_controls(rag_env):
    store, vstore, retriever, audit = rag_env
    svc = ChatService(llm=FakeRAGLLM(), translator=FakeTranslator(), rag_retriever=retriever, audit_logger=audit)
    client = TestClient(create_app(chat_service=svc, document_store=store, vector_store=vstore, audit_logger=audit))
    html = client.get("/").text
    assert "/summarize" in html
    assert "Sources" in html
    assert "cite-link" in html


def test_verify_citations_normalizes_parenthesized_valid_tags():
    chunk = RetrievedChunk(chunk_id=1, doc_id="cv1", filename="heyab_getachew_cv.pdf", page_number=1, chunk_index=0, bm25_score=1.0, vector_score=1.0, rrf_score=1.0, relevance_score=0.95, text="Senior AI Developer specializing in offline RAG pipelines.")
    reply = "Heyab is a Senior AI Developer (heyab_getachew_cv.pdf, p. 1) focusing on offline RAG (heyab_getachew_cv.pdf, page 1)."
    cleaned, verified = verify_citations(reply, [chunk])
    assert "[heyab_getachew_cv.pdf, p. 1]" in cleaned
    assert "(heyab_getachew_cv.pdf, p. 1)" not in cleaned
    assert "(heyab_getachew_cv.pdf, page 1)" not in cleaned
    assert len(verified) == 1
    assert verified[0].filename == "heyab_getachew_cv.pdf"
    assert verified[0].page_number == 1


def test_verify_citations_strips_parenthesized_hallucinated_tags():
    chunk = RetrievedChunk(chunk_id=1, doc_id="cv1", filename="heyab_getachew_cv.pdf", page_number=1, chunk_index=0, bm25_score=1.0, vector_score=1.0, rrf_score=1.0, relevance_score=0.95, text="Senior AI Developer in Addis Ababa.")
    reply = "Based in Addis Ababa (heyab_getachew_cv.pdf, p. 1) and invented claim (fake_doc.pdf, p. 9)."
    cleaned, verified = verify_citations(reply, [chunk])
    assert "[heyab_getachew_cv.pdf, p. 1]" in cleaned
    assert "fake_doc.pdf" not in cleaned
    assert len(verified) == 1
