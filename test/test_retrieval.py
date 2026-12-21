# -*- coding: utf-8 -*-
"""Hybrid retrieval tests: retrieval encoder, LanceDB vector store, BM25, RRF, and relevance ranker."""
from pathlib import Path
import math

import pytest

from jarvis.audit import AuditLogger
from jarvis.ingest import DocumentStore, IngestionPipeline
from jarvis.rag.encoder import RetrievalEncoder, tokenize
from jarvis.rag.vector_store import LanceVectorStore
from jarvis.rag.retriever import HybridRetriever, RelevanceRanker, RetrievedChunk


CORPUS_DIR = Path(__file__).resolve().parents[1] / "samples" / "corpus_200"


@pytest.fixture(scope="module")
def corpus_env(tmp_path_factory):
    """Ingest the 200-document developer corpus into an isolated SQLite + LanceDB pair."""
    base = tmp_path_factory.mktemp("rag_corpus_200")
    store = DocumentStore(base / "jarvis.db")
    encoder = RetrievalEncoder(dim=384)
    vstore = LanceVectorStore(base / "lancedb", encoder=encoder)
    audit = AuditLogger(base / "audit.jsonl")
    pipeline = IngestionPipeline(store=store, vector_store=vstore)
    report = pipeline.ingest_directory(CORPUS_DIR)
    assert report.ingested == 200
    assert report.failed == 0
    retriever = HybridRetriever(
        document_store=store,
        vector_store=vstore,
        encoder=encoder,
        audit_logger=audit,
    )
    return store, vstore, encoder, retriever, audit


def test_encoder_produces_normalized_deterministic_vectors():
    enc = RetrievalEncoder(dim=384)
    vecs = enc.encode(["Local Language Models DOC-001-P2", "ከመስመር ውጭ የሚሰራ ረዳት"])
    assert len(vecs) == 2
    for v in vecs:
        assert len(v) == 384
        norm = math.sqrt(sum(x * x for x in v))
        assert abs(norm - 1.0) < 1e-4
    assert enc.encode_query("Local Language Models DOC-001-P2") == vecs[0]


def test_encoder_similarity_orders_related_texts_higher():
    enc = RetrievalEncoder(dim=384)
    q = enc.encode_query("quantized 3 billion parameter language model CPU 2 GB")
    close = enc.encode_query("A quantized 3 billion parameter language model runs on a CPU with about 2 GB of weights")
    far = enc.encode_query("Drip irrigation delivers water directly to plant roots in dry climates")
    assert RetrievalEncoder.cosine_similarity(q, close) > RetrievalEncoder.cosine_similarity(q, far)


def test_tokenizer_handles_latin_ethiopic_and_reference_codes():
    tokens = tokenize("Check DOC-001-P2 and MD-010 plus ከመስመር ውጭ ኢንተርኔት")
    assert "doc-001-p2" in tokens
    assert "md-010" in tokens
    assert "ከመስመር" in tokens
    assert "ኢንተርኔት" in tokens


def test_lancedb_vector_store_add_search_delete_and_sync(tmp_path):
    store = DocumentStore(tmp_path / "jarvis.db")
    enc = RetrievalEncoder(dim=128)
    vstore = LanceVectorStore(tmp_path / "lancedb", encoder=enc)
    pipeline = IngestionPipeline(store=store)

    r1 = pipeline.ingest_bytes("solar.txt", b"Solar panels charge lithium batteries for off-grid homes.")
    r2 = pipeline.ingest_bytes("water.txt", b"Rainwater harvesting collects clean water for agriculture.")
    assert r1.document is not None and r2.document is not None

    sync1 = vstore.sync_from_store(store)
    assert sync1["added_docs"] == 2
    assert vstore.count_rows() == store.count_chunks()

    hits = vstore.search(enc.encode_query("off-grid solar panels batteries"), limit=2)
    assert hits and hits[0]["filename"] == "solar.txt"
    assert hits[0]["page_number"] == 1
    assert 0.0 <= hits[0]["vector_score"] <= 1.0

    # Delete from SQLite and re-sync removes stale rows from LanceDB.
    store.delete_document(r1.document.doc_id)
    sync2 = vstore.sync_from_store(store)
    assert sync2["removed_docs"] == 1
    assert vstore.count_rows() == store.count_chunks()
    assert r1.document.doc_id not in vstore.indexed_doc_ids()

    # Direct delete_document works cleanly too.
    vstore.delete_document(r2.document.doc_id)
    assert vstore.count_rows() == 0


def test_vector_store_synced_with_200_document_corpus(corpus_env):
    store, vstore, _, _, _ = corpus_env
    assert store.count_documents() == 200
    assert vstore.count_rows() == store.count_chunks()
    assert vstore.count_rows() >= 260


@pytest.mark.parametrize(
    "question,expected_file,expected_page",
    [
        (
            "What is the reference code and reference value for Local Language Models, "
            "and roughly how much weight storage does a quantized 3B model need on CPU?",
            "pdf_001.pdf",
            2,
        ),
        (
            "What is the reference value for DOC-025-P2, and why does SHA-256 make duplicate detection simple?",
            "pdf_025.pdf",
            2,
        ),
        (
            "In note MD-010, what does a relevance ranker do, and what related off-grid topic is paired with it?",
            "md_010.md",
            1,
        ),
        (
            "In TXT-002, where does an offline assistant store documents, "
            "and what does the Document Ingestion section say is recorded with each chunk?",
            "txt_002.txt",
            1,
        ),
    ],
)
def test_readme_four_questions_rank_exact_page_first(corpus_env, question, expected_file, expected_page):
    _, _, _, retriever, _ = corpus_env
    hits = retriever.retrieve(question, top_k=5)
    assert hits, f"No chunks retrieved for: {question}"
    top = hits[0]
    assert isinstance(top, RetrievedChunk)
    assert top.filename == expected_file, f"Expected {expected_file}, got {top.filename} (top 3: {[(h.filename, h.page_number, h.relevance_score) for h in hits[:3]]})"
    assert top.page_number == expected_page, f"Expected p.{expected_page}, got p.{top.page_number}"
    assert top.relevance_score >= 0.25


def test_multilingual_corpus_recall_and_mrr(corpus_env):
    """Evaluate Recall@5 and MRR across all 4 supported languages (eng, amh, orm, tir)."""
    _, _, _, retriever, _ = corpus_env
    queries = [
        ("DOC-001-P1 offline AI assistant local computer", "pdf_001.pdf", 1),
        ("DOC-025-P1 UTF-8 Ethiopic letters character encoding", "pdf_025.pdf", 1),
        ("TXT-002 በአካባቢው ኮምፒውተር ኢንተርኔት አያስፈልግም", "txt_002.txt", 1),
        ("TXT-003 Afaan Oromo offline assistant", "txt_003.txt", 1),
        ("TXT-004 Tigrinya offline assistant", "txt_004.txt", 1),
        ("MD-010 relevance ranker Energy Efficient Lighting", "md_010.md", 1),
    ]
    hits_at_5 = 0
    rr_sum = 0.0
    for q, want_file, want_page in queries:
        results = retriever.retrieve(q, top_k=5)
        rank = None
        for idx, r in enumerate(results, start=1):
            if r.filename == want_file and r.page_number == want_page:
                rank = idx
                break
        if rank is not None:
            hits_at_5 += 1
            rr_sum += 1.0 / rank

    recall_at_5 = hits_at_5 / len(queries)
    mrr = rr_sum / len(queries)
    assert recall_at_5 == 1.0, f"Recall@5={recall_at_5:.2f}"
    assert mrr >= 0.9, f"MRR={mrr:.2f}"


def test_relevance_ranker_reorders_exact_match_above_weak_candidate():
    ranker = RelevanceRanker()
    weak = RetrievedChunk(
        chunk_id=1, doc_id="d1", filename="other.txt", page_number=1, chunk_index=0,
        text="General notes about gardening and soil moisture.",
        bm25_score=0.5, vector_score=0.2, rrf_score=0.015, relevance_score=0.0,
    )
    strong = RetrievedChunk(
        chunk_id=2, doc_id="d2", filename="pdf_025.pdf", page_number=2, chunk_index=1,
        text="SHA-256 produces a 256-bit fingerprint. Reference code: DOC-025-P2. Value: 271 units.",
        bm25_score=5.0, vector_score=0.6, rrf_score=0.032, relevance_score=0.0,
    )
    ranked = ranker.rank("What is the reference value for DOC-025-P2 and SHA-256?", [weak, strong])
    assert ranked[0].filename == "pdf_025.pdf"
    assert ranked[0].relevance_score > ranked[1].relevance_score


def test_casual_greeting_scores_below_grounding_threshold(corpus_env):
    _, _, _, retriever, _ = corpus_env
    hits = retriever.retrieve("Hello, how are you doing today?", top_k=3)
    if hits:
        assert hits[0].relevance_score < 0.18


def test_retrieval_writes_audit_event_and_server_log(corpus_env, caplog):
    _, _, _, retriever, audit = corpus_env
    with caplog.at_level("INFO", logger="jarvis.rag"):
        hits = retriever.retrieve("DOC-001-P2 Local Language Models", top_k=3)
    assert hits
    assert any("rag retrieve" in r.message.lower() for r in caplog.records)
    events = [e for e in audit.recent(limit=20) if e["event"] == "rag.retrieve"]
    assert events
    last = events[-1]
    assert last["status"] == "ok"
    assert last["details"]["result_count"] >= 1
    assert last["details"]["top_filename"] == "pdf_001.pdf"
    assert last["details"]["top_page"] == 2
