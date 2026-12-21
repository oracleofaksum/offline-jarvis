"""Hybrid retriever combining SQLite BM25, LanceDB vector search, RRF, and a relevance ranker."""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
import logging
import math
from pathlib import Path
import time
from typing import Sequence

from .. import config
from ..audit import AuditLogger
from ..ingest.store import DocumentStore, StoredChunk
from .encoder import RetrievalEncoder, content_tokens, extract_reference_codes, tokenize
from .vector_store import LanceVectorStore

log = logging.getLogger("jarvis.rag")


@dataclass(frozen=True)
class RetrievedChunk:
    """One ranked chunk returned by hybrid retrieval and the relevance ranker."""

    chunk_id: int
    doc_id: str
    filename: str
    page_number: int
    chunk_index: int
    text: str
    bm25_score: float
    vector_score: float
    rrf_score: float
    relevance_score: float

    def to_dict(self) -> dict:
        return asdict(self)


def _bm25_rank(
    query_tokens: Sequence[str],
    chunks: Sequence[StoredChunk],
    k1: float = 1.5,
    b: float = 0.75,
) -> list[tuple[StoredChunk, float]]:
    """Compute Okapi BM25 scores across all chunks."""
    if not query_tokens or not chunks:
        return []
    n_docs = len(chunks)
    tokenized_docs = [tokenize(c.text) for c in chunks]
    avgdl = sum(len(t) for t in tokenized_docs) / max(1, n_docs)

    q_set = set(query_tokens)
    doc_freq: dict[str, int] = {t: 0 for t in q_set}
    tfs: list[Counter[str]] = []
    for doc_toks in tokenized_docs:
        tf = Counter(doc_toks)
        tfs.append(tf)
        for t in q_set:
            if tf.get(t, 0) > 0:
                doc_freq[t] += 1

    idf = {
        t: math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
        for t, df in doc_freq.items()
    }

    scored: list[tuple[StoredChunk, float]] = []
    for chunk, doc_toks, tf in zip(chunks, tokenized_docs, tfs):
        dl = len(doc_toks) or 1
        score = 0.0
        for t in q_set:
            freq = tf.get(t, 0)
            if freq <= 0:
                continue
            denom = freq + k1 * (1.0 - b + b * (dl / avgdl))
            score += idf[t] * (freq * (k1 + 1.0)) / denom
        if score > 0.0:
            scored.append((chunk, score))

    scored.sort(key=lambda item: (-item[1], item[0].chunk_id))
    return scored


class RelevanceRanker:
    """Re-scores fused candidates using reference-code boost, term/phrase overlap, BM25, and cosine similarity."""

    def rank(self, query: str, candidates: Sequence[RetrievedChunk]) -> list[RetrievedChunk]:
        if not candidates:
            return []

        q_content = content_tokens(query)
        q_codes = set(extract_reference_codes(query))
        q_unique = set(q_content)
        q_bigrams = set(zip(q_content, q_content[1:])) if len(q_content) >= 2 else set()
        max_rrf = max((c.rrf_score for c in candidates), default=0.0) or 1.0

        ranked: list[RetrievedChunk] = []
        for cand in candidates:
            if not q_unique and not q_codes:
                rel = round(min(0.10, cand.vector_score * 0.15), 4)
            else:
                text_lower = cand.text.lower()
                c_tokens = content_tokens(cand.text)
                c_set = set(c_tokens)
                c_bigrams = set(zip(c_tokens, c_tokens[1:])) if len(c_tokens) >= 2 else set()

                # 1. Exact reference code or filename stem match.
                ref_boost = 0.0
                if q_codes:
                    c_codes = set(extract_reference_codes(cand.text))
                    if q_codes & c_codes:
                        ref_boost = 0.45
                stem = Path(cand.filename).stem.lower()
                if stem and (stem in query.lower() or stem.replace("_", "-") in query.lower()):
                    ref_boost = max(ref_boost, 0.35)

                # 2. Content-term coverage.
                matched_terms = sum(1 for t in q_unique if t in c_set or (len(t) >= 4 and t in text_lower))
                coverage = matched_terms / max(1, len(q_unique))

                # 3. Bigram / phrase overlap.
                bigram_overlap = (
                    len(q_bigrams & c_bigrams) / len(q_bigrams)
                    if q_bigrams
                    else 0.0
                )

                # 4. Normalized BM25, dense cosine, and RRF signals.
                bm25_norm = cand.bm25_score / (cand.bm25_score + 4.0) if cand.bm25_score > 0 else 0.0
                vec_norm = max(0.0, min(1.0, cand.vector_score))
                rrf_norm = cand.rrf_score / max_rrf

                if matched_terms == 0 and ref_boost == 0.0:
                    rel = round(min(0.14, vec_norm * 0.16), 4)
                else:
                    rel = round(
                        ref_boost
                        + 0.32 * coverage
                        + 0.18 * bigram_overlap
                        + 0.25 * bm25_norm
                        + 0.18 * vec_norm
                        + 0.07 * rrf_norm,
                        4,
                    )

            ranked.append(
                RetrievedChunk(
                    chunk_id=cand.chunk_id,
                    doc_id=cand.doc_id,
                    filename=cand.filename,
                    page_number=cand.page_number,
                    chunk_index=cand.chunk_index,
                    text=cand.text,
                    bm25_score=round(cand.bm25_score, 4),
                    vector_score=round(cand.vector_score, 4),
                    rrf_score=round(cand.rrf_score, 6),
                    relevance_score=rel,
                )
            )

        ranked.sort(key=lambda c: (-round(c.relevance_score * 20) / 20.0, c.filename, c.page_number, -c.relevance_score, c.chunk_id))
        return ranked


class HybridRetriever:
    """Hybrid retriever combining SQLite BM25 + LanceDB dense search via RRF and a relevance ranker."""

    def __init__(
        self,
        document_store: DocumentStore,
        vector_store: LanceVectorStore,
        encoder: RetrievalEncoder | None = None,
        ranker: RelevanceRanker | None = None,
        audit_logger: AuditLogger | None = None,
        rrf_k: int = 60,
    ):
        self.document_store = document_store
        self.vector_store = vector_store
        self.encoder = encoder or vector_store.encoder
        self.ranker = ranker or RelevanceRanker()
        self.audit_logger = audit_logger
        self.rrf_k = int(rrf_k)

    def retrieve(
        self,
        query: str,
        top_k: int = config.RAG_TOP_K,
        extra_queries: Sequence[str] | None = None,
    ) -> list[RetrievedChunk]:
        t0 = time.perf_counter()
        if not isinstance(query, str) or not query.strip():
            return []

        combined_query = query.strip()
        if extra_queries:
            extras = [q.strip() for q in extra_queries if isinstance(q, str) and q.strip() and q.strip() != combined_query]
            if extras:
                combined_query = combined_query + " " + " ".join(extras)

        chunks = self.document_store.list_all_chunks()
        if not chunks:
            return []

        # Keep LanceDB synced if SQLite has documents that have not been indexed yet.
        if self.vector_store.count_rows() != len(chunks):
            self.vector_store.sync_from_store(self.document_store)

        candidate_k = max(20, top_k * 4)

        # 1. BM25 lexical search over SQLite chunks.
        q_tokens = content_tokens(combined_query) or tokenize(combined_query)
        bm25_hits = _bm25_rank(q_tokens, chunks)[:candidate_k]

        # 2. Dense vector search via LanceDB + retrieval encoder.
        q_vec = self.encoder.encode_query(combined_query)
        vec_hits = self.vector_store.search(q_vec, limit=candidate_k)

        # 3. Reciprocal Rank Fusion (RRF).
        chunk_by_id: dict[int, StoredChunk] = {c.chunk_id: c for c in chunks}
        bm25_scores: dict[int, float] = {}
        vec_scores: dict[int, float] = {}
        rrf_scores: dict[int, float] = {}

        for rank, (chunk, score) in enumerate(bm25_hits, start=1):
            cid = chunk.chunk_id
            bm25_scores[cid] = score
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (self.rrf_k + rank)

        for rank, row in enumerate(vec_hits, start=1):
            cid = int(row["chunk_id"])
            if cid not in chunk_by_id:
                continue
            vec_scores[cid] = float(row["vector_score"])
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (self.rrf_k + rank)

        fused_ids = sorted(rrf_scores.keys(), key=lambda cid: (-rrf_scores[cid], cid))[:candidate_k]
        candidates = [
            RetrievedChunk(
                chunk_id=cid,
                doc_id=chunk_by_id[cid].doc_id,
                filename=chunk_by_id[cid].filename,
                page_number=chunk_by_id[cid].page_number,
                chunk_index=chunk_by_id[cid].chunk_index,
                text=chunk_by_id[cid].text,
                bm25_score=bm25_scores.get(cid, 0.0),
                vector_score=vec_scores.get(cid, 0.0),
                rrf_score=rrf_scores[cid],
                relevance_score=0.0,
            )
            for cid in fused_ids
        ]

        # 4. Relevance ranker re-scoring.
        ranked = self.ranker.rank(combined_query, candidates)[: max(1, int(top_k))]
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        top_file = ranked[0].filename if ranked else None
        top_page = ranked[0].page_number if ranked else None
        top_score = ranked[0].relevance_score if ranked else 0.0

        log.info(
            "rag retrieve query_chars=%d bm25_hits=%d vector_hits=%d returned=%d top=%s p.%s score=%.4f elapsed_ms=%.2f",
            len(combined_query), len(bm25_hits), len(vec_hits), len(ranked),
            top_file, top_page, top_score, elapsed_ms,
        )
        if self.audit_logger is not None:
            self.audit_logger.record(
                "rag.retrieve",
                status="ok",
                query_chars=len(combined_query),
                bm25_hits=len(bm25_hits),
                vector_hits=len(vec_hits),
                result_count=len(ranked),
                top_filename=top_file,
                top_page=top_page,
                top_score=top_score,
                elapsed_ms=elapsed_ms,
            )
        return ranked
