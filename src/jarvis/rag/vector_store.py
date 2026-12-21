"""LanceDB vector store for page-scoped document chunks."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Sequence

import lancedb
import pyarrow as pa

from .. import config
from ..ingest.store import DocumentStore, StoredChunk
from .encoder import RetrievalEncoder

log = logging.getLogger("jarvis.rag")


def _escape_sql_str(value: str) -> str:
    return value.replace("'", "''")


class LanceVectorStore:
    """Persistent LanceDB vector index synchronized with SQLite DocumentStore."""

    def __init__(
        self,
        db_dir: Path | str | None = None,
        table_name: str = config.LANCEDB_TABLE,
        encoder: RetrievalEncoder | None = None,
    ):
        self.db_dir = Path(db_dir) if db_dir is not None else Path(config.LANCEDB_DIR)
        self.db_dir.mkdir(parents=True, exist_ok=True)
        self.table_name = table_name
        self.encoder = encoder or RetrievalEncoder(dim=config.ENCODER_DIM)
        self._db = lancedb.connect(str(self.db_dir))

    def _schema(self) -> pa.Schema:
        return pa.schema([
            pa.field("chunk_id", pa.int64()),
            pa.field("doc_id", pa.string()),
            pa.field("filename", pa.string()),
            pa.field("page_number", pa.int32()),
            pa.field("chunk_index", pa.int32()),
            pa.field("text", pa.string()),
            pa.field("vector", pa.list_(pa.float32(), self.encoder.dim)),
        ])

    def _table_names(self) -> list[str]:
        result = self._db.list_tables()
        if hasattr(result, "tables"):
            return list(result.tables)
        return list(result)

    def _open_table(self):
        if self.table_name not in self._table_names():
            return None
        return self._db.open_table(self.table_name)

    def _ensure_table(self):
        table = self._open_table()
        if table is not None:
            return table
        return self._db.create_table(self.table_name, schema=self._schema(), exist_ok=True)

    def count_rows(self) -> int:
        table = self._open_table()
        if table is None:
            return 0
        return int(table.count_rows())

    def indexed_doc_ids(self) -> set[str]:
        table = self._open_table()
        if table is None or table.count_rows() == 0:
            return set()
        arrow_tbl = table.to_arrow().select(["doc_id"])
        return {str(v) for v in arrow_tbl.column("doc_id").to_pylist() if v is not None}

    def delete_document(self, doc_id: str) -> None:
        table = self._open_table()
        if table is None or table.count_rows() == 0:
            return
        safe = _escape_sql_str(doc_id)
        table.delete(f"doc_id = '{safe}'")
        log.info("lancedb delete doc_id=%s table=%s", doc_id, self.table_name)

    def index_chunks(self, chunks: Sequence[StoredChunk]) -> int:
        if not chunks:
            return 0
        table = self._ensure_table()
        doc_ids = sorted({c.doc_id for c in chunks})
        if table.count_rows() > 0:
            for doc_id in doc_ids:
                safe = _escape_sql_str(doc_id)
                table.delete(f"doc_id = '{safe}'")

        vectors = self.encoder.encode([c.text for c in chunks])
        rows = [
            {
                "chunk_id": int(c.chunk_id),
                "doc_id": c.doc_id,
                "filename": c.filename,
                "page_number": int(c.page_number),
                "chunk_index": int(c.chunk_index),
                "text": c.text,
                "vector": vec,
            }
            for c, vec in zip(chunks, vectors)
        ]
        table.add(rows)
        log.info(
            "lancedb indexed docs=%d chunks=%d table=%s dir=%s",
            len(doc_ids), len(rows), self.table_name, self.db_dir,
        )
        return len(rows)

    def search(self, query_vector: Sequence[float], limit: int = 10) -> list[dict]:
        table = self._open_table()
        if table is None or table.count_rows() == 0:
            return []
        rows = (
            table.search(list(query_vector))
            .metric("cosine")
            .limit(max(1, int(limit)))
            .to_list()
        )
        out: list[dict] = []
        for row in rows:
            dist = float(row.get("_distance", 1.0))
            sim = max(0.0, min(1.0, 1.0 - dist))
            out.append({
                "chunk_id": int(row["chunk_id"]),
                "doc_id": str(row["doc_id"]),
                "filename": str(row["filename"]),
                "page_number": int(row["page_number"]),
                "chunk_index": int(row["chunk_index"]),
                "text": str(row["text"]),
                "vector_score": round(sim, 6),
            })
        return out

    def sync_from_store(self, document_store: DocumentStore) -> dict:
        """Ensure LanceDB matches SQLite DocumentStore (add missing docs, drop deleted docs)."""
        store_docs = {d.doc_id for d in document_store.list_documents()}
        indexed_docs = self.indexed_doc_ids()

        stale = sorted(indexed_docs - store_docs)
        missing = sorted(store_docs - indexed_docs)

        for doc_id in stale:
            self.delete_document(doc_id)

        added_chunks = 0
        if missing:
            to_add: list[StoredChunk] = []
            for doc_id in missing:
                to_add.extend(document_store.get_chunks(doc_id))
            added_chunks = self.index_chunks(to_add)

        total_rows = self.count_rows()
        if stale or missing:
            log.info(
                "lancedb sync added_docs=%d added_chunks=%d removed_docs=%d total_rows=%d",
                len(missing), added_chunks, len(stale), total_rows,
            )
        return {
            "added_docs": len(missing),
            "added_chunks": added_chunks,
            "removed_docs": len(stale),
            "total_rows": total_rows,
        }
