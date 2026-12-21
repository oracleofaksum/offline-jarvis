"""SQLite-backed document and chunk registry with SHA-256 deduplication."""
from dataclasses import asdict, dataclass
from pathlib import Path
import sqlite3
from typing import Sequence

from .normalize import DocumentChunk


@dataclass(frozen=True)
class DocumentRecord:
    """Metadata for one ingested document."""

    doc_id: str
    filename: str
    content_type: str
    sha256: str
    size_bytes: int
    page_count: int
    chunk_count: int
    ocr_used: bool
    ingested_at: str

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class StoredChunk:
    """A persisted chunk row with exact document and 1-indexed page metadata."""

    chunk_id: int
    doc_id: str
    filename: str
    page_number: int
    chunk_index: int
    text: str
    char_start: int
    char_end: int

    def to_dict(self) -> dict:
        return asdict(self)


_SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    doc_id TEXT PRIMARY KEY,
    filename TEXT NOT NULL,
    content_type TEXT NOT NULL,
    sha256 TEXT NOT NULL UNIQUE,
    size_bytes INTEGER NOT NULL,
    page_count INTEGER NOT NULL,
    chunk_count INTEGER NOT NULL,
    ocr_used INTEGER NOT NULL,
    ingested_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS chunks (
    chunk_id INTEGER PRIMARY KEY AUTOINCREMENT,
    doc_id TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
    filename TEXT NOT NULL,
    page_number INTEGER NOT NULL,
    chunk_index INTEGER NOT NULL,
    text TEXT NOT NULL,
    char_start INTEGER NOT NULL DEFAULT 0,
    char_end INTEGER NOT NULL DEFAULT 0
);

CREATE INDEX IF NOT EXISTS idx_documents_sha256 ON documents(sha256);
CREATE INDEX IF NOT EXISTS idx_chunks_doc_page ON chunks(doc_id, page_number, chunk_index);
"""


class DocumentStore:
    """Persistent SQLite registry for ingested documents and their page-scoped chunks."""

    def __init__(self, db_path: Path | str):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode = WAL;")
            conn.executescript(_SCHEMA)

    @staticmethod
    def _row_to_doc(row: sqlite3.Row) -> DocumentRecord:
        return DocumentRecord(
            doc_id=row["doc_id"],
            filename=row["filename"],
            content_type=row["content_type"],
            sha256=row["sha256"],
            size_bytes=row["size_bytes"],
            page_count=row["page_count"],
            chunk_count=row["chunk_count"],
            ocr_used=bool(row["ocr_used"]),
            ingested_at=row["ingested_at"],
        )

    @staticmethod
    def _row_to_chunk(row: sqlite3.Row) -> StoredChunk:
        return StoredChunk(
            chunk_id=row["chunk_id"],
            doc_id=row["doc_id"],
            filename=row["filename"],
            page_number=row["page_number"],
            chunk_index=row["chunk_index"],
            text=row["text"],
            char_start=row["char_start"],
            char_end=row["char_end"],
        )

    def get_by_sha256(self, sha256: str) -> DocumentRecord | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE sha256 = ?", (sha256,)
            ).fetchone()
        return self._row_to_doc(row) if row else None

    def add_document(
        self,
        record: DocumentRecord,
        chunks: Sequence[DocumentChunk],
    ) -> DocumentRecord:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO documents (
                    doc_id, filename, content_type, sha256, size_bytes,
                    page_count, chunk_count, ocr_used, ingested_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.doc_id,
                    record.filename,
                    record.content_type,
                    record.sha256,
                    record.size_bytes,
                    record.page_count,
                    record.chunk_count,
                    1 if record.ocr_used else 0,
                    record.ingested_at,
                ),
            )
            conn.executemany(
                """
                INSERT INTO chunks (
                    doc_id, filename, page_number, chunk_index, text, char_start, char_end
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        record.doc_id,
                        c.filename,
                        c.page_number,
                        c.chunk_index,
                        c.text,
                        c.char_start,
                        c.char_end,
                    )
                    for c in chunks
                ],
            )
        return record

    def get_document(self, doc_id: str) -> DocumentRecord | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE doc_id = ?", (doc_id,)
            ).fetchone()
        return self._row_to_doc(row) if row else None

    def get_chunks(self, doc_id: str) -> list[StoredChunk]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM chunks
                WHERE doc_id = ?
                ORDER BY chunk_index ASC, page_number ASC
                """,
                (doc_id,),
            ).fetchall()
        return [self._row_to_chunk(r) for r in rows]

    def list_all_chunks(self) -> list[StoredChunk]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM chunks
                ORDER BY chunk_id ASC
                """
            ).fetchall()
        return [self._row_to_chunk(r) for r in rows]

    def list_documents(self) -> list[DocumentRecord]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM documents ORDER BY ingested_at DESC, filename ASC"
            ).fetchall()
        return [self._row_to_doc(r) for r in rows]

    def delete_document(self, doc_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))
            return cur.rowcount > 0

    def count_documents(self) -> int:
        with self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS cnt FROM documents").fetchone()
            return int(row["cnt"])

    def count_chunks(self) -> int:
        with self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS cnt FROM chunks").fetchone()
            return int(row["cnt"])

    def stats(self) -> dict:
        return {
            "total_documents": self.count_documents(),
            "total_chunks": self.count_chunks(),
        }
