# -*- coding: utf-8 -*-
"""Embedded LanceDB tests.

Creates a small table "chunks" at data/lancedb with columns
chunk_id, doc_id, lang, vector. Runs a similarity search and searches with a
language filter. Only ids, language labels and vectors are stored; no
document text.

Run from the project folder with the venv active:
    pytest test/test_lancedb.py -v -s
"""
import pytest

from conftest import DATA

DB_DIR = DATA / "lancedb"
TABLE = "chunks"

# Deterministic toy vectors, one per chunk. lang is a label only.
ROWS = [
    {"chunk_id": "c1", "doc_id": "d1", "lang": "eng", "vector": [0.90, 0.10, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00]},
    {"chunk_id": "c2", "doc_id": "d1", "lang": "amh", "vector": [0.80, 0.20, 0.10, 0.00, 0.00, 0.00, 0.00, 0.00]},
    {"chunk_id": "c3", "doc_id": "d2", "lang": "orm", "vector": [0.10, 0.90, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00]},
    {"chunk_id": "c4", "doc_id": "d2", "lang": "tir", "vector": [0.00, 0.80, 0.20, 0.00, 0.00, 0.00, 0.00, 0.00]},
    {"chunk_id": "c5", "doc_id": "d3", "lang": "orm", "vector": [0.00, 0.00, 0.90, 0.10, 0.00, 0.00, 0.00, 0.00]},
    {"chunk_id": "c6", "doc_id": "d3", "lang": "tir", "vector": [0.00, 0.00, 0.10, 0.90, 0.00, 0.00, 0.00, 0.00]},
    {"chunk_id": "c7", "doc_id": "d4", "lang": "amh", "vector": [0.70, 0.00, 0.00, 0.00, 0.30, 0.00, 0.00, 0.00]},
    {"chunk_id": "c8", "doc_id": "d4", "lang": "eng", "vector": [0.00, 0.00, 0.00, 0.00, 0.00, 0.90, 0.10, 0.00]},
]
QUERY = [0.85, 0.15, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00]


def fmt(rows) -> str:
    lines = []
    for r in rows:
        dist = r.get("_distance")
        dist_s = f"{dist:.4f}" if isinstance(dist, (int, float)) else "-"
        lines.append(f"    chunk_id={r['chunk_id']}  doc_id={r['doc_id']}  lang={r['lang']}  distance={dist_s}")
    return "\n".join(lines)


@pytest.fixture(scope="module")
def chunks_table():
    try:
        import lancedb
    except ImportError as exc:
        pytest.fail(f"missing Python package: {exc}")
    DB_DIR.mkdir(parents=True, exist_ok=True)
    db = lancedb.connect(str(DB_DIR))
    table = db.create_table(TABLE, data=ROWS, mode="overwrite")
    print(f"\nLanceDB {getattr(lancedb, '__version__', '')} at {DB_DIR}")
    names = db.list_tables()
    names = list(getattr(names, "tables", names))
    print(f"Tables: {names}")
    return table


def test_lancedb_table_has_all_rows(chunks_table):
    n = chunks_table.count_rows()
    print(f"\nTable '{TABLE}' rows: {n}")
    assert n == len(ROWS), f"expected {len(ROWS)} rows, found {n}"


def test_lancedb_similarity_search_top_hit(chunks_table):
    print(f"\nSimilarity search, top 3, query vector {QUERY}:")
    hits = chunks_table.search(QUERY).limit(3).to_list()
    print(fmt(hits))
    assert hits, "similarity search returned nothing"
    assert hits[0]["chunk_id"] in {"c1", "c2"}, (
        f"nearest chunk should be c1 or c2, got {hits[0]['chunk_id']}")


def test_lancedb_language_filter_amharic(chunks_table):
    print("\nSimilarity search with language filter lang = 'amh', top 3:")
    amh = chunks_table.search(QUERY).where("lang = 'amh'").limit(3).to_list()
    print(fmt(amh))
    assert amh, "language filter lang = 'amh' returned nothing"
    assert all(r["lang"] == "amh" for r in amh), "filter returned a non-Amharic row"


def test_lancedb_language_filter_oromo_tigrinya(chunks_table):
    print("\nSimilarity search with language filter lang IN ('orm', 'tir'), top 3:")
    ot = chunks_table.search(QUERY).where("lang IN ('orm', 'tir')").limit(3).to_list()
    print(fmt(ot))
    assert ot, "language filter lang IN ('orm', 'tir') returned nothing"
    assert all(r["lang"] in {"orm", "tir"} for r in ot), "filter returned another language"


def test_lancedb_table_persists_on_disk(chunks_table):
    import lancedb

    reopened = lancedb.connect(str(DB_DIR)).open_table(TABLE)
    n = reopened.count_rows()
    print(f"\nReopened table rows: {n}")
    assert n == len(ROWS), f"reopened table has {n} rows, expected {len(ROWS)}"
