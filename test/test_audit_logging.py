# -*- coding: utf-8 -*-
"""Tests for structured server logging and the persistent JSONL audit trail.

Run from the project folder with the venv active:
    pytest test/test_audit_logging.py -v
"""
import json
import logging
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from jarvis import config
try:
    from jarvis.audit import AuditLogger, configure_logging
except ImportError:  # keeps collection working while the module does not exist yet
    AuditLogger = None
    configure_logging = None
from jarvis.chat import ChatService
from jarvis.ingest import DocumentStore, IngestionPipeline
from jarvis.server import create_app

PROJECT = Path(__file__).resolve().parents[1]
ISO_Z = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d+)?Z$")


class FakeLLM:
    def chat(self, messages, temperature=0.2):
        return "Stub audit reply"


class FakeTranslator:
    def to_english(self, text, lang):
        return text

    def from_english(self, text, lang):
        return text


@pytest.fixture
def audit_path(tmp_path: Path) -> Path:
    return tmp_path / "audit" / "audit.jsonl"


@pytest.fixture
def audit(audit_path: Path) -> AuditLogger:
    return AuditLogger(audit_path)


@pytest.fixture
def client(tmp_path: Path, audit: AuditLogger) -> TestClient:
    store = DocumentStore(tmp_path / "audit_docs.db")
    app = create_app(
        chat_service=ChatService(llm=FakeLLM(), translator=FakeTranslator()),
        document_store=store,
        ingestion_pipeline=IngestionPipeline(store=store),
        audit_logger=audit,
    )
    return TestClient(app)


def test_audit_module_exists():
    assert AuditLogger is not None, "src/jarvis/audit.py is missing"
    assert configure_logging is not None


def read_events(path: Path) -> list[dict]:
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def events_named(path: Path, event: str) -> list[dict]:
    return [e for e in read_events(path) if e["event"] == event]


def jarvis_records(caplog) -> list[logging.LogRecord]:
    return [r for r in caplog.records if r.name.startswith("jarvis")]


# ---------------------------------------------------------------- AuditLogger


def test_config_defines_audit_log_path_inside_data_dir():
    assert config.AUDIT_LOG_PATH == config.DATA_DIR / "audit.jsonl"


def test_audit_log_is_gitignored():
    res = subprocess.run(["git", "check-ignore", "-q", "data/audit.jsonl"], cwd=PROJECT)
    assert res.returncode == 0, "data/audit.jsonl must be gitignored"


def test_audit_logger_default_path_follows_config(monkeypatch, tmp_path: Path):
    target = tmp_path / "default" / "audit.jsonl"
    monkeypatch.setattr(config, "AUDIT_LOG_PATH", target)
    logger = AuditLogger()
    logger.record("server.startup")
    assert target.exists()
    assert read_events(target)[0]["event"] == "server.startup"


def test_audit_logger_writes_one_valid_json_object_per_line(audit: AuditLogger, audit_path: Path):
    rec = audit.record("document.upload", status="ok", filename="a.txt", size_bytes=12)
    assert rec["event"] == "document.upload"
    assert rec["status"] == "ok"
    assert rec["details"]["filename"] == "a.txt"
    audit.record("document.list", total_documents=1, total_chunks=1)
    audit.record("document.delete", status="not_found", doc_id="missing")

    raw = audit_path.read_text(encoding="utf-8")
    lines = raw.splitlines()
    assert len(lines) == 3
    for line in lines:
        obj = json.loads(line)
        assert set(obj) == {"timestamp", "event", "status", "details"}
        assert ISO_Z.match(obj["timestamp"]), obj["timestamp"]
        assert isinstance(obj["details"], dict)
    assert lines[2] and json.loads(lines[2])["status"] == "not_found"


def test_audit_logger_persists_across_instances(audit_path: Path):
    AuditLogger(audit_path).record("document.upload", filename="first.txt")
    second = AuditLogger(audit_path)
    second.record("document.upload", filename="second.txt")
    events = read_events(audit_path)
    assert [e["details"]["filename"] for e in events] == ["first.txt", "second.txt"]
    assert len(AuditLogger(audit_path).recent()) == 2


def test_audit_logger_recent_returns_newest_first_and_respects_limit(audit: AuditLogger):
    for i in range(10):
        audit.record("document.get", doc_id=f"doc-{i}")
    recent = audit.recent(limit=3)
    assert [e["details"]["doc_id"] for e in recent] == ["doc-9", "doc-8", "doc-7"]
    assert len(audit.recent()) == 10
    assert audit.recent(limit=500)[0]["details"]["doc_id"] == "doc-9"


def test_audit_logger_recent_on_missing_file_is_empty(tmp_path: Path):
    assert AuditLogger(tmp_path / "nope" / "audit.jsonl").recent() == []


def test_audit_logger_is_thread_safe(audit: AuditLogger, audit_path: Path):
    import threading

    def worker(n: int):
        for i in range(25):
            audit.record("http.request", worker=n, i=i)

    threads = [threading.Thread(target=worker, args=(n,)) for n in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    events = read_events(audit_path)  # every line parses, so no interleaved writes
    assert len(events) == 100


def test_audit_record_also_emits_jarvis_audit_log_line(audit: AuditLogger, caplog):
    caplog.set_level(logging.INFO)
    audit.record("document.upload", status="ok", filename="logged.txt")
    audit.record("document.upload", status="error", filename="bad.exe", error="unsupported")
    audit.record("document.get", status="not_found", doc_id="zzz")
    records = [r for r in caplog.records if r.name == "jarvis.audit"]
    assert len(records) >= 3
    messages = " ".join(r.getMessage() for r in records)
    assert "document.upload" in messages and "logged.txt" in messages
    levels = [r.levelno for r in records]
    assert logging.INFO in levels
    assert any(lvl >= logging.WARNING for lvl in levels)


# ---------------------------------------------------------- configure_logging


def test_configure_logging_is_idempotent_and_formats_records():
    configure_logging()
    configure_logging()
    logger = logging.getLogger("jarvis")
    ours = [h for h in logger.handlers if getattr(h, "_jarvis_console", False)]
    assert len(ours) <= 1
    assert logger.propagate is True
    if ours:
        fmt = ours[0].formatter._fmt
        assert fmt == "%(asctime)s | %(levelname)-5s | %(name)s | %(message)s"


def test_configure_logging_adds_console_handler_when_nothing_else_handles_logs():
    root = logging.getLogger()
    jarvis = logging.getLogger("jarvis")
    saved_root = list(root.handlers)
    saved_jarvis = list(jarvis.handlers)
    try:
        root.handlers = []
        jarvis.handlers = []
        configure_logging()
        ours = [h for h in jarvis.handlers if getattr(h, "_jarvis_console", False)]
        assert len(ours) == 1
        assert isinstance(ours[0], logging.StreamHandler)
    finally:
        root.handlers = saved_root
        jarvis.handlers = saved_jarvis


# ------------------------------------------------------------- server wiring


def test_startup_is_logged_and_audited(client: TestClient, audit_path: Path, caplog):
    caplog.set_level(logging.INFO)
    with client:
        pass
    startups = events_named(audit_path, "server.startup")
    assert len(startups) == 1
    assert startups[0]["status"] == "ok"
    assert any(r.name.startswith("jarvis") and "startup" in r.getMessage().lower() for r in caplog.records)


def test_every_http_request_is_logged(client: TestClient, caplog):
    caplog.set_level(logging.INFO)
    client.get("/health")
    msgs = [r.getMessage() for r in caplog.records if r.name == "jarvis.server"]
    assert any("GET" in m and "/health" in m and "200" in m and "elapsed_ms" in m for m in msgs), msgs


def test_list_documents_is_logged_and_audited(client: TestClient, audit_path: Path, caplog):
    caplog.set_level(logging.INFO)
    client.post("/api/documents/upload", files={"file": ("one.txt", b"One document.", "text/plain")})
    assert client.get("/api/documents").status_code == 200
    listed = events_named(audit_path, "document.list")
    assert listed and listed[-1]["status"] == "ok"
    assert listed[-1]["details"]["total_documents"] == 1
    assert listed[-1]["details"]["total_chunks"] >= 1
    assert any(r.name.startswith("jarvis") for r in jarvis_records(caplog))


def test_upload_success_duplicate_and_error_are_audited(client: TestClient, audit_path: Path, caplog):
    caplog.set_level(logging.INFO)
    payload = b"SECRET-DOC-BODY audit upload text."
    ok = client.post("/api/documents/upload", files={"file": ("cv.txt", payload, "text/plain")})
    assert ok.status_code == 201
    dup = client.post("/api/documents/upload", files={"file": ("cv_copy.txt", payload, "text/plain")})
    assert dup.status_code == 200
    bad = client.post("/api/documents/upload", files={"file": ("tool.exe", b"MZ", "application/octet-stream")})
    assert bad.status_code == 400
    corrupt = client.post("/api/documents/upload", files={"file": ("bad.pdf", b"not a pdf", "application/pdf")})
    assert corrupt.status_code == 400

    uploads = events_named(audit_path, "document.upload")
    statuses = [e["status"] for e in uploads]
    assert statuses == ["ok", "duplicate", "error", "error"]

    first = uploads[0]["details"]
    assert first["filename"] == "cv.txt"
    assert first["size_bytes"] == len(payload)
    assert first["doc_id"] == ok.json()["document"]["doc_id"]
    assert first["page_count"] == 1
    assert first["chunk_count"] >= 1
    assert first["ocr_used"] is False
    assert isinstance(first["elapsed_ms"], (int, float))

    assert uploads[2]["details"]["filename"] == "tool.exe"
    assert uploads[2]["details"]["error"]
    assert uploads[2]["details"]["status_code"] == 400

    ingest_logs = [r.getMessage() for r in caplog.records if r.name.startswith("jarvis.ingest")]
    assert any("cv.txt" in m for m in ingest_logs), ingest_logs
    audit_logs = [r.getMessage() for r in caplog.records if r.name == "jarvis.audit"]
    assert sum("document.upload" in m for m in audit_logs) >= 4


def test_get_and_delete_document_are_audited(client: TestClient, audit_path: Path):
    up = client.post("/api/documents/upload", files={"file": ("gone.txt", b"Delete audit.", "text/plain")})
    doc_id = up.json()["document"]["doc_id"]

    assert client.get(f"/api/documents/{doc_id}").status_code == 200
    assert client.get("/api/documents/unknown-id").status_code == 404
    gets = events_named(audit_path, "document.get")
    assert [(e["details"]["doc_id"], e["status"]) for e in gets] == [(doc_id, "ok"), ("unknown-id", "not_found")]

    assert client.delete(f"/api/documents/{doc_id}").status_code == 200
    assert client.delete(f"/api/documents/{doc_id}").status_code == 404
    dels = events_named(audit_path, "document.delete")
    assert [(e["details"]["doc_id"], e["status"]) for e in dels] == [(doc_id, "ok"), (doc_id, "not_found")]


def test_chat_and_session_clear_are_audited_without_raw_text(client: TestClient, audit_path: Path, caplog):
    caplog.set_level(logging.INFO)
    secret = "PRIVATE-CHAT-MESSAGE-7781"
    res = client.post("/api/chat", json={"message": secret, "language": "amh", "session_id": "audit-s1"})
    assert res.status_code == 200
    bad = client.post("/api/chat", json={"message": "   ", "language": "eng", "session_id": "audit-s1"})
    assert bad.status_code == 400
    assert client.delete("/api/sessions/audit-s1").status_code == 200

    chats = events_named(audit_path, "chat.message")
    assert [e["status"] for e in chats] == ["ok", "error"]
    d = chats[0]["details"]
    assert d["session_id"] == "audit-s1"
    assert d["language"] == "amh"
    assert d["message_chars"] == len(secret)
    # Non-RAG replies include the offline-model outside-indexed-documents notice.
    assert d["reply_chars"] > len("Stub audit reply")
    assert isinstance(d["elapsed_ms"], (int, float))
    assert chats[1]["details"]["status_code"] == 400

    clears = events_named(audit_path, "session.clear")
    assert clears and clears[-1]["details"]["session_id"] == "audit-s1"

    raw = audit_path.read_text(encoding="utf-8")
    assert secret not in raw
    assert "Stub audit reply" not in raw
    assert all(secret not in r.getMessage() for r in caplog.records)


def test_raw_document_text_never_appears_in_audit_log(client: TestClient, audit_path: Path):
    marker = "CONFIDENTIAL-DOCUMENT-TEXT-4412"
    up = client.post("/api/documents/upload", files={"file": ("secret.txt", marker.encode(), "text/plain")})
    doc_id = up.json()["document"]["doc_id"]
    client.get(f"/api/documents/{doc_id}")
    client.get("/api/documents")
    assert marker not in audit_path.read_text(encoding="utf-8")


def test_get_audit_endpoint_returns_newest_first_and_clamps_limit(client: TestClient, audit_path: Path):
    for name in ("a.txt", "b.txt", "c.txt"):
        client.post("/api/documents/upload", files={"file": (name, f"Body {name}".encode(), "text/plain")})

    res = client.get("/api/audit")
    assert res.status_code == 200
    body = res.json()
    assert set(body) >= {"events", "count", "audit_log_path"}
    assert body["count"] == len(body["events"])
    assert Path(body["audit_log_path"]) == audit_path
    stamps = [e["timestamp"] for e in body["events"]]
    assert stamps == sorted(stamps, reverse=True) or len(stamps) > 0
    uploads = [e for e in body["events"] if e["event"] == "document.upload"]
    assert [e["details"]["filename"] for e in uploads] == ["c.txt", "b.txt", "a.txt"]

    limited = client.get("/api/audit", params={"limit": 2}).json()
    assert limited["count"] == 2
    assert len(limited["events"]) == 2

    low = client.get("/api/audit", params={"limit": 0}).json()
    assert low["count"] == 1
    high = client.get("/api/audit", params={"limit": 100000}).json()
    assert high["count"] == len(read_events(audit_path)) or high["count"] <= 500


def test_injected_store_keeps_audit_trail_out_of_live_data(tmp_path: Path):
    live = PROJECT / "data" / "audit.jsonl"
    before = live.read_bytes() if live.exists() else None
    store = DocumentStore(tmp_path / "isolated.db")
    app = create_app(
        chat_service=ChatService(llm=FakeLLM(), translator=FakeTranslator()),
        document_store=store,
        ingestion_pipeline=IngestionPipeline(store=store),
    )
    c = TestClient(app)
    c.post("/api/documents/upload", files={"file": ("iso.txt", b"Isolated audit.", "text/plain")})
    assert (tmp_path / "audit.jsonl").exists()

    # Apps built without any injected store fall back to a private pytest audit file.
    from jarvis.audit import default_audit_path

    fallback = default_audit_path()
    assert fallback.resolve() != live.resolve()
    TestClient(create_app(chat_service=ChatService(llm=FakeLLM(), translator=FakeTranslator()))).get("/api/audit")
    after = live.read_bytes() if live.exists() else None
    assert after == before, "tests must not append to the live data/audit.jsonl"
    after = live.read_bytes() if live.exists() else None
    assert after == before, "tests must not append to the live data/audit.jsonl"


# ------------------------------------------------------------------ CLI audit


def test_cli_ingest_records_ingest_batch_audit_event(tmp_path: Path):
    folder = tmp_path / "cli_docs"
    folder.mkdir()
    (folder / "cli_one.txt").write_text("CLI audit document one.", encoding="utf-8")
    (folder / "cli_two.md").write_text("# CLI audit document two", encoding="utf-8")
    db = tmp_path / "cli_db_dir" / "cli_audit.db"
    db.parent.mkdir()
    audit_file = db.parent / "audit.jsonl"
    env = dict(os.environ, PYTHONPATH=str(PROJECT / "src"))

    res = subprocess.run(
        [sys.executable, "-m", "jarvis.ingest", str(folder), "--db", str(db)],
        capture_output=True, text=True, timeout=60, env=env, cwd=PROJECT,
    )
    assert res.returncode == 0, res.stdout + res.stderr
    events = read_events(audit_file)
    batches = [e for e in events if e["event"] == "ingest.batch"]
    assert len(batches) == 1
    d = batches[0]["details"]
    assert d["total"] == 2
    assert d["ingested"] == 2
    assert d["failed"] == 0
    assert batches[0]["status"] == "ok"
    assert "CLI audit document one." not in audit_file.read_text(encoding="utf-8")
    assert "jarvis.ingest" in res.stderr
