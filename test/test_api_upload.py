# -*- coding: utf-8 -*-
"""HTTP API tests for document upload, listing, inspection, deletion, and UI controls.

Run from the project folder with the venv active:
    pytest test/test_api_upload.py -v
"""
import io
import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from jarvis.chat import ChatService
from jarvis.ingest import DocumentStore, IngestionPipeline
from jarvis.server import create_app
from test_ingestion import make_multipage_pdf_bytes, render_text_image


class FakeLLM:
    def chat(self, messages, temperature=0.2):
        return "Stub reply"


class FakeTranslator:
    def to_english(self, text, lang):
        return text

    def from_english(self, text, lang):
        return text


@pytest.fixture
def doc_store(tmp_path: Path) -> DocumentStore:
    return DocumentStore(tmp_path / "api_docs.db")


@pytest.fixture
def client(doc_store: DocumentStore) -> TestClient:
    service = ChatService(llm=FakeLLM(), translator=FakeTranslator())
    pipeline = IngestionPipeline(store=doc_store)
    app = create_app(
        chat_service=service,
        document_store=doc_store,
        ingestion_pipeline=pipeline,
    )
    return TestClient(app)


def test_list_documents_empty_initially(client: TestClient):
    res = client.get("/api/documents")
    assert res.status_code == 200
    body = res.json()
    assert body["documents"] == []
    assert body["total_documents"] == 0
    assert body["total_chunks"] == 0


def test_upload_txt_document(client: TestClient):
    res = client.post(
        "/api/documents/upload",
        files={"file": ("brief.txt", "Offline brief.\nሰላም ዓለም።".encode("utf-8"), "text/plain")},
    )
    assert res.status_code == 201
    body = res.json()
    assert body["status"] == "ingested"
    assert body["duplicate"] is False
    doc = body["document"]
    assert doc["filename"] == "brief.txt"
    assert doc["content_type"] == "text/plain"
    assert doc["page_count"] == 1
    assert doc["chunk_count"] >= 1
    assert doc["ocr_used"] is False
    assert doc["size_bytes"] > 0
    assert doc["ingested_at"]
    assert doc["doc_id"]

    listing = client.get("/api/documents").json()
    assert listing["total_documents"] == 1
    assert listing["total_chunks"] == doc["chunk_count"]
    assert listing["documents"][0]["doc_id"] == doc["doc_id"]


def test_upload_markdown_document(client: TestClient):
    res = client.post(
        "/api/documents/upload",
        files={"file": ("guide.md", b"# Local Guide\n\nStep one: stay offline.", "text/markdown")},
    )
    assert res.status_code == 201
    doc = res.json()["document"]
    assert doc["filename"] == "guide.md"
    assert doc["content_type"] == "text/markdown"
    assert doc["page_count"] == 1


def test_upload_multipage_pdf_document(client: TestClient):
    pdf_bytes = make_multipage_pdf_bytes([
        ["Uploaded PDF Page 1", "First page details."],
        ["Uploaded PDF Page 2", "Second page details."],
    ])
    res = client.post(
        "/api/documents/upload",
        files={"file": ("contract.pdf", pdf_bytes, "application/pdf")},
    )
    assert res.status_code == 201
    doc = res.json()["document"]
    assert doc["filename"] == "contract.pdf"
    assert doc["page_count"] == 2
    assert doc["chunk_count"] >= 2
    assert doc["ocr_used"] is False


def test_upload_png_image_document(client: TestClient, amharic_font: Path):
    img = render_text_image(["Uploaded PNG note", "Invoice 8812"], amharic_font)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    res = client.post(
        "/api/documents/upload",
        files={"file": ("invoice.png", buf.getvalue(), "image/png")},
    )
    assert res.status_code == 201
    doc = res.json()["document"]
    assert doc["filename"] == "invoice.png"
    assert doc["ocr_used"] is True
    assert doc["page_count"] == 1


def test_upload_duplicate_returns_duplicate_flag_without_duplicating(client: TestClient):
    payload = b"Identical uploaded file bytes."
    r1 = client.post("/api/documents/upload", files={"file": ("a.txt", payload, "text/plain")})
    r2 = client.post("/api/documents/upload", files={"file": ("b.txt", payload, "text/plain")})
    assert r1.status_code == 201
    assert r2.status_code == 200
    b2 = r2.json()
    assert b2["status"] == "duplicate"
    assert b2["duplicate"] is True
    assert b2["document"]["doc_id"] == r1.json()["document"]["doc_id"]
    assert client.get("/api/documents").json()["total_documents"] == 1


def test_upload_unsupported_extension_returns_400(client: TestClient):
    res = client.post(
        "/api/documents/upload",
        files={"file": ("script.exe", b"MZ binary", "application/octet-stream")},
    )
    assert res.status_code == 400
    assert "detail" in res.json()


def test_upload_corrupt_pdf_returns_400(client: TestClient):
    res = client.post(
        "/api/documents/upload",
        files={"file": ("bad.pdf", b"not a real pdf", "application/pdf")},
    )
    assert res.status_code == 400
    assert "detail" in res.json()


def test_upload_empty_file_returns_400(client: TestClient):
    res = client.post(
        "/api/documents/upload",
        files={"file": ("empty.txt", b"", "text/plain")},
    )
    assert res.status_code == 400
    assert "detail" in res.json()


def test_get_document_detail_and_chunks_with_page_numbers(client: TestClient):
    pdf_bytes = make_multipage_pdf_bytes([
        ["Chapter One", "Opening paragraph."],
        ["Chapter Two", "Closing paragraph."],
    ])
    up = client.post("/api/documents/upload", files={"file": ("book.pdf", pdf_bytes, "application/pdf")})
    doc_id = up.json()["document"]["doc_id"]

    res = client.get(f"/api/documents/{doc_id}")
    assert res.status_code == 200
    body = res.json()
    assert body["document"]["doc_id"] == doc_id
    assert body["document"]["filename"] == "book.pdf"
    chunks = body["chunks"]
    assert len(chunks) >= 2
    assert {c["page_number"] for c in chunks} == {1, 2}
    assert any("Chapter One" in c["text"] and c["page_number"] == 1 for c in chunks)
    assert any("Chapter Two" in c["text"] and c["page_number"] == 2 for c in chunks)


def test_get_document_unknown_id_returns_404(client: TestClient):
    res = client.get("/api/documents/nonexistent-id")
    assert res.status_code == 404


def test_delete_document_and_cascade(client: TestClient):
    up = client.post("/api/documents/upload", files={"file": ("temp.txt", b"Delete me soon.", "text/plain")})
    doc_id = up.json()["document"]["doc_id"]

    del_res = client.delete(f"/api/documents/{doc_id}")
    assert del_res.status_code == 200
    assert del_res.json()["deleted"] is True
    assert del_res.json()["doc_id"] == doc_id

    assert client.get(f"/api/documents/{doc_id}").status_code == 404
    listing = client.get("/api/documents").json()
    assert listing["total_documents"] == 0
    assert listing["total_chunks"] == 0


def test_delete_document_unknown_id_returns_404(client: TestClient):
    res = client.delete("/api/documents/missing-doc")
    assert res.status_code == 404


def test_health_includes_indexed_documents_count(client: TestClient):
    h0 = client.get("/health").json()
    assert h0["status"] == "ok"
    assert h0["offline"] is True
    assert h0["indexed_documents"] == 0

    client.post("/api/documents/upload", files={"file": ("one.txt", b"First doc.", "text/plain")})
    h1 = client.get("/health").json()
    assert h1["indexed_documents"] == 1


def test_index_ui_has_upload_controls_and_zero_external_urls(client: TestClient):
    html = client.get("/").text
    assert not re.search(r"https?://", html, re.IGNORECASE), "external http(s) URL found in UI"
    assert not re.search(r"//(cdn|fonts|unpkg|ajax)\.", html, re.IGNORECASE)
    assert "@import" not in html
    assert 'type="file"' in html
    assert "/api/documents" in html



def test_index_ui_script_tags_are_literal_and_javascript_parses(client: TestClient, tmp_path: Path):
    import shutil
    import subprocess

    html = client.get("/").text
    assert r"<\/script>" not in html, "escaped closing script tag found; browsers will not execute the UI script"
    assert r"<\/" not in html, "stray escaped slash found in index.html"
    opens = re.findall(r"<script(?:\s[^>]*)?>", html, flags=re.IGNORECASE)
    closes = re.findall(r"<\/script\s*>", html, flags=re.IGNORECASE)
    assert len(opens) >= 1
    assert len(opens) == len(closes), r"every <script> must have a literal <\/script>"
    assert html.rstrip().lower().endswith("</html>")
    tail = html[html.lower().rfind("</script"):]
    assert "</body>" in tail.lower()

    scripts = re.findall(r"<script(?:\s[^>]*)?>(.*?)<\/script\s*>", html, flags=re.IGNORECASE | re.DOTALL)
    node = shutil.which("node")
    for i, js in enumerate(scripts):
        assert js.strip(), "script block is empty"
        if node:
            js_file = tmp_path / f"ui_script_{i}.js"
            js_file.write_text(js, encoding="utf-8")
            res = subprocess.run([node, "--check", str(js_file)], capture_output=True, text=True)
            assert res.returncode == 0, res.stderr


def test_index_ui_document_list_is_scrollable_and_shows_clear_status(client: TestClient):
    html = client.get("/").text
    css = re.search(r"#docList\s*\{([^}]*)\}", html)
    assert css, "#docList style rule missing"
    rule = css.group(1)
    assert "max-height" in rule and "overflow-y" in rule, "document list must scroll when 200 documents are indexed"
    assert "documents indexed locally" in html or "indexed locally" in html
    for marker in ("Ingesting ", "Indexed ", "Already indexed: ", "Error "):
        assert marker in html, f"upload status text missing: {marker}"
    assert "refreshDocuments()" in html


def test_ui_document_library_is_collapsible_drawer(client):
    html = client.get("/").text
    assert '<details id="docDrawer">' in html
    assert '<details id="docDrawer" open' not in html
    assert 'id="docSummary"' in html
    assert 'id="docList"' in html
    assert 'id="docFile"' in html
    assert 'id="uploadBtn"' in html
