# -*- coding: utf-8 -*-
"""Document ingestion, normalization, OCR fallback, SQLite registry, and batch tests.

Run from the project folder with the venv active:
    pytest test/test_ingestion.py -v
"""
import io
import resource
from pathlib import Path

import pytest
from PIL import Image, ImageDraw, ImageFont

from jarvis.ingest import (
    BatchReport,
    CorruptFileError,
    DocumentChunk,
    DocumentStore,
    IngestionPipeline,
    PageContent,
    UnsupportedFormatError,
    chunk_pages,
    normalize_text,
)


def _pdf_escape(s: str) -> str:
    return s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def make_multipage_pdf_bytes(pages_lines: list[list[str]]) -> bytes:
    """Build a valid multi-page PDF with Helvetica text layers (no extra deps)."""
    # Object 1: Catalog
    # Object 2: Pages
    # Object 3: Font (Helvetica)
    # For each page i (0-based):
    #   page_obj_id = 4 + 2*i
    #   content_obj_id = 5 + 2*i
    num_pages = len(pages_lines)
    kid_refs = " ".join(f"{4 + 2 * i} 0 R" for i in range(num_pages))
    objects: list[bytes] = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        f"<< /Type /Pages /Kids [{kid_refs}] /Count {num_pages} >>".encode("ascii"),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
    ]
    for i, lines in enumerate(pages_lines):
        content_id = 5 + 2 * i
        ops = ["BT", "/F1 18 Tf", "72 740 Td", "26 TL"]
        for idx, line in enumerate(lines):
            if idx:
                ops.append("T*")
            ops.append(f"({_pdf_escape(line)}) Tj")
        ops.append("ET")
        stream = "\n".join(ops).encode("latin-1")
        page_obj = (
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {content_id} 0 R >>"
        ).encode("ascii")
        content_obj = (
            b"<< /Length " + str(len(stream)).encode("ascii") + b" >>\nstream\n" + stream + b"\nendstream"
        )
        objects.append(page_obj)
        objects.append(content_obj)

    out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets: list[int] = []
    for n, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{n} 0 obj\n".encode("ascii") + body + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n".encode("ascii")
    out += b"0000000000 65535 f \n"
    for off in offsets:
        out += f"{off:010d} 00000 n \n".encode("ascii")
    out += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode("ascii")
    return bytes(out)


def render_text_image(lines: list[str], font_path: Path, size: int = 34) -> Image.Image:
    """Render clean dark text on a white canvas for reliable offline OCR tests."""
    font = ImageFont.truetype(str(font_path), size)
    img = Image.new("RGB", (1100, max(260, 80 + 64 * len(lines))), "white")
    draw = ImageDraw.Draw(img)
    y = 40
    for line in lines:
        draw.text((40, y), line, fill="black", font=font)
        y += 64
    return img


@pytest.fixture
def store(tmp_path: Path) -> DocumentStore:
    return DocumentStore(tmp_path / "jarvis.db")


@pytest.fixture
def pipeline(store: DocumentStore) -> IngestionPipeline:
    return IngestionPipeline(store=store)


def test_ingest_plain_text_utf8_and_amharic(pipeline: IngestionPipeline, store: DocumentStore):
    content = "Offline JARVIS note.\nሰላም፣ እንደምን አደሩ? ዛሬ ስብሰባ አለ።\n".encode("utf-8")
    res = pipeline.ingest_bytes("notes_amh.txt", content)
    assert res.status == "ingested"
    assert res.document is not None
    assert res.document.filename == "notes_amh.txt"
    assert res.document.content_type == "text/plain"
    assert res.document.page_count == 1
    assert res.document.ocr_used is False
    assert res.document.chunk_count >= 1

    chunks = store.get_chunks(res.document.doc_id)
    assert len(chunks) == res.document.chunk_count
    assert chunks[0].page_number == 1
    assert chunks[0].filename == "notes_amh.txt"
    assert "ሰላም" in chunks[0].text
    assert "Offline JARVIS note." in chunks[0].text


def test_ingest_markdown(pipeline: IngestionPipeline, store: DocumentStore):
    md = "# Quarterly Report\n\nRevenue increased by 18 percent in Q3.\n\n- Item one\n- Item two\n"
    res = pipeline.ingest_bytes("report.md", md.encode("utf-8"))
    assert res.status == "ingested"
    assert res.document is not None
    assert res.document.content_type == "text/markdown"
    assert res.document.page_count == 1
    assert res.document.ocr_used is False
    chunks = store.get_chunks(res.document.doc_id)
    assert chunks[0].page_number == 1
    assert "Quarterly Report" in chunks[0].text
    assert "Revenue increased by 18 percent" in chunks[0].text


def test_ingest_multipage_text_pdf_preserves_page_numbers(pipeline: IngestionPipeline, store: DocumentStore):
    pdf_bytes = make_multipage_pdf_bytes([
        ["Page One Alpha", "Executive summary of the local archive."],
        ["Page Two Beta", "Technical specification and hardware limits."],
        ["Page Three Gamma", "Appendix with budget and schedule."],
    ])
    res = pipeline.ingest_bytes("manual.pdf", pdf_bytes)
    assert res.status == "ingested"
    assert res.document is not None
    assert res.document.page_count == 3
    assert res.document.ocr_used is False

    chunks = store.get_chunks(res.document.doc_id)
    pages_seen = {c.page_number for c in chunks}
    assert pages_seen == {1, 2, 3}
    by_page = {c.page_number: c.text for c in chunks}
    assert "Page One Alpha" in by_page[1]
    assert "Page Two Beta" in by_page[2]
    assert "Page Three Gamma" in by_page[3]
    for c in chunks:
        assert c.filename == "manual.pdf"


def test_ingest_scanned_pdf_triggers_ocr_fallback(
    pipeline: IngestionPipeline, store: DocumentStore, amharic_font: Path
):
    img1 = render_text_image(["Scanned Page One", "Offline archive test"], amharic_font)
    img2 = render_text_image(["Scanned Page Two", "Addis Ababa meeting"], amharic_font)
    buf = io.BytesIO()
    img1.save(buf, format="PDF", save_all=True, append_images=[img2], resolution=150.0)

    res = pipeline.ingest_bytes("scanned_two_pages.pdf", buf.getvalue())
    assert res.status == "ingested"
    assert res.document is not None
    assert res.document.page_count == 2
    assert res.document.ocr_used is True

    chunks = store.get_chunks(res.document.doc_id)
    by_page = {c.page_number: c.text for c in chunks}
    assert set(by_page.keys()) == {1, 2}
    assert "Page One" in by_page[1]
    assert "Page Two" in by_page[2]


def test_ingest_png_image_mixed_english_amharic(
    pipeline: IngestionPipeline, store: DocumentStore, amharic_font: Path
):
    img = render_text_image(["Offline JARVIS image note", "ሰላም አዲስ አበባ"], amharic_font)
    buf = io.BytesIO()
    img.save(buf, format="PNG")

    res = pipeline.ingest_bytes("mixed_note.png", buf.getvalue())
    assert res.status == "ingested"
    assert res.document is not None
    assert res.document.page_count == 1
    assert res.document.ocr_used is True
    assert res.document.content_type == "image/png"

    chunks = store.get_chunks(res.document.doc_id)
    assert len(chunks) >= 1
    assert chunks[0].page_number == 1
    assert "Offline JARVIS" in chunks[0].text
    assert "ሰላም" in chunks[0].text


def test_ingest_jpg_image(pipeline: IngestionPipeline, store: DocumentStore, amharic_font: Path):
    img = render_text_image(["Receipt number 4021", "Total amount 500 birr"], amharic_font)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=95)

    res = pipeline.ingest_bytes("receipt.jpg", buf.getvalue())
    assert res.status == "ingested"
    assert res.document is not None
    assert res.document.ocr_used is True
    assert res.document.content_type == "image/jpeg"
    chunks = store.get_chunks(res.document.doc_id)
    assert "4021" in chunks[0].text


def test_normalize_ethiopic_punctuation_and_whitespace():
    raw = "  ሰላም፡እንደምን  አደሩ፡፡\r\n\r\n\r\nዛሬ   ስብሰባ ፣ አለ ፤  ነገ   እንገናኝ ።  "
    norm = normalize_text(raw)
    assert "፡፡" not in norm
    assert "፡" not in norm
    assert "ሰላም እንደምን አደሩ።" in norm
    assert "ስብሰባ፣ አለ፤ ነገ እንገናኝ።" in norm
    assert "\r" not in norm
    assert "\n\n\n" not in norm


def test_chunk_pages_splits_long_page_with_overlap():
    words = [f"word{i:03d}" for i in range(250)]
    long_text = " ".join(words)
    pages = [PageContent(page_number=2, text=long_text, ocr_used=False)]
    chunks = chunk_pages(pages, filename="long.pdf", chunk_size=300, chunk_overlap=60)
    assert len(chunks) >= 5
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
    for c in chunks:
        assert isinstance(c, DocumentChunk)
        assert c.filename == "long.pdf"
        assert c.page_number == 2
        assert len(c.text) <= 300
    # Verify overlap: tail words of chunk 0 appear at start of chunk 1
    tail_word = chunks[0].text.split()[-1]
    assert tail_word in chunks[1].text


def test_chunk_pages_never_merges_across_pages():
    pages = [
        PageContent(page_number=1, text="Alpha page content only."),
        PageContent(page_number=2, text="Beta page content only."),
        PageContent(page_number=3, text="Gamma page content only."),
    ]
    chunks = chunk_pages(pages, filename="three.pdf", chunk_size=1000, chunk_overlap=100)
    assert len(chunks) == 3
    assert [c.page_number for c in chunks] == [1, 2, 3]
    assert "Beta" not in chunks[0].text
    assert "Alpha" not in chunks[1].text
    assert "Gamma" not in chunks[1].text


def test_chunk_pages_invalid_params_raise():
    pages = [PageContent(page_number=1, text="Some text")]
    with pytest.raises(ValueError):
        chunk_pages(pages, filename="a.txt", chunk_size=0, chunk_overlap=0)
    with pytest.raises(ValueError):
        chunk_pages(pages, filename="a.txt", chunk_size=100, chunk_overlap=100)
    with pytest.raises(ValueError):
        chunk_pages(pages, filename="a.txt", chunk_size=100, chunk_overlap=-5)


def test_duplicate_detection_by_sha256(pipeline: IngestionPipeline, store: DocumentStore):
    payload = b"Unique document content for deduplication test."
    first = pipeline.ingest_bytes("doc_v1.txt", payload)
    second = pipeline.ingest_bytes("doc_copy.txt", payload)
    assert first.status == "ingested"
    assert second.status == "duplicate"
    assert first.document is not None and second.document is not None
    assert second.document.doc_id == first.document.doc_id
    assert store.count_documents() == 1
    assert store.count_chunks() == first.document.chunk_count


def test_corrupt_pdf_raises(pipeline: IngestionPipeline):
    with pytest.raises(CorruptFileError):
        pipeline.ingest_bytes("broken.pdf", b"%PDF-1.4 this is not a valid pdf stream!!!")


def test_corrupt_image_raises(pipeline: IngestionPipeline):
    with pytest.raises(CorruptFileError):
        pipeline.ingest_bytes("broken.png", b"not actually a png image")


def test_unsupported_extension_raises(pipeline: IngestionPipeline):
    with pytest.raises(UnsupportedFormatError):
        pipeline.ingest_bytes("malware.exe", b"MZ fake binary")


def test_empty_file_raises(pipeline: IngestionPipeline):
    with pytest.raises(CorruptFileError):
        pipeline.ingest_bytes("empty.txt", b"")


def test_whitespace_only_text_raises(pipeline: IngestionPipeline):
    with pytest.raises(CorruptFileError):
        pipeline.ingest_bytes("blank.txt", b"   \n\t  \n ")


def test_store_persistence_and_crud(tmp_path: Path):
    db_path = tmp_path / "persist.db"
    store1 = DocumentStore(db_path)
    pipe1 = IngestionPipeline(store=store1)
    r1 = pipe1.ingest_bytes("alpha.txt", b"Alpha document body.")
    r2 = pipe1.ingest_bytes("beta.md", b"# Beta\n\nBeta document body.")
    assert r1.document is not None and r2.document is not None

    # Reopen from disk to confirm SQLite persistence
    store2 = DocumentStore(db_path)
    assert store2.count_documents() == 2
    assert store2.count_chunks() == 2
    docs = store2.list_documents()
    assert {d.filename for d in docs} == {"alpha.txt", "beta.md"}

    fetched = store2.get_document(r1.document.doc_id)
    assert fetched is not None
    assert fetched.filename == "alpha.txt"
    assert len(store2.get_chunks(r1.document.doc_id)) == 1

    assert store2.delete_document(r1.document.doc_id) is True
    assert store2.delete_document(r1.document.doc_id) is False
    assert store2.get_document(r1.document.doc_id) is None
    assert store2.get_chunks(r1.document.doc_id) == []
    assert store2.count_documents() == 1
    assert store2.count_chunks() == 1


def test_batch_ingestion_fault_tolerance(tmp_path: Path, pipeline: IngestionPipeline, store: DocumentStore):
    f1 = tmp_path / "good1.txt"
    f1.write_text("First valid document.", encoding="utf-8")
    f2 = tmp_path / "good2.md"
    f2.write_text("# Second\n\nValid markdown document.", encoding="utf-8")
    f_dup = tmp_path / "dup.txt"
    f_dup.write_text("First valid document.", encoding="utf-8")
    f_bad_pdf = tmp_path / "corrupt.pdf"
    f_bad_pdf.write_bytes(b"corrupt pdf bytes")
    f_unsup = tmp_path / "program.exe"
    f_unsup.write_bytes(b"MZ binary")

    report = pipeline.ingest_batch([f1, f2, f_dup, f_bad_pdf, f_unsup])
    assert isinstance(report, BatchReport)
    assert report.total == 5
    assert report.ingested == 2
    assert report.skipped_duplicates == 1
    assert report.failed == 2
    assert report.total_chunks == 2
    assert report.elapsed_seconds >= 0
    assert store.count_documents() == 2


def test_ingest_directory(tmp_path: Path, pipeline: IngestionPipeline, store: DocumentStore):
    docs_dir = tmp_path / "inbox"
    docs_dir.mkdir()
    (docs_dir / "a.txt").write_text("Document A content.", encoding="utf-8")
    (docs_dir / "b.md").write_text("Document B content.", encoding="utf-8")
    report = pipeline.ingest_directory(docs_dir)
    assert report.total == 2
    assert report.ingested == 2
    assert report.failed == 0
    assert store.count_documents() == 2


CORPUS_DIR = Path(__file__).resolve().parents[1] / "samples" / "corpus_200"
SUPPORTED_CORPUS_EXTS = {".txt", ".md", ".pdf", ".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".tif", ".webp"}


def _corpus_files() -> list[Path]:
    assert CORPUS_DIR.is_dir(), f"Developer corpus missing: {CORPUS_DIR}"
    return sorted(p for p in CORPUS_DIR.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_CORPUS_EXTS)


def test_developer_corpus_has_exactly_200_supported_files():
    files = _corpus_files()
    assert len(files) == 200
    exts = [f.suffix.lower() for f in files]
    assert exts.count(".pdf") == 40
    assert exts.count(".md") == 80
    assert exts.count(".txt") == 80
    total_bytes = sum(f.stat().st_size for f in files)
    assert total_bytes < 1024 * 1024, f"corpus too large: {total_bytes} bytes"
    # Every file must have distinct content so SHA-256 deduplication does not skip any.
    import hashlib

    digests = {hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    assert len(digests) == 200


def test_developer_corpus_gitignore_tracks_corpus_but_not_db(project_dir: Path):
    import subprocess

    corpus_file = sorted(CORPUS_DIR.glob("*.pdf"))[0]
    tracked = subprocess.run(
        ["git", "check-ignore", "-q", str(corpus_file.relative_to(project_dir))],
        cwd=project_dir,
    )
    assert tracked.returncode == 1, "samples/corpus_200 must not be gitignored"
    db = subprocess.run(["git", "check-ignore", "-q", "data/jarvis.db"], cwd=project_dir)
    assert db.returncode == 0, "data/jarvis.db must stay gitignored"
    scratch = subprocess.run(["git", "check-ignore", "-q", "samples/text_layer.pdf"], cwd=project_dir)
    assert scratch.returncode == 0, "test-generated scratch samples must stay gitignored"


def test_200_document_batch_ingestion(store: DocumentStore):
    import pypdfium2 as pdfium

    files = _corpus_files()
    assert len(files) == 200

    # Expected page counts straight from each PDF, so page metadata can be checked exactly.
    expected_pages: dict[str, int] = {}
    for f in files:
        if f.suffix.lower() == ".pdf":
            doc = pdfium.PdfDocument(str(f))
            expected_pages[f.name] = len(doc)
            doc.close()
            assert expected_pages[f.name] in (2, 3)
        else:
            expected_pages[f.name] = 1

    pipeline = IngestionPipeline(store=store)
    report = pipeline.ingest_directory(CORPUS_DIR)

    assert report.total == 200
    assert report.ingested == 200
    assert report.skipped_duplicates == 0
    assert report.failed == 0
    assert store.count_documents() == 200
    assert report.total_chunks >= sum(expected_pages.values())
    assert store.count_chunks() == report.total_chunks

    all_docs = store.list_documents()
    assert len(all_docs) == 200
    assert {d.filename for d in all_docs} == {f.name for f in files}
    for doc in all_docs:
        chunks = store.get_chunks(doc.doc_id)
        assert len(chunks) == doc.chunk_count
        pages = expected_pages[doc.filename]
        assert doc.page_count == pages
        assert {c.page_number for c in chunks} == set(range(1, pages + 1))
        for c in chunks:
            assert c.filename == doc.filename

    # Re-ingesting the same corpus reports every file as a duplicate.
    again = pipeline.ingest_directory(CORPUS_DIR)
    assert again.skipped_duplicates == 200
    assert again.ingested == 0
    assert store.count_documents() == 200

    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    assert rss_mb < 8192.0, f"RSS exceeded 8 GB budget: {rss_mb:.1f} MB"


def test_cli_ingest_folder_and_summary(tmp_path: Path):
    import subprocess
    import sys

    db = tmp_path / "cli.db"
    cmd = [sys.executable, "-m", "jarvis.ingest", str(CORPUS_DIR), "--db", str(db)]
    first = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    assert first.returncode == 0, first.stdout + first.stderr
    out = first.stdout
    assert "Ingested: 200" in out
    assert "Duplicates: 0" in out
    assert "Failed: 0" in out
    assert "Chunks:" in out
    assert "Elapsed:" in out

    store = DocumentStore(db)
    assert store.count_documents() == 200

    second = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    assert second.returncode == 0, second.stdout + second.stderr
    assert "Ingested: 0" in second.stdout
    assert "Duplicates: 200" in second.stdout
    assert store.count_documents() == 200


def test_cli_reports_failures_and_missing_path(tmp_path: Path):
    import subprocess
    import sys

    folder = tmp_path / "mixed"
    folder.mkdir()
    (folder / "good.txt").write_text("A valid CLI document.", encoding="utf-8")
    (folder / "bad.exe").write_bytes(b"MZ binary")
    db = tmp_path / "cli_mixed.db"

    res = subprocess.run(
        [sys.executable, "-m", "jarvis.ingest", str(folder), "--db", str(db)],
        capture_output=True, text=True, timeout=60,
    )
    assert res.returncode == 1
    assert "Ingested: 1" in res.stdout
    assert "Failed: 1" in res.stdout
    assert DocumentStore(db).count_documents() == 1

    missing = subprocess.run(
        [sys.executable, "-m", "jarvis.ingest", str(tmp_path / "nope"), "--db", str(db)],
        capture_output=True, text=True, timeout=60,
    )
    assert missing.returncode == 2
    assert "not found" in (missing.stdout + missing.stderr).lower()
