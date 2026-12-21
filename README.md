# Offline JARVIS

**AI for everyone. Internet not required.**

Offline JARVIS is an open-source, 100% offline, CPU-only AI assistant designed to run on modest hardware (8 GB RAM, 10 GB storage target, no GPU, no cloud APIs, and no paid tokens). It runs locally on Linux with four supported languages: **English (`eng`)**, **Amharic (`amh`)**, **Afaan Oromo (`orm`)**, and **Tigrinya (`tir`)**.

Once the local models are installed, nothing is sent to the internet.

---

## Vision

Offline JARVIS is built to become an open-source platform, not just a single-purpose application.

An Ethiopian school should be able to install it on one computer, load educational knowledge packs from a USB drive, and give students access to a private AI tutor without paying for internet access or per-token API fees. The same stack can serve rural communities, libraries, universities, and households.

AI should not be a privilege reserved for people who can afford constant connectivity and expensive subscriptions.

---

## MVP Capabilities

| Module | MVP Functionality | Current Status |
| --- | --- | --- |
| **AI Engine** | Local Meta Llama (`llama3.2:3b`, Q4_K_M) inference via Ollama on CPU | Implemented |
| **Chat Interface** | Zero-dependency offline web UI served locally on `127.0.0.1:8000` | Implemented |
| **Offline Core** | `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, zero external links or CDNs | Implemented |
| **Localization** | Four supported languages: English, Amharic, Afaan Oromo, Tigrinya | Core translation implemented; full UI strings planned |
| **Multimodal Input** | Text, Markdown, PDF (text-layer and scanned OCR), image OCR, page-aware chunking, SQLite registry, 200-doc batch pipeline | Implemented |
| **Advanced RAG** | Hybrid retrieval (SQLite BM25 + LanceDB vector search + retrieval encoder + RRF + relevance ranker) | Implemented |
| **Citations** | Verifiable inline `[filename, p. N]` references, collapsible Sources drawer, and PDF summarization | Implemented |
| **Security** | Prompt injection defense (direct blocking + indirect document excerpt sanitization), offline PII redaction, and permission/path boundaries | Implemented |
| **MCP** | Local Model Context Protocol tool integration | Planned |
| **Automation** | Scheduled and recurring local tasks | Planned |
| **Hardware** | Arduino serial communication for local sensor data | Planned |
| **Voice** | Offline speech recognition (STT) and speech synthesis (TTS) | Planned |
| **TDD** | Automated tests designed before implementation | Active (246 passing; MVP target: 200+ met) |

---

## Target Demo Scenarios

1. Upload 200 documents and ask questions across the entire local knowledge base.
2. Ask questions in Amharic, Afaan Oromo, Tigrinya, and English.
3. Ask JARVIS to summarize a PDF and cite the exact page number.
4. Test malicious prompt instructions embedded inside uploaded documents.
5. Schedule and trigger an automated local recurring task.
6. Ask JARVIS to read live sensor data from an Arduino over serial.
7. Interact using voice (speech-to-text and text-to-speech) without internet.
8. Disconnect the internet completely and demonstrate that every core workflow still works.

---

## MVP Success Criteria

- 200 documents successfully ingested and indexed locally.
- 200 automated tests passing.
- All core modules integrated behind the local interface.
- Four-language interface and AI workflows (English, Amharic, Afaan Oromo, Tigrinya).
- Offline voice interaction (STT + TTS).
- Zero paid API tokens or external cloud calls.
- Full core functionality verified with internet disconnected.
- Fits within an **8 GB RAM / 10 GB storage** hardware target.

---

## Tech Stack & Resource Footprint

| Component | Details |
| --- | --- |
| **OS & Runtime** | Linux (WSL Ubuntu), Python 3.14, PyTorch (CPU), Hugging Face Transformers |
| **Local LLM** | Ollama (`127.0.0.1:11434`) + `llama3.2:3b` (Q4_K_M, ~2.0 GB, 131K context) |
| **Offline Translation** | Local Helsinki-NLP OPUS Bible-trained Marian models (`models/ethio-five-to-en` and `models/ethio-five-from-en`) using `>>amh<<`, `>>orm<<`, `>>tir<<` |
| **OCR & PDF** | Tesseract OCR (`amh+eng`), `pytesseract`, `pypdfium2`, Pillow, OpenCV |
| **Document Registry & Vector Store** | Local SQLite WAL document/chunk registry (`data/jarvis.db`) and embedded LanceDB (`data/lancedb`), pandas, PyArrow |
| **Web Server & UI** | FastAPI, Uvicorn, and a single self-contained offline HTML/CSS/JS interface |
| **Testing** | Native `pytest` (`testpaths = test`, `pythonpath = src`) |

**Measured Footprint (Current Build):**
- Project directory (`/root/offline-jarvis`): **3.7 GB** (`.venv` 1.9 GB, local translators 1.8 GB)
- Ollama model (`llama3.2:3b`): **1.9 GB**
- **Total storage:** **~5.6 GB** (well within the 10 GB target)
- **Memory:** Fits comfortably inside an **8 GB RAM** CPU-only environment (~2.4 GB server RSS when translators are loaded)

---

## Project Layout

```text
/root/offline-jarvis
├── src/
│   └── jarvis/
│       ├── __init__.py
│       ├── config.py          # 4-language config, offline flags, paths, Ollama defaults
│       ├── llm.py             # Local Ollama HTTP client (stdlib) and RAM reporting
│       ├── translator.py      # Lazy-loaded offline OPUS Marian translator wrapper
│       ├── audit.py           # Structured server logging and persistent JSONL audit trail
│       ├── chat.py            # ChatService: language routing and per-session history
│       ├── server.py          # FastAPI app serving the UI, chat API, and document API
│       ├── ingest/
│       │   ├── __init__.py    # Public ingestion exports
│       │   ├── normalize.py   # Ethiopic punctuation/whitespace cleanup and page-aware chunker
│       │   ├── parsers.py     # .txt, .md, multi-page/scanned PDF, and image OCR parsers
│       │   ├── store.py       # SQLite WAL document and chunk registry with SHA-256 deduplication
│       │   ├── pipeline.py    # Single-file, byte-payload, and fault-tolerant batch ingestion
│       │   └── __main__.py    # CLI: python -m jarvis.ingest <file-or-folder> [--db PATH]
│       └── static/
│           └── index.html     # Self-contained offline chat and document library UI (zero external links)
├── test/                      # Native pytest suite (176 passing tests)
├── data/                      # Local SQLite registry (data/jarvis.db), audit trail (data/audit.jsonl), and LanceDB (data/lancedb)
├── models/                    # Local offline translator models
├── samples/                   # Test-generated images and PDFs (ignored by Git)
│   └── corpus_200/            # 200-document developer corpus tracked by Git (40 PDFs, 80 Markdown, 80 text)
├── scripts/
│   └── generate_corpus.py     # Deterministic generator for samples/corpus_200
├── docs/                      # Project notes
├── pyproject.toml             # Package metadata, dependencies, and CLI entry point
├── pytest.ini                 # Pytest configuration
├── README.md
└── .gitignore
```

---

## Quick Start

Everything below runs 100% offline once the one-time installation downloads are complete.

### 1. Install system OCR, Ollama, and Llama 3.2 3B

Install Tesseract OCR (with the Amharic language pack) and Ollama on Ubuntu / WSL:

```bash
sudo apt update
sudo apt install -y tesseract-ocr tesseract-ocr-amh

# Install Ollama
curl -fsSL https://ollama.com/install.sh | sh

# Pull the local Llama 3.2 3B model (~2.0 GB, one-time download)
ollama pull llama3.2:3b

# Verify Ollama is running on 127.0.0.1:11434 and the model is installed
systemctl status ollama
ollama list
```

### 2. Install Python dependencies

Create and activate a Python virtual environment, then install Offline JARVIS from `pyproject.toml`:

```bash
cd /root/offline-jarvis
python3 -m venv .venv
source .venv/bin/activate

# On CPU-only machines, install CPU PyTorch first to avoid downloading CUDA wheels:
pip install torch --index-url https://download.pytorch.org/whl/cpu

# Install Offline JARVIS and dev/test dependencies in editable mode:
pip install -e ".[dev]"
```

### 3. Download the offline translator models (one-time setup)

Offline JARVIS translates Amharic (`amh`), Afaan Oromo (`orm`), and Tigrinya (`tir`) locally using two MarianMT models stored under `models/`. Download them once while online:

```bash
export HF_HOME=/root/offline-jarvis/models/hf-cache

python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download(
    "Helsinki-NLP/opus-mt-tc-bible-big-afa-en",
    local_dir="/root/offline-jarvis/models/ethio-five-to-en",
    ignore_patterns=["pytorch_model.bin"],
)
snapshot_download(
    "Helsinki-NLP/opus-mt-tc-bible-big-deu_eng_fra_por_spa-afa",
    local_dir="/root/offline-jarvis/models/ethio-five-from-en",
    ignore_patterns=["pytorch_model.bin"],
)
PY

```

After these models and `llama3.2:3b` are saved locally, you can disconnect from the internet. Offline JARVIS sets `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1` automatically so it never reaches out to the network at runtime.

### 4. Launch the offline chat interface


```bash
uvicorn jarvis.server:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000` in your browser. The interface is a single self-contained HTML file with no external CDNs, fonts, or scripts, so it works with your internet connection disabled. Stop the server with `Ctrl+C`.

### Local API Endpoints

| Endpoint | Method | Purpose |
| --- | --- | --- |
| `/` | `GET` | Serves the self-contained offline chat and document library UI |
| `/health` | `GET` | Returns offline status, active security status, supported languages, Ollama health, model, available RAM, and indexed document count |
| `/api/chat` | `POST` | Sends a message in `eng`, `amh`, `orm`, or `tir` (`use_rag`: `auto`, `always`, `never`) with prompt injection defense and PII redaction; returns grounded replies, verified `citations`, `security` metadata, and latency/RAM metrics |
| `/api/sessions/{session_id}` | `DELETE` | Clears conversation history for a session |
| `/api/documents` | `GET` | Lists all ingested documents with metadata and total document/chunk counts |
| `/api/documents/upload` | `POST` | Uploads and ingests `.txt`, `.md`, `.pdf`, or image files with SHA-256 deduplication |
| `/api/documents/{doc_id}` | `GET` | Returns metadata and page-numbered chunks for a single document |
| `/api/documents/{doc_id}/summarize` | `POST` | Summarizes all pages of an indexed document with verified `[filename, p. N]` citations |
| `/api/documents/{doc_id}` | `DELETE` | Deletes a document from SQLite and removes its vectors from LanceDB |
| `/api/audit?limit=50` | `GET` | Returns the newest audit trail events first (`limit` is clamped to 1..500) with the audit log path |
| `/api/security/status` | `GET` | Returns active permission policy, injection blocking, PII redaction settings, and size limits |
| `/api/security/scan` | `POST` | Scans text for prompt injection patterns and returns a PII-redacted preview with findings |

### Developer Corpus, UI Upload, and Command-Line Ingestion

The repository includes a 200-document developer corpus in `samples/corpus_200/` so anyone can test document ingestion out of the box:

| File type | Count | Contents |
| --- | --- | --- |
| `.pdf` | 40 | Multi-page knowledge manuals (20 with 2 pages, 20 with 3 pages) with a text layer and page-specific reference codes |
| `.md` | 80 | Structured notes on offline AI, Arduino sensors, solar and off-grid systems, agriculture, health basics, and Ethiopian geography and history |
| `.txt` | 80 | Plain-text notes in English, Amharic, Afaan Oromo, and Tigrinya |

The corpus is about 170 KB and is generated deterministically by `scripts/generate_corpus.py` (standard library only), so re-running the generator reproduces identical files.

**Option A: Upload from the web UI**

1. Start the server with `offline-jarvis` and open `http://127.0.0.1:8000`.
2. Use the **Document Library** file picker to select files from `samples/corpus_200/` (`.txt`, `.md`, `.pdf`, or images) and click **Upload**.
3. Each uploaded file is parsed, normalized, chunked with exact page numbers, deduplicated by SHA-256 hash, and added to the Document Library immediately.
4. After the upload, the status line reports the result (`Indexed ...`, `Already indexed: ...`, or `Error ...`), and the document list, the `N documents indexed locally` summary, and the `Docs: N` badge refresh automatically. With all 200 documents indexed, the list scrolls inside the Document Library panel.
5. If the page was open before an update, reload it with `Ctrl+F5` so the browser fetches the latest `index.html`.

**Option B: Batch-ingest all 200 documents from the command line**

```bash
python -m jarvis.ingest samples/corpus_200
python -m jarvis.ingest path/to/document.pdf --db /path/to/jarvis.db
python -m jarvis.ingest samples/corpus_200 --recursive
```

The command prints a summary with total, ingested, duplicates, failed, chunks, and elapsed time. It writes to `data/jarvis.db` by default (override with `--db` or the `JARVIS_DATA_DIR` environment variable), skips duplicates by SHA-256 content hash, and exits with code 1 if any file failed or code 2 if the path does not exist. After ingesting the corpus, the Document Library in the web UI lists all 200 indexed documents.

### Sample Verification Questions (200-Document Corpus)

Ask these four questions directly in the chat UI (or via `POST /api/chat`) to verify end-to-end hybrid retrieval (SQLite BM25 + LanceDB dense vectors + relevance ranker) and verified `[filename, p. N]` citations against `samples/corpus_200/`:

1. **Multi-page PDF (`samples/corpus_200/pdf_001.pdf`, page 2):** What is the reference code and reference value for Local Language Models, and roughly how much weight storage does a quantized 3B model need on CPU?
   - Expected fact: Reference code `DOC-001-P2`, reference value `103 units`, about `2 GB` of weights.
2. **Multi-page PDF (`samples/corpus_200/pdf_025.pdf`, page 2):** What is the reference value for `DOC-025-P2`, and why does SHA-256 make duplicate detection simple?
   - Expected fact: `271 units`; SHA-256 produces a 256-bit fingerprint where identical files always produce the same hash.
3. **Markdown note (`samples/corpus_200/md_010.md`, page 1):** In note `MD-010`, what does a relevance ranker do, and what related off-grid topic is paired with it?
   - Expected fact: A relevance ranker scores candidate passages returned by retrieval and reorders them so the most relevant evidence is read first; the related topic is Energy Efficient Lighting (LED lamps powered by a small solar kit).
4. **Amharic text note (`samples/corpus_200/txt_002.txt`, page 1):** In `TXT-002`, where does an offline assistant store documents, and what does the Document Ingestion section say is recorded with each chunk?
   - Expected fact: Only on the local computer with no internet required (`በአካባቢው ኮምፒውተር ላይ ብቻ`, `ኢንተርኔት አያስፈልግም`); Document Ingestion records the source filename with each chunk.

---

## Testing (TDD)

All tests enforce `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`. Missing prerequisites fail explicitly rather than silently skipping.

```bash
pytest -m "not slow" -v                # Run the fast unit and API suite
pytest -v                              # Run the full suite (including live models)
pytest -v -s                           # Run with diagnostic output
pytest test/test_ingestion.py -v       # Run multimodal ingestion and 200-doc batch tests
pytest test/test_pipeline.py -v -s     # Run the end-to-end Amharic pipeline test
```

### Server Logging and Audit Trail

Every change ships with automated tests and with server logging plus an audit trail entry.

- **Console logging:** the `jarvis` logger hierarchy (`jarvis.server`, `jarvis.ingest`, `jarvis.rag`, `jarvis.chat`, `jarvis.security`, `jarvis.audit`) writes timestamped lines straight to the Uvicorn terminal in the format `%(asctime)s | %(levelname)-5s | %(name)s | %(message)s`. Every HTTP request is logged with its method, path, status code, and elapsed milliseconds, and ingestion logs each file as ingested, duplicate, or failed.
- **Audit trail:** `src/jarvis/audit.py` appends one JSON object per line to `data/audit.jsonl` (inside `JARVIS_DATA_DIR` when that variable is set). Each record has `timestamp` (UTC, ISO-8601 with `Z`), `event`, `status` (`ok`, `duplicate`, `error`, `not_found`, `partial`, `blocked`, or `denied`), and a compact `details` object. Every record is also mirrored to the terminal through `jarvis.audit`.
- **Recorded events:** `server.startup`, `chat.message` (with `citation_count`), `rag.retrieve`, `rag.summarize`, `session.clear`, `document.list`, `document.upload`, `document.get`, `document.delete`, and `ingest.batch` (from `python -m jarvis.ingest`), `security.injection_blocked`, `security.document_sanitized`, `security.pii_redacted`, `security.permission_denied`, and `security.scan`.
- **Privacy:** only metadata is stored, such as filename, document id, byte size, page and chunk counts, OCR flag, language, session id, character counts, status codes, and timings. Raw document content and raw chat message text are never written.
- **Reading the trail:** call `GET /api/audit?limit=50`, or open `data/audit.jsonl` directly. The file lives under `data/`, which is ignored by Git.

Example terminal output:

```text
2026-12-21 08:57:51,733 | INFO  | jarvis.audit | audit server.startup status=ok indexed_documents=200 audit_log_path=/root/offline-jarvis/data/audit.jsonl model=llama3.2:3b
2026-12-21 08:57:51,783 | INFO  | jarvis.audit | audit document.list status=ok total_documents=200 total_chunks=260
2026-12-21 08:57:51,788 | INFO  | jarvis.server | GET /api/documents status=200 elapsed_ms=12.44
```

### Verified Test Suite (`246 passed, 0 failed, 4 warnings`)

| Test File | Cases | Coverage |
| --- | --- | --- |
| `test/test_chat_service.py` | 30 | Language routing, session history caps, error handling, live English and Amharic Q&A |
| `test/test_config.py` | 22 | Four-language enforcement, offline env flags, paths, Ollama defaults |
| `test/test_ingestion.py` | 24 | `.txt`/`.md`/multi-page PDF/scanned PDF OCR/image OCR, Ethiopic normalization, page-aware chunking, SHA-256 dedup, SQLite CRUD, `samples/corpus_200` contents and Git tracking, 200-document batch, `python -m jarvis.ingest` CLI |
| `test/test_api_chat.py` | 18 | `/health`, offline UI zero-external-link check, `/api/chat`, session reset, HTTP 503 handling |
| `test/test_api_upload.py` | 17 | `/api/documents*` upload/list/detail/delete, duplicate handling, error codes, `/health` document count, offline UI upload controls, literal script tags with `node --check` syntax validation, scrollable document list |
| `test/test_audit_logging.py` | 22 | `AuditLogger` JSONL writes, persistence, newest-first `recent`, thread safety, `configure_logging`, request logging, audit records for chat, sessions, and document endpoints, `GET /api/audit` ordering and limit clamping, privacy checks, CLI `ingest.batch` record, test isolation from the live audit log |
| `test/test_retrieval.py` | 13 | Offline CPU retrieval encoder, Unicode tokenizer, LanceDB vector store CRUD/sync, 200-doc corpus indexing, BM25 + RRF + relevance ranker, Recall@5/MRR across 4 languages, all 4 README questions at rank #1, `rag.retrieve` audit logging |
| `test/test_citations.py` | 17 | Grounded prompt builder, inline citation extraction/verification, hallucinated-citation stripping, refusal handling, `ChatService` RAG modes (`auto`/`always`/`never`), translation citation preservation, `/api/chat` citations + audit count, upload/delete LanceDB sync, UI Sources drawer & Summarize controls |
| `test/test_security_injection.py` | 20 | Direct prompt injection blocking, indirect document sanitization, untrusted excerpt framing, benign query non-blocking, privacy-safe audit events |
| `test/test_security_pii.py` | 9 | Offline PII redaction (emails, international + Ethiopian phones, Luhn cards, SSN/TIN/Fayda IDs, API keys/tokens, IPs), zero corpus false positives, audit privacy |
| `test/test_security_permissions.py` | 7 | PermissionPolicy defaults, HTTP 403 enforcement, path traversal/symlink confinement, filename sanitization, upload/message limits, `/api/security/status`, `/api/security/scan`, UI security badge |
| `test/test_summarize.py` | 4 | Multi-page PDF summarization with verified `[filename, p. N]` citations, hallucinated-page stripping, `/api/documents/{doc_id}/summarize` (200/404/503), `rag.summarize` audit logging |
| `test/test_translator.py` | 11 | Two-way translation and script checks for Amharic, Afaan Oromo, and Tigrinya |
| `test/test_pipeline.py` | 9 | End-to-end Amharic pipeline: scanned page OCR -> translate -> LanceDB -> Llama 3.2 3B -> Amharic reply |
| `test/test_ocr_pdf.py` | 8 | Text-layer PDF extraction (`pypdfium2`) and scanned PDF OCR (`amh+eng`) |
| `test/test_ocr_image.py` | 5 | Mixed English/Amharic image OCR with Ethiopic punctuation normalization (`፡፡` -> `።`) |
| `test/test_lancedb.py` | 5 | Embedded LanceDB rows, vector search, language filters, and disk persistence |
| `test/test_llama.py` | 5 | Local Ollama model listing, ~3B parameter check, generation, arithmetic, RAM reporting |

*(All 4 warnings are the harmless `Recommended: pip install sacremoses.` notice from Transformers.)*

---

## Known Limitations

- **Translation quality on short inputs and proper names:** The open-source OPUS translators are Bible-trained. English and Amharic work well for straightforward Q&A, while short Afaan Oromo and Tigrinya greetings and modern Ethiopian personal names can be mistranslated.
- **`sacremoses` warning:** Transformers emits a harmless suggestion to install `sacremoses` when loading Marian tokenizers.

---

## Open Source & Contributing

Offline JARVIS is developed in the open with a strict test-first workflow. Issues, benchmarks, language-quality improvements, and pull requests are welcome once the repository is published.
