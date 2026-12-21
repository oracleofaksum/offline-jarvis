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
| **Multimodal Input** | Text, PDF (text-layer and scanned), and image OCR ingestion | Core OCR verified; 200-doc batch pipeline planned |
| **Advanced RAG** | Hybrid retrieval (BM25 + retrieval encoder + relevance ranker) | Embedded LanceDB + single-page pipeline verified; full hybrid RAG planned |
| **Citations** | Verifiable source references with filename and exact page number | Planned |
| **Security** | Prompt injection defense, PII redaction, and permission controls | Planned |
| **MCP** | Local Model Context Protocol tool integration | Planned |
| **Automation** | Scheduled and recurring local tasks | Planned |
| **Hardware** | Arduino serial communication for local sensor data | Planned |
| **Voice** | Offline speech recognition (STT) and speech synthesis (TTS) | Planned |
| **TDD** | Automated tests designed before implementation | Active (113 passing; MVP target: 200+) |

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
| **Vector Store** | Embedded LanceDB on local disk (`data/lancedb`), pandas, PyArrow |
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
│       ├── chat.py            # ChatService: language routing and per-session history
│       ├── server.py          # FastAPI app serving the UI and local chat API
│       └── static/
│           └── index.html     # Self-contained offline chat UI (zero external links)
├── test/                      # Native pytest suite (113 passing tests)
├── data/                      # Local LanceDB storage (data/lancedb)
├── models/                    # Local offline translator models
├── samples/                   # Test-generated images and PDFs
├── docs/                      # Project notes
├── pyproject.toml             # Package metadata, dependencies, and CLI entry point
├── pytest.ini                 # Pytest configuration
├── README.md
└── .gitignore
```

---

## Quick Start

### 1. Install dependencies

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

Verify Ollama is running locally (it runs as a systemd service on `127.0.0.1:11434`):

```bash
systemctl status ollama
ollama list
```

### 2. Launch the offline chat interface

```bash
offline-jarvis
```

Or run Uvicorn directly:

```bash
uvicorn jarvis.server:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000` in your browser. The interface is a single self-contained HTML file with no external CDNs, fonts, or scripts, so it works with your internet connection disabled. Stop the server with `Ctrl+C`.

### Local API Endpoints

| Endpoint | Method | Purpose |
| --- | --- | --- |
| `/` | `GET` | Serves the self-contained offline chat UI |
| `/health` | `GET` | Returns offline status, supported languages, Ollama health, model, and available RAM |
| `/api/chat` | `POST` | Sends a message in `eng`, `amh`, `orm`, or `tir` with session history and returns latency/RAM metrics |
| `/api/sessions/{session_id}` | `DELETE` | Clears conversation history for a session |

---

## Testing (TDD)

All tests enforce `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`. Missing prerequisites fail explicitly rather than silently skipping.

```bash
pytest -v                              # Run the full suite
pytest -v -s                           # Run with diagnostic output
pytest test/test_pipeline.py -v -s     # Run the end-to-end Amharic pipeline test
pytest -v -k "amh"                     # Filter tests by keyword
```

### Verified Test Suite (`113 passed, 0 failed, 4 warnings`)

| Test File | Cases | Coverage |
| --- | --- | --- |
| `test/test_config.py` | 22 | Four-language enforcement, offline env flags, paths, Ollama defaults |
| `test/test_chat_service.py` | 30 | Language routing, session history caps, error handling, live English and Amharic Q&A |
| `test/test_api_chat.py` | 18 | `/health`, offline UI zero-external-link check, `/api/chat`, session reset, HTTP 503 handling |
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
- **Document RAG not yet wired into live chat:** The current chat interface answers directly from Llama 3.2 3B; batch document upload, hybrid retrieval, and inline page citations are under active development.
- **`sacremoses` warning:** Transformers emits a harmless suggestion to install `sacremoses` when loading Marian tokenizers.

---

## Open Source & Contributing

Offline JARVIS is developed in the open with a strict test-first workflow. Issues, benchmarks, language-quality improvements, and pull requests are welcome once the repository is published.
