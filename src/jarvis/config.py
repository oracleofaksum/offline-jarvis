"""Project configuration for Offline JARVIS.

Four supported languages only: English (eng), Amharic (amh),
Afaan Oromo (orm) and Tigrinya (tir).
"""
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = PROJECT_ROOT / "models"
DATA_DIR = Path(os.environ.get("JARVIS_DATA_DIR", str(PROJECT_ROOT / "data")))
DB_PATH = DATA_DIR / "jarvis.db"
LANCEDB_DIR = DATA_DIR / "lancedb"
LANCEDB_TABLE = "jarvis_chunks"
AUDIT_LOG_PATH = DATA_DIR / "audit.jsonl"
STATIC_DIR = Path(__file__).resolve().parent / "static"

SUPPORTED_LANGUAGES = ("eng", "amh", "orm", "tir")

LANGUAGE_LABELS = {
    "eng": "English",
    "amh": "አማርኛ",
    "orm": "Afaan Oromo",
    "tir": "ትግርኛ",
}

# Target-language prefixes understood by models/ethio-five-from-en.
OPUS_PREFIXES = {
    "amh": ">>amh<<",
    "orm": ">>orm<<",
    "tir": ">>tir<<",
}

TRANSLATOR_TO_EN_DIR = MODELS_DIR / "ethio-five-to-en"
TRANSLATOR_FROM_EN_DIR = MODELS_DIR / "ethio-five-from-en"
WHISPER_MODEL_DIR = Path(os.environ.get("JARVIS_WHISPER_MODEL_DIR", str(MODELS_DIR / "whisper-tiny")))

OLLAMA_URL = "http://127.0.0.1:11434"
DEFAULT_MODEL = "llama3.2:3b"

SERVER_HOST = "127.0.0.1"
SERVER_PORT = 8000

MAX_HISTORY_TURNS = 10

ENCODER_DIM = 384
RAG_TOP_K = 3
RAG_MIN_RELEVANCE = 0.18

SECURITY_BLOCK_INJECTION = True
SECURITY_REDACT_PII = True
MAX_UPLOAD_BYTES = 25 * 1024 * 1024
MAX_MESSAGE_CHARS = 8000

ALLOW_TOOLS = os.environ.get("JARVIS_ALLOW_TOOLS", "").strip().lower() in ("1", "true", "yes", "on")
ALLOW_HARDWARE_SERIAL = os.environ.get("JARVIS_ALLOW_HARDWARE_SERIAL", "").strip().lower() in (
    "1",
    "true",
    "yes",
    "on",
)
ARDUINO_PORT = os.environ.get("JARVIS_ARDUINO_PORT", "").strip()
ARDUINO_BAUDRATE = int(os.environ.get("JARVIS_ARDUINO_BAUDRATE", "9600"))


def is_supported_language(code) -> bool:
    """True only for exactly one of the four supported language codes."""
    return isinstance(code, str) and code in SUPPORTED_LANGUAGES


def enforce_offline_env() -> None:
    """Force Hugging Face / Transformers into offline mode (no downloads)."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
