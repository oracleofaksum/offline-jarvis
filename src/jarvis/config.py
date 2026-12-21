"""Project configuration for Offline JARVIS.

Four supported languages only: English (eng), Amharic (amh),
Afaan Oromo (orm) and Tigrinya (tir). Somali and Afar are not supported.
"""
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = PROJECT_ROOT / "models"
DATA_DIR = PROJECT_ROOT / "data"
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

OLLAMA_URL = "http://127.0.0.1:11434"
DEFAULT_MODEL = "llama3.2:3b"

SERVER_HOST = "127.0.0.1"
SERVER_PORT = 8000

MAX_HISTORY_TURNS = 10


def is_supported_language(code) -> bool:
    """True only for exactly one of the four supported language codes."""
    return isinstance(code, str) and code in SUPPORTED_LANGUAGES


def enforce_offline_env() -> None:
    """Force Hugging Face / Transformers into offline mode (no downloads)."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
