# -*- coding: utf-8 -*-
"""Phase 1 config tests: four supported languages, offline flags, paths.

Run from the project folder with the venv active:
    pytest test/test_config.py -v
"""
import os
from pathlib import Path

import pytest

from jarvis import config


def test_supported_languages_are_exactly_four():
    assert config.SUPPORTED_LANGUAGES == ("eng", "amh", "orm", "tir")


@pytest.mark.parametrize("code", ["eng", "amh", "orm", "tir"])
def test_is_supported_language_accepts_four(code):
    assert config.is_supported_language(code) is True


@pytest.mark.parametrize("code", ["som", "aar", "fra", "", "EN", "am", "xx", None, 5])
def test_is_supported_language_rejects_others(code):
    assert config.is_supported_language(code) is False


def test_removed_languages_not_supported():
    assert "som" not in config.SUPPORTED_LANGUAGES
    assert "aar" not in config.SUPPORTED_LANGUAGES


def test_language_labels_cover_four_languages():
    assert set(config.LANGUAGE_LABELS) == set(config.SUPPORTED_LANGUAGES)
    assert all(isinstance(v, str) and v for v in config.LANGUAGE_LABELS.values())


def test_opus_prefixes_for_translated_languages():
    assert config.OPUS_PREFIXES["amh"] == ">>amh<<"
    assert config.OPUS_PREFIXES["orm"] == ">>orm<<"
    assert config.OPUS_PREFIXES["tir"] == ">>tir<<"
    assert "som" not in config.OPUS_PREFIXES
    assert "aar" not in config.OPUS_PREFIXES


def test_enforce_offline_env_sets_flags(monkeypatch):
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.delenv("TRANSFORMERS_OFFLINE", raising=False)
    config.enforce_offline_env()
    assert os.environ["HF_HUB_OFFLINE"] == "1"
    assert os.environ["TRANSFORMERS_OFFLINE"] == "1"


def test_enforce_offline_env_overrides_disabled_flags(monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "0")
    config.enforce_offline_env()
    assert os.environ["HF_HUB_OFFLINE"] == "1"
    assert os.environ["TRANSFORMERS_OFFLINE"] == "1"


def test_offline_env_already_active_in_tests():
    # conftest.py sets these before anything imports transformers.
    assert os.environ.get("HF_HUB_OFFLINE") == "1"
    assert os.environ.get("TRANSFORMERS_OFFLINE") == "1"


def test_project_paths():
    assert isinstance(config.PROJECT_ROOT, Path)
    assert config.PROJECT_ROOT == Path(__file__).resolve().parents[1]
    assert config.MODELS_DIR == config.PROJECT_ROOT / "models"
    assert config.DATA_DIR == config.PROJECT_ROOT / "data"
    assert (config.MODELS_DIR / "ethio-five-to-en").is_dir()
    assert (config.MODELS_DIR / "ethio-five-from-en").is_dir()


def test_ollama_defaults_are_local():
    assert config.OLLAMA_URL == "http://127.0.0.1:11434"
    assert config.DEFAULT_MODEL == "llama3.2:3b"
