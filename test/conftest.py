# -*- coding: utf-8 -*-
"""Shared pytest setup for the Offline JARVIS tests.

- Keeps Hugging Face / Transformers fully offline.
- Defines the project paths.
- Missing prerequisites (model folders, Ollama, packages) make tests FAIL
  with a clear message; nothing is skipped.
"""
import os
from pathlib import Path

# Must be set before transformers is imported anywhere.
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import pytest  # noqa: E402

PROJECT = Path(__file__).resolve().parents[1]
MODELS = PROJECT / "models"
SAMPLES = PROJECT / "samples"
DATA = PROJECT / "data"

FONT_CANDIDATES = [
    Path("/usr/share/fonts/truetype/freefont/FreeSerif.ttf"),
    Path("/usr/share/fonts/opentype/unifont/unifont.otf"),
]


@pytest.fixture(scope="session")
def project_dir() -> Path:
    return PROJECT


@pytest.fixture(scope="session")
def samples_dir() -> Path:
    SAMPLES.mkdir(parents=True, exist_ok=True)
    return SAMPLES


@pytest.fixture(scope="session")
def amharic_font() -> Path:
    """A font that can draw Ethiopic text; fails if none is installed."""
    for f in FONT_CANDIDATES:
        if f.exists():
            return f
    pytest.fail("No Amharic-capable font found. Install fonts-freefont-ttf or fonts-unifont.")
