"""Red-then-Green tests for 4-language UI localization (eng, amh, orm, tir)."""
from __future__ import annotations

from pathlib import Path
import re
import subprocess

from fastapi.testclient import TestClient

from jarvis.i18n import SUPPORTED_UI_LANGUAGES, get_all_ui_strings, get_ui_strings
from jarvis.server import create_app

PROJECT = Path(__file__).resolve().parents[1]
INDEX_HTML = PROJECT / "src" / "jarvis" / "static" / "index.html"

REQUIRED_KEYS = {
    "header_subtitle",
    "offline_badge",
    "language_label",
    "new_chat",
    "doc_library_title",
    "upload_btn",
    "summarize_btn",
    "delete_btn",
    "tools_drawer_title",
    "mcp_tools_heading",
    "scheduled_tasks_heading",
    "arduino_heading",
    "empty_greeting",
    "empty_prompt",
    "input_placeholder",
    "send_btn",
    "input_hint",
    "mic_start",
    "mic_stop",
    "speak_btn",
    "voice_status_heading",
    "voice_limitation_notice",
}

GEEZ_RE = re.compile(r"[\u1200-\u137f]")


def test_supported_ui_languages_strictly_four():
    assert SUPPORTED_UI_LANGUAGES == ("eng", "amh", "orm", "tir")
    assert "som" not in SUPPORTED_UI_LANGUAGES
    assert "aar" not in SUPPORTED_UI_LANGUAGES


def test_all_language_bundles_have_identical_nonempty_keys():
    bundles = get_all_ui_strings()
    assert set(bundles.keys()) == {"eng", "amh", "orm", "tir"}
    eng_keys = set(bundles["eng"].keys())
    assert REQUIRED_KEYS <= eng_keys
    for lang, catalog in bundles.items():
        assert set(catalog.keys()) == eng_keys, f"Key mismatch for {lang}"
        for k, v in catalog.items():
            assert isinstance(v, str) and v.strip(), f"Empty string for {lang}.{k}"
            assert "\u2014" not in v, f"Em-dash found in {lang}.{k}"


def test_native_scripts_for_geez_and_latin_languages():
    amh = get_ui_strings("amh")
    tir = get_ui_strings("tir")
    orm = get_ui_strings("orm")
    eng = get_ui_strings("eng")

    assert GEEZ_RE.search(amh["empty_greeting"]), "Amharic should use Ge'ez script"
    assert GEEZ_RE.search(tir["empty_greeting"]), "Tigrinya should use Ge'ez script"
    assert not GEEZ_RE.search(eng["empty_greeting"])
    assert not GEEZ_RE.search(orm["empty_greeting"])
    assert orm["send_btn"] != eng["send_btn"]
    assert orm["doc_library_title"] != eng["doc_library_title"]


def test_api_i18n_endpoints():
    app = create_app()
    client = TestClient(app)

    r_all = client.get("/api/i18n")
    assert r_all.status_code == 200
    body = r_all.json()
    assert body["languages"] == ["eng", "amh", "orm", "tir"]
    assert set(body["bundles"].keys()) == {"eng", "amh", "orm", "tir"}

    for code in ("eng", "amh", "orm", "tir"):
        r = client.get(f"/api/i18n/{code}")
        assert r.status_code == 200
        b = r.json()
        assert b["language"] == code
        assert REQUIRED_KEYS <= set(b["strings"].keys())

    r_bad = client.get("/api/i18n/som")
    assert r_bad.status_code == 400


def test_index_html_i18n_and_voice_controls_and_hygiene():
    html = INDEX_HTML.read_text(encoding="utf-8")
    assert "data-i18n=" in html
    assert "/api/i18n" in html
    assert 'id="micBtn"' in html
    assert "/api/voice/transcribe" in html
    assert "/api/voice/synthesize" in html
    assert "/api/voice/status" in html
    assert "\u2014" not in html
    assert not re.search(r"https?://", html), "External URL found in index.html"

    scripts = re.findall(r"<script[^>]*>(.*?)</script>", html, flags=re.S)
    assert scripts, "No inline script found"
    proc = subprocess.run(
        ["node", "--check", "-"],
        input="\n".join(scripts),
        text=True,
        capture_output=True,
    )
    assert proc.returncode == 0, proc.stderr

