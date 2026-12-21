# -*- coding: utf-8 -*-
"""Phase 1 HTTP API and offline chat UI tests (FastAPI TestClient).

Run from the project folder with the venv active:
    pytest test/test_api_chat.py -v
"""
import re

import pytest
from fastapi.testclient import TestClient

from jarvis.chat import ChatService
from jarvis.server import create_app

LANGS = ["eng", "amh", "orm", "tir"]


class FakeLLM:
    def __init__(self):
        self.calls = []

    def chat(self, messages, temperature=0.2):
        self.calls.append([dict(m) for m in messages])
        return "Answer number " + str(len(self.calls))


class FakeTranslator:
    def to_english(self, text, lang):
        return f"EN[{lang}] {text}"

    def from_english(self, text, lang):
        return f"{lang.upper()}<<{text}>>"


@pytest.fixture
def llm():
    return FakeLLM()


@pytest.fixture
def service(llm):
    return ChatService(llm=llm, translator=FakeTranslator())


@pytest.fixture
def client(service):
    return TestClient(create_app(chat_service=service))


def test_health(client):
    res = client.get("/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert body["offline"] is True
    assert body["languages"] == LANGS
    assert body["model"] == "llama3.2:3b"
    assert isinstance(body["ollama_ok"], bool)
    assert body["ram_available_mb"] > 0


def test_index_serves_offline_chat_ui(client):
    res = client.get("/")
    assert res.status_code == 200
    assert "text/html" in res.headers["content-type"]
    html = res.text
    assert "<html" in html.lower()
    for code in LANGS:
        assert f'value="{code}"' in html, f"language option {code} missing"
    assert "JARVIS" in html


def test_index_has_no_external_urls(client):
    html = client.get("/").text
    assert not re.search(r"https?://", html, re.IGNORECASE), "external http(s) URL found in UI"
    assert not re.search(r"//(cdn|fonts|unpkg|ajax)\.", html, re.IGNORECASE)
    assert "@import" not in html


def test_chat_english(client):
    res = client.post("/api/chat", json={"message": "Hello", "language": "eng", "session_id": "api1"})
    assert res.status_code == 200
    body = res.json()
    assert body["reply"] == "Answer number 1"
    assert body["language"] == "eng"
    assert body["session_id"] == "api1"
    assert body["elapsed_ms"] >= 0
    assert body["ram_available_mb"] > 0


def test_chat_defaults(client):
    res = client.post("/api/chat", json={"message": "Hello"})
    assert res.status_code == 200
    body = res.json()
    assert body["language"] == "eng"
    assert body["session_id"] == "default"


@pytest.mark.parametrize("lang", ["amh", "orm", "tir"])
def test_chat_translated_languages(client, lang):
    res = client.post("/api/chat", json={"message": "question", "language": lang})
    assert res.status_code == 200
    body = res.json()
    assert body["language"] == lang
    assert body["reply"] == f"{lang.upper()}<<Answer number 1>>"


def test_chat_preserves_session_history(client, llm):
    client.post("/api/chat", json={"message": "My name is Heyab.", "session_id": "hist"})
    res = client.post("/api/chat", json={"message": "What is my name?", "session_id": "hist"})
    assert res.status_code == 200
    assert "My name is Heyab." in [m["content"] for m in llm.calls[1]]


@pytest.mark.parametrize("lang", ["som", "aar", "fra"])
def test_chat_rejects_unsupported_language(client, lang):
    res = client.post("/api/chat", json={"message": "Hello", "language": lang})
    assert res.status_code in (400, 422)


@pytest.mark.parametrize("message", ["", "   "])
def test_chat_rejects_empty_message(client, message):
    res = client.post("/api/chat", json={"message": message, "language": "eng"})
    assert res.status_code in (400, 422)


def test_chat_missing_message_rejected(client):
    res = client.post("/api/chat", json={"language": "eng"})
    assert res.status_code in (400, 422)


def test_delete_session_clears_history(client, service, llm):
    client.post("/api/chat", json={"message": "Remember this", "session_id": "del"})
    assert service.get_history("del")
    res = client.delete("/api/sessions/del")
    assert res.status_code == 200
    assert res.json()["cleared"] is True
    assert service.get_history("del") == []
    client.post("/api/chat", json={"message": "Fresh start", "session_id": "del"})
    assert [m["content"] for m in llm.calls[-1] if m["role"] != "system"] == ["Fresh start"]


def test_delete_unknown_session(client):
    res = client.delete("/api/sessions/unknown")
    assert res.status_code == 200
    assert res.json()["cleared"] is False


def test_llm_unavailable_returns_503():
    from jarvis.llm import LLMUnavailableError

    class DownLLM:
        def chat(self, messages, temperature=0.2):
            raise LLMUnavailableError("Ollama is not reachable")

    c = TestClient(create_app(chat_service=ChatService(llm=DownLLM(), translator=FakeTranslator())))
    res = c.post("/api/chat", json={"message": "Hello"})
    assert res.status_code == 503
