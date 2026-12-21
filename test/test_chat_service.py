# -*- coding: utf-8 -*-
"""Phase 1 chat service tests.

Fast unit tests use clean fake LLM / translator doubles. The live tests
(marked slow) use the real local Ollama llama3.2:3b and the local OPUS
translators.

Run from the project folder with the venv active:
    pytest test/test_chat_service.py -v
"""
import dataclasses
import re

import pytest

from jarvis.chat import ChatReply, ChatService
from jarvis.llm import LLMUnavailableError, OllamaClient

AMHARIC_Q = "\u1275\u121d\u1205\u122d\u1275 \u1264\u1271 \u1218\u127c \u12ed\u12a8\u1348\u1273\u120d?"
ETHIOPIC = re.compile("[\u1200-\u137f]")


class FakeLLM:
    """Records every call; answers with a fixed English sentence."""

    def __init__(self, answer="The school opens at 8 a.m."):
        self.answer = answer
        self.calls = []

    def chat(self, messages, temperature=0.2):
        self.calls.append([dict(m) for m in messages])
        return self.answer


class FakeTranslator:
    """Deterministic translator double that records every call."""

    def __init__(self):
        self.to_en_calls = []
        self.from_en_calls = []

    def to_english(self, text, lang):
        self.to_en_calls.append((text, lang))
        return f"EN[{lang}] {text}"

    def from_english(self, text, lang):
        self.from_en_calls.append((text, lang))
        return f"{lang.upper()}<<{text}>>"


class DownLLM:
    def chat(self, messages, temperature=0.2):
        raise LLMUnavailableError("Ollama is not reachable")


@pytest.fixture
def llm():
    return FakeLLM()


@pytest.fixture
def translator():
    return FakeTranslator()


@pytest.fixture
def service(llm, translator):
    return ChatService(llm=llm, translator=translator)


# --- routing ---------------------------------------------------------------

def test_english_bypasses_translator(service, llm, translator):
    r = service.ask("When does the school open?", language="eng")
    assert isinstance(r, ChatReply)
    assert r.reply.endswith(llm.answer)
    assert "outside your indexed documents" in r.reply
    assert r.language == "eng"
    assert translator.to_en_calls == []
    assert translator.from_en_calls == []
    assert len(llm.calls) == 1
    assert llm.calls[0][-1]["role"] == "user"
    assert llm.calls[0][-1]["content"] == "When does the school open?"


def test_default_language_is_english(service, translator):
    r = service.ask("Hello")
    assert r.language == "eng"
    assert translator.to_en_calls == []


@pytest.mark.parametrize("lang", ["amh", "orm", "tir"])
def test_translated_language_round_trip(service, llm, translator, lang):
    r = service.ask("some question", language=lang)
    assert translator.to_en_calls == [("some question", lang)]
    # The LLM sees the English translation, never the original text.
    assert llm.calls[0][-1]["content"] == f"EN[{lang}] some question"
    assert len(translator.from_en_calls) == 1 and translator.from_en_calls[0][1] == lang
    assert translator.from_en_calls[0][0].endswith(llm.answer)
    assert r.reply.startswith(f"{lang.upper()}<<") and r.reply.endswith(f"{llm.answer}>>")
    assert "outside your indexed documents" in r.reply
    assert r.language == lang


def test_system_prompt_is_sent_first(service, llm):
    service.ask("Hello")
    assert llm.calls[0][0]["role"] == "system"


# --- validation ------------------------------------------------------------

@pytest.mark.parametrize("lang", ["som", "aar", "fra", "xx", ""])
def test_unsupported_language_raises(service, llm, lang):
    with pytest.raises(ValueError):
        service.ask("Hello", language=lang)
    assert llm.calls == []


@pytest.mark.parametrize("message", ["", "   ", "\n\t", None])
def test_empty_message_raises(service, llm, message):
    with pytest.raises(ValueError):
        service.ask(message, language="eng")
    assert llm.calls == []


# --- session history -------------------------------------------------------

def test_history_preserved_across_turns(service, llm):
    service.ask("My name is Heyab.", session_id="s1")
    service.ask("What is my name?", session_id="s1")
    second = llm.calls[1]
    contents = [m["content"] for m in second]
    assert "My name is Heyab." in contents
    assert llm.answer in contents
    assert second[-1]["content"] == "What is my name?"
    history = service.get_history("s1")
    assert [h["role"] for h in history] == ["user", "assistant", "user", "assistant"]


def test_sessions_are_independent(service, llm):
    service.ask("First session secret", session_id="a")
    service.ask("Question in b", session_id="b")
    assert "First session secret" not in [m["content"] for m in llm.calls[1]]
    assert service.get_history("b")[0]["content"] == "Question in b"
    assert len(service.get_history("a")) == 2


def test_history_capped_at_max_turns(llm, translator):
    svc = ChatService(llm=llm, translator=translator, max_turns=3)
    for i in range(6):
        svc.ask(f"question {i}", session_id="cap")
    history = svc.get_history("cap")
    assert len(history) == 6  # 3 turns x (user + assistant)
    user_msgs = [h["content"] for h in history if h["role"] == "user"]
    assert user_msgs == ["question 3", "question 4", "question 5"]
    # The LLM prompt is capped too.
    assert len([m for m in llm.calls[-1] if m["role"] != "system"]) <= 6


def test_history_stores_english_for_translated_turns(service):
    service.ask("ጥያቄ", language="amh", session_id="am")
    history = service.get_history("am")
    assert history[0]["content"] == "EN[amh] ጥያቄ"


def test_clear_session_resets_history(service, llm):
    service.ask("Hello", session_id="c")
    assert service.get_history("c")
    assert service.clear_session("c") is True
    assert service.get_history("c") == []
    service.ask("Again", session_id="c")
    assert [m["content"] for m in llm.calls[-1] if m["role"] != "system"] == ["Again"]


def test_clear_unknown_session_is_safe(service):
    assert service.clear_session("never-used") is False


def test_get_history_returns_copy(service):
    service.ask("Hello", session_id="d")
    h = service.get_history("d")
    h.clear()
    assert len(service.get_history("d")) == 2


# --- reply fields and failures ---------------------------------------------

def test_reply_fields(service):
    r = service.ask("Hello", language="eng", session_id="fields")
    assert dataclasses.is_dataclass(r)
    assert isinstance(r.reply, str) and r.reply
    assert r.language == "eng"
    assert r.session_id == "fields"
    assert isinstance(r.elapsed_ms, (int, float)) and r.elapsed_ms >= 0
    assert isinstance(r.ram_available_mb, (int, float)) and r.ram_available_mb > 0


def test_default_session_id(service):
    assert service.ask("Hello").session_id == "default"


def test_llm_unavailable_propagates(translator):
    svc = ChatService(llm=DownLLM(), translator=translator)
    with pytest.raises(LLMUnavailableError):
        svc.ask("Hello")


def test_unreachable_ollama_raises():
    client = OllamaClient(base_url="http://127.0.0.1:9", timeout=2)
    assert client.is_available() is False
    svc = ChatService(llm=client, translator=FakeTranslator())
    with pytest.raises(LLMUnavailableError):
        svc.ask("Hello")


def test_ram_available_mb_positive():
    from jarvis.llm import ram_available_mb

    assert ram_available_mb() > 0


# --- live integration ------------------------------------------------------

@pytest.fixture(scope="module")
def live_service():
    from jarvis.llm import OllamaClient
    from jarvis.translator import LocalTranslator

    client = OllamaClient()
    if not client.is_available():
        pytest.fail("Ollama is not reachable at 127.0.0.1:11434")
    return ChatService(llm=client, translator=LocalTranslator())


@pytest.mark.slow
def test_live_english_qa(live_service):
    r = live_service.ask("What is 12 multiplied by 7? Answer with the number only.",
                         language="eng", session_id="live-en")
    print(f"\nEnglish reply: {r.reply!r} ({r.elapsed_ms:.0f} ms, RAM {r.ram_available_mb:.0f} MB)")
    assert "84" in r.reply


@pytest.mark.slow
def test_live_amharic_qa(live_service):
    r = live_service.ask(AMHARIC_Q, language="amh", session_id="live-am")
    print(f"\nAmharic question: {AMHARIC_Q}\nAmharic reply: {r.reply!r} ({r.elapsed_ms:.0f} ms)")
    assert r.reply.strip()
    assert r.language == "amh"
    assert ETHIOPIC.search(r.reply), f"Amharic reply is not in Ethiopic script: {r.reply!r}"


@pytest.mark.slow
def test_live_translator_directions():
    from jarvis.translator import LocalTranslator

    tr = LocalTranslator()
    en = tr.to_english("ሰላም፣ እንደምን አደሩ?", "amh")
    print(f"\nAmharic -> English: {en}")
    assert en.strip()
    for lang in ("orm", "tir"):
        out = tr.from_english("Good morning.", lang)
        print(f"English -> {lang}: {out}")
        assert out.strip()
    with pytest.raises(ValueError):
        tr.from_english("Good morning.", "som")
