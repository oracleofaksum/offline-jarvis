"""Red-then-Green tests for offline voice (Whisper STT + espeak-ng TTS)."""
from __future__ import annotations

import base64
import io
import logging
import math
import os
import struct
import wave

from fastapi.testclient import TestClient
import pytest

from jarvis.audit import AuditLogger
from jarvis.chat import ChatService
from jarvis.server import create_app
from jarvis.voice import (
    EspeakTTS,
    MAX_AUDIO_BYTES,
    MAX_TTS_CHARS,
    VoiceService,
    VoiceUnavailableError,
    WhisperSTT,
)


def _make_test_wav(duration_sec: float = 0.25, sample_rate: int = 16000) -> bytes:
    buf = io.BytesIO()
    n_samples = int(duration_sec * sample_rate)
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        frames = bytearray()
        for i in range(n_samples):
            val = int(12000 * math.sin(2.0 * math.pi * 440.0 * i / sample_rate))
            frames.extend(struct.pack("<h", val))
        wf.writeframes(bytes(frames))
    return buf.getvalue()


class _StubSTT:
    engine_name = "stub-whisper"
    available = True

    def __init__(self, text: str = "Hello Jarvis from audio"):
        self.text = text

    def transcribe(self, audio_bytes: bytes, filename: str = "audio.wav", language: str | None = None) -> dict:
        return {
            "text": self.text,
            "language": language or "eng",
            "engine": self.engine_name,
        }

    def status(self) -> dict:
        return {
            "available": True,
            "engine": self.engine_name,
            "model": "whisper-tiny",
            "offline_only": True,
            "supported_languages": ["eng", "amh", "orm", "tir"],
            "language_support": {
                "eng": {"tier": "primary", "note": "Reliable offline English transcription."},
                "amh": {"tier": "experimental", "note": "Limited accuracy on whisper-tiny."},
                "orm": {"tier": "experimental", "note": "Not natively trained in whisper-tiny; limited."},
                "tir": {"tier": "experimental", "note": "Not natively trained in whisper-tiny; limited."},
            },
        }


class _StubTTS:
    engine_name = "stub-espeak"
    available = True

    def synthesize(self, text: str, language: str = "eng") -> dict:
        return {
            "wav_bytes": _make_test_wav(0.2),
            "language": language,
            "voice": "en" if language == "eng" else "am",
            "engine": self.engine_name,
            "fallback_used": language != "eng",
        }

    def status(self) -> dict:
        return {
            "available": True,
            "engine": self.engine_name,
            "offline_only": True,
            "voices": {"eng": "en", "amh": "am", "orm": "om", "tir": "am"},
            "language_support": {
                "eng": {"tier": "primary", "voice": "en", "fallback": False},
                "amh": {"tier": "limited", "voice": "am", "fallback": False},
                "orm": {"tier": "limited", "voice": "om", "fallback": False},
                "tir": {"tier": "fallback", "voice": "am", "fallback": True},
            },
        }


class _StubLLM:
    def is_available(self) -> bool:
        return True

    def chat(self, messages, **kwargs) -> str:
        return "Good day, sir. Voice pipeline is operational."


class _StubTranslator:
    def to_english(self, text: str, source_lang: str) -> str:
        return text

    def from_english(self, text: str, target_lang: str) -> str:
        return text


def _build_voice_client(tmp_path):
    audit = AuditLogger(tmp_path / "audit.jsonl")
    voice_svc = VoiceService(stt=_StubSTT(), tts=_StubTTS(), audit_logger=audit)
    chat_svc = ChatService(llm=_StubLLM(), translator=_StubTranslator(), audit_logger=audit)
    app = create_app(chat_service=chat_svc, audit_logger=audit, voice_service=voice_svc)
    return TestClient(app), audit


def test_voice_status_endpoint_and_honest_language_limitations(tmp_path):
    client, _ = _build_voice_client(tmp_path)
    r = client.get("/api/voice/status")
    assert r.status_code == 200
    body = r.json()
    assert body["offline_only"] is True
    assert body["supported_languages"] == ["eng", "amh", "orm", "tir"]
    assert body["stt"]["available"] is True
    assert body["tts"]["available"] is True
    assert set(body["stt"]["language_support"].keys()) == {"eng", "amh", "orm", "tir"}
    assert set(body["tts"]["language_support"].keys()) == {"eng", "amh", "orm", "tir"}
    notice = body.get("notice", "").lower()
    assert "english" in notice
    assert any(word in notice for word in ("limited", "experimental", "fallback"))


def test_transcribe_wav_endpoint_and_privacy_safe_audit(tmp_path, caplog):
    client, audit = _build_voice_client(tmp_path)
    wav = _make_test_wav()
    with caplog.at_level(logging.INFO, logger="jarvis.voice"):
        r = client.post(
            "/api/voice/transcribe",
            files={"file": ("sample.wav", wav, "audio/wav")},
            data={"language": "eng"},
        )
    assert r.status_code == 200
    body = r.json()
    assert body["text"] == "Hello Jarvis from audio"
    assert body["language"] == "eng"
    assert body["offline_only"] is True
    assert isinstance(body["elapsed_ms"], (int, float))

    records = [rec for rec in audit.read_all() if rec["event"] == "voice.transcribe"]
    assert len(records) == 1
    details = records[0]["details"]
    assert details["audio_bytes"] == len(wav)
    assert details["text_chars"] == len("Hello Jarvis from audio")
    assert "Hello Jarvis from audio" not in str(records[0])


def test_transcribe_rejects_empty_oversized_and_unsupported(tmp_path):
    client, _ = _build_voice_client(tmp_path)

    r_empty = client.post(
        "/api/voice/transcribe",
        files={"file": ("empty.wav", b"", "audio/wav")},
    )
    assert r_empty.status_code == 400

    r_ext = client.post(
        "/api/voice/transcribe",
        files={"file": ("notes.txt", b"hello", "text/plain")},
    )
    assert r_ext.status_code == 400

    r_lang = client.post(
        "/api/voice/transcribe",
        files={"file": ("sample.wav", _make_test_wav(), "audio/wav")},
        data={"language": "som"},
    )
    assert r_lang.status_code == 400

    r_big = client.post(
        "/api/voice/transcribe",
        content=b"0" * (MAX_AUDIO_BYTES + 16),
        headers={"X-Filename": "huge.wav", "Content-Type": "audio/wav"},
    )
    assert r_big.status_code == 413


def test_synthesize_endpoint_returns_wav_and_privacy_safe_audit(tmp_path, caplog):
    client, audit = _build_voice_client(tmp_path)
    secret_phrase = "Private spoken response 9942"
    with caplog.at_level(logging.INFO, logger="jarvis.voice"):
        r = client.post(
            "/api/voice/synthesize",
            json={"text": secret_phrase, "language": "eng"},
        )
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("audio/wav")
    assert r.content[:4] == b"RIFF"
    assert r.content[8:12] == b"WAVE"

    records = [rec for rec in audit.read_all() if rec["event"] == "voice.synthesize"]
    assert len(records) == 1
    assert records[0]["details"]["text_chars"] == len(secret_phrase)
    assert secret_phrase not in str(records[0])


def test_synthesize_rejects_empty_long_and_unsupported_language(tmp_path):
    client, _ = _build_voice_client(tmp_path)

    assert client.post("/api/voice/synthesize", json={"text": "   ", "language": "eng"}).status_code == 400
    assert client.post("/api/voice/synthesize", json={"text": "a" * (MAX_TTS_CHARS + 1), "language": "eng"}).status_code == 400
    assert client.post("/api/voice/synthesize", json={"text": "Hello", "language": "som"}).status_code == 400


def test_voice_chat_endpoint_roundtrip_and_audit(tmp_path):
    client, audit = _build_voice_client(tmp_path)
    wav = _make_test_wav()
    r = client.post(
        "/api/voice/chat",
        files={"file": ("prompt.wav", wav, "audio/wav")},
        data={"language": "eng", "session_id": "v-sess-1", "speak": "true"},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["transcript"] == "Hello Jarvis from audio"
    assert "operational" in body["reply"].lower()
    assert body["offline_only"] is True
    assert body["knowledge_source"] in ("offline_model", "indexed_documents", "local_tool")
    assert isinstance(body["outside_indexed_documents"], bool)
    decoded = base64.b64decode(body["audio_wav_base64"])
    assert decoded[:4] == b"RIFF" and decoded[8:12] == b"WAVE"

    records = [rec for rec in audit.read_all() if rec["event"] == "voice.chat"]
    assert len(records) == 1
    assert "Hello Jarvis from audio" not in str(records[0])
    assert "operational" not in str(records[0])


def test_whisper_stt_enforces_local_files_only_when_model_missing(tmp_path):
    stt = WhisperSTT(model_dir=tmp_path / "does-not-exist")
    assert stt.available is False
    with pytest.raises(VoiceUnavailableError):
        stt.transcribe(_make_test_wav(), filename="sample.wav", language="eng")


@pytest.mark.slow
def test_real_espeak_tts_synthesizes_valid_wav_offline():
    tts = EspeakTTS()
    assert tts.available is True, "espeak-ng must be installed"
    out = tts.synthesize("Hello from offline Jarvis", language="eng")
    wav_bytes = out["wav_bytes"]
    assert wav_bytes[:4] == b"RIFF"
    assert wav_bytes[8:12] == b"WAVE"
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        assert wf.getnframes() > 0
        assert wf.getframerate() >= 8000


@pytest.mark.slow
def test_real_espeak_tts_to_whisper_stt_roundtrip_offline(monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    tts = EspeakTTS()
    stt = WhisperSTT()
    assert tts.available is True, "espeak-ng must be installed"
    assert stt.available is True, "local whisper-tiny model must be downloaded"

    tts_out = tts.synthesize("Hello from offline Jarvis", language="eng")
    stt_out = stt.transcribe(tts_out["wav_bytes"], filename="roundtrip.wav", language="eng")
    transcript = stt_out["text"].strip().lower()
    assert transcript, "Whisper returned empty transcript"
    assert any(tok in transcript for tok in ("hello", "jarvis", "offline")), f"Unexpected transcript: {transcript!r}"

