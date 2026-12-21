"""Unified offline VoiceService coordinating STT, TTS, logging, and privacy-safe audits."""
from __future__ import annotations

import logging
import time

from .. import config
from ..audit import AuditLogger
from .stt import WhisperSTT
from .tts import EspeakTTS

log = logging.getLogger("jarvis.voice")

VOICE_LIMITATION_NOTICE = (
    "Offline voice is English-primary: English speech-to-text (whisper-tiny) and "
    "text-to-speech (espeak-ng) work reliably offline. Amharic, Afaan Oromo, and "
    "Tigrinya voice support is limited/experimental or uses fallback voices."
)


class VoiceService:
    """Facade combining offline STT, offline TTS, structured logs, and audit events."""

    def __init__(
        self,
        stt: WhisperSTT | None = None,
        tts: EspeakTTS | None = None,
        audit_logger: AuditLogger | None = None,
    ):
        self.stt = stt if stt is not None else WhisperSTT()
        self.tts = tts if tts is not None else EspeakTTS()
        self.audit = audit_logger or AuditLogger()

    def status(self) -> dict:
        return {
            "offline_only": True,
            "supported_languages": list(config.SUPPORTED_LANGUAGES),
            "stt": self.stt.status(),
            "tts": self.tts.status(),
            "notice": VOICE_LIMITATION_NOTICE,
        }

    def transcribe(
        self,
        audio_bytes: bytes,
        filename: str = "audio.wav",
        language: str | None = None,
    ) -> dict:
        t0 = time.perf_counter()
        result = self.stt.transcribe(audio_bytes, filename=filename, language=language)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        text = str(result.get("text", "")).strip()
        lang_code = str(result.get("language", language or "eng"))
        engine = str(result.get("engine", getattr(self.stt, "engine_name", "stt")))
        log.info(
            "voice.transcribe engine=%s lang=%s audio_bytes=%d text_chars=%d elapsed_ms=%.2f",
            engine,
            lang_code,
            len(audio_bytes),
            len(text),
            elapsed_ms,
        )
        self.audit.record(
            "voice.transcribe",
            status="ok",
            engine=engine,
            language=lang_code,
            audio_bytes=len(audio_bytes),
            text_chars=len(text),
            elapsed_ms=elapsed_ms,
            offline_only=True,
        )
        return {
            "text": text,
            "language": lang_code,
            "engine": engine,
            "elapsed_ms": elapsed_ms,
            "offline_only": True,
        }

    def synthesize(self, text: str, language: str = "eng") -> dict:
        t0 = time.perf_counter()
        result = self.tts.synthesize(text, language=language)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        wav_bytes: bytes = result["wav_bytes"]
        lang_code = str(result.get("language", language))
        voice = str(result.get("voice", ""))
        engine = str(result.get("engine", getattr(self.tts, "engine_name", "tts")))
        fallback_used = bool(result.get("fallback_used", False))
        log.info(
            "voice.synthesize engine=%s voice=%s lang=%s text_chars=%d wav_bytes=%d fallback=%s elapsed_ms=%.2f",
            engine,
            voice,
            lang_code,
            len(text),
            len(wav_bytes),
            fallback_used,
            elapsed_ms,
        )
        self.audit.record(
            "voice.synthesize",
            status="ok",
            engine=engine,
            voice=voice,
            language=lang_code,
            text_chars=len(text),
            wav_bytes=len(wav_bytes),
            fallback_used=fallback_used,
            elapsed_ms=elapsed_ms,
            offline_only=True,
        )
        return {
            "wav_bytes": wav_bytes,
            "language": lang_code,
            "voice": voice,
            "engine": engine,
            "fallback_used": fallback_used,
            "elapsed_ms": elapsed_ms,
            "offline_only": True,
        }

