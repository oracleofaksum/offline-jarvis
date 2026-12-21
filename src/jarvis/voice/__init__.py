"""Offline voice stack (local Whisper STT + local espeak-ng TTS)."""
from .service import VoiceService
from .stt import (
    ALLOWED_AUDIO_EXTENSIONS,
    MAX_AUDIO_BYTES,
    VoiceError,
    VoiceUnavailableError,
    WhisperSTT,
)
from .tts import EspeakTTS, MAX_TTS_CHARS

__all__ = [
    "ALLOWED_AUDIO_EXTENSIONS",
    "EspeakTTS",
    "MAX_AUDIO_BYTES",
    "MAX_TTS_CHARS",
    "VoiceError",
    "VoiceService",
    "VoiceUnavailableError",
    "WhisperSTT",
]

