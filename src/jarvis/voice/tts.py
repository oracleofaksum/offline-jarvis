"""Offline text-to-speech using local espeak-ng.

Synthesizes 16-bit PCM WAV bytes completely offline on CPU.
Inspects the installed espeak-ng voices at runtime so language support and
fallback voices are reported honestly.
"""
from __future__ import annotations

import logging
import shutil
import subprocess

from .. import config
from .stt import VoiceError, VoiceUnavailableError

log = logging.getLogger("jarvis.voice")

MAX_TTS_CHARS = 2000


def _discover_espeak_voices(binary: str | None) -> set[str]:
    """Return the set of language codes installed in local espeak-ng."""
    if not binary:
        return set()
    try:
        proc = subprocess.run(
            [binary, "--voices"],
            capture_output=True,
            text=True,
            timeout=10,
        )
    except Exception:
        return set()
    if proc.returncode != 0:
        return set()
    codes: set[str] = set()
    for line in proc.stdout.splitlines()[1:]:
        parts = line.split()
        if len(parts) >= 2:
            code = parts[1].strip().lower()
            codes.add(code)
            if "-" in code:
                codes.add(code.split("-", 1)[0])
    return codes


class EspeakTTS:
    """Offline CPU speech synthesis via local espeak-ng."""

    engine_name = "espeak-ng"

    def __init__(self, binary: str | None = None):
        self._binary = binary
        self._installed_voices: set[str] | None = None

    @property
    def binary_path(self) -> str | None:
        return self._binary or shutil.which("espeak-ng")

    @property
    def available(self) -> bool:
        return self.binary_path is not None

    def _voices(self) -> set[str]:
        if self._installed_voices is None:
            self._installed_voices = _discover_espeak_voices(self.binary_path)
        return self._installed_voices

    def resolve_voice(self, language: str) -> tuple[str, bool, str, str]:
        """Return (espeak_voice, fallback_used, tier, note) for a supported language."""
        installed = self._voices()
        if language == "eng":
            return "en", False, "primary", "Native offline English voice via espeak-ng."
        if language == "amh":
            if "am" in installed:
                return "am", False, "limited", "Basic offline Amharic phonetic voice via espeak-ng (am); robotic quality."
            return "en", True, "fallback", "Amharic voice not installed in espeak-ng; falls back to English voice."
        if language == "orm":
            if "om" in installed:
                return "om", False, "limited", "Basic offline Afaan Oromo voice via espeak-ng (om); robotic quality."
            return "en", True, "fallback", "Afaan Oromo voice not installed in espeak-ng; falls back to English phonetic voice."
        if language == "tir":
            if "ti" in installed:
                return "ti", False, "limited", "Basic offline Tigrinya voice via espeak-ng (ti)."
            if "am" in installed:
                return "am", True, "fallback", "Tigrinya has no native espeak-ng voice; falls back to Amharic (am) Ge'ez voice."
            return "en", True, "fallback", "Tigrinya has no native espeak-ng voice; falls back to English voice."
        raise VoiceError(f"Unsupported language {language!r}")

    def synthesize(self, text: str, language: str = "eng") -> dict:
        cleaned = (text or "").strip()
        if not cleaned:
            raise VoiceError("Text to synthesize cannot be empty")
        if len(cleaned) > MAX_TTS_CHARS:
            raise VoiceError(f"Text exceeds maximum length of {MAX_TTS_CHARS} characters")
        lang_code = (language or "eng").strip().lower()
        if not config.is_supported_language(lang_code):
            raise VoiceError(
                f"Unsupported language {lang_code!r}. Supported: {', '.join(config.SUPPORTED_LANGUAGES)}"
            )

        binary = self.binary_path
        if not binary:
            raise VoiceUnavailableError("Local espeak-ng binary is not installed")

        voice, fallback_used, tier, _ = self.resolve_voice(lang_code)
        try:
            proc = subprocess.run(
                [binary, "--stdout", "-v", voice, cleaned],
                capture_output=True,
                timeout=15,
            )
        except subprocess.TimeoutExpired as exc:
            raise VoiceError("espeak-ng timed out while synthesizing audio") from exc

        if proc.returncode != 0 or not proc.stdout.startswith(b"RIFF"):
            err = (proc.stderr or b"").decode("utf-8", errors="replace").strip()
            raise VoiceError(f"espeak-ng synthesis failed: {err or 'invalid WAV output'}")

        return {
            "wav_bytes": proc.stdout,
            "language": lang_code,
            "voice": voice,
            "engine": self.engine_name,
            "fallback_used": fallback_used,
            "support_tier": tier,
        }

    def status(self) -> dict:
        lang_support = {}
        voices = {}
        for code in config.SUPPORTED_LANGUAGES:
            v, fb, tier, note = self.resolve_voice(code)
            voices[code] = v
            lang_support[code] = {
                "tier": tier,
                "voice": v,
                "fallback": fb,
                "note": note,
            }
        return {
            "available": self.available,
            "engine": self.engine_name,
            "offline_only": True,
            "voices": voices,
            "language_support": lang_support,
        }

