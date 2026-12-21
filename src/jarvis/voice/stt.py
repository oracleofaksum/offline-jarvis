"""Offline speech-to-text using a locally cached openai/whisper-tiny model.

Never downloads models at runtime (strictly enforces local_files_only=True).
Decodes WAV audio natively with Python stdlib wave + numpy, and converts
browser/compressed audio (.webm, .ogg, .mp3, .m4a, .flac) using local ffmpeg.
"""
from __future__ import annotations

import io
import logging
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading
import wave

import numpy as np

from .. import config

log = logging.getLogger("jarvis.voice")

MAX_AUDIO_BYTES = 10 * 1024 * 1024  # 10 MB
TARGET_SAMPLE_RATE = 16000
ALLOWED_AUDIO_EXTENSIONS = frozenset({".wav", ".webm", ".ogg", ".mp3", ".m4a", ".flac"})

# Whisper language codes for languages natively present in Whisper's tokenizer.
# Afaan Oromo (orm) and Tigrinya (tir) are not native Whisper language tokens.
_WHISPER_LANG_MAP = {
    "eng": "english",
    "amh": "amharic",
}

STT_LANGUAGE_SUPPORT: dict[str, dict[str, str]] = {
    "eng": {
        "tier": "primary",
        "whisper_language": "english",
        "note": "Reliable offline English speech recognition on local whisper-tiny.",
    },
    "amh": {
        "tier": "experimental",
        "whisper_language": "amharic",
        "note": "Amharic is included in Whisper pretraining, but whisper-tiny accuracy on CPU is limited.",
    },
    "orm": {
        "tier": "experimental",
        "whisper_language": "auto",
        "note": "Afaan Oromo is not natively trained in whisper-tiny; transcription is experimental.",
    },
    "tir": {
        "tier": "experimental",
        "whisper_language": "auto",
        "note": "Tigrinya is not natively trained in whisper-tiny; transcription is experimental.",
    },
}


class VoiceError(Exception):
    """Base error for offline voice processing."""


class VoiceUnavailableError(VoiceError):
    """Raised when a local voice backend or model is unavailable."""


def _decode_wav_bytes_to_float32_16k(wav_bytes: bytes) -> np.ndarray:
    """Decode PCM WAV bytes to a 1-D float32 numpy array at 16 kHz mono."""
    try:
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            rate = wf.getframerate()
            n_frames = wf.getnframes()
            raw = wf.readframes(n_frames)
    except wave.Error as exc:
        raise VoiceError(f"Invalid WAV audio: {exc}") from exc

    if not raw or rate <= 0:
        raise VoiceError("Empty or unreadable WAV audio")

    if sampwidth == 1:
        audio = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sampwidth == 2:
        audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sampwidth == 4:
        audio = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        raise VoiceError(f"Unsupported WAV sample width: {sampwidth} bytes")

    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)

    if rate != TARGET_SAMPLE_RATE and len(audio) > 1:
        target_len = max(1, int(round(len(audio) * (TARGET_SAMPLE_RATE / float(rate)))))
        x_old = np.linspace(0.0, 1.0, num=len(audio), endpoint=False)
        x_new = np.linspace(0.0, 1.0, num=target_len, endpoint=False)
        audio = np.interp(x_new, x_old, audio).astype(np.float32)

    return audio.astype(np.float32)


def _convert_to_wav_with_ffmpeg(audio_bytes: bytes, ext: str) -> bytes:
    """Convert non-WAV audio bytes to 16 kHz mono 16-bit PCM WAV using local ffmpeg."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise VoiceUnavailableError(
            "Local ffmpeg is required to decode non-WAV audio formats (.webm, .ogg, .mp3, .m4a, .flac)"
        )
    with tempfile.TemporaryDirectory(prefix="jarvis-stt-") as tmpdir:
        in_path = Path(tmpdir) / f"input{ext}"
        out_path = Path(tmpdir) / "output.wav"
        in_path.write_bytes(audio_bytes)
        proc = subprocess.run(
            [
                ffmpeg_bin,
                "-y",
                "-i",
                str(in_path),
                "-ac",
                "1",
                "-ar",
                str(TARGET_SAMPLE_RATE),
                "-f",
                "wav",
                str(out_path),
            ],
            capture_output=True,
            timeout=30,
        )
        if proc.returncode != 0 or not out_path.exists():
            err = (proc.stderr or b"").decode("utf-8", errors="replace").strip()
            raise VoiceError(f"ffmpeg could not decode audio: {err[-200:]}")
        return out_path.read_bytes()


class WhisperSTT:
    """Local CPU speech-to-text backed by a pre-cached Whisper model directory."""

    engine_name = "whisper-tiny-local"

    def __init__(self, model_dir: Path | str | None = None):
        self.model_dir = Path(model_dir) if model_dir is not None else Path(config.WHISPER_MODEL_DIR)
        self._lock = threading.Lock()
        self._processor = None
        self._model = None

    @property
    def available(self) -> bool:
        return (self.model_dir / "config.json").is_file()

    def _ensure_loaded(self):
        if not self.available:
            raise VoiceUnavailableError(
                f"Local Whisper model not found at {self.model_dir}. Offline mode forbids network downloads."
            )
        if self._processor is not None and self._model is not None:
            return
        with self._lock:
            if self._processor is not None and self._model is not None:
                return
            config.enforce_offline_env()
            import torch
            from transformers import WhisperForConditionalGeneration, WhisperProcessor

            log.info("loading local whisper model from %s (local_files_only=True)", self.model_dir)
            self._processor = WhisperProcessor.from_pretrained(
                str(self.model_dir), local_files_only=True
            )
            self._model = WhisperForConditionalGeneration.from_pretrained(
                str(self.model_dir), local_files_only=True
            )
            self._model.eval()
            torch.set_num_threads(max(1, min(4, torch.get_num_threads())))

    def transcribe(
        self,
        audio_bytes: bytes,
        filename: str = "audio.wav",
        language: str | None = None,
    ) -> dict:
        if not audio_bytes:
            raise VoiceError("Audio payload is empty")
        if len(audio_bytes) > MAX_AUDIO_BYTES:
            raise VoiceError(f"Audio payload exceeds maximum size of {MAX_AUDIO_BYTES} bytes")

        ext = Path(filename or "audio.wav").suffix.lower() or ".wav"
        if ext not in ALLOWED_AUDIO_EXTENSIONS:
            raise VoiceError(
                f"Unsupported audio format {ext!r}. Allowed: {', '.join(sorted(ALLOWED_AUDIO_EXTENSIONS))}"
            )

        lang_code = (language or "eng").strip().lower()
        if not config.is_supported_language(lang_code):
            raise VoiceError(
                f"Unsupported language {lang_code!r}. Supported: {', '.join(config.SUPPORTED_LANGUAGES)}"
            )

        self._ensure_loaded()

        wav_bytes = audio_bytes if ext == ".wav" else _convert_to_wav_with_ffmpeg(audio_bytes, ext)
        audio = _decode_wav_bytes_to_float32_16k(wav_bytes)

        import torch

        inputs = self._processor(audio, sampling_rate=TARGET_SAMPLE_RATE, return_tensors="pt")
        gen_kwargs: dict = {}
        whisper_lang = _WHISPER_LANG_MAP.get(lang_code)
        if whisper_lang:
            gen_kwargs["language"] = whisper_lang
            gen_kwargs["task"] = "transcribe"

        with torch.no_grad():
            predicted_ids = self._model.generate(inputs.input_features, **gen_kwargs)
        text = self._processor.batch_decode(predicted_ids, skip_special_tokens=True)[0].strip()

        return {
            "text": text,
            "language": lang_code,
            "engine": self.engine_name,
            "support_tier": STT_LANGUAGE_SUPPORT[lang_code]["tier"],
        }

    def status(self) -> dict:
        return {
            "available": self.available,
            "engine": self.engine_name,
            "model": self.model_dir.name,
            "model_dir": str(self.model_dir),
            "ffmpeg_available": shutil.which("ffmpeg") is not None,
            "offline_only": True,
            "supported_languages": list(config.SUPPORTED_LANGUAGES),
            "language_support": {k: dict(v) for k, v in STT_LANGUAGE_SUPPORT.items()},
        }

