"""Local OPUS (Marian) translators for Amharic, Afaan Oromo and Tigrinya.

  models/ethio-five-to-en    -> English
  models/ethio-five-from-en  English -> target, chosen by >>amh<< / >>orm<< / >>tir<<

Models are loaded lazily from local folders only; nothing is downloaded.
"""
from .config import (
    OPUS_PREFIXES,
    TRANSLATOR_FROM_EN_DIR,
    TRANSLATOR_TO_EN_DIR,
    enforce_offline_env,
)

TRANSLATABLE = ("amh", "orm", "tir")


class LocalTranslator:
    def __init__(self):
        enforce_offline_env()
        self._to_en = None
        self._from_en = None

    @staticmethod
    def _load(path):
        if not path.is_dir():
            raise FileNotFoundError(f"translator model folder not found: {path}")
        from transformers import MarianMTModel, MarianTokenizer

        tokenizer = MarianTokenizer.from_pretrained(str(path), local_files_only=True)
        try:
            model = MarianMTModel.from_pretrained(str(path), local_files_only=True, use_kernels=False)
        except TypeError:
            model = MarianMTModel.from_pretrained(str(path), local_files_only=True)
        model.eval()
        return tokenizer, model

    @staticmethod
    def _run(pair, text: str) -> str:
        import torch

        tokenizer, model = pair
        inputs = tokenizer([text], return_tensors="pt", padding=True, truncation=True, max_length=512)
        with torch.no_grad():
            output = model.generate(**inputs, max_length=512, num_beams=4)
        return tokenizer.batch_decode(output, skip_special_tokens=True)[0].strip()

    @staticmethod
    def _check(lang: str) -> None:
        if lang not in TRANSLATABLE:
            raise ValueError(f"unsupported translation language: {lang!r} "
                             f"(expected one of {', '.join(TRANSLATABLE)})")

    def to_english(self, text: str, lang: str) -> str:
        self._check(lang)
        if self._to_en is None:
            self._to_en = self._load(TRANSLATOR_TO_EN_DIR)
        return self._run(self._to_en, text)

    def from_english(self, text: str, lang: str) -> str:
        self._check(lang)
        if self._from_en is None:
            self._from_en = self._load(TRANSLATOR_FROM_EN_DIR)
        return self._run(self._from_en, f"{OPUS_PREFIXES[lang]} {text}")
