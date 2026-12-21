"""Deterministic, 100% offline CPU retrieval encoder with Unicode support.

Produces L2-normalized float32 dense vectors via signed feature hashing over
word unigrams, word bigrams, and character n-grams across Latin and Ethiopic
scripts, requiring zero network access and negligible memory.
"""
from __future__ import annotations

import hashlib
import math
import re
from typing import Sequence

import numpy as np

from .. import config

_REF_CODE_RE = re.compile(r"\b[A-Za-z]{2,6}-\d{2,4}(?:-[A-Za-z0-9]+)?\b")
_HYPHEN_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:-[A-Za-z0-9]+)+")
_WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)

STOPWORDS = frozenset({
    "a", "about", "an", "and", "are", "as", "at", "be", "been", "being", "but",
    "by", "can", "could", "did", "do", "does", "doing", "for", "from", "good",
    "had", "has", "have", "hello", "hey", "hi", "how", "i", "if", "in", "into",
    "is", "it", "its", "just", "me", "more", "my", "no", "not", "of", "on",
    "or", "our", "out", "please", "say", "so", "some", "tell", "than", "thank",
    "thanks", "that", "the", "their", "them", "then", "there", "these", "they",
    "this", "to", "today", "up", "us", "very", "was", "we", "were", "what",
    "when", "where", "which", "who", "why", "will", "with", "would", "yes",
    "you", "your",
})


def extract_reference_codes(text: str) -> list[str]:
    """Return lowercased reference codes such as doc-001-p2, md-010, txt-002."""
    if not text:
        return []
    seen: set[str] = set()
    out: list[str] = []
    for match in _REF_CODE_RE.findall(text):
        code = match.lower()
        if code not in seen:
            seen.add(code)
            out.append(code)
    return out


def tokenize(text: str) -> list[str]:
    """Unicode-aware tokenizer preserving hyphenated codes and Ethiopic words."""
    if not text:
        return []
    lowered = text.lower()
    tokens: list[str] = []
    for match in _HYPHEN_TOKEN_RE.findall(lowered):
        tokens.append(match)
    for match in _WORD_RE.findall(lowered):
        if len(match) >= 1:
            tokens.append(match)
    return tokens


def content_tokens(text: str) -> list[str]:
    """Meaningful tokens with common conversational stopwords removed."""
    out: list[str] = []
    for tok in tokenize(text):
        if tok in STOPWORDS:
            continue
        if len(tok) == 1 and tok.isascii():
            continue
        out.append(tok)
    return out


def _hash_feature(feature: str, dim: int) -> tuple[int, float]:
    digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
    val = int.from_bytes(digest, "little", signed=False)
    idx = val % dim
    sign = 1.0 if ((val >> 63) & 1) == 0 else -1.0
    return idx, sign


class RetrievalEncoder:
    """Offline CPU retrieval encoder mapping text to L2-normalized dense vectors."""

    def __init__(self, dim: int = config.ENCODER_DIM):
        if dim < 16:
            raise ValueError("dim must be at least 16")
        self.dim = int(dim)

    def _encode_one(self, text: str) -> list[float]:
        vec = np.zeros(self.dim, dtype=np.float32)
        tokens = tokenize(text)
        if not tokens:
            return vec.tolist()

        for tok in tokens:
            weight = 0.4 if tok in STOPWORDS else 2.2
            if "-" in tok:
                weight = 3.2
            idx, sign = _hash_feature(f"w:{tok}", self.dim)
            vec[idx] += sign * weight

            if len(tok) >= 4 and tok not in STOPWORDS:
                padded = f"<{tok}>"
                for n in (3, 4):
                    for i in range(len(padded) - n + 1):
                        idx_c, sign_c = _hash_feature(f"c{n}:{padded[i:i + n]}", self.dim)
                        vec[idx_c] += sign_c * 0.45

        meaningful = [t for t in tokens if t not in STOPWORDS]
        for a, b in zip(meaningful, meaningful[1:]):
            idx_b, sign_b = _hash_feature(f"bg:{a}_{b}", self.dim)
            vec[idx_b] += sign_b * 1.6

        norm = float(np.linalg.norm(vec))
        if norm > 0.0:
            vec /= norm
        return vec.tolist()

    def encode(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._encode_one(t or "") for t in texts]

    def encode_query(self, text: str) -> list[float]:
        return self._encode_one(text or "")

    @staticmethod
    def cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
        if not vec_a or not vec_b or len(vec_a) != len(vec_b):
            return 0.0
        dot = sum(a * b for a, b in zip(vec_a, vec_b))
        na = math.sqrt(sum(a * a for a in vec_a))
        nb = math.sqrt(sum(b * b for b in vec_b))
        if na == 0.0 or nb == 0.0:
            return 0.0
        return float(dot / (na * nb))
