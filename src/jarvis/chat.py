"""Chat service: language routing, hybrid RAG grounding, local LLM call and per-session history.

English goes straight to the LLM. Amharic, Afaan Oromo and Tigrinya are
translated to English, answered by the LLM, then translated back while keeping
inline [filename, p. N] citations intact. History is kept in English so later
turns stay consistent.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import logging
import time

from . import config
from .config import MAX_HISTORY_TURNS, is_supported_language
from .llm import ram_available_mb
from .rag.citations import (
    NO_CONTEXT_REPLY,
    build_grounded_messages,
    enforce_grounding,
    protect_citations_for_translation,
    restore_citations_after_translation,
    verify_citations,
)

log = logging.getLogger("jarvis.chat")

VALID_RAG_MODES = ("auto", "always", "never")

SYSTEM_PROMPT = (
    "You are JARVIS, a helpful offline assistant running locally. "
    "Answer clearly and concisely in English."
)


@dataclass
class ChatReply:
    reply: str
    language: str
    session_id: str
    elapsed_ms: float
    ram_available_mb: float
    citations: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


class ChatService:
    def __init__(
        self,
        llm=None,
        translator=None,
        max_turns: int = MAX_HISTORY_TURNS,
        rag_retriever=None,
        audit_logger=None,
        min_relevance: float = config.RAG_MIN_RELEVANCE,
    ):
        if llm is None:
            from .llm import OllamaClient
            llm = OllamaClient()
        if translator is None:
            from .translator import LocalTranslator
            translator = LocalTranslator()
        if max_turns < 1:
            raise ValueError("max_turns must be at least 1")
        self.llm = llm
        self.translator = translator
        self.max_turns = max_turns
        self.rag_retriever = rag_retriever
        self.audit_logger = audit_logger
        self.min_relevance = float(min_relevance)
        self._sessions: dict[str, list[dict]] = {}

    def get_history(self, session_id: str = "default") -> list[dict]:
        return [dict(m) for m in self._sessions.get(session_id, [])]

    def clear_session(self, session_id: str = "default") -> bool:
        return self._sessions.pop(session_id, None) is not None

    def ask(
        self,
        message,
        language: str = "eng",
        session_id: str = "default",
        use_rag: str = "auto",
    ) -> ChatReply:
        t0 = time.perf_counter()
        if not is_supported_language(language):
            raise ValueError(f"unsupported language: {language!r} (supported: eng, amh, orm, tir)")
        if not isinstance(message, str) or not message.strip():
            raise ValueError("message must not be empty")
        if use_rag not in VALID_RAG_MODES:
            raise ValueError(f"unsupported use_rag mode: {use_rag!r} (supported: auto, always, never)")

        message = message.strip()
        session_id = session_id or "default"

        if language == "eng":
            user_en = message
            extra_queries = None
        else:
            user_en = self.translator.to_english(message, language)
            extra_queries = [message]

        history = self._sessions.setdefault(session_id, [])
        recent = history[-(self.max_turns * 2 - 1):]

        citations_out: list[dict] = []
        used_rag = False

        if use_rag != "never" and self.rag_retriever is not None:
            retrieved = self.rag_retriever.retrieve(
                user_en,
                top_k=config.RAG_TOP_K,
                extra_queries=extra_queries,
            )
            grounded = enforce_grounding(retrieved, self.min_relevance)
            if grounded:
                used_rag = True
                messages = build_grounded_messages(user_en, retrieved, history=recent)
                raw_answer = self.llm.chat(messages, temperature=0.1)
                answer_en, verified = verify_citations(raw_answer, retrieved)
                citations_out = [c.to_dict() for c in verified]
            elif use_rag == "always":
                used_rag = True
                answer_en = NO_CONTEXT_REPLY
                citations_out = []

        if not used_rag:
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                *recent,
                {"role": "user", "content": user_en},
            ]
            answer_en = self.llm.chat(messages, temperature=0.2)

        history.append({"role": "user", "content": user_en})
        history.append({"role": "assistant", "content": answer_en})
        limit = self.max_turns * 2
        if len(history) > limit:
            del history[:-limit]

        if language == "eng":
            reply = answer_en
        else:
            protected, placeholders = protect_citations_for_translation(answer_en)
            translated = self.translator.from_english(protected, language)
            reply = restore_citations_after_translation(translated, placeholders)

        elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
        log.info(
            "chat ask session=%s lang=%s use_rag=%s grounded=%s citations=%d elapsed_ms=%.1f",
            session_id, language, use_rag, used_rag, len(citations_out), elapsed_ms,
        )
        return ChatReply(
            reply=reply,
            language=language,
            session_id=session_id,
            elapsed_ms=elapsed_ms,
            ram_available_mb=ram_available_mb(),
            citations=citations_out,
        )
