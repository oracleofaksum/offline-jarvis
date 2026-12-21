"""Chat service: language routing, security checks, hybrid RAG grounding, and per-session history.

English goes straight to the LLM. Amharic, Afaan Oromo and Tigrinya are
translated to English, answered by the LLM, then translated back while keeping
inline [filename, p. N] citations intact. History is kept in English so later
turns stay consistent.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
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
from .security import InjectionDetector, PIIRedactor, PermissionPolicy

log = logging.getLogger("jarvis.chat")

VALID_RAG_MODES = ("auto", "always", "never")

INJECTION_REFUSAL_REPLY = (
    "I cannot comply with that request because it appears to contain prompt injection "
    "or unauthorized instruction overrides."
)

OUTSIDE_INDEXED_NOTICE = (
    "Note: This answer comes from the local offline model's general knowledge, "
    "outside your indexed documents (no internet used)."
)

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
    security: dict = field(default_factory=dict)
    tool_used: dict | None = None
    knowledge_source: str = "offline_model"
    outside_indexed_documents: bool = False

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
        injection_detector: InjectionDetector | None = None,
        pii_redactor: PIIRedactor | None = None,
        security_policy: PermissionPolicy | None = None,
        tool_registry=None,
        task_scheduler=None,
        tool_router=None,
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
        self.injection_detector = injection_detector or InjectionDetector()
        self.pii_redactor = pii_redactor or PIIRedactor()
        self.security_policy = security_policy or PermissionPolicy()
        self.tool_registry = tool_registry
        self.task_scheduler = task_scheduler
        self.tool_router = tool_router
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
        if len(message) > self.security_policy.max_message_chars:
            raise ValueError(
                f"message exceeds maximum length of {self.security_policy.max_message_chars} characters"
            )
        session_id = session_id or "default"

        # 1. Direct prompt injection scan on raw input before translation or LLM call.
        scan = self.injection_detector.scan(
            message,
            source="user",
            block=self.security_policy.block_injection,
            audit_logger=self.audit_logger,
        )
        if scan.blocked:
            elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
            return ChatReply(
                reply=INJECTION_REFUSAL_REPLY,
                knowledge_source="security_blocked",
                outside_indexed_documents=False,
                language=language,
                session_id=session_id,
                elapsed_ms=elapsed_ms,
                ram_available_mb=ram_available_mb(),
                citations=[],
                security={
                    "blocked": True,
                    "injection_detected": True,
                    "matched_rules": list(scan.matched_rules),
                    "risk_level": scan.risk_level,
                    "pii_redacted": False,
                    "pii_categories": [],
                    "sanitized_chunks": 0,
                },
            )

        if language == "eng":
            user_en = message
            extra_queries = None
        else:
            user_en = self.translator.to_english(message, language)
            extra_queries = [message]
            scan_en = self.injection_detector.scan(
                user_en,
                source="user_translated",
                block=self.security_policy.block_injection,
                audit_logger=self.audit_logger,
            )
            if scan_en.blocked:
                elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
                return ChatReply(
                    reply=INJECTION_REFUSAL_REPLY,
                knowledge_source="security_blocked",
                outside_indexed_documents=False,
                    language=language,
                    session_id=session_id,
                    elapsed_ms=elapsed_ms,
                    ram_available_mb=ram_available_mb(),
                    citations=[],
                    security={
                        "blocked": True,
                        "injection_detected": True,
                        "matched_rules": list(scan_en.matched_rules),
                        "risk_level": scan_en.risk_level,
                        "pii_redacted": False,
                        "pii_categories": [],
                        "sanitized_chunks": 0,
                    },
                )

        # 2. Deterministic local tool routing (after injection scans, before PII/RAG/LLM).
        if self.tool_registry is not None:
            if self.tool_router is None:
                from .tools.chat_router import ChatToolRouter
                self.tool_router = ChatToolRouter()
            outcome = self.tool_router.route_and_execute(
                user_en,
                registry=self.tool_registry,
                policy=self.security_policy,
                scheduler=self.task_scheduler,
                audit_logger=self.audit_logger,
            )
            if outcome is not None:
                answer_en = outcome.reply
                history = self._sessions.setdefault(session_id, [])
                history.append({"role": "user", "content": user_en})
                history.append({"role": "assistant", "content": answer_en})
                limit = self.max_turns * 2
                if len(history) > limit:
                    del history[:-limit]
                reply = answer_en if language == "eng" else self.translator.from_english(answer_en, language)
                elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
                log.info(
                    "chat ask session=%s lang=%s tool=%s tool_status=%s elapsed_ms=%.1f",
                    session_id, language, outcome.tool, outcome.status, elapsed_ms,
                )
                return ChatReply(
                    reply=reply,
                    language=language,
                    session_id=session_id,
                    elapsed_ms=elapsed_ms,
                    ram_available_mb=ram_available_mb(),
                    citations=[],
                    security={
                        "blocked": False,
                        "injection_detected": scan.detected,
                        "matched_rules": list(scan.matched_rules),
                        "risk_level": scan.risk_level,
                        "pii_redacted": False,
                        "pii_categories": [],
                        "sanitized_chunks": 0,
                    },
                    tool_used=outcome.to_dict(),
                    knowledge_source="local_tool",
                    outside_indexed_documents=False,
                )

        # 2. Offline PII redaction before the prompt reaches the LLM or session history.
        pii_redacted = False
        pii_categories: list[str] = []
        if self.security_policy.redact_pii:
            pii_res = self.pii_redactor.redact(user_en, audit_logger=self.audit_logger, source="chat")
            user_en = pii_res.redacted_text
            pii_redacted = pii_res.redacted
            pii_categories = list(pii_res.categories)

        history = self._sessions.setdefault(session_id, [])
        recent = history[-(self.max_turns * 2 - 1):]

        citations_out: list[dict] = []
        used_rag = False
        sanitized_chunks = 0

        if use_rag != "never" and self.rag_retriever is not None:
            retrieved = self.rag_retriever.retrieve(
                user_en,
                top_k=config.RAG_TOP_K,
                extra_queries=extra_queries,
            )
            grounded = enforce_grounding(retrieved, self.min_relevance)
            if grounded:
                used_rag = True
                safe_chunks = []
                for ch in retrieved:
                    clean_text, rules = self.injection_detector.sanitize_document_text(
                        ch.text,
                        audit_logger=self.audit_logger,
                        filename=ch.filename,
                    )
                    if rules:
                        sanitized_chunks += 1
                        safe_chunks.append(replace(ch, text=clean_text))
                    else:
                        safe_chunks.append(ch)
                messages = build_grounded_messages(user_en, safe_chunks, history=recent)
                raw_answer = self.llm.chat(messages, temperature=0.1)
                answer_en, verified = verify_citations(raw_answer, safe_chunks)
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

        if used_rag:
            knowledge_source = "indexed_documents"
        else:
            knowledge_source = "offline_model"
            answer_en = OUTSIDE_INDEXED_NOTICE + "\n\n" + answer_en

        if language == "eng":
            reply = answer_en
        else:
            protected, placeholders = protect_citations_for_translation(answer_en)
            translated = self.translator.from_english(protected, language)
            reply = restore_citations_after_translation(translated, placeholders)

        elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
        log.info(
            "chat ask session=%s lang=%s use_rag=%s grounded=%s citations=%d pii_redacted=%s sanitized_chunks=%d elapsed_ms=%.1f",
            session_id, language, use_rag, used_rag, len(citations_out),
            pii_redacted, sanitized_chunks, elapsed_ms,
        )
        return ChatReply(
            reply=reply,
            language=language,
            session_id=session_id,
            elapsed_ms=elapsed_ms,
            ram_available_mb=ram_available_mb(),
            citations=citations_out,
            security={
                "blocked": False,
                "injection_detected": scan.detected,
                "matched_rules": list(scan.matched_rules),
                "risk_level": scan.risk_level,
                "pii_redacted": pii_redacted,
                "pii_categories": pii_categories,
                "sanitized_chunks": sanitized_chunks,
            },
            knowledge_source=knowledge_source,
            outside_indexed_documents=(knowledge_source == "offline_model"),
        )
