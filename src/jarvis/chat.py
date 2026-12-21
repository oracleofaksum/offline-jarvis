"""Chat service: language routing, local LLM call and per-session history.

English goes straight to the LLM. Amharic, Afaan Oromo and Tigrinya are
translated to English, answered by the LLM, then translated back. History is
kept in English so later turns stay consistent.
"""
import time
from dataclasses import asdict, dataclass

from .config import MAX_HISTORY_TURNS, is_supported_language
from .llm import ram_available_mb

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

    def to_dict(self) -> dict:
        return asdict(self)


class ChatService:
    def __init__(self, llm=None, translator=None, max_turns: int = MAX_HISTORY_TURNS):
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
        self._sessions: dict[str, list[dict]] = {}

    def get_history(self, session_id: str = "default") -> list[dict]:
        return [dict(m) for m in self._sessions.get(session_id, [])]

    def clear_session(self, session_id: str = "default") -> bool:
        return self._sessions.pop(session_id, None) is not None

    def ask(self, message, language: str = "eng", session_id: str = "default") -> ChatReply:
        t0 = time.perf_counter()
        if not is_supported_language(language):
            raise ValueError(f"unsupported language: {language!r} (supported: eng, amh, orm, tir)")
        if not isinstance(message, str) or not message.strip():
            raise ValueError("message must not be empty")
        message = message.strip()
        session_id = session_id or "default"

        if language == "eng":
            user_en = message
        else:
            user_en = self.translator.to_english(message, language)

        history = self._sessions.setdefault(session_id, [])
        recent = history[-(self.max_turns * 2 - 1):]
        messages = [{"role": "system", "content": SYSTEM_PROMPT}, *recent,
                    {"role": "user", "content": user_en}]
        answer_en = self.llm.chat(messages, temperature=0.2)

        history.append({"role": "user", "content": user_en})
        history.append({"role": "assistant", "content": answer_en})
        limit = self.max_turns * 2
        if len(history) > limit:
            del history[:-limit]

        reply = answer_en if language == "eng" else self.translator.from_english(answer_en, language)
        return ChatReply(
            reply=reply,
            language=language,
            session_id=session_id,
            elapsed_ms=round((time.perf_counter() - t0) * 1000, 1),
            ram_available_mb=ram_available_mb(),
        )
