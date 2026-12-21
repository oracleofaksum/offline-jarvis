"""Local Llama inference through Ollama, using only the Python standard library."""
import json
from urllib.parse import urlparse
import urllib.error
import urllib.request

from .config import DEFAULT_MODEL, OLLAMA_URL


LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


def assert_loopback_url(base_url: str) -> None:
    """Reject any LLM base URL that is not on the local loopback interface."""
    parsed = urlparse(base_url)
    host = (parsed.hostname or "").lower()
    if parsed.scheme not in ("http", "https") or host not in LOOPBACK_HOSTS:
        raise ValueError(
            f"Offline JARVIS only allows a loopback local LLM URL (127.0.0.1, localhost, ::1); got {base_url!r}"
        )


class LLMUnavailableError(RuntimeError):
    """Raised when the local Ollama server cannot be reached or fails."""


def ram_available_mb() -> float:
    """MemAvailable from /proc/meminfo, in MB."""
    try:
        with open("/proc/meminfo", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    return round(int(line.split()[1]) / 1024, 1)
    except OSError:
        pass
    return 0.0


class OllamaClient:
    """Minimal client for a local Ollama server (default 127.0.0.1:11434)."""

    def __init__(self, base_url: str = OLLAMA_URL, model: str = DEFAULT_MODEL,
                 timeout: float = 180.0):
        assert_loopback_url(base_url)
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout

    def _request(self, path: str, payload=None, timeout=None):
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        req = urllib.request.Request(
            self.base_url + path, data=data,
            headers={"Content-Type": "application/json"} if data else {},
            method="POST" if data else "GET")
        try:
            with urllib.request.urlopen(req, timeout=timeout or self.timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, OSError, ValueError) as exc:
            raise LLMUnavailableError(
                f"Ollama at {self.base_url} is not reachable or failed: {exc}. "
                "Check: systemctl status ollama; ollama list") from exc

    def is_available(self) -> bool:
        try:
            self._request("/api/tags", timeout=3)
            return True
        except LLMUnavailableError:
            return False

    def chat(self, messages, temperature: float = 0.2) -> str:
        """Send chat messages to the local model and return its reply text."""
        body = self._request("/api/chat", {
            "model": self.model,
            "messages": list(messages),
            "stream": False,
            "options": {"temperature": temperature},
        })
        text = ((body.get("message") or {}).get("content") or "").strip()
        if not text:
            raise LLMUnavailableError("Ollama returned an empty reply")
        return text
