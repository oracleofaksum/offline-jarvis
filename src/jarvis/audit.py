"""Structured server logging and a persistent JSONL audit trail for Offline JARVIS.

- ``configure_logging()`` sets up the ``jarvis`` logger hierarchy so that
  timestamped records appear in the Uvicorn console while still flowing to the
  root logger (so pytest ``caplog`` sees them too).
- ``AuditLogger`` appends one compact JSON object per line to
  ``config.AUDIT_LOG_PATH`` and mirrors every record to ``jarvis.audit``.

Only metadata is recorded (names, ids, counts, timings, status codes). Raw
document content and raw chat message text are never written.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import sys
import threading

from . import config

LOG_FORMAT = "%(asctime)s | %(levelname)-5s | %(name)s | %(message)s"
LOGGER_NAME = "jarvis"
AUDIT_LOGGER_NAME = "jarvis.audit"

_FAILURE_STATUSES = {"error", "failed"}
_WARN_STATUSES = {"duplicate", "not_found", "partial", "blocked", "denied"}


def _is_capture_handler(handler: logging.Handler) -> bool:
    """True for pytest's caplog handlers, which must not count as console output."""
    module = type(handler).__module__ or ""
    return module.startswith("_pytest") or module.startswith("pytest")


def _has_console_handler(logger: logging.Logger) -> bool:
    return any(not _is_capture_handler(h) for h in logger.handlers)


def configure_logging(level: int = logging.INFO) -> logging.Logger:
    """Configure the ``jarvis`` logger hierarchy (idempotent).

    Records always propagate to the root logger. A stderr StreamHandler is added
    to ``jarvis`` only when neither ``jarvis`` nor the root logger already has a
    real (non-pytest) handler, so Uvicorn shows the lines without duplicates.
    """
    logger = logging.getLogger(LOGGER_NAME)
    logger.setLevel(level)
    logger.propagate = True

    ours = [h for h in logger.handlers if getattr(h, "_jarvis_console", False)]
    root = logging.getLogger()
    others = [h for h in logger.handlers if h not in ours and not _is_capture_handler(h)]
    if _has_console_handler(root) or others:
        return logger
    if not ours:
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(logging.Formatter(LOG_FORMAT))
        handler.setLevel(level)
        handler._jarvis_console = True  # type: ignore[attr-defined]
        logger.addHandler(handler)
    return logger


def utc_timestamp() -> str:
    """Current UTC time as ISO-8601 with millisecond precision and a trailing Z."""
    now = datetime.now(timezone.utc)
    return now.strftime("%Y-%m-%dT%H:%M:%S.") + f"{now.microsecond // 1000:03d}Z"


def _compact(value):
    """Convert values to JSON-safe primitives without embedding large payloads."""
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, dict):
        return {str(k): _compact(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_compact(v) for v in value]
    return str(value)


def format_details(details: dict) -> str:
    parts = []
    for key, value in details.items():
        if isinstance(value, str):
            text = value if value and " " not in value else json.dumps(value, ensure_ascii=False)
        else:
            text = json.dumps(value, ensure_ascii=False)
        parts.append(f"{key}={text}")
    return " ".join(parts)


_PYTEST_DATA_DIR: Path | None = None


def default_audit_path() -> Path:
    """Resolve the default audit file.

    Normally config.AUDIT_LOG_PATH. Inside a pytest session that did not set
    JARVIS_DATA_DIR itself, a private temporary folder is used instead, so
    tests that build the app without injecting a store never append to the live
    data/audit.jsonl.
    """
    global _PYTEST_DATA_DIR
    configured = Path(config.AUDIT_LOG_PATH)
    live = Path(config.PROJECT_ROOT) / "data" / "audit.jsonl"
    if "PYTEST_CURRENT_TEST" in os.environ or "pytest" in sys.modules:
        # Only the live file is redirected; explicit or overridden paths are honored.
        if configured.resolve() != live.resolve():
            return configured
        if _PYTEST_DATA_DIR is None:
            import tempfile

            _PYTEST_DATA_DIR = Path(tempfile.mkdtemp(prefix="jarvis-pytest-audit-"))
        return _PYTEST_DATA_DIR / "audit.jsonl"
    return configured


class AuditLogger:
    """Thread-safe, append-only JSONL audit trail."""

    def __init__(self, path: Path | str | None = None):
        self.path = Path(path) if path is not None else default_audit_path()
        self._lock = threading.Lock()
        self._log = logging.getLogger(AUDIT_LOGGER_NAME)

    def record(self, event: str, status: str = "ok", details: dict | None = None, **fields) -> dict:
        """Append one audit record and mirror it to the ``jarvis.audit`` logger."""
        merged: dict = {}
        if details:
            merged.update(details)
        merged.update(fields)
        entry = {
            "timestamp": utc_timestamp(),
            "event": str(event),
            "status": str(status),
            "details": {str(k): _compact(v) for k, v in merged.items() if v is not None},
        }
        line = json.dumps(entry, ensure_ascii=False, separators=(",", ":"))
        try:
            with self._lock:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with open(self.path, "a", encoding="utf-8") as fh:
                    fh.write(line + "\n")
        except OSError as exc:
            self._log.error("audit write failed path=%s error=%s", self.path, exc)

        if status in _FAILURE_STATUSES:
            level = logging.ERROR
        elif status in _WARN_STATUSES:
            level = logging.WARNING
        else:
            level = logging.INFO
        self._log.log(level, "audit %s status=%s %s", entry["event"], entry["status"], format_details(entry["details"]))
        return entry

    def read_all(self) -> list[dict]:
        """Return every parsable record in file order (oldest first)."""
        if not self.path.exists():
            return []
        records: list[dict] = []
        with self._lock:
            with open(self.path, "r", encoding="utf-8") as fh:
                for raw in fh:
                    raw = raw.strip()
                    if not raw:
                        continue
                    try:
                        obj = json.loads(raw)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(obj, dict):
                        records.append(obj)
        return records

    def recent(self, limit: int = 50) -> list[dict]:
        """Return the newest ``limit`` records, newest first."""
        limit = max(1, int(limit))
        records = self.read_all()
        return list(reversed(records[-limit:]))
