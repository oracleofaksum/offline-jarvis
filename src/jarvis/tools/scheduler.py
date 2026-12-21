"""Persistent SQLite task scheduler for Offline JARVIS."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import json
import logging
from pathlib import Path
import sqlite3
import threading
import time
from typing import Callable
import uuid

from ..audit import AuditLogger
from ..llm import ram_available_mb

log = logging.getLogger("jarvis.scheduler")

ALLOWED_TASK_ACTIONS: tuple[str, ...] = ("reminder", "health_check", "tool_call")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS scheduled_tasks (
    task_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    action TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    run_at TEXT NOT NULL,
    interval_seconds INTEGER,
    status TEXT NOT NULL,
    last_run_at TEXT,
    last_result TEXT,
    run_count INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_scheduled_tasks_status_run_at
    ON scheduled_tasks (status, run_at);
"""


def _format_utc(dt: datetime) -> str:
    utc = dt.astimezone(timezone.utc)
    return utc.strftime("%Y-%m-%dT%H:%M:%S.") + f"{utc.microsecond // 1000:03d}Z"


def _parse_utc(value: datetime | str | None) -> datetime:
    if value is None:
        return datetime.now(timezone.utc)
    if isinstance(value, datetime):
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)
    if isinstance(value, str):
        text = value.strip()
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        dt = datetime.fromisoformat(text)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    raise ValueError(f"Invalid datetime value: {value!r}")


@dataclass
class ScheduledTask:
    task_id: str
    name: str
    action: str
    payload: dict
    run_at: str
    interval_seconds: int | None
    status: str
    last_run_at: str | None
    last_result: str | None
    run_count: int
    created_at: str

    def to_dict(self) -> dict:
        return {
            "task_id": self.task_id,
            "name": self.name,
            "action": self.action,
            "payload": dict(self.payload),
            "run_at": self.run_at,
            "interval_seconds": self.interval_seconds,
            "status": self.status,
            "last_run_at": self.last_run_at,
            "last_result": self.last_result,
            "run_count": self.run_count,
            "created_at": self.created_at,
        }


class TaskScheduler:
    """SQLite-backed local task scheduler supporting one-shot and recurring tasks."""

    def __init__(self, db_path: Path | str, audit_logger: AuditLogger | None = None) -> None:
        self.db_path = Path(db_path)
        self.audit_logger = audit_logger
        self._lock = threading.RLock()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(_SCHEMA)

    @staticmethod
    def _row_to_task(row: sqlite3.Row) -> ScheduledTask:
        try:
            payload = json.loads(row["payload_json"]) if row["payload_json"] else {}
        except json.JSONDecodeError:
            payload = {}
        return ScheduledTask(
            task_id=row["task_id"],
            name=row["name"],
            action=row["action"],
            payload=payload if isinstance(payload, dict) else {},
            run_at=row["run_at"],
            interval_seconds=row["interval_seconds"],
            status=row["status"],
            last_run_at=row["last_run_at"],
            last_result=row["last_result"],
            run_count=int(row["run_count"]),
            created_at=row["created_at"],
        )

    def create_task(
        self,
        name: str,
        action: str,
        payload: dict | None = None,
        run_at: datetime | str | None = None,
        delay_seconds: int = 0,
        interval_seconds: int | None = None,
    ) -> ScheduledTask:
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Task name must be a non-empty string")
        if action not in ALLOWED_TASK_ACTIONS:
            raise ValueError(f"Unsupported task action {action!r}; allowed: {ALLOWED_TASK_ACTIONS}")
        if payload is None:
            payload_dict: dict = {}
        elif isinstance(payload, dict):
            payload_dict = dict(payload)
        else:
            raise ValueError("Task payload must be a dictionary")
        if action == "tool_call":
            tool_name = payload_dict.get("tool")
            if not isinstance(tool_name, str) or not tool_name.strip():
                raise ValueError("tool_call action requires a non-empty payload['tool'] string")
        if int(delay_seconds) < 0:
            raise ValueError("delay_seconds must be >= 0")
        if interval_seconds is not None:
            interval_seconds = int(interval_seconds)
            if interval_seconds < 1:
                raise ValueError("interval_seconds must be >= 1")

        now = datetime.now(timezone.utc)
        created_at = _format_utc(now)
        if run_at is not None:
            scheduled_dt = _parse_utc(run_at)
        else:
            scheduled_dt = now + timedelta(seconds=int(delay_seconds))
        run_at_iso = _format_utc(scheduled_dt)

        task = ScheduledTask(
            task_id=uuid.uuid4().hex[:12],
            name=name.strip(),
            action=action,
            payload=payload_dict,
            run_at=run_at_iso,
            interval_seconds=interval_seconds,
            status="pending",
            last_run_at=None,
            last_result=None,
            run_count=0,
            created_at=created_at,
        )
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO scheduled_tasks (
                    task_id, name, action, payload_json, run_at,
                    interval_seconds, status, last_run_at, last_result,
                    run_count, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    task.task_id,
                    task.name,
                    task.action,
                    json.dumps(task.payload, ensure_ascii=False),
                    task.run_at,
                    task.interval_seconds,
                    task.status,
                    task.last_run_at,
                    task.last_result,
                    task.run_count,
                    task.created_at,
                ),
            )
        log.info(
            "scheduler create task_id=%s action=%s run_at=%s interval_seconds=%s",
            task.task_id,
            task.action,
            task.run_at,
            task.interval_seconds,
        )
        if self.audit_logger is not None:
            self.audit_logger.record(
                "scheduler.create",
                status="ok",
                task_id=task.task_id,
                action=task.action,
                interval_seconds=task.interval_seconds,
            )
        return task

    def list_tasks(self, status: str | None = None, limit: int = 100) -> list[ScheduledTask]:
        limit = max(1, min(500, int(limit)))
        with self._connect() as conn:
            if status:
                rows = conn.execute(
                    "SELECT * FROM scheduled_tasks WHERE status = ? ORDER BY run_at ASC LIMIT ?",
                    (status, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM scheduled_tasks ORDER BY created_at DESC LIMIT ?",
                    (limit,),
                ).fetchall()
        return [self._row_to_task(r) for r in rows]

    def get_task(self, task_id: str) -> ScheduledTask | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM scheduled_tasks WHERE task_id = ?",
                (task_id,),
            ).fetchone()
        return self._row_to_task(row) if row is not None else None

    def cancel_task(self, task_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE scheduled_tasks SET status = 'canceled' WHERE task_id = ?",
                (task_id,),
            )
            changed = cur.rowcount > 0
        if changed:
            log.info("scheduler cancel task_id=%s", task_id)
            if self.audit_logger is not None:
                self.audit_logger.record("scheduler.cancel", status="ok", task_id=task_id)
        return changed

    def run_due_tasks(
        self,
        now: datetime | str | None = None,
        tool_executor: Callable[[str, dict], object] | None = None,
    ) -> list[dict]:
        """Execute all pending tasks with run_at <= now (thread-safe)."""
        with self._lock:
            return self._run_due_tasks_locked(now=now, tool_executor=tool_executor)

    def _run_due_tasks_locked(
        self,
        now: datetime | str | None = None,
        tool_executor: Callable[[str, dict], object] | None = None,
    ) -> list[dict]:
        now_dt = _parse_utc(now)
        now_iso = _format_utc(now_dt)

        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM scheduled_tasks WHERE status = 'pending' AND run_at <= ? ORDER BY run_at ASC",
                (now_iso,),
            ).fetchall()
        due_tasks = [self._row_to_task(r) for r in rows]

        executed: list[dict] = []
        for task in due_tasks:
            t0 = time.perf_counter()
            new_run_count = task.run_count + 1
            next_run_at = task.run_at
            try:
                if task.action == "reminder":
                    result_text = f"Reminder triggered: {task.name}"
                elif task.action == "health_check":
                    result_text = f"Health check ok: ram_available_mb={ram_available_mb()}"
                elif task.action == "tool_call":
                    if tool_executor is None:
                        raise RuntimeError("No tool executor configured for tool_call task")
                    tool_name = str(task.payload.get("tool", ""))
                    tool_args = task.payload.get("arguments") or {}
                    out = tool_executor(tool_name, tool_args)
                    result_text = f"Tool {tool_name} executed: {json.dumps(out, ensure_ascii=False)[:300]}"
                else:
                    raise ValueError(f"Unknown action: {task.action}")

                if task.interval_seconds is not None:
                    next_status = "pending"
                    next_run_at = _format_utc(now_dt + timedelta(seconds=task.interval_seconds))
                else:
                    next_status = "completed"
                audit_status = "ok"
            except Exception as exc:
                next_status = "failed"
                result_text = f"Error: {exc}"
                audit_status = "error"

            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            with self._connect() as conn:
                conn.execute(
                    """
                    UPDATE scheduled_tasks
                    SET status = ?, run_at = ?, last_run_at = ?, last_result = ?, run_count = ?
                    WHERE task_id = ?
                    """,
                    (next_status, next_run_at, now_iso, result_text, new_run_count, task.task_id),
                )

            log.info(
                "scheduler run task_id=%s action=%s status=%s run_count=%d elapsed_ms=%.2f",
                task.task_id,
                task.action,
                next_status,
                new_run_count,
                elapsed_ms,
            )
            if self.audit_logger is not None:
                self.audit_logger.record(
                    "scheduler.run",
                    status=audit_status,
                    task_id=task.task_id,
                    action=task.action,
                    task_status=next_status,
                    run_count=new_run_count,
                    elapsed_ms=elapsed_ms,
                )

            executed.append(
                {
                    "task_id": task.task_id,
                    "name": task.name,
                    "action": task.action,
                    "status": next_status,
                    "last_result": result_text,
                    "run_count": new_run_count,
                    "next_run_at": next_run_at,
                }
            )

        return executed
