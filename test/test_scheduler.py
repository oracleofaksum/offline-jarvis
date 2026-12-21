"""Tests for the persistent SQLite task scheduler and its API endpoints."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import pytest
from fastapi.testclient import TestClient

from jarvis.audit import AuditLogger
from jarvis.ingest import DocumentStore
from jarvis.security import Permission, PermissionPolicy
from jarvis.server import create_app
from jarvis.tools.scheduler import ScheduledTask, TaskScheduler


def _policy_run_tools() -> PermissionPolicy:
    base = PermissionPolicy()
    return PermissionPolicy(allowed=base.allowed | {Permission.RUN_TOOLS})


def test_scheduler_create_list_cancel_and_persistence(tmp_path):
    db_path = tmp_path / "jarvis.db"
    audit = AuditLogger(tmp_path / "audit.jsonl")
    sched = TaskScheduler(db_path=db_path, audit_logger=audit)

    task = sched.create_task(
        name="Morning backup check",
        action="reminder",
        payload={"note": "Check USB drive"},
        delay_seconds=60,
    )
    assert isinstance(task, ScheduledTask)
    assert task.status == "pending"
    assert task.run_count == 0

    # Re-open from SQLite to confirm persistence
    sched2 = TaskScheduler(db_path=db_path, audit_logger=audit)
    fetched = sched2.get_task(task.task_id)
    assert fetched is not None
    assert fetched.name == "Morning backup check"
    assert len(sched2.list_tasks()) == 1

    # Cancel task
    assert sched2.cancel_task(task.task_id) is True
    assert sched2.get_task(task.task_id).status == "canceled"
    assert sched2.cancel_task("missing-id") is False

    events = [e["event"] for e in audit.read_all()]
    assert "scheduler.create" in events
    assert "scheduler.cancel" in events


def test_scheduler_validation_rejects_bad_inputs(tmp_path):
    sched = TaskScheduler(db_path=tmp_path / "jarvis.db")
    with pytest.raises(ValueError):
        sched.create_task(name="", action="reminder")
    with pytest.raises(ValueError):
        sched.create_task(name="Bad action", action="shell_exec")
    with pytest.raises(ValueError):
        sched.create_task(name="Bad interval", action="reminder", interval_seconds=0)
    with pytest.raises(ValueError):
        sched.create_task(name="Missing tool name", action="tool_call", payload={})


def test_scheduler_run_due_one_shot_recurring_and_tool_call(tmp_path):
    db_path = tmp_path / "jarvis.db"
    audit = AuditLogger(tmp_path / "audit.jsonl")
    sched = TaskScheduler(db_path=db_path, audit_logger=audit)

    now = datetime(2026, 12, 21, 10, 0, 0, tzinfo=timezone.utc)
    past = (now - timedelta(seconds=30)).strftime("%Y-%m-%dT%H:%M:%S.000Z")
    future = (now + timedelta(seconds=300)).strftime("%Y-%m-%dT%H:%M:%S.000Z")

    t_rem = sched.create_task(name="Water plants", action="reminder", run_at=past)
    t_health = sched.create_task(name="Periodic health", action="health_check", run_at=past, interval_seconds=60)
    t_tool = sched.create_task(name="Sys snapshot", action="tool_call", payload={"tool": "system_info", "arguments": {}}, run_at=past)
    t_future = sched.create_task(name="Later task", action="reminder", run_at=future)

    called = []
    def fake_exec(tool_name, args):
        called.append((tool_name, args))
        return {"offline": True}

    ran = sched.run_due_tasks(now=now, tool_executor=fake_exec)
    assert len(ran) == 3
    assert called == [("system_info", {})]

    # One-shot reminder -> completed
    assert sched.get_task(t_rem.task_id).status == "completed"
    assert sched.get_task(t_rem.task_id).run_count == 1
    assert "Water plants" in sched.get_task(t_rem.task_id).last_result

    # Recurring health check -> still pending with advanced run_at
    h_after = sched.get_task(t_health.task_id)
    assert h_after.status == "pending"
    assert h_after.run_count == 1
    assert h_after.run_at > past

    # Tool call -> completed
    assert sched.get_task(t_tool.task_id).status == "completed"

    # Future task untouched
    assert sched.get_task(t_future.task_id).status == "pending"
    assert sched.get_task(t_future.task_id).run_count == 0

    run_events = [e for e in audit.read_all() if e["event"] == "scheduler.run"]
    assert len(run_events) == 3


def test_scheduler_api_endpoints_and_permission_gating(tmp_path):
    store = DocumentStore(tmp_path / "jarvis.db")
    audit = AuditLogger(tmp_path / "audit.jsonl")

    # Default policy: GET /api/tasks works, mutations return 403
    app_default = create_app(document_store=store, audit_logger=audit)
    c_def = TestClient(app_default)
    assert c_def.get("/api/tasks").status_code == 200
    assert c_def.post("/api/tasks", json={"name": "Ping", "action": "reminder"}).status_code == 403
    assert c_def.post("/api/tasks/run-due").status_code == 403
    assert c_def.delete("/api/tasks/nonexistent").status_code == 403

    # Enabled policy: full create -> list -> run-due -> cancel lifecycle
    app_ok = create_app(
        document_store=store,
        audit_logger=audit,
        permission_policy=_policy_run_tools(),
    )
    c_ok = TestClient(app_ok)

    r_create = c_ok.post(
        "/api/tasks",
        json={"name": "Check solar battery", "action": "reminder", "delay_seconds": 0},
    )
    assert r_create.status_code == 201
    tid = r_create.json()["task_id"]

    r_list = c_ok.get("/api/tasks")
    assert r_list.status_code == 200
    assert r_list.json()["count"] == 1

    r_run = c_ok.post("/api/tasks/run-due")
    assert r_run.status_code == 200
    assert r_run.json()["count"] == 1
    assert r_run.json()["executed"][0]["status"] == "completed"

    # Create a future task and cancel it
    r_create2 = c_ok.post(
        "/api/tasks",
        json={"name": "Evening check", "action": "health_check", "delay_seconds": 3600},
    )
    tid2 = r_create2.json()["task_id"]
    r_del = c_ok.delete(f"/api/tasks/{tid2}")
    assert r_del.status_code == 200
    assert r_del.json()["canceled"] is True

    assert c_ok.delete("/api/tasks/does-not-exist").status_code == 404
