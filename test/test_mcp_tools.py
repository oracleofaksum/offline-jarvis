"""Tests for local MCP tool registry, JSON-RPC 2.0 server, built-in tools, and permissions."""
from __future__ import annotations

from pathlib import Path
import pytest
from fastapi.testclient import TestClient

from jarvis.audit import AuditLogger
from jarvis.ingest import DocumentStore, IngestionPipeline
from jarvis.security import Permission, PermissionDeniedError, PermissionPolicy
from jarvis.server import create_app
from jarvis.tools.arduino import ArduinoController, MockSerialTransport
from jarvis.tools.mcp import (
    LocalMCPServer,
    ToolNotFoundError,
    ToolRegistry,
    ToolResult,
    ToolSpec,
    build_default_registry,
)
from jarvis.tools.scheduler import TaskScheduler


def _policy_with(*extra: Permission, allowed_roots: tuple[Path, ...] | None = None) -> PermissionPolicy:
    base = PermissionPolicy()
    kwargs = {"allowed": base.allowed | frozenset(extra)}
    if allowed_roots is not None:
        kwargs["allowed_roots"] = allowed_roots
    return PermissionPolicy(**kwargs)


def test_tool_registry_register_list_and_call(tmp_path):
    audit = AuditLogger(tmp_path / "audit.jsonl")
    reg = ToolRegistry(audit_logger=audit)
    reg.register(
        ToolSpec(
            name="echo_upper",
            description="Uppercase a string locally.",
            input_schema={"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]},
        ),
        lambda args: {"text": str(args["text"]).upper()},
    )

    tools = reg.list_tools()
    assert len(tools) == 1
    assert tools[0]["name"] == "echo_upper"
    assert tools[0]["required_permission"] == "run_tools"

    # Denied by default policy
    with pytest.raises(PermissionDeniedError):
        reg.call_tool("echo_upper", {"text": "hello"}, policy=PermissionPolicy())

    # Allowed with RUN_TOOLS
    res = reg.call_tool("echo_upper", {"text": "hello"}, policy=_policy_with(Permission.RUN_TOOLS))
    assert isinstance(res, ToolResult)
    assert res.ok is True
    assert res.data == {"text": "HELLO"}
    assert res.elapsed_ms >= 0.0

    # Audit trail records both denied and ok calls without raw text payload
    events = [e for e in audit.read_all() if e["event"] == "tool.call"]
    assert len(events) == 2
    assert events[0]["status"] == "denied"
    assert events[1]["status"] == "ok"
    assert events[1]["details"]["tool"] == "echo_upper"
    raw_audit = (tmp_path / "audit.jsonl").read_text(encoding="utf-8")
    assert "HELLO" not in raw_audit

    with pytest.raises(ToolNotFoundError):
        reg.call_tool("does_not_exist", {}, policy=_policy_with(Permission.RUN_TOOLS))


def test_builtin_workspace_tools_and_pii_redaction(tmp_path):
    workspace = tmp_path / "ws"
    workspace.mkdir()
    note = workspace / "note.txt"
    note.write_text("Contact abebe.test@example.org or +251 911 234 567 for info.", encoding="utf-8")

    store = DocumentStore(tmp_path / "jarvis.db")
    scheduler = TaskScheduler(tmp_path / "jarvis.db")
    arduino = ArduinoController(transport=MockSerialTransport())
    policy = _policy_with(Permission.RUN_TOOLS, allowed_roots=(workspace,))
    audit = AuditLogger(tmp_path / "audit.jsonl")

    reg = build_default_registry(
        document_store=store,
        rag_retriever=None,
        scheduler=scheduler,
        arduino=arduino,
        allowed_roots=(workspace,),
        policy_provider=lambda: policy,
        audit_logger=audit,
    )

    sys_res = reg.call_tool("system_info", {}, policy=policy)
    assert sys_res.ok is True
    assert sys_res.data["offline"] is True
    assert sys_res.data["indexed_documents"] == 0
    assert sys_res.data["ram_total_gb"] > 0

    ls_res = reg.call_tool("list_workspace_files", {}, policy=policy)
    assert ls_res.ok is True
    assert any(entry["name"] == "note.txt" for entry in ls_res.data["files"])

    read_res = reg.call_tool("read_workspace_file", {"path": str(note)}, policy=policy)
    assert read_res.ok is True
    assert "abebe.test@example.org" not in read_res.data["content"]
    assert "911 234 567" not in read_res.data["content"]
    assert read_res.data["pii_redacted"] is True
    assert "REDACTED" in read_res.data["content"]

    # Path traversal blocked
    with pytest.raises(ValueError):
        reg.call_tool("read_workspace_file", {"path": "/etc/passwd"}, policy=policy)
    with pytest.raises(ValueError):
        reg.call_tool("list_workspace_files", {"path": str(workspace / "..")}, policy=policy)


def test_builtin_search_documents_tool(tmp_path):
    store = DocumentStore(tmp_path / "jarvis.db")
    IngestionPipeline(store=store).ingest_bytes(
        "solar_guide.txt",
        b"Solar microgrids store energy in lithium iron phosphate batteries for offline schools.",
    )
    scheduler = TaskScheduler(tmp_path / "jarvis.db")
    arduino = ArduinoController(transport=MockSerialTransport())
    policy = _policy_with(Permission.RUN_TOOLS, allowed_roots=(tmp_path,))
    reg = build_default_registry(
        document_store=store,
        rag_retriever=None,
        scheduler=scheduler,
        arduino=arduino,
        allowed_roots=(tmp_path,),
        policy_provider=lambda: policy,
    )

    res = reg.call_tool("search_documents", {"query": "lithium iron phosphate", "top_k": 3}, policy=policy)
    assert res.ok is True
    assert res.data["count"] >= 1
    assert res.data["results"][0]["filename"] == "solar_guide.txt"
    assert res.data["results"][0]["page_number"] == 1


def test_local_mcp_server_jsonrpc_protocol(tmp_path):
    store = DocumentStore(tmp_path / "jarvis.db")
    scheduler = TaskScheduler(tmp_path / "jarvis.db")
    arduino = ArduinoController(transport=MockSerialTransport())
    policy = _policy_with(Permission.RUN_TOOLS, allowed_roots=(tmp_path,))
    reg = build_default_registry(
        document_store=store,
        rag_retriever=None,
        scheduler=scheduler,
        arduino=arduino,
        allowed_roots=(tmp_path,),
        policy_provider=lambda: policy,
    )
    mcp = LocalMCPServer(registry=reg, policy_provider=lambda: policy)

    init_resp = mcp.handle_request({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    assert init_resp["jsonrpc"] == "2.0"
    assert init_resp["id"] == 1
    assert init_resp["result"]["serverInfo"]["name"] == "offline-jarvis"
    assert "tools" in init_resp["result"]["capabilities"]

    list_resp = mcp.handle_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    tool_names = {t["name"] for t in list_resp["result"]["tools"]}
    assert {"system_info", "list_workspace_files", "read_workspace_file", "search_documents", "schedule_task", "list_scheduled_tasks", "arduino_command"} <= tool_names

    call_resp = mcp.handle_request({
        "jsonrpc": "2.0",
        "id": 3,
        "method": "tools/call",
        "params": {"name": "system_info", "arguments": {}},
    })
    assert call_resp["result"]["isError"] is False
    assert call_resp["result"]["data"]["offline"] is True

    # Unknown method -> -32601
    bad_method = mcp.handle_request({"jsonrpc": "2.0", "id": 4, "method": "prompts/unknown"})
    assert bad_method["error"]["code"] == -32601

    # Permission denied -> -32003 (arduino_command requires HARDWARE_SERIAL)
    denied = mcp.handle_request({
        "jsonrpc": "2.0",
        "id": 5,
        "method": "tools/call",
        "params": {"name": "arduino_command", "arguments": {"command": "PING"}},
    })
    assert denied["error"]["code"] == -32003


def test_api_tools_and_mcp_endpoints_permission_gating(tmp_path):
    store = DocumentStore(tmp_path / "jarvis.db")
    audit = AuditLogger(tmp_path / "audit.jsonl")

    # Default policy denies tool calls with HTTP 403
    app_default = create_app(document_store=store, audit_logger=audit)
    client_default = TestClient(app_default)

    health = client_default.get("/health")
    assert health.status_code == 200
    assert health.json()["tools_count"] >= 7

    r_list = client_default.get("/api/tools")
    assert r_list.status_code == 200
    body = r_list.json()
    assert body["count"] >= 7
    assert body["tools_enabled"] is False
    assert body["hardware_serial_enabled"] is False

    r_denied = client_default.post("/api/tools/call", json={"tool": "system_info", "arguments": {}})
    assert r_denied.status_code == 403

    r_mcp_denied = client_default.post(
        "/api/mcp",
        json={"jsonrpc": "2.0", "id": 9, "method": "tools/call", "params": {"name": "system_info", "arguments": {}}},
    )
    assert r_mcp_denied.status_code == 200
    assert r_mcp_denied.json()["error"]["code"] == -32003

    # Enabled RUN_TOOLS allows /api/tools/call and /api/mcp tools/call
    app_enabled = create_app(
        document_store=store,
        audit_logger=audit,
        permission_policy=_policy_with(Permission.RUN_TOOLS, allowed_roots=(tmp_path,)),
    )
    client_enabled = TestClient(app_enabled)

    r_ok = client_enabled.post("/api/tools/call", json={"tool": "system_info", "arguments": {}})
    assert r_ok.status_code == 200
    assert r_ok.json()["ok"] is True
    assert r_ok.json()["data"]["offline"] is True

    r_404 = client_enabled.post("/api/tools/call", json={"tool": "nonexistent_tool", "arguments": {}})
    assert r_404.status_code == 404

    r_mcp_init = client_enabled.post("/api/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "initialize"})
    assert r_mcp_init.status_code == 200
    assert r_mcp_init.json()["result"]["serverInfo"]["name"] == "offline-jarvis"
