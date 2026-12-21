"""Tests for the official Python MCP SDK integration (FastMCP and mcp.types)."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
import tomllib

import pytest
from fastapi.testclient import TestClient

from jarvis.audit import AuditLogger
from jarvis.chat import ChatService
from jarvis.ingest import DocumentStore
from jarvis.security import Permission, PermissionDeniedError, PermissionPolicy
from jarvis.server import create_app
from jarvis.tools.arduino import ArduinoController, MockSerialTransport
from jarvis.tools.chat_router import ChatToolRouter
from jarvis.tools.mcp import (
    LocalMCPServer,
    ToolRegistry,
    ToolSpec,
    build_default_registry,
)
from jarvis.tools.scheduler import TaskScheduler

PROJECT = Path(__file__).resolve().parents[1]
BUILTINS = {
    "system_info",
    "list_workspace_files",
    "read_workspace_file",
    "search_documents",
    "schedule_task",
    "list_scheduled_tasks",
    "arduino_command",
}


def _policy(*extra: Permission) -> PermissionPolicy:
    base = PermissionPolicy()
    return PermissionPolicy(allowed=base.allowed | frozenset(extra))


def _registry(tmp_path, policy: PermissionPolicy, audit: AuditLogger | None = None) -> ToolRegistry:
    store = DocumentStore(tmp_path / "jarvis.db")
    scheduler = TaskScheduler(tmp_path / "scheduler.db", audit_logger=audit)
    arduino = ArduinoController(transport=MockSerialTransport(), audit_logger=audit)
    return build_default_registry(
        document_store=store,
        rag_retriever=None,
        scheduler=scheduler,
        arduino=arduino,
        allowed_roots=(tmp_path, PROJECT),
        policy_provider=lambda: policy,
        audit_logger=audit,
    )


def _events(audit: AuditLogger, name: str) -> list[dict]:
    return [e for e in audit.read_all() if e["event"] == name]


def test_mcp_sdk_is_official_fastmcp_v1():
    import importlib.metadata as md
    from mcp.server.fastmcp import FastMCP

    version = md.version("mcp")
    assert version.split(".")[0] == "1", version
    reg = ToolRegistry()
    assert isinstance(reg.fastmcp, FastMCP)


def test_toolspec_to_mcp_tool_returns_validated_mcp_types_tool():
    from mcp import types as mcp_types

    spec = ToolSpec(
        name="echo_upper",
        description="Uppercase a string locally.",
        input_schema={"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]},
    )
    tool = spec.to_mcp_tool()
    assert isinstance(tool, mcp_types.Tool)
    assert tool.name == "echo_upper"
    assert tool.description == "Uppercase a string locally."
    assert tool.inputSchema["required"] == ["text"]


def test_fastmcp_lists_every_builtin_tool_as_mcp_types_tool(tmp_path):
    from mcp import types as mcp_types

    reg = _registry(tmp_path, _policy(Permission.RUN_TOOLS))
    tools = asyncio.run(reg.fastmcp.list_tools())
    names = {t.name for t in tools}
    assert BUILTINS <= names
    for t in tools:
        assert isinstance(t, mcp_types.Tool)
        assert t.name and isinstance(t.description, str) and t.description
        assert t.inputSchema.get("type") == "object"
        spec = reg.get_spec(t.name)
        assert t.inputSchema == spec.input_schema


def test_fastmcp_call_enforces_permission_policy_and_audit(tmp_path):
    audit = AuditLogger(tmp_path / "audit.jsonl")
    denied_policy = _policy()
    reg = _registry(tmp_path, denied_policy, audit)
    with pytest.raises(Exception) as excinfo:
        asyncio.run(reg.fastmcp.call_tool("system_info", {}))
    assert "permission" in str(excinfo.value).lower() or "denied" in str(excinfo.value).lower()
    assert _events(audit, "security.permission_denied")
    assert not _events(audit, "tool.executed")

    allowed = _policy(Permission.RUN_TOOLS)
    reg2 = _registry(tmp_path / "b", allowed, audit)
    (tmp_path / "b").mkdir(exist_ok=True)
    out = asyncio.run(reg2.fastmcp.call_tool("system_info", {}))
    text = "".join(getattr(c, "text", "") for c in out) if isinstance(out, list) else json.dumps(out)
    assert "offline" in text
    executed = _events(audit, "tool.executed")
    assert executed and executed[-1]["details"]["tool"] == "system_info"


def test_fastmcp_call_records_tool_error(tmp_path):
    audit = AuditLogger(tmp_path / "audit.jsonl")
    reg = _registry(tmp_path, _policy(Permission.RUN_TOOLS), audit)
    with pytest.raises(Exception):
        asyncio.run(reg.fastmcp.call_tool("read_workspace_file", {"path": "/etc/passwd"}))
    errs = _events(audit, "tool.error")
    assert errs and errs[-1]["details"]["tool"] == "read_workspace_file"


class _FakeLLM:
    def __init__(self):
        self.calls = 0

    def chat(self, messages, temperature=0.2):
        self.calls += 1
        return "FAKE LLM ANSWER"


class _FakeTranslator:
    def to_english(self, text, lang):
        return text

    def from_english(self, text, lang):
        return text


def _app(tmp_path, policy, reg, audit):
    store = DocumentStore(tmp_path / "jarvis.db")
    service = ChatService(
        llm=_FakeLLM(),
        translator=_FakeTranslator(),
        audit_logger=audit,
        security_policy=policy,
        tool_registry=reg,
    )
    app = create_app(
        chat_service=service,
        document_store=store,
        audit_logger=audit,
        permission_policy=policy,
        tool_registry=reg,
    )
    return TestClient(app)


def _assert_everywhere(reg, client, name, alias):
    assert name in {t.name for t in asyncio.run(reg.fastmcp.list_tools())}
    assert name in {t["name"] for t in client.get("/api/tools").json()["tools"]}
    listed = client.post("/api/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"}).json()
    assert name in {t["name"] for t in listed["result"]["tools"]}
    called = client.post(
        "/api/mcp",
        json={"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": name, "arguments": {"text": "hi"}}},
    ).json()
    assert called["result"]["data"] == {"echo": "hi"}
    router = ChatToolRouter()
    intent = router.match(alias, reg)
    assert intent is not None and intent.tool == name
    chat = client.post("/api/chat", json={"message": alias, "language": "eng"}).json()
    assert chat["tool_used"]["tool"] == name
    assert chat["tool_used"]["status"] == "ok"


def test_runtime_custom_tools_via_register_and_decorator(tmp_path):
    audit = AuditLogger(tmp_path / "audit.jsonl")
    policy = _policy(Permission.RUN_TOOLS)
    reg = _registry(tmp_path, policy, audit)
    client = _app(tmp_path, policy, reg, audit)

    reg.register(
        ToolSpec(
            name="custom_echo_a",
            description="Echo text (registered).",
            input_schema={"type": "object", "properties": {"text": {"type": "string"}}},
            category="custom",
            chat_aliases=("run custom echo a",),
        ),
        lambda args: {"echo": args.get("text", "")},
    )
    _assert_everywhere(reg, client, "custom_echo_a", "run custom echo a")

    @reg.tool(
        name="custom_echo_b",
        description="Echo text (decorator).",
        required_permission=Permission.RUN_TOOLS,
        category="custom",
        chat_aliases=("run custom echo b",),
    )
    def custom_echo_b(text: str = "") -> dict:
        return {"echo": text}

    spec_b = reg.get_spec("custom_echo_b")
    assert spec_b is not None
    assert spec_b.input_schema["properties"]["text"]["type"] == "string"
    _assert_everywhere(reg, client, "custom_echo_b", "run custom echo b")

    for name in ("custom_echo_a", "custom_echo_b"):
        assert reg.unregister(name) is True
        assert reg.get_spec(name) is None
        assert name not in {t.name for t in asyncio.run(reg.fastmcp.list_tools())}
        assert name not in {t["name"] for t in client.get("/api/tools").json()["tools"]}
    assert reg.unregister("custom_echo_a") is False


def test_decorator_infers_name_and_supports_dict_handlers(tmp_path):
    reg = ToolRegistry()

    @reg.tool(description="Double a number.")
    def double_number(value: int) -> dict:
        return {"value": value * 2}

    spec = reg.get_spec("double_number")
    assert spec is not None and spec.description == "Double a number."
    assert spec.input_schema["required"] == ["value"]
    res = reg.call_tool("double_number", {"value": 4})
    assert res.data == {"value": 8}


def test_local_mcp_server_uses_official_mcp_types(tmp_path):
    from mcp import types as mcp_types

    policy = _policy(Permission.RUN_TOOLS)
    reg = _registry(tmp_path, policy)
    server = LocalMCPServer(registry=reg, policy_provider=lambda: policy)
    assert server.uses_official_sdk is True

    init = server.handle_request({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    mcp_types.InitializeResult.model_validate(init["result"])

    listed = server.handle_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    result = mcp_types.ListToolsResult.model_validate(listed["result"])
    assert BUILTINS <= {t.name for t in result.tools}

    called = server.handle_request({
        "jsonrpc": "2.0", "id": 3, "method": "tools/call",
        "params": {"name": "system_info", "arguments": {}},
    })
    call_result = mcp_types.CallToolResult.model_validate(called["result"])
    assert call_result.isError is False
    assert isinstance(call_result.content[0], mcp_types.TextContent)
    assert json.loads(call_result.content[0].text)["offline"] is True
    assert called["result"]["data"]["offline"] is True


def test_stdio_entry_point_is_available():
    import jarvis.tools.mcp as m

    assert callable(m.main)
    assert (PROJECT / "src" / "jarvis" / "tools" / "mcp.py").read_text(encoding="utf-8").count('transport="stdio"') >= 1


_DIST_FOR_IMPORT = {
    "PIL": "pillow",
    "cv2": "opencv-python-headless",
    "cv": "opencv-python-headless",
    "serial": "pyserial",
    "pypdfium2": "pypdfium2",
    "yaml": "pyyaml",
}


def test_pyproject_declares_mcp_and_all_runtime_dependencies():
    import ast
    import sys

    data = tomllib.loads((PROJECT / "pyproject.toml").read_text(encoding="utf-8"))
    deps = data["project"]["dependencies"]
    declared = {d.split(">")[0].split("<")[0].split("=")[0].split("[")[0].strip().lower().replace("_", "-") for d in deps}
    assert "mcp" in declared
    dev = {d.split(">")[0].split("<")[0].strip().lower() for d in data["project"]["optional-dependencies"]["dev"]}
    assert {"pytest", "httpx"} <= dev

    stdlib = set(sys.stdlib_module_names)
    missing = []
    for path in (PROJECT / "src" / "jarvis").rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            mods = []
            if isinstance(node, ast.Import):
                mods = [a.name.split(".")[0] for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                mods = [node.module.split(".")[0]]
            for mod in mods:
                if mod in stdlib or mod == "jarvis":
                    continue
                dist = _DIST_FOR_IMPORT.get(mod, mod).lower().replace("_", "-")
                if dist not in declared:
                    missing.append((path.name, mod, dist))
    assert not missing, missing
