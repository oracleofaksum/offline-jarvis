"""Production-readiness hardening tests: dynamic tools, honest Arduino demo mode, concurrency, and hygiene."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
import shutil
import subprocess

from fastapi.testclient import TestClient
import pytest

from jarvis.audit import AuditLogger
from jarvis.chat import ChatService
from jarvis.ingest import DocumentStore
from jarvis.security import Permission, PermissionPolicy
from jarvis.server import create_app
from jarvis.tools.arduino import ArduinoController, MockSerialTransport, PySerialTransport
from jarvis.tools.mcp import ToolRegistry, ToolSpec, build_default_registry
from jarvis.tools.scheduler import TaskScheduler

ROOT = Path(__file__).resolve().parents[1]
CHAT_ROUTER_PY = ROOT / "src" / "jarvis" / "tools" / "chat_router.py"
INDEX_HTML = ROOT / "src" / "jarvis" / "static" / "index.html"
README_MD = ROOT / "README.md"

BUILTIN_TOOL_NAMES = (
    "system_info",
    "list_workspace_files",
    "read_workspace_file",
    "search_documents",
    "schedule_task",
    "list_scheduled_tasks",
    "arduino_command",
)


class _FakeLLM:
    def __init__(self) -> None:
        self.calls = 0

    def chat(self, messages, temperature: float = 0.2) -> str:
        self.calls += 1
        return "FAKE LLM ANSWER"


class _FakeTranslator:
    def to_english(self, text: str, src: str) -> str:
        return text

    def from_english(self, text: str, dst: str) -> str:
        return text


class _FakeHardwareTransport:
    """Minimal real-hardware SerialTransport double (not MockSerialTransport)."""

    def __init__(self, port: str = "/dev/ttyACM0") -> None:
        self.port = port
        self._open = True
        self.sent: list[str] = []

    @property
    def is_open(self) -> bool:
        return self._open

    def open(self) -> None:
        self._open = True

    def close(self) -> None:
        self._open = False

    def send_line(self, line: str) -> str:
        self.sent.append(line)
        if line == "LED ON":
            return "OK LED ON"
        if line == "PING":
            return "PONG"
        return f"OK {line}"


def _policy(tmp_path: Path, *extra: Permission) -> PermissionPolicy:
    base = PermissionPolicy().allowed
    return PermissionPolicy(allowed=frozenset(base | set(extra)), allowed_roots=(tmp_path,))


def _build_app(tmp_path: Path, policy: PermissionPolicy, arduino: ArduinoController | None = None):
    store = DocumentStore(tmp_path / "jarvis.db")
    audit = AuditLogger(tmp_path / "audit.jsonl")
    scheduler = TaskScheduler(db_path=tmp_path / "jarvis.db", audit_logger=audit)
    ctrl = arduino or ArduinoController(transport=MockSerialTransport(), audit_logger=audit)
    registry = build_default_registry(
        document_store=store,
        rag_retriever=None,
        scheduler=scheduler,
        arduino=ctrl,
        allowed_roots=(tmp_path,),
        policy_provider=lambda: policy,
        audit_logger=audit,
    )
    llm = _FakeLLM()
    service = ChatService(
        llm=llm,
        translator=_FakeTranslator(),
        audit_logger=audit,
        security_policy=policy,
        tool_registry=registry,
        task_scheduler=scheduler,
    )
    app = create_app(
        chat_service=service,
        document_store=store,
        audit_logger=audit,
        permission_policy=policy,
        task_scheduler=scheduler,
        arduino_controller=ctrl,
        tool_registry=registry,
    )
    return TestClient(app), registry, scheduler, ctrl, llm, audit


def _chat(client: TestClient, message: str) -> dict:
    r = client.post("/api/chat", json={"message": message, "lang": "eng", "use_rag": "never"})
    assert r.status_code == 200, r.text
    return r.json()


# ---------------------------------------------------------------------------
# 1. Dynamic Tool Discovery & Zero Static Tool Naming
# ---------------------------------------------------------------------------


def test_registry_dynamic_metadata_and_unregister(tmp_path):
    pol = _policy(tmp_path, Permission.RUN_TOOLS)
    client, registry, _, _, _, _ = _build_app(tmp_path, pol)

    assert registry.get_spec("nonexistent_tool") is None
    hw_specs = registry.find_by_category("hardware")
    assert len(hw_specs) >= 1
    assert all(s.category == "hardware" for s in hw_specs)

    tools_meta = registry.list_tools()
    assert all("category" in t for t in tools_meta)

    custom_spec = ToolSpec(
        name="custom_metric_tool",
        description="Return a synthetic offline metric reading.",
        input_schema={
            "type": "object",
            "properties": {"metric": {"type": "string"}, "value": {"type": "integer"}},
        },
        required_permission=Permission.RUN_TOOLS,
        category="custom",
        chat_aliases=("check custom metric",),
    )
    registry.register(custom_spec, lambda args: {"metric": args.get("metric", "default"), "value": args.get("value", 7)})

    assert registry.get_spec("custom_metric_tool") == custom_spec
    assert any(s.name == "custom_metric_tool" for s in registry.find_by_category("custom"))

    assert registry.unregister("custom_metric_tool") is True
    assert registry.unregister("custom_metric_tool") is False
    assert registry.get_spec("custom_metric_tool") is None


def test_runtime_custom_tool_discovery_and_execution(tmp_path):
    pol = _policy(tmp_path, Permission.RUN_TOOLS, Permission.HARDWARE_SERIAL)
    client, registry, _, _, llm, _ = _build_app(tmp_path, pol)

    registry.register(
        ToolSpec(
            name="custom_metric_tool",
            description="Report a custom offline metric value.",
            input_schema={
                "type": "object",
                "properties": {"metric": {"type": "string"}, "value": {"type": "integer"}},
            },
            required_permission=Permission.RUN_TOOLS,
            category="custom",
            chat_aliases=("check custom metric",),
        ),
        lambda args: {"metric": args.get("metric", "cpu_load"), "value": args.get("value", 42)},
    )

    # 1) GET /api/tools lists it dynamically
    res = client.get("/api/tools")
    assert res.status_code == 200
    names = [t["name"] for t in res.json()["tools"]]
    assert "custom_metric_tool" in names

    # 2) POST /api/mcp tools/list lists it dynamically
    mcp_list = client.post("/api/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
    assert mcp_list.status_code == 200
    mcp_names = [t["name"] for t in mcp_list.json()["result"]["tools"]]
    assert "custom_metric_tool" in mcp_names

    # 3) Chat "List your available tools" includes it dynamically
    listed = _chat(client, "List your available tools")
    assert "custom_metric_tool" in listed["reply"]

    # 4) Execute via /tool with JSON arguments
    r1 = _chat(client, '/tool custom_metric_tool {"metric":"temp","value":99}')
    assert r1["tool_used"]["tool"] == "custom_metric_tool"
    assert r1["tool_used"]["status"] == "ok"
    assert "99" in r1["reply"]

    # 5) Execute via "run tool <name>"
    r2 = _chat(client, "run tool custom_metric_tool")
    assert r2["tool_used"]["tool"] == "custom_metric_tool"
    assert r2["tool_used"]["status"] == "ok"
    assert "42" in r2["reply"]

    # 6) Execute via declarative chat_alias
    r3 = _chat(client, "Please check custom metric?")
    assert r3["tool_used"]["tool"] == "custom_metric_tool"
    assert r3["tool_used"]["status"] == "ok"
    assert "cpu_load" in r3["reply"]

    # 7) Execute via MCP JSON-RPC tools/call
    mcp_call = client.post(
        "/api/mcp",
        json={
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {"name": "custom_metric_tool", "arguments": {"metric": "disk", "value": 15}},
        },
    )
    assert mcp_call.status_code == 200
    assert mcp_call.json()["result"]["data"] == {"metric": "disk", "value": 15}
    assert llm.calls == 0


def test_unregistered_builtin_tools_do_not_crash_router(tmp_path):
    pol = _policy(tmp_path, Permission.RUN_TOOLS, Permission.HARDWARE_SERIAL)
    client, registry, _, _, llm, _ = _build_app(tmp_path, pol)

    assert registry.unregister("arduino_command") is True
    assert registry.unregister("system_info") is True

    # Neither should crash; both should fall through cleanly to chat
    r_ard = _chat(client, "Turn Arduino LED on")
    assert r_ard.get("tool_used") is None
    assert r_ard["reply"].endswith("FAKE LLM ANSWER")

    r_sys = _chat(client, "Check system info")
    assert r_sys.get("tool_used") is None
    assert r_sys["reply"].endswith("FAKE LLM ANSWER")
    assert llm.calls == 2


def test_chat_router_has_no_static_builtin_tool_names():
    src = CHAT_ROUTER_PY.read_text(encoding="utf-8")
    for name in BUILTIN_TOOL_NAMES:
        assert name not in src, f"Hardcoded tool name {name!r} found in chat_router.py"


# ---------------------------------------------------------------------------
# 2. Honest Arduino DEMO / SIMULATED Labeling
# ---------------------------------------------------------------------------


def test_simulated_arduino_status_and_chat_are_explicitly_labeled_demo(tmp_path):
    pol = _policy(tmp_path, Permission.RUN_TOOLS, Permission.HARDWARE_SERIAL)
    client, _, _, ctrl, _, _ = _build_app(tmp_path, pol)

    st = ctrl.status()
    assert st["simulated"] is True
    assert st["hardware_connected"] is False
    assert st["notice"] is not None
    assert "DEMO" in st["notice"] and "SIMULATED" in st["notice"]
    assert "no physical Arduino connected" in st["notice"]

    api_st = client.get("/api/hardware/arduino/status").json()
    assert api_st["simulated"] is True
    assert api_st["hardware_connected"] is False
    assert "no physical Arduino connected" in (api_st.get("notice") or "")

    res = ctrl.send_command("LED ON", policy=pol)
    assert res["simulated"] is True
    assert res["hardware_connected"] is False
    assert "DEMO" in (res.get("notice") or "")

    chat_res = _chat(client, "Turn Arduino LED on")
    assert chat_res["tool_used"]["status"] == "ok"
    assert "DEMO / SIMULATED" in chat_res["reply"]
    assert "no physical Arduino connected" in chat_res["reply"]
    assert "OK LED ON" in chat_res["reply"]


def test_real_serial_transport_not_labeled_demo(tmp_path):
    pol = _policy(tmp_path, Permission.RUN_TOOLS, Permission.HARDWARE_SERIAL)
    fake_hw = _FakeHardwareTransport(port="/dev/ttyACM0")
    ctrl = ArduinoController(transport=fake_hw, port="/dev/ttyACM0")
    client, _, _, _, _, _ = _build_app(tmp_path, pol, arduino=ctrl)

    st = ctrl.status()
    assert st["mode"] == "serial"
    assert st["simulated"] is False
    assert st["hardware_connected"] is True
    assert st["notice"] is None

    chat_res = _chat(client, "Turn Arduino LED on")
    assert chat_res["tool_used"]["status"] == "ok"
    assert "DEMO" not in chat_res["reply"]
    assert "SIMULATED" not in chat_res["reply"]
    assert "/dev/ttyACM0" in chat_res["reply"]
    assert "OK LED ON" in chat_res["reply"]
    assert fake_hw.sent == ["LED ON"]


def test_nonexistent_physical_serial_port_fails_loudly():
    ctrl = ArduinoController(port="/dev/ttyACM99")
    assert ctrl.mode == "serial"
    assert ctrl.status()["simulated"] is False
    assert ctrl.status()["hardware_connected"] is False
    with pytest.raises(RuntimeError, match="does not exist|pyserial"):
        ctrl.send_command("PING")


# ---------------------------------------------------------------------------
# 3. Concurrency, Edge Cases, Security, UI, and README Hygiene
# ---------------------------------------------------------------------------


def test_malformed_json_without_closing_brace_returns_clean_error(tmp_path):
    pol = _policy(tmp_path, Permission.RUN_TOOLS)
    client, _, _, _, llm, _ = _build_app(tmp_path, pol)

    r_bad = _chat(client, "/tool system_info {bad json")
    assert r_bad["tool_used"]["tool"] == "system_info"
    assert r_bad["tool_used"]["status"] == "error"
    assert "json" in r_bad["reply"].lower()

    r_unknown = _chat(client, "/tool does_not_exist")
    assert r_unknown["tool_used"]["tool"] == "does_not_exist"
    assert r_unknown["tool_used"]["status"] == "error"
    assert llm.calls == 0


def test_concurrent_scheduler_run_due_executes_oneshot_exactly_once(tmp_path):
    sched = TaskScheduler(db_path=tmp_path / "sched.db")
    task = sched.create_task(
        name="Single-fire backup",
        action="reminder",
        payload={"message": "Run once"},
        delay_seconds=0,
    )

    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(sched.run_due_tasks) for _ in range(8)]
        results = [f.result() for f in futures]

    total_runs = sum(len(batch) for batch in results)
    assert total_runs == 1
    updated = sched.get_task(task.task_id)
    assert updated is not None
    assert updated.status == "completed"
    assert updated.run_count == 1


def test_concurrent_mock_serial_transport_thread_safe():
    transport = MockSerialTransport()
    cmds = ["PING", "LED ON", "LED OFF", "READ_SENSOR TEMP", "STATUS"] * 10
    with ThreadPoolExecutor(max_workers=8) as pool:
        responses = list(pool.map(transport.send_line, cmds))
    assert len(responses) == len(cmds)
    assert all(isinstance(r, str) and r for r in responses)


def test_symlink_escape_blocked_in_read_workspace_file(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    outside = tmp_path / "secret.txt"
    outside.write_text("TOP SECRET OUTSIDE WORKSPACE", encoding="utf-8")
    link = workspace / "escape.txt"
    link.symlink_to(outside)

    pol = _policy(workspace, Permission.RUN_TOOLS)
    client, _, _, _, llm, _ = _build_app(workspace, pol)

    res = _chat(client, f"read workspace file {link}")
    assert res["tool_used"]["status"] == "error"
    assert "TOP SECRET" not in res["reply"]
    assert llm.calls == 0


def test_ui_demo_labeling_no_static_tools_and_hygiene():
    html = INDEX_HTML.read_text(encoding="utf-8")
    assert "DEMO / SIMULATED" in html
    assert "no physical Arduino connected" in html
    for name in BUILTIN_TOOL_NAMES:
        assert name not in html, f"Hardcoded tool name {name!r} found in index.html"
    assert "\u2014" not in html
    assert not re.search(r"https?://", html)
    scripts = re.findall(r"<script>(.*?)<\/script>", html, flags=re.S)
    assert scripts
    node = shutil.which("node")
    if node:
        for s in scripts:
            p = subprocess.run([node, "--check", "-"], input=s, text=True, capture_output=True)
            assert p.returncode == 0, p.stderr


def test_readme_launch_command_assumptions_and_hygiene():
    readme = README_MD.read_text(encoding="utf-8")
    expected_cmd = (
        "JARVIS_ALLOW_TOOLS=1 JARVIS_ALLOW_HARDWARE_SERIAL=1 "
        "PYTHONPATH=src uvicorn jarvis.server:app --host 127.0.0.1 --port 8000"
    )
    assert expected_cmd in readme
    assert "## Assumptions & Operational Boundaries" in readme
    assert "\u2014" not in readme
    assert not re.search(r"\bPhase\s+[0-9]+\b", readme)
    assert "Oracle of Aksum" not in readme
    assert "retrieval encoder" in readme.lower()
    assert "relevance ranker" in readme.lower()
