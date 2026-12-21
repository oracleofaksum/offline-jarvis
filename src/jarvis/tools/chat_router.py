"""Dynamic, deterministic offline chat router for local MCP tools and the task scheduler.

All tool discovery and execution is driven dynamically from ToolRegistry
(using tool names, categories, schemas, and declarative chat_aliases).
No built-in tool names are hardcoded in this module, so custom tools
registered at runtime work automatically and unregistered tools never
cause crashes.

Direct prompt injection scanning always runs in ChatService before this
router is consulted.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import logging
import re
from typing import Any

from ..security import Permission, PermissionDeniedError, PermissionPolicy, check_permission
from .mcp import ToolNotFoundError, ToolRegistry, ToolSpec
from .scheduler import TaskScheduler

log = logging.getLogger("jarvis.tools")

ENABLE_TOOLS_FLAG = "JARVIS_ALLOW_TOOLS=1"
ENABLE_HARDWARE_FLAG = "JARVIS_ALLOW_HARDWARE_SERIAL=1"
_QUOTES = "\"'" + chr(96)

_SENSOR_MAP = {
    "temp": "TEMP",
    "temperature": "TEMP",
    "humidity": "HUMIDITY",
    "light": "LIGHT",
    "soil": "SOIL",
}

_POLITE_PREFIX = r"(?:please\s+|jarvis[,\s]+|hey\s+jarvis[,\s]+|can\s+you\s+|could\s+you\s+|would\s+you\s+)*"
_POLITE_SUFFIX = r"(?:\s+please)?\s*[?.!]*"
_STRIP_POLITE = re.compile(r"^\s*" + _POLITE_PREFIX + r"(?P<body>.+?)" + _POLITE_SUFFIX + r"\s*$", re.IGNORECASE)


def _rx(body: str) -> re.Pattern[str]:
    return re.compile(r"^\s*" + _POLITE_PREFIX + r"(?:" + body + r")" + _POLITE_SUFFIX + r"\s*$", re.IGNORECASE)


def _normalize_phrase(text: str) -> str:
    m = _STRIP_POLITE.match(text.strip())
    body = m.group("body") if m else text.strip()
    return " ".join(body.lower().split())


_BT = chr(96)
_TRAILING_PUNCT = " 	.!?,;:" + _BT


def _strip_stray_markup(text: str) -> str:
    """Remove stray backticks and trailing punctuation around a chat command.

    Examples: "ping arduino" + backtick, backtick-wrapped commands.
    Explicit "/tool" JSON commands only lose wrapping backticks so the JSON
    body itself stays intact.
    """
    t = text.strip()
    wrapped = False
    while len(t) >= 2 and t.startswith(_BT) and t.endswith(_BT):
        t = t[1:-1].strip()
        wrapped = True
    if wrapped:
        t = t.rstrip(_TRAILING_PUNCT.replace(_BT, "")).strip()
        while len(t) >= 2 and t.startswith(_BT) and t.endswith(_BT):
            t = t[1:-1].strip()
    if re.match(r"^(?:/tool|(?:run|use|call|execute)\s+tool)\b", t, re.IGNORECASE):
        return t
    t = t.replace(_BT, "")
    return t.rstrip(_TRAILING_PUNCT).strip()


def _normalize_hardware_phrase(cmd: str) -> str:
    """Map natural-language hardware phrases to allowlisted Arduino commands.

    Unrecognized text is returned unchanged (uppercased by the allowlist later)
    so genuinely disallowed commands are still rejected by the strict allowlist.
    """
    raw = cmd.strip().strip(_QUOTES).strip()
    phrase = " ".join(raw.lower().replace(_BT, "").split()).rstrip(".!?")
    phrase = re.sub(r"^(?:please\s+)", "", phrase)
    m = re.fullmatch(r"(?:turn|switch|set)\s+(?:the\s+)?(?:arduino\s+)?(?:led|light)\s+(on|off)", phrase) or \
        re.fullmatch(r"(?:turn|switch)\s+(on|off)\s+(?:the\s+)?(?:arduino\s+)?(?:led|light)", phrase) or \
        re.fullmatch(r"(?:led|light)\s+(on|off)", phrase)
    if m:
        return "LED " + m.group(1).upper()
    m = re.fullmatch(r"(?:turn|switch|set)\s+(?:the\s+)?(?:arduino\s+)?relay\s+([1-4])\s+(on|off)", phrase) or \
        re.fullmatch(r"(?:turn|switch)\s+(on|off)\s+(?:the\s+)?(?:arduino\s+)?relay\s+([1-4])", phrase) or \
        re.fullmatch(r"relay\s+([1-4])\s+(on|off)", phrase)
    if m:
        groups = m.groups()
        if groups[0] in ("on", "off"):
            state, idx = groups[0], groups[1]
        else:
            idx, state = groups[0], groups[1]
        return "RELAY " + idx + " " + state.upper()
    m = re.fullmatch(r"(?:read|get|check)\s+(?:the\s+)?(temperature|temp|humidity|light|soil)(?:\s+sensor)?", phrase) or \
        re.fullmatch(r"(temperature|temp|humidity|light|soil)\s+sensor", phrase)
    if m:
        return "READ_SENSOR " + _SENSOR_MAP[m.group(1)]
    if phrase in ("ping", "send ping", "ping arduino"):
        return "PING"
    if phrase in ("status", "get status", "check status"):
        return "STATUS"
    return raw


@dataclass
class ChatToolOutcome:
    """Result of a chat message that was handled by a local tool."""

    tool: str
    status: str  # "ok", "denied", or "error"
    reply: str
    permission_required: str | None = None
    data: Any = field(default=None, repr=False)

    def to_dict(self) -> dict:
        return {
            "tool": self.tool,
            "status": self.status,
            "permission_required": self.permission_required,
        }


@dataclass
class _Intent:
    tool: str
    arguments: dict = field(default_factory=dict)
    kind: str = "tool"  # "list", "tool", "run_due", or "bad_args"
    error: str | None = None


class ChatToolRouter:
    """Match explicit tool intents dynamically against ToolRegistry and execute them safely."""

    _LIST = _rx(
        r"(?:list|show)(?:\s+(?:me|all|the|your|available|registered|local|mcp))*\s+tools"
        r"|what\s+tools\s+(?:do\s+you\s+have|are\s+(?:available|there)|can\s+you\s+(?:use|run))"
        r"|(?:available|registered)\s+(?:mcp\s+|local\s+)?tools"
    )
    _EXPLICIT = re.compile(
        r"^\s*(?:/tool|(?:run|use|call|execute)\s+tool)\s+(?P<name>[A-Za-z_][A-Za-z0-9_]*)(?:\s+(?P<args>.+))?\s*$",
        re.IGNORECASE | re.DOTALL,
    )
    _LIST_FILES = _rx(r"list\s+(?:the\s+)?workspace\s+files(?:\s+(?:in|under|inside)\s+(?P<path1>\S+))?")
    _LIST_FILES_IN = _rx(r"list\s+(?:the\s+)?files\s+(?:in|under|inside)\s+(?P<path2>\S+)")
    _READ_FILE = _rx(r"read\s+(?:the\s+)?(?:workspace\s+)?file\s+(?P<path>\S+)")
    _SCHEDULE = _rx(
        r"schedule\s+(?:a\s+|an\s+)?reminder\s*(?:to|for|about|:)?\s+(?P<t1>.+?)"
        r"|remind\s+me\s+(?:to\s+)?(?P<t2>.+?)"
        r"|schedule\s+(?:a\s+)?task\s*(?:to|for|:)?\s+(?P<t3>.+?)"
    )
    _LIST_TASKS = _rx(r"(?:list|show)(?:\s+(?:me|my|all|the))*\s+scheduled\s+tasks")
    _RUN_DUE = _rx(r"(?:run|execute|process)\s+(?:all\s+)?(?:the\s+)?due\s+(?:scheduled\s+)?tasks")

    _HW_STATUS = _rx(r"(?:check\s+|show\s+|get\s+)?(?:the\s+)?arduino\s+status|status\s+of\s+(?:the\s+)?arduino")
    _HW_PING = _rx(r"ping\s+(?:the\s+)?arduino|arduino\s+ping|send\s+(?:a\s+)?ping\s+to\s+(?:the\s+)?arduino")
    _HW_LED = _rx(
        r"(?:turn\s+(?:the\s+)?arduino\s+(?:led|light)\s+(?P<s1>on|off))"
        r"|(?:turn\s+(?P<s2>on|off)\s+(?:the\s+)?arduino\s+(?:led|light))"
        r"|(?:arduino\s+(?:led|light)\s+(?P<s3>on|off))"
        r"|(?:switch\s+(?:the\s+)?arduino\s+(?:led|light)\s+(?P<s4>on|off))"
    )
    _HW_RELAY = _rx(
        r"(?:turn\s+(?:the\s+)?arduino\s+relay\s+(?P<n1>[1-4])\s+(?P<r1>on|off))"
        r"|(?:turn\s+(?P<r2>on|off)\s+(?:the\s+)?arduino\s+relay\s+(?P<n2>[1-4]))"
        r"|(?:arduino\s+relay\s+(?P<n3>[1-4])\s+(?P<r3>on|off))"
    )
    _HW_SENSOR = _rx(
        r"read\s+(?:the\s+)?arduino\s+(?P<k1>temperature|temp|humidity|light|soil)\s+sensor"
        r"|arduino\s+read\s+(?:the\s+)?(?P<k2>temperature|temp|humidity|light|soil)(?:\s+sensor)?"
        r"|read\s+(?:the\s+)?(?P<k3>temperature|temp|humidity|light|soil)\s+sensor\s+(?:on|from)\s+(?:the\s+)?arduino"
    )
    _HW_SEND = re.compile(
        r"^\s*" + _POLITE_PREFIX + r"send\s+(?P<cmd>.+?)\s+to\s+(?:the\s+)?arduino\s*[?.!]*\s*$",
        re.IGNORECASE,
    )
    _HW_RAW = re.compile(
        r"^\s*" + _POLITE_PREFIX + r"arduino(?:\s+command)?\s*[:,]?\s+(?P<cmd>.+?)\s*$",
        re.IGNORECASE,
    )

    @staticmethod
    def _find_tool(
        registry: ToolRegistry,
        category: str,
        *,
        required_keys: tuple[str, ...] = (),
        forbidden_required: tuple[str, ...] = (),
    ) -> ToolSpec | None:
        for spec in registry.find_by_category(category):
            req = set(spec.input_schema.get("required") or ())
            if all(k in req for k in required_keys) and not any(k in req for k in forbidden_required):
                return spec
        return None

    @staticmethod
    def _resolve_by_name(registry: ToolRegistry, name: str) -> str:
        direct = registry.get_spec(name)
        if direct is not None:
            return direct.name
        lowered = name.lower()
        for spec in registry.all_specs():
            if spec.name.lower() == lowered:
                return spec.name
        return name

    def match(self, message: str, registry: ToolRegistry | None = None) -> _Intent | None:
        if not isinstance(message, str):
            return None
        text = _strip_stray_markup(message)
        if not text:
            return None

        m = self._EXPLICIT.match(text)
        if m:
            raw_name = m.group("name")
            name = self._resolve_by_name(registry, raw_name) if registry is not None else raw_name.lower()
            raw_args = (m.group("args") or "").strip()
            args: dict = {}
            if raw_args:
                try:
                    parsed = json.loads(raw_args)
                except json.JSONDecodeError:
                    return _Intent(
                        tool=name,
                        kind="bad_args",
                        error='Tool arguments must be valid JSON, for example {"command":"LED ON"}',
                    )
                if not isinstance(parsed, dict):
                    return _Intent(tool=name, kind="bad_args", error="Tool arguments must be a JSON object")
                args = parsed
            if name.lower() in ("list_tools", "tools"):
                return _Intent(tool="tools.list", kind="list")
            if name.lower() == "run_due_tasks":
                return _Intent(tool="run_due_tasks", kind="run_due")
            return _Intent(tool=name, arguments=args)

        if self._LIST.match(text):
            return _Intent(tool="tools.list", kind="list")
        if self._RUN_DUE.match(text):
            return _Intent(tool="run_due_tasks", kind="run_due")

        if registry is None:
            return None

        # 1) Dynamic exact tool-name or declarative chat_alias match
        clean = _normalize_phrase(text)
        for spec in registry.all_specs():
            if clean == spec.name.lower():
                return _Intent(tool=spec.name)
            for alias in spec.chat_aliases:
                if clean == " ".join(alias.lower().split()):
                    return _Intent(tool=spec.name)

        # 2) Dynamic category + schema routing (only when a matching tool is registered)
        ws_list = self._find_tool(registry, "workspace", forbidden_required=("path",))
        if ws_list is not None:
            m = self._LIST_FILES.match(text)
            if m:
                args = {"path": m.group("path1").strip(_QUOTES)} if m.group("path1") else {}
                return _Intent(tool=ws_list.name, arguments=args)
            m = self._LIST_FILES_IN.match(text)
            if m:
                return _Intent(tool=ws_list.name, arguments={"path": m.group("path2").strip(_QUOTES)})

        ws_read = self._find_tool(registry, "workspace", required_keys=("path",))
        if ws_read is not None:
            m = self._READ_FILE.match(text)
            if m:
                return _Intent(tool=ws_read.name, arguments={"path": m.group("path").strip(_QUOTES)})

        sched_list = self._find_tool(registry, "scheduler", forbidden_required=("action",))
        if sched_list is not None and self._LIST_TASKS.match(text):
            return _Intent(tool=sched_list.name)

        sched_create = self._find_tool(registry, "scheduler", required_keys=("name", "action"))
        if sched_create is not None:
            m = self._SCHEDULE.match(text)
            if m:
                body = (m.group("t1") or m.group("t2") or m.group("t3") or "").strip()
                if body:
                    short = body if len(body) <= 60 else body[:57].rstrip() + "..."
                    return _Intent(
                        tool=sched_create.name,
                        arguments={
                            "name": short,
                            "action": "reminder",
                            "payload": {"message": body},
                            "delay_seconds": 0,
                        },
                    )

        hw_tool = self._find_tool(registry, "hardware", required_keys=("command",))
        if hw_tool is not None:
            if self._HW_STATUS.match(text):
                return _Intent(tool=hw_tool.name, arguments={"command": "STATUS"})
            if self._HW_PING.match(text):
                return _Intent(tool=hw_tool.name, arguments={"command": "PING"})
            m = self._HW_LED.match(text)
            if m:
                state = next(g for g in (m.group("s1"), m.group("s2"), m.group("s3"), m.group("s4")) if g)
                return _Intent(tool=hw_tool.name, arguments={"command": "LED " + state.upper()})
            m = self._HW_RELAY.match(text)
            if m:
                idx = m.group("n1") or m.group("n2") or m.group("n3")
                state = m.group("r1") or m.group("r2") or m.group("r3")
                return _Intent(tool=hw_tool.name, arguments={"command": "RELAY " + str(idx) + " " + state.upper()})
            m = self._HW_SENSOR.match(text)
            if m:
                key = (m.group("k1") or m.group("k2") or m.group("k3")).lower()
                return _Intent(tool=hw_tool.name, arguments={"command": "READ_SENSOR " + _SENSOR_MAP[key]})
            m = self._HW_SEND.match(text)
            if m:
                cmd = _normalize_hardware_phrase(m.group("cmd"))
                return _Intent(tool=hw_tool.name, arguments={"command": cmd})
            m = self._HW_RAW.match(text)
            if m:
                cmd = _normalize_hardware_phrase(m.group("cmd"))
                return _Intent(tool=hw_tool.name, arguments={"command": cmd})

        return None

    @staticmethod
    def _perm_name(registry: ToolRegistry, tool: str) -> str | None:
        spec = registry.get_spec(tool)
        return spec.required_permission.value if spec is not None else None

    @staticmethod
    def _denied_reply(tool: str, permission: str) -> str:
        flag = ENABLE_HARDWARE_FLAG if permission == Permission.HARDWARE_SERIAL.value else ENABLE_TOOLS_FLAG
        label = "hardware serial control" if permission == Permission.HARDWARE_SERIAL.value else "local tools"
        return (
            "Sorry, I cannot run '" + tool + "' from chat because the '" + permission + "' permission is disabled. "
            "Offline JARVIS keeps " + label + " locked by default. To enable it, stop the server and restart it with "
            + flag + " (for example: JARVIS_ALLOW_TOOLS=1 JARVIS_ALLOW_HARDWARE_SERIAL=1 PYTHONPATH=src "
            "uvicorn jarvis.server:app --host 127.0.0.1 --port 8000). "
            "Listing tools with 'list tools' always works."
        )

    def _list_tools(self, registry: ToolRegistry, policy: PermissionPolicy) -> ChatToolOutcome:
        tools_on = policy.is_allowed(Permission.RUN_TOOLS)
        hw_on = policy.is_allowed(Permission.HARDWARE_SERIAL)
        registered = registry.list_tools()
        lines = ["Here are the local MCP tools currently registered (" + str(len(registered)) + "):"]
        for spec in registered:
            perm = spec.get("required_permission", "run_tools")
            enabled = hw_on if perm == Permission.HARDWARE_SERIAL.value else tools_on
            state = "enabled" if enabled else "locked"
            cat = spec.get("category", "general")
            lines.append(
                "- " + spec["name"] + " [" + cat + "]: " + spec.get("description", "")
                + " (requires " + perm + ": " + state + ")"
            )
        lines.append("")
        lines.append("Local tools (run_tools): " + ("enabled" if tools_on else "locked") + ".")
        lines.append("Hardware serial (hardware_serial): " + ("enabled" if hw_on else "locked") + ".")
        if not tools_on or not hw_on:
            lines.append(
                "To unlock them, restart the server with JARVIS_ALLOW_TOOLS=1 JARVIS_ALLOW_HARDWARE_SERIAL=1."
            )
        if registered:
            sample_name = registered[0]["name"]
            lines.append("You can invoke any registered tool directly with '/tool " + sample_name + "' or 'run tool <name>'.")
        return ChatToolOutcome(tool="tools.list", status="ok", reply="\n".join(lines), permission_required=None)

    def _run_due(
        self,
        registry: ToolRegistry,
        policy: PermissionPolicy,
        scheduler: TaskScheduler | None,
        audit_logger,
    ) -> ChatToolOutcome:
        perm = Permission.RUN_TOOLS.value
        try:
            check_permission(policy, Permission.RUN_TOOLS, actor="local_user", audit_logger=audit_logger)
        except PermissionDeniedError:
            log.warning("chat tool denied tool=run_due_tasks permission=%s", perm)
            return ChatToolOutcome("run_due_tasks", "denied", self._denied_reply("run_due_tasks", perm), perm)
        if scheduler is None:
            return ChatToolOutcome("run_due_tasks", "error", "The local task scheduler is not available.", perm)

        def _exec(tool_name: str, tool_args: dict):
            return registry.call_tool(tool_name, tool_args, policy=policy, audit_logger=audit_logger).data

        try:
            executed = scheduler.run_due_tasks(tool_executor=_exec)
        except Exception as exc:
            return ChatToolOutcome("run_due_tasks", "error", "Could not run due tasks: " + str(exc), perm)
        if not executed:
            reply = "No scheduled tasks are due right now."
        else:
            lines = ["Ran " + str(len(executed)) + " due task(s):"]
            for item in executed:
                name = item.get("name", item.get("task_id", "task"))
                status = item.get("status", "done")
                result = item.get("result") or item.get("last_result") or ""
                lines.append("- " + str(name) + " [" + str(status) + "]" + (": " + str(result) if result else ""))
            reply = "\n".join(lines)
        return ChatToolOutcome("run_due_tasks", "ok", reply, perm, executed)

    def route_and_execute(
        self,
        message: str,
        registry: ToolRegistry,
        policy: PermissionPolicy,
        scheduler: TaskScheduler | None = None,
        audit_logger=None,
    ) -> ChatToolOutcome | None:
        intent = self.match(message, registry=registry)
        if intent is None:
            return None

        if intent.kind == "list":
            outcome = self._list_tools(registry, policy)
        elif intent.kind == "run_due":
            outcome = self._run_due(registry, policy, scheduler, audit_logger)
        elif intent.kind == "bad_args":
            outcome = ChatToolOutcome(
                intent.tool,
                "error",
                "Could not run '" + intent.tool + "': " + str(intent.error),
                self._perm_name(registry, intent.tool),
            )
        else:
            outcome = self._call(intent, registry, policy, audit_logger)

        log.info("chat tool route tool=%s status=%s", outcome.tool, outcome.status)
        if audit_logger is not None:
            audit_logger.record(
                "chat.tool",
                status=outcome.status,
                tool=outcome.tool,
                permission=outcome.permission_required,
            )
        return outcome

    def _call(self, intent: _Intent, registry: ToolRegistry, policy: PermissionPolicy, audit_logger) -> ChatToolOutcome:
        name = intent.tool
        spec = registry.get_spec(name)
        perm = spec.required_permission.value if spec is not None else None
        try:
            result = registry.call_tool(name, intent.arguments, policy=policy, audit_logger=audit_logger)
        except PermissionDeniedError as exc:
            denied_perm = getattr(exc, "permission", None)
            perm = denied_perm.value if denied_perm is not None else (perm or Permission.RUN_TOOLS.value)
            return ChatToolOutcome(name, "denied", self._denied_reply(name, perm), perm)
        except ToolNotFoundError:
            names = ", ".join(s["name"] for s in registry.list_tools())
            return ChatToolOutcome(name, "error", "Unknown tool '" + name + "'. Available tools: " + names + ".", None)
        except ValueError as exc:
            msg = str(exc)
            if spec is not None and spec.category == "hardware":
                reply = (
                    "The hardware command was rejected: " + msg + ". "
                    "Allowed commands: PING, STATUS, LED ON/OFF, RELAY 1-4 ON/OFF, READ_SENSOR TEMP/HUMIDITY/LIGHT/SOIL."
                )
            else:
                reply = "Could not run '" + name + "': " + msg + "."
            return ChatToolOutcome(name, "error", reply, perm)
        except Exception as exc:
            log.warning("chat tool failed tool=%s error=%s", name, exc)
            return ChatToolOutcome(name, "error", "Could not run '" + name + "': " + str(exc) + ".", perm)
        return ChatToolOutcome(name, "ok", format_tool_reply(name, intent.arguments, result.data, spec=spec), perm, result.data)


def format_tool_reply(name: str, arguments: dict, data: Any, spec: ToolSpec | None = None) -> str:
    """Render any tool result dynamically from its data shape and category."""
    if not isinstance(data, dict):
        return name + " result:\n" + json.dumps(data, ensure_ascii=False, indent=2)

    # Hardware serial response (explicitly distinguishes DEMO/SIMULATED from real hardware)
    if "command" in data and "response" in data and "mode" in data:
        port = str(data.get("port") or ("mock://arduino" if data.get("mode") == "simulated" else "serial"))
        is_sim = bool(data.get("simulated")) or data.get("mode") == "simulated"
        if is_sim:
            return (
                "[DEMO / SIMULATED - no physical Arduino connected on " + port + "] "
                "Sent '" + str(data.get("command")) + "', response: " + str(data.get("response"))
                + " (set JARVIS_ARDUINO_PORT=/dev/ttyACM0 for real hardware)"
            )
        return "[HARDWARE " + port + "] Sent '" + str(data.get("command")) + "', response: " + str(data.get("response"))

    if "ram_available_gb" in data and "disk_free_gb" in data:
        return "\n".join([
            "System info (running fully offline):",
            "- RAM: " + str(data.get("ram_available_gb")) + " GB available of " + str(data.get("ram_total_gb")) + " GB",
            "- Disk free: " + str(data.get("disk_free_gb")) + " GB",
            "- Indexed documents: " + str(data.get("indexed_documents")),
            "- Platform: " + str(data.get("platform")),
        ])

    if "directory" in data and "files" in data:
        files = data.get("files", [])
        lines = ["Workspace files in " + str(data.get("directory")) + " (" + str(data.get("count", len(files))) + "):"]
        for f in files:
            kind = "dir " if f.get("is_dir") else "file"
            lines.append("- [" + kind + "] " + str(f.get("name")) + ("" if f.get("is_dir") else " (" + str(f.get("size_bytes", 0)) + " bytes)"))
        if not files:
            lines.append("- (empty)")
        return "\n".join(lines)

    if "path" in data and "content" in data:
        header = "Contents of " + str(data.get("path"))
        if data.get("truncated"):
            header += " (truncated to 16 KB)"
        if data.get("pii_redacted"):
            header += " (PII redacted)"
        return header + ":\n\n" + str(data.get("content", ""))

    if "query" in data and "results" in data:
        results = data.get("results", [])
        lines = ["Top " + str(len(results)) + " document match(es) for '" + str(data.get("query")) + "':"]
        for r in results:
            snippet = " ".join(str(r.get("snippet", "")).split())
            lines.append("- [" + str(r.get("filename")) + ", p. " + str(r.get("page_number")) + "] " + snippet)
        return "\n".join(lines)

    if "task_id" in data and "action" in data and "run_at" in data:
        msg = (data.get("payload") or {}).get("message")
        return (
            "Scheduled " + str(data.get("action")) + " '" + str(data.get("name")) + "'"
            + (": " + str(msg) if msg and msg != data.get("name") else "")
            + " (task id " + str(data.get("task_id", ""))[:8] + ", runs at " + str(data.get("run_at")) + "). "
            "Say 'run due tasks' to execute due tasks."
        )

    if "tasks" in data and isinstance(data.get("tasks"), list):
        tasks = data.get("tasks", [])
        if not tasks:
            return "There are no scheduled tasks."
        lines = ["Scheduled tasks (" + str(data.get("count", len(tasks))) + "):"]
        for t in tasks:
            lines.append("- " + str(t.get("name")) + " [" + str(t.get("action")) + ", " + str(t.get("status")) + "] runs at " + str(t.get("run_at")))
        return "\n".join(lines)

    return name + " result:\n" + json.dumps(data, ensure_ascii=False, indent=2)
