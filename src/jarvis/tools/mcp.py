"""Local offline MCP tool registry, JSON-RPC 2.0 server, and built-in safe tools.

Tool definitions and MCP protocol types are backed by the official Python MCP SDK
(mcp.server.fastmcp.FastMCP and mcp.types). Every call that arrives through the
SDK FastMCP server (including the optional stdio transport) goes through the same
PermissionPolicy checks, structured logging, and audit trail as the registry.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import inspect
import json
import logging
from pathlib import Path
import platform
import shutil
import time
from typing import Any, Callable, Sequence

from mcp import types as mcp_types
from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.tools.base import Tool as FastMCPTool
from mcp.server.fastmcp.utilities.func_metadata import ArgModelBase
from pydantic import ConfigDict

from .. import config
from ..audit import AuditLogger
from ..ingest import DocumentStore
from ..rag.encoder import tokenize
from ..rag.retriever import HybridRetriever, _bm25_rank
from ..security import (
    PIIRedactor,
    PathSecurityError,
    Permission,
    PermissionDeniedError,
    PermissionPolicy,
    assert_safe_path,
    check_permission,
)
from .arduino import ArduinoController
from .scheduler import TaskScheduler

log = logging.getLogger("jarvis.tools")
mcp_log = logging.getLogger("jarvis.tools.mcp")

MCP_SERVER_NAME = "offline-jarvis"

MAX_WORKSPACE_LIST = 200
MAX_WORKSPACE_READ_BYTES = 16 * 1024


class ToolNotFoundError(KeyError):
    """Raised when a requested local MCP tool is not registered."""


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    input_schema: dict = field(default_factory=lambda: {"type": "object", "properties": {}})
    required_permission: Permission = Permission.RUN_TOOLS
    category: str = "general"
    chat_aliases: tuple[str, ...] = ()

    def to_mcp_tool(self) -> mcp_types.Tool:
        """Return this spec as a validated official SDK mcp.types.Tool."""
        return mcp_types.Tool(
            name=self.name,
            description=self.description,
            inputSchema=dict(self.input_schema),
        )

    def to_mcp_dict(self) -> dict:
        data = self.to_mcp_tool().model_dump(mode="json", by_alias=True, exclude_none=True)
        data.update({
            "required_permission": self.required_permission.value,
            "category": self.category,
        })
        return data


@dataclass
class ToolResult:
    tool: str
    ok: bool
    data: Any
    error: str | None = None
    elapsed_ms: float = 0.0

    def to_dict(self) -> dict:
        return {
            "tool": self.tool,
            "ok": self.ok,
            "data": self.data,
            "error": self.error,
            "elapsed_ms": self.elapsed_ms,
        }


class _PassthroughArgs(ArgModelBase):
    """SDK argument model that forwards MCP tool arguments unchanged."""

    model_config = ConfigDict(extra="allow", arbitrary_types_allowed=True)

    def model_dump_one_level(self) -> dict[str, Any]:
        return dict(self.__pydantic_extra__ or {})


class ToolRegistry:
    """Registry and permission-checked executor for offline local tools."""

    def __init__(
        self,
        audit_logger: AuditLogger | None = None,
        server_name: str = MCP_SERVER_NAME,
        policy_provider: Callable[[], PermissionPolicy] | None = None,
    ) -> None:
        self._specs: dict[str, ToolSpec] = {}
        self._handlers: dict[str, Callable[[dict], Any]] = {}
        self.audit_logger = audit_logger
        self.policy_provider = policy_provider
        self.server_name = server_name
        # Official MCP SDK server. Every tool registered here is mirrored into it
        # behind a wrapper that enforces the same permission and audit rules.
        self.fastmcp = FastMCP(name=server_name)

    def _sdk_policy(self) -> PermissionPolicy:
        if self.policy_provider is not None:
            return self.policy_provider()
        return PermissionPolicy()

    def _mirror_to_fastmcp(self, spec: ToolSpec) -> None:
        registry = self
        tool_name = spec.name

        async def _sdk_handler(**kwargs: Any) -> Any:
            mcp_log.info("mcp sdk call tool=%s", tool_name)
            result = registry.call_tool(
                tool_name,
                dict(kwargs),
                policy=registry._sdk_policy(),
                audit_logger=registry.audit_logger,
            )
            return result.data

        _sdk_handler.__name__ = tool_name if tool_name.isidentifier() else "mcp_tool"
        if self.fastmcp._tool_manager.get_tool(tool_name) is not None:
            self.fastmcp.remove_tool(tool_name)
        sdk_tool = self.fastmcp._tool_manager.add_tool(
            _sdk_handler,
            name=tool_name,
            description=spec.description,
        )
        # Keep the declared JSON schema exactly, and pass arguments through untouched
        # so the registry handler (not the SDK signature model) owns validation.
        sdk_tool.parameters = dict(spec.input_schema)
        sdk_tool.fn_metadata = sdk_tool.fn_metadata.model_copy(update={"arg_model": _PassthroughArgs})

    def register(self, spec: ToolSpec, handler: Callable[[dict], Any]) -> None:
        if not spec.name or not isinstance(spec.name, str):
            raise ValueError("ToolSpec name must be a non-empty string")
        self._specs[spec.name] = spec
        self._handlers[spec.name] = handler
        self._mirror_to_fastmcp(spec)

    def get_spec(self, name: str) -> ToolSpec | None:
        return self._specs.get(name)

    def all_specs(self) -> list[ToolSpec]:
        return [self._specs[name] for name in sorted(self._specs)]

    def find_by_category(self, category: str) -> list[ToolSpec]:
        return [self._specs[name] for name in sorted(self._specs) if self._specs[name].category == category]

    def unregister(self, name: str) -> bool:
        existed = name in self._specs
        self._specs.pop(name, None)
        self._handlers.pop(name, None)
        if self.fastmcp._tool_manager.get_tool(name) is not None:
            self.fastmcp.remove_tool(name)
        return existed

    def tool(
        self,
        name: str | Callable[..., Any] | None = None,
        description: str | None = None,
        *,
        required_permission: Permission = Permission.RUN_TOOLS,
        category: str = "general",
        chat_aliases: Sequence[str] = (),
        input_schema: dict | None = None,
    ) -> Callable[..., Any]:
        """Decorator that registers an industry-standard Python MCP tool.

        Example:
            @registry.tool(category="custom", chat_aliases=("say hi",))
            def greet(person: str = "world") -> dict:
                return {"greeting": "hello " + person}

        The JSON input schema is generated by the official MCP SDK from the
        function type annotations unless input_schema is given. Functions that
        take a single dict argument named args or arguments receive the raw
        arguments dict instead.
        """
        def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
            tool_name = name if isinstance(name, str) and name else fn.__name__
            desc = description or inspect.getdoc(fn) or tool_name
            if input_schema is not None:
                schema = dict(input_schema)
            else:
                generated = FastMCPTool.from_function(fn, name=tool_name, description=desc)
                schema = dict(generated.parameters)
                schema.pop("title", None)
            params = [
                p for p in inspect.signature(fn).parameters.values()
                if p.kind not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
            ]
            dict_style = len(params) == 1 and params[0].name in ("args", "arguments")

            if dict_style:
                handler: Callable[[dict], Any] = fn
            elif inspect.iscoroutinefunction(fn):
                def handler(args: dict, _fn=fn) -> Any:
                    import asyncio
                    return asyncio.run(_fn(**args))
            else:
                def handler(args: dict, _fn=fn) -> Any:
                    return _fn(**args)

            self.register(
                ToolSpec(
                    name=tool_name,
                    description=desc,
                    input_schema=schema,
                    required_permission=required_permission,
                    category=category,
                    chat_aliases=tuple(chat_aliases),
                ),
                handler,
            )
            return fn

        if callable(name):
            fn = name
            name = None
            return decorator(fn)
        return decorator

    def list_tools(self) -> list[dict]:
        return [self._specs[name].to_mcp_dict() for name in sorted(self._specs)]

    def call_tool(
        self,
        name: str,
        arguments: dict | None = None,
        policy: PermissionPolicy | None = None,
        audit_logger: AuditLogger | None = None,
    ) -> ToolResult:
        t0 = time.perf_counter()
        audit = audit_logger or self.audit_logger
        spec = self.get_spec(name)
        if spec is None:
            raise ToolNotFoundError(f"Unknown local tool: {name!r}")

        if policy is not None:
            try:
                check_permission(policy, spec.required_permission, actor="local_user", audit_logger=audit)
            except PermissionDeniedError:
                elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                if audit is not None:
                    audit.record(
                        "tool.call",
                        status="denied",
                        tool=name,
                        permission=spec.required_permission.value,
                        elapsed_ms=elapsed_ms,
                    )
                raise

        if arguments is None:
            args: dict = {}
        elif isinstance(arguments, dict):
            args = dict(arguments)
        else:
            raise ValueError("Tool arguments must be a JSON object")

        handler = self._handlers[name]
        try:
            data = handler(args)
        except (ValueError, PathSecurityError) as exc:
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            log.warning("tool call error tool=%s elapsed_ms=%.2f error=%s", name, elapsed_ms, exc)
            if audit is not None:
                audit.record("tool.call", status="error", tool=name, elapsed_ms=elapsed_ms)
                audit.record("tool.error", status="error", tool=name, elapsed_ms=elapsed_ms)
            raise ValueError(str(exc)) from exc

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        log.info("tool call ok tool=%s elapsed_ms=%.2f", name, elapsed_ms)
        if audit is not None:
            audit.record("tool.call", status="ok", tool=name, elapsed_ms=elapsed_ms)
            audit.record("tool.executed", status="ok", tool=name, elapsed_ms=elapsed_ms)
        return ToolResult(tool=name, ok=True, data=data, elapsed_ms=elapsed_ms)


class LocalMCPServer:
    """Offline JSON-RPC 2.0 Model Context Protocol server backed by ToolRegistry.

    Response payloads for tools/list and tools/call are built from the official
    SDK types mcp.types.Tool, mcp.types.TextContent, and mcp.types.CallToolResult.
    """

    uses_official_sdk = True

    PROTOCOL_VERSION = "2024-11-05"

    def __init__(
        self,
        registry: ToolRegistry,
        policy_provider: Callable[[], PermissionPolicy] | None = None,
        audit_logger: AuditLogger | None = None,
    ) -> None:
        self.registry = registry
        self.policy_provider = policy_provider
        self.audit_logger = audit_logger

    @staticmethod
    def _error(req_id: Any, code: int, message: str) -> dict:
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": code, "message": message},
        }

    def _list_tools_payload(self) -> dict:
        tools = [spec.to_mcp_tool() for spec in self.registry.all_specs()]
        mcp_types.ListToolsResult(tools=tools)
        return {"tools": self.registry.list_tools()}

    def handle_request(self, payload: dict, policy: PermissionPolicy | None = None) -> dict:
        if not isinstance(payload, dict):
            return self._error(None, -32600, "Invalid Request: body must be a JSON object")
        req_id = payload.get("id")
        if payload.get("jsonrpc") != "2.0" or not isinstance(payload.get("method"), str):
            return self._error(req_id, -32600, "Invalid Request: jsonrpc='2.0' and method are required")

        method = payload["method"]
        params = payload.get("params") or {}
        active_policy = policy or (self.policy_provider() if self.policy_provider is not None else PermissionPolicy())

        if method == "initialize":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": self.PROTOCOL_VERSION,
                    "serverInfo": {"name": "offline-jarvis", "version": "0.1.0"},
                    "capabilities": {"tools": {}},
                },
            }

        if method == "tools/list":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": self._list_tools_payload(),
            }

        if method == "tools/call":
            if not isinstance(params, dict) or not isinstance(params.get("name"), str):
                return self._error(req_id, -32602, "Invalid params: 'name' string is required")
            tool_name = params["name"]
            tool_args = params.get("arguments") or {}
            try:
                res = self.registry.call_tool(
                    tool_name,
                    tool_args,
                    policy=active_policy,
                    audit_logger=self.audit_logger,
                )
            except PermissionDeniedError as exc:
                return self._error(req_id, -32003, str(exc))
            except (ToolNotFoundError, ValueError) as exc:
                return self._error(req_id, -32602, str(exc))
            content = [
                mcp_types.TextContent(type="text", text=json.dumps(res.data, ensure_ascii=False))
            ]
            call_result = mcp_types.CallToolResult(content=content, isError=not res.ok)
            result = call_result.model_dump(mode="json", by_alias=True, exclude_none=True)
            result.pop("structuredContent", None)
            result["data"] = res.data
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": result,
            }
        return self._error(req_id, -32601, f"Method not found: {method}")


def build_default_registry(
    document_store: DocumentStore,
    rag_retriever: HybridRetriever | None,
    scheduler: TaskScheduler,
    arduino: ArduinoController,
    allowed_roots: Sequence[Path | str],
    policy_provider: Callable[[], PermissionPolicy] | None = None,
    audit_logger: AuditLogger | None = None,
) -> ToolRegistry:
    """Build the default Offline JARVIS local tool registry."""
    registry = ToolRegistry(audit_logger=audit_logger, policy_provider=policy_provider)
    roots = tuple(Path(r) for r in allowed_roots)
    redactor = PIIRedactor()

    def _active_policy() -> PermissionPolicy:
        return policy_provider() if policy_provider is not None else PermissionPolicy()

    def _meminfo_gb() -> tuple[float, float]:
        total_kb = 0
        avail_kb = 0
        try:
            with open("/proc/meminfo", "r", encoding="utf-8") as fh:
                for line in fh:
                    if line.startswith("MemTotal:"):
                        total_kb = int(line.split()[1])
                    elif line.startswith("MemAvailable:"):
                        avail_kb = int(line.split()[1])
        except OSError:
            pass
        return round(total_kb / (1024 ** 2), 2), round(avail_kb / (1024 ** 2), 2)

    def _system_info(_args: dict) -> dict:
        ram_total_gb, ram_available_gb = _meminfo_gb()
        disk = shutil.disk_usage(str(roots[0]) if roots else str(config.PROJECT_ROOT))
        return {
            "offline": True,
            "platform": platform.platform(),
            "ram_total_gb": ram_total_gb,
            "ram_available_gb": ram_available_gb,
            "disk_free_gb": round(disk.free / (1024 ** 3), 2),
            "indexed_documents": document_store.count_documents(),
        }

    def _list_workspace_files(args: dict) -> dict:
        raw_path = args.get("path")
        target = Path(raw_path) if raw_path else roots[0]
        safe_dir = assert_safe_path(target, roots)
        if not safe_dir.exists() or not safe_dir.is_dir():
            raise ValueError(f"Directory does not exist: {raw_path or safe_dir}")
        limit = max(1, min(MAX_WORKSPACE_LIST, int(args.get("limit", 50))))
        entries = []
        for entry in sorted(safe_dir.iterdir(), key=lambda p: p.name)[:limit]:
            entries.append(
                {
                    "name": entry.name,
                    "is_dir": entry.is_dir(),
                    "size_bytes": entry.stat().st_size if entry.is_file() else 0,
                }
            )
        return {"directory": str(safe_dir), "files": entries, "count": len(entries)}

    def _read_workspace_file(args: dict) -> dict:
        raw_path = args.get("path")
        if not isinstance(raw_path, str) or not raw_path.strip():
            raise ValueError("path is required")
        safe_file = assert_safe_path(raw_path, roots)
        if not safe_file.exists() or not safe_file.is_file():
            raise ValueError(f"File does not exist: {raw_path}")
        raw_bytes = safe_file.read_bytes()[:MAX_WORKSPACE_READ_BYTES]
        text = raw_bytes.decode("utf-8", errors="replace")
        truncated = safe_file.stat().st_size > MAX_WORKSPACE_READ_BYTES
        pii_redacted = False
        if _active_policy().redact_pii:
            res = redactor.redact(text, audit_logger=audit_logger, source="tool.read_workspace_file")
            text = res.redacted_text
            pii_redacted = res.redacted
        return {
            "path": str(safe_file),
            "content": text,
            "truncated": truncated,
            "pii_redacted": pii_redacted,
        }

    def _search_documents(args: dict) -> dict:
        query = args.get("query")
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string")
        top_k = max(1, min(10, int(args.get("top_k", 3))))
        results = []
        if rag_retriever is not None:
            hits = rag_retriever.retrieve(query, top_k=top_k)
            for h in hits:
                results.append(
                    {
                        "filename": h.filename,
                        "page_number": h.page_number,
                        "snippet": h.text[:240],
                        "score": round(float(getattr(h, "relevance_score", getattr(h, "rrf_score", 0.0))), 4),
                    }
                )
        else:
            chunks = document_store.list_all_chunks()
            ranked = _bm25_rank(tokenize(query), chunks)[:top_k]
            for chunk, score in ranked:
                results.append(
                    {
                        "filename": chunk.filename,
                        "page_number": chunk.page_number,
                        "snippet": chunk.text[:240],
                        "score": round(float(score), 4),
                    }
                )
        return {"query": query, "results": results, "count": len(results)}

    def _schedule_task(args: dict) -> dict:
        task = scheduler.create_task(
            name=args.get("name", ""),
            action=args.get("action", "reminder"),
            payload=args.get("payload"),
            run_at=args.get("run_at"),
            delay_seconds=int(args.get("delay_seconds", 0)),
            interval_seconds=args.get("interval_seconds"),
        )
        return task.to_dict()

    def _list_scheduled_tasks(args: dict) -> dict:
        tasks = scheduler.list_tasks(
            status=args.get("status"),
            limit=int(args.get("limit", 50)),
        )
        return {"tasks": [t.to_dict() for t in tasks], "count": len(tasks)}

    def _arduino_command(args: dict) -> dict:
        command = args.get("command")
        if not isinstance(command, str):
            raise ValueError("command string is required")
        return arduino.send_command(command, policy=None, audit_logger=audit_logger)

    registry.register(
        ToolSpec(
            name="system_info",
            description="Return local RAM, disk free space, indexed document count, and offline status.",
            input_schema={"type": "object", "properties": {}},
            required_permission=Permission.RUN_TOOLS,
            category="system",
            chat_aliases=(
                "check system info",
                "show system info",
                "get system info",
                "display system info",
                "check the system info",
                "show the system info",
                "system info",
                "system information",
                "system status",
                "check system status",
                "show system status",
                "check ram and disk",
                "show ram and disk",
                "show me ram and disk",
                "ram and disk",
                "how much ram and disk",
                "how much ram and disk space is free",
            ),
        ),
        _system_info,
    )
    registry.register(
        ToolSpec(
            name="list_workspace_files",
            description="List files inside an allowed local workspace directory.",
            input_schema={
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "limit": {"type": "integer", "minimum": 1, "maximum": MAX_WORKSPACE_LIST},
                },
            },
            required_permission=Permission.RUN_TOOLS,
            category="workspace",
            chat_aliases=("list workspace files", "list the workspace files", "show workspace files"),
        ),
        _list_workspace_files,
    )
    registry.register(
        ToolSpec(
            name="read_workspace_file",
            description="Read a UTF-8 text file inside an allowed local workspace directory (max 16 KB, PII-redacted).",
            input_schema={
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
            required_permission=Permission.RUN_TOOLS,
            category="workspace",
        ),
        _read_workspace_file,
    )
    registry.register(
        ToolSpec(
            name="search_documents",
            description="Search the locally indexed document corpus using hybrid retrieval or BM25.",
            input_schema={
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "top_k": {"type": "integer", "minimum": 1, "maximum": 10},
                },
                "required": ["query"],
            },
            required_permission=Permission.RUN_TOOLS,
            category="documents",
        ),
        _search_documents,
    )
    registry.register(
        ToolSpec(
            name="schedule_task",
            description="Create a persistent local scheduled task (reminder, health_check, or tool_call).",
            input_schema={
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "action": {"type": "string", "enum": ["reminder", "health_check", "tool_call"]},
                    "payload": {"type": "object"},
                    "run_at": {"type": "string"},
                    "delay_seconds": {"type": "integer", "minimum": 0},
                    "interval_seconds": {"type": "integer", "minimum": 1},
                },
                "required": ["name", "action"],
            },
            required_permission=Permission.RUN_TOOLS,
            category="scheduler",
        ),
        _schedule_task,
    )
    registry.register(
        ToolSpec(
            name="list_scheduled_tasks",
            description="List persistent local scheduled tasks.",
            input_schema={
                "type": "object",
                "properties": {
                    "status": {"type": "string"},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 500},
                },
            },
            required_permission=Permission.RUN_TOOLS,
            category="scheduler",
            chat_aliases=("list scheduled tasks", "show scheduled tasks", "list my scheduled tasks", "show my scheduled tasks"),
        ),
        _list_scheduled_tasks,
    )
    registry.register(
        ToolSpec(
            name="arduino_command",
            description="Send an allowlisted command to the local Arduino serial controller.",
            input_schema={
                "type": "object",
                "properties": {"command": {"type": "string"}},
                "required": ["command"],
            },
            required_permission=Permission.HARDWARE_SERIAL,
            category="hardware",
        ),
        _arduino_command,
    )
    return registry


def create_default_registry(*args: Any, **kwargs: Any) -> ToolRegistry:
    """Alias of build_default_registry for SDK-style callers."""
    return build_default_registry(*args, **kwargs)


def main() -> None:
    """Run the local MCP server over stdio for standard offline MCP clients.

    Launch with: PYTHONPATH=src python -m jarvis.tools.mcp
    Tool calls stay locked unless JARVIS_ALLOW_TOOLS=1 (and
    JARVIS_ALLOW_HARDWARE_SERIAL=1 for Arduino commands) is set.
    """
    from ..audit import AuditLogger
    from ..ingest import DocumentStore

    config.enforce_offline_env()
    audit = AuditLogger()
    policy_provider = PermissionPolicy.from_env
    store = DocumentStore(config.DB_PATH)
    scheduler = TaskScheduler(db_path=config.DB_PATH, audit_logger=audit)
    arduino = ArduinoController(
        port=getattr(config, "ARDUINO_PORT", "") or None,
        baudrate=getattr(config, "ARDUINO_BAUDRATE", 9600),
        audit_logger=audit,
    )
    registry = build_default_registry(
        document_store=store,
        rag_retriever=None,
        scheduler=scheduler,
        arduino=arduino,
        allowed_roots=policy_provider().allowed_roots,
        policy_provider=policy_provider,
        audit_logger=audit,
    )
    mcp_log.info("starting offline MCP stdio server name=%s", registry.server_name)
    registry.fastmcp.run(transport="stdio")


if __name__ == "__main__":
    main()
