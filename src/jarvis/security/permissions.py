"""Permission boundaries, path confinement, and filename sanitization."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import logging
import os
from pathlib import Path
import re
from typing import Sequence

from .. import config

log = logging.getLogger("jarvis.security")

_CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]")


class Permission(str, Enum):
    """Granular capability permissions for Offline JARVIS."""

    CHAT = "chat"
    READ_DOCUMENTS = "read_documents"
    WRITE_DOCUMENTS = "write_documents"
    DELETE_DOCUMENTS = "delete_documents"
    SUMMARIZE = "summarize"
    VIEW_AUDIT = "view_audit"
    VIEW_SECURITY = "view_security"
    MANAGE_SECURITY = "manage_security"
    RUN_TOOLS = "run_tools"
    HARDWARE_SERIAL = "hardware_serial"


DEFAULT_ALLOWED_PERMISSIONS: frozenset[Permission] = frozenset(
    {
        Permission.CHAT,
        Permission.READ_DOCUMENTS,
        Permission.WRITE_DOCUMENTS,
        Permission.DELETE_DOCUMENTS,
        Permission.SUMMARIZE,
        Permission.VIEW_AUDIT,
        Permission.VIEW_SECURITY,
    }
)


class PermissionDeniedError(PermissionError):
    """Raised when an action violates the active PermissionPolicy."""

    def __init__(self, permission: Permission, actor: str = "local_user"):
        self.permission = permission
        self.actor = actor
        super().__init__(f"Permission denied: '{permission.value}' is not enabled for actor '{actor}'")


class PathSecurityError(ValueError):
    """Raised when a filesystem path escapes the allowed workspace roots."""


@dataclass(frozen=True)
class PermissionPolicy:
    """Active security and permission policy for the local assistant."""

    allowed: frozenset[Permission] = DEFAULT_ALLOWED_PERMISSIONS
    block_injection: bool = field(default_factory=lambda: config.SECURITY_BLOCK_INJECTION)
    redact_pii: bool = field(default_factory=lambda: config.SECURITY_REDACT_PII)
    max_upload_bytes: int = field(default_factory=lambda: config.MAX_UPLOAD_BYTES)
    max_message_chars: int = field(default_factory=lambda: config.MAX_MESSAGE_CHARS)
    allowed_roots: tuple[Path, ...] = field(
        default_factory=lambda: (config.PROJECT_ROOT, config.DATA_DIR)
    )

    @classmethod
    def from_env(cls) -> "PermissionPolicy":
        allowed = set(DEFAULT_ALLOWED_PERMISSIONS)
        tools_env = os.environ.get("JARVIS_ALLOW_TOOLS")
        hw_env = os.environ.get("JARVIS_ALLOW_HARDWARE_SERIAL")
        allow_tools = (
            tools_env.strip().lower() in ("1", "true", "yes", "on")
            if tools_env is not None
            else bool(config.ALLOW_TOOLS)
        )
        allow_hw = (
            hw_env.strip().lower() in ("1", "true", "yes", "on")
            if hw_env is not None
            else bool(config.ALLOW_HARDWARE_SERIAL)
        )
        if allow_tools:
            allowed.add(Permission.RUN_TOOLS)
        if allow_hw:
            allowed.add(Permission.HARDWARE_SERIAL)
        return cls(allowed=frozenset(allowed))

    def is_allowed(self, permission: Permission) -> bool:
        return permission in self.allowed

    def to_dict(self) -> dict:
        return {
            "security_active": True,
            "block_injection": self.block_injection,
            "redact_pii": self.redact_pii,
            "max_upload_bytes": self.max_upload_bytes,
            "max_message_chars": self.max_message_chars,
            "permissions": {p.value: self.is_allowed(p) for p in Permission},
        }


def check_permission(
    policy: PermissionPolicy,
    permission: Permission,
    actor: str = "local_user",
    audit_logger=None,
) -> None:
    """Enforce a permission check, logging and auditing denials."""
    if policy.is_allowed(permission):
        return
    log.warning("permission denied actor=%s permission=%s", actor, permission.value)
    if audit_logger is not None:
        audit_logger.record(
            "security.permission_denied",
            status="denied",
            permission=permission.value,
            actor=actor,
            status_code=403,
        )
    raise PermissionDeniedError(permission, actor=actor)


def assert_safe_path(
    path: Path | str,
    allowed_roots: Sequence[Path | str],
) -> Path:
    """Resolve symlinks and verify the path stays inside allowed_roots."""
    raw = str(path)
    if not raw or "\x00" in raw:
        raise PathSecurityError("Path is empty or contains null bytes")
    if not allowed_roots:
        raise PathSecurityError("No allowed workspace roots configured")

    resolved = Path(path).resolve(strict=False)
    for root in allowed_roots:
        root_resolved = Path(root).resolve(strict=False)
        if resolved == root_resolved or resolved.is_relative_to(root_resolved):
            return resolved

    log.warning("blocked unsafe path=%s", raw)
    raise PathSecurityError(f"Path escapes allowed workspace roots: {raw}")


def sanitize_filename(filename: str) -> str:
    """Strip directory components, null bytes, and control characters from an upload filename."""
    if not isinstance(filename, str):
        raise ValueError("Filename must be a string")
    cleaned = _CONTROL_CHARS_RE.sub("", filename).strip()
    cleaned = cleaned.replace("\\", "/")
    base = cleaned.rsplit("/", 1)[-1].strip()
    if not base or base in (".", ".."):
        raise ValueError(f"Invalid filename: {filename!r}")
    return base
