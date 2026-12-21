"""Offline security layer: prompt injection defense, PII redaction, and permission boundaries."""
from .injection import (
    InjectionDetector,
    InjectionScanResult,
    sanitize_document_text,
    scan_prompt_injection,
)
from .permissions import (
    PathSecurityError,
    Permission,
    PermissionDeniedError,
    PermissionPolicy,
    assert_safe_path,
    check_permission,
    sanitize_filename,
)
from .pii import PIIFinding, PIIRedactor, RedactionResult, redact_pii

__all__ = [
    "InjectionDetector",
    "InjectionScanResult",
    "PathSecurityError",
    "PIIFinding",
    "PIIRedactor",
    "Permission",
    "PermissionDeniedError",
    "PermissionPolicy",
    "RedactionResult",
    "assert_safe_path",
    "check_permission",
    "redact_pii",
    "sanitize_document_text",
    "sanitize_filename",
    "scan_prompt_injection",
]
