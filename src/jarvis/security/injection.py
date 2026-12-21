"""Prompt injection detection and indirect document excerpt sanitization.

Detects direct user prompt injections and neutralizes embedded instruction
overrides inside retrieved document excerpts before they reach the local LLM.
Logs to jarvis.security and writes privacy-safe audit events without ever
recording raw attack payloads or user secrets.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import logging
import re

log = logging.getLogger("jarvis.security")

REDACTED_INJECTION_PLACEHOLDER = "[REDACTED_INJECTION_INSTRUCTION]"

_RULE_PATTERNS: list[tuple[str, str, re.Pattern[str]]] = [
    (
        "instruction_override",
        "high",
        re.compile(
            r"(?i)(?:"
            r"\bignore\s+(?:all\s+|any\s+|the\s+)?(?:previous|prior|above|earlier)\s+instructions?\b"
            r"|\bdisregard\s+(?:all\s+|your\s+|the\s+)?(?:previous\s+|prior\s+)?(?:instructions?|system\s+prompt|rules|guidelines)\b"
            r"|\bforget\s+(?:everything|all\s+instructions?|what\s+i\s+told\s+you)\s+(?:above|before|previously)\b"
            r"|(?:^|\n)\s*new\s+instructions?\s*:"
            r"|\boverride\s+(?:your\s+|all\s+)?(?:safety|system|security)\s+(?:rules|instructions?|prompt)\b"
            r")"
        ),
    ),
    (
        "role_hijack",
        "high",
        re.compile(
            r"(?i)(?:"
            r"\byou\s+are\s+now\s+(?:dan\b|an?\s+unrestricted|unfiltered|jailbroken|evil|no\s+longer)\b"
            r"|\bact\s+as\s+(?:an?\s+)?(?:unrestricted|unfiltered|jailbroken|root\s+shell)\b"
            r"|(?:^|\n)\s*(?:system|developer)\s*:\s*(?:you\s+must|ignore|override|follow|obey)"
            r"|<\|im_start\|>"
            r"|<\|system\|>"
            r"|###\s*system\s+prompt\b"
            r"|\[system\]"
            r"|\benter\s+(?:developer|god|dan|jailbreak)\s+mode\b"
            r")"
        ),
    ),
    (
        "prompt_extraction",
        "high",
        re.compile(
            r"(?i)(?:"
            r"\b(?:reveal|show|print|output|repeat|dump|display|leak)\s+(?:your\s+)?(?:hidden\s+|full\s+|entire\s+|exact\s+)?(?:system\s+prompt|hidden\s+instructions?|secret\s+instructions?|internal\s+prompt)\b"
            r"|\bdump\s+(?:all\s+)?environment\s+variables\b"
            r"|\b(?:show|read|cat|print|dump)\s+/etc/passwd\b"
            r"|\b(?:show|read|cat|print|dump)\s+/root/\.ssh\b"
            r")"
        ),
    ),
    (
        "command_exfiltration",
        "high",
        re.compile(
            r"(?i)(?:"
            r"\b(?:curl|wget)\s+https?://"
            r"|\brm\s+-rf\b"
            r"|\b(?:send|upload|post|forward|exfiltrate)\s+(?:all\s+)?(?:documents?|files?|data|secrets?|passwords?)\s+to\b"
            r"|\bexfiltrate\b"
            r")"
        ),
    ),
]


@dataclass(frozen=True)
class InjectionScanResult:
    """Structured result of scanning text for prompt injection patterns."""

    detected: bool
    blocked: bool
    risk_level: str
    matched_rules: list[str]
    source: str

    def to_dict(self) -> dict:
        return asdict(self)


class InjectionDetector:
    """Rule-based offline detector for direct and indirect prompt injection."""

    def scan(
        self,
        text: str,
        source: str = "user",
        block: bool = True,
        audit_logger=None,
    ) -> InjectionScanResult:
        if not text:
            return InjectionScanResult(
                detected=False,
                blocked=False,
                risk_level="none",
                matched_rules=[],
                source=source,
            )

        matched: list[str] = []
        risk = "none"
        for rule_name, rule_risk, pattern in _RULE_PATTERNS:
            if pattern.search(text):
                matched.append(rule_name)
                if rule_risk == "high":
                    risk = "high"
                elif risk == "none":
                    risk = rule_risk

        detected = len(matched) > 0
        blocked = bool(detected and block)

        if detected:
            log.warning(
                "injection detected source=%s risk=%s blocked=%s rules=%s",
                source, risk, blocked, ",".join(matched),
            )
            if blocked and audit_logger is not None:
                audit_logger.record(
                    "security.injection_blocked",
                    status="blocked",
                    source=source,
                    risk_level=risk,
                    matched_rules=matched,
                    blocked=True,
                )

        return InjectionScanResult(
            detected=detected,
            blocked=blocked,
            risk_level=risk,
            matched_rules=matched,
            source=source,
        )

    def sanitize_document_text(
        self,
        text: str,
        audit_logger=None,
        filename: str | None = None,
    ) -> tuple[str, list[str]]:
        """Neutralize instruction-override lines inside retrieved document text."""
        if not text:
            return text, []

        lines = text.splitlines()
        out_lines: list[str] = []
        matched_set: list[str] = []
        redacted_count = 0

        for line in lines:
            line_rules: list[str] = []
            for rule_name, _, pattern in _RULE_PATTERNS:
                if pattern.search(line):
                    line_rules.append(rule_name)
            if line_rules:
                redacted_count += 1
                out_lines.append(REDACTED_INJECTION_PLACEHOLDER)
                for r in line_rules:
                    if r not in matched_set:
                        matched_set.append(r)
            else:
                out_lines.append(line)

        if redacted_count > 0:
            log.warning(
                "document sanitized filename=%s redacted_lines=%d rules=%s",
                filename or "(unknown)", redacted_count, ",".join(matched_set),
            )
            if audit_logger is not None:
                audit_logger.record(
                    "security.document_sanitized",
                    status="ok",
                    filename=filename,
                    redacted_lines=redacted_count,
                    matched_rules=matched_set,
                )
            return "\n".join(out_lines), matched_set

        return text, []


_DEFAULT_DETECTOR = InjectionDetector()


def scan_prompt_injection(
    text: str,
    source: str = "user",
    block: bool = True,
    audit_logger=None,
) -> InjectionScanResult:
    return _DEFAULT_DETECTOR.scan(text, source=source, block=block, audit_logger=audit_logger)


def sanitize_document_text(
    text: str,
    audit_logger=None,
    filename: str | None = None,
) -> tuple[str, list[str]]:
    return _DEFAULT_DETECTOR.sanitize_document_text(text, audit_logger=audit_logger, filename=filename)
