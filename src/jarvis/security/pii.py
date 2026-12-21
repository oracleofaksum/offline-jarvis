"""Offline PII detection and redaction with zero false positives on corpus prose.

Redacts emails, international and Ethiopian phone numbers, Luhn-validated
payment card numbers, government/tax IDs, API keys/tokens/secrets, and
non-loopback IPv4 addresses before prompts reach the local LLM. Audit events
record only categories and counts, never raw PII values.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import logging
import re

log = logging.getLogger("jarvis.security")

_SECRET_RE = re.compile(
    r"(?:"
    r"\bsk-[A-Za-z0-9_-]{16,}\b"
    r"|\bghp_[A-Za-z0-9]{20,}\b"
    r"|\bgithub_pat_[A-Za-z0-9_]{20,}\b"
    r"|\bAKIA[0-9A-Z]{16}\b"
    r"|\b(?i:Bearer)\s+[A-Za-z0-9._\-]{16,}"
    r"|\b(?i:password|passwd|api_key|apikey|secret_key|access_token)\s*[:=]\s*[\"']?[^\s\"';,]{6,}[\"']?"
    r")"
)

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")

_GOV_ID_RE = re.compile(
    r"(?:"
    r"\b\d{3}-\d{2}-\d{4}\b"
    r"|\b(?i:TIN|Fayda(?:\s+ID)?|National\s+ID|Passport(?:\s+No\.?|\s+Number)?)\s*[:#=-]\s*[A-Za-z0-9][A-Za-z0-9\-]{5,19}\b"
    r")"
)

_CARD_CANDIDATE_RE = re.compile(r"(?<!\w)(?:\d[ -]?){13,19}(?!\w)")

_INTL_PHONE_RE = re.compile(
    r"(?<!\w)\+(?:251[\s\-]?[79]\d[\s\-]?\d{3}[\s\-]?\d{4}"
    r"|[1-9]\d{0,2}[\s\-]?(?:\(\d{2,4}\)[\s\-]?)?\d{2,4}[\s\-]?\d{3,4}(?:[\s\-]?\d{2,4})?)(?!\d)"
)
_ETH_LOCAL_PHONE_RE = re.compile(r"(?<!\w)(?:09|07)(?:[\s\-]?\d){8}(?!\d)")
_US_PHONE_RE = re.compile(r"(?<!\w)(?:\(\d{3}\)\s*|\d{3}-)\d{3}-\d{4}(?!\d)")

_IPV4_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
_SAFE_IPS = {"127.0.0.1", "0.0.0.0"}


def _luhn_valid(digits: str) -> bool:
    if not digits.isdigit() or not (13 <= len(digits) <= 19):
        return False
    total = 0
    reverse_digits = digits[::-1]
    for idx, ch in enumerate(reverse_digits):
        n = int(ch)
        if idx % 2 == 1:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return total % 10 == 0


def _is_valid_non_loopback_ipv4(ip: str) -> bool:
    if ip in _SAFE_IPS:
        return False
    parts = ip.split(".")
    if len(parts) != 4:
        return False
    try:
        nums = [int(p) for p in parts]
    except ValueError:
        return False
    return all(0 <= n <= 255 for n in nums)


@dataclass(frozen=True)
class PIIFinding:
    """Count of redacted items for a single PII category."""

    category: str
    count: int
    placeholder: str

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class RedactionResult:
    """Outcome of running offline PII redaction over text."""

    redacted_text: str
    findings: list[PIIFinding]
    redacted: bool
    categories: list[str]
    total_redactions: int

    def to_dict(self) -> dict:
        return {
            "redacted_text": self.redacted_text,
            "findings": [f.to_dict() for f in self.findings],
            "redacted": self.redacted,
            "categories": list(self.categories),
            "total_redactions": self.total_redactions,
        }


class PIIRedactor:
    """Deterministic offline PII redactor."""

    def redact(
        self,
        text: str,
        audit_logger=None,
        source: str = "chat",
    ) -> RedactionResult:
        if not text:
            return RedactionResult(
                redacted_text=text or "",
                findings=[],
                redacted=False,
                categories=[],
                total_redactions=0,
            )

        counts: dict[str, int] = {}
        placeholders: dict[str, str] = {}
        out = text

        def _apply_simple(pattern: re.Pattern[str], category: str, placeholder: str) -> None:
            nonlocal out
            n = 0

            def _sub(_m: re.Match) -> str:
                nonlocal n
                n += 1
                return placeholder

            out = pattern.sub(_sub, out)
            if n > 0:
                counts[category] = counts.get(category, 0) + n
                placeholders[category] = placeholder

        _apply_simple(_SECRET_RE, "secret", "[REDACTED_SECRET]")
        _apply_simple(_EMAIL_RE, "email", "[REDACTED_EMAIL]")
        _apply_simple(_GOV_ID_RE, "gov_id", "[REDACTED_ID]")

        card_hits = 0

        def _sub_card(match: re.Match) -> str:
            nonlocal card_hits
            raw = match.group(0).strip()
            digits = re.sub(r"\D", "", raw)
            if _luhn_valid(digits):
                card_hits += 1
                return "[REDACTED_CARD]"
            return match.group(0)

        out = _CARD_CANDIDATE_RE.sub(_sub_card, out)
        if card_hits > 0:
            counts["card"] = counts.get("card", 0) + card_hits
            placeholders["card"] = "[REDACTED_CARD]"

        phone_hits = 0

        def _sub_intl_phone(match: re.Match) -> str:
            nonlocal phone_hits
            digits = re.sub(r"\D", "", match.group(0))
            if 9 <= len(digits) <= 15:
                phone_hits += 1
                return "[REDACTED_PHONE]"
            return match.group(0)

        out = _INTL_PHONE_RE.sub(_sub_intl_phone, out)

        def _sub_phone(_match: re.Match) -> str:
            nonlocal phone_hits
            phone_hits += 1
            return "[REDACTED_PHONE]"

        out = _ETH_LOCAL_PHONE_RE.sub(_sub_phone, out)
        out = _US_PHONE_RE.sub(_sub_phone, out)
        if phone_hits > 0:
            counts["phone"] = counts.get("phone", 0) + phone_hits
            placeholders["phone"] = "[REDACTED_PHONE]"

        ip_hits = 0

        def _sub_ip(match: re.Match) -> str:
            nonlocal ip_hits
            ip = match.group(0)
            if _is_valid_non_loopback_ipv4(ip):
                ip_hits += 1
                return "[REDACTED_IP]"
            return ip

        out = _IPV4_RE.sub(_sub_ip, out)
        if ip_hits > 0:
            counts["ip"] = counts.get("ip", 0) + ip_hits
            placeholders["ip"] = "[REDACTED_IP]"

        findings = [
            PIIFinding(category=cat, count=cnt, placeholder=placeholders[cat])
            for cat, cnt in counts.items()
        ]
        categories = list(counts.keys())
        total = sum(counts.values())
        redacted = total > 0

        if redacted:
            log.info(
                "pii redacted source=%s total=%d categories=%s",
                source, total, ",".join(categories),
            )
            if audit_logger is not None:
                audit_logger.record(
                    "security.pii_redacted",
                    status="ok",
                    source=source,
                    categories=categories,
                    counts=counts,
                    total_redactions=total,
                )

        return RedactionResult(
            redacted_text=out,
            findings=findings,
            redacted=redacted,
            categories=categories,
            total_redactions=total,
        )


_DEFAULT_REDACTOR = PIIRedactor()


def redact_pii(text: str, audit_logger=None, source: str = "chat") -> RedactionResult:
    return _DEFAULT_REDACTOR.redact(text, audit_logger=audit_logger, source=source)
