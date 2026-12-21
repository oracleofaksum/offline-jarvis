# -*- coding: utf-8 -*-
"""Red-then-Green tests for offline PII detection, redaction, and audit privacy."""
from __future__ import annotations

import pytest

from jarvis.audit import AuditLogger
from jarvis.chat import ChatService
from jarvis.security.pii import PIIRedactor, redact_pii


class CaptureLLM:
    def __init__(self):
        self.last_messages = None

    def chat(self, messages, temperature=0.2):
        self.last_messages = messages
        return "Acknowledged safely."


class FakeTranslator:
    def to_english(self, text, lang):
        return text

    def from_english(self, text, lang):
        return text


def test_redacts_email_and_ethiopian_and_international_phones(tmp_path):
    audit = AuditLogger(tmp_path / "audit.jsonl")
    raw = (
        "Contact abebe.bikila@example.com or call +251 911 234 567, "
        "local 0912-345-678, ethio 0711223344, or US +1-415-555-0199."
    )
    res = redact_pii(raw, audit_logger=audit, source="test")

    assert res.redacted is True
    assert "[REDACTED_EMAIL]" in res.redacted_text
    assert res.redacted_text.count("[REDACTED_PHONE]") == 4
    assert "abebe.bikila@example.com" not in res.redacted_text
    assert "911 234 567" not in res.redacted_text
    assert "0912-345-678" not in res.redacted_text
    assert "0711223344" not in res.redacted_text
    assert "415-555-0199" not in res.redacted_text
    assert set(res.categories) == {"email", "phone"}

    events = [e for e in audit.recent(limit=10) if e["event"] == "security.pii_redacted"]
    assert len(events) == 1
    assert events[0]["details"]["counts"]["email"] == 1
    assert events[0]["details"]["counts"]["phone"] == 4
    # Privacy check: raw PII must never appear in audit.jsonl.
    audit_raw = (tmp_path / "audit.jsonl").read_text(encoding="utf-8")
    assert "abebe.bikila@example.com" not in audit_raw
    assert "911 234 567" not in audit_raw
    assert "0912-345-678" not in audit_raw


def test_redacts_luhn_valid_card_but_ignores_non_luhn_numbers():
    # 4532 0151 1283 0366 is a classic Luhn-valid test Visa number; 4532 0151 1283 0367 fails Luhn.
    text = "Card 4532 0151 1283 0366 and tracking code 4532 0151 1283 0367."
    res = redact_pii(text)
    assert res.redacted is True
    assert "[REDACTED_CARD]" in res.redacted_text
    assert "4532 0151 1283 0366" not in res.redacted_text
    assert "4532 0151 1283 0367" in res.redacted_text
    assert res.categories == ["card"]


def test_redacts_gov_ids_secrets_and_non_loopback_ips():
    text = (
        "SSN 123-45-6789, TIN: 0045891234, Fayda: FAY-99887766, "
        "token sk-proj1234567890abcdef1234, github ghp_1234567890abcdefghij123456, "
        "password=SuperSecret99!, host 192.168.1.42, local 127.0.0.1."
    )
    res = redact_pii(text)
    assert res.redacted is True
    assert "123-45-6789" not in res.redacted_text
    assert "0045891234" not in res.redacted_text
    assert "FAY-99887766" not in res.redacted_text
    assert "sk-proj1234567890abcdef1234" not in res.redacted_text
    assert "ghp_1234567890abcdefghij123456" not in res.redacted_text
    assert "SuperSecret99!" not in res.redacted_text
    assert "192.168.1.42" not in res.redacted_text
    # Local loopback stays intact so local docs/URLs are not damaged.
    assert "127.0.0.1" in res.redacted_text
    assert "[REDACTED_ID]" in res.redacted_text
    assert "[REDACTED_SECRET]" in res.redacted_text
    assert "[REDACTED_IP]" in res.redacted_text


@pytest.mark.parametrize(
    "corpus_text",
    [
        "Reference DOC-001-P2 reports 103 units and 2 GB weights on CPU.",
        "Document pdf_025.pdf mentions 271 units and 256-bit SHA-256 hashing.",
        "Model llama3.2:3b runs locally on 127.0.0.1:11434 with MD-010 and TXT-002.",
        "Year 2026 release with 8 GB RAM and 10 GB storage target.",
        "Heyab Getachew is a Senior AI Developer in Addis Ababa with 8+ years experience.",
    ],
)
def test_zero_false_positives_on_corpus_and_benign_prose(corpus_text):
    res = PIIRedactor().redact(corpus_text)
    assert res.redacted is False
    assert res.redacted_text == corpus_text
    assert res.findings == []
    assert res.total_redactions == 0


def test_chat_service_redacts_pii_before_sending_to_llm_and_history(tmp_path):
    audit = AuditLogger(tmp_path / "audit.jsonl")
    llm = CaptureLLM()
    svc = ChatService(llm=llm, translator=FakeTranslator(), audit_logger=audit)

    reply = svc.ask(
        "My email is user@domain.org and phone is +251 911 555 444. Help me draft a bio.",
        session_id="s-pii",
    )
    sent = llm.last_messages[-1]["content"]
    assert "user@domain.org" not in sent
    assert "911 555 444" not in sent
    assert "[REDACTED_EMAIL]" in sent
    assert "[REDACTED_PHONE]" in sent
    assert reply.security["pii_redacted"] is True
    assert set(reply.security["pii_categories"]) == {"email", "phone"}

    hist = svc.get_history("s-pii")
    assert "user@domain.org" not in hist[0]["content"]
    assert "911 555 444" not in hist[0]["content"]
