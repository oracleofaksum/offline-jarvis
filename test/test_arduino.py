"""Tests for the offline Arduino serial controller, command allowlist, permissions, and UI panel."""
from __future__ import annotations

from pathlib import Path
import re
import subprocess
import pytest
from fastapi.testclient import TestClient

from jarvis.audit import AuditLogger
from jarvis.ingest import DocumentStore
from jarvis.security import Permission, PermissionDeniedError, PermissionPolicy
from jarvis.server import create_app
from jarvis.tools.arduino import (
    ArduinoController,
    MockSerialTransport,
    PySerialTransport,
    validate_command,
)

INDEX_HTML = Path(__file__).resolve().parents[1] / "src" / "jarvis" / "static" / "index.html"


def _policy_hardware() -> PermissionPolicy:
    base = PermissionPolicy()
    return PermissionPolicy(allowed=base.allowed | {Permission.HARDWARE_SERIAL, Permission.RUN_TOOLS})


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("PING", "PING"),
        ("ping", "PING"),
        ("STATUS", "STATUS"),
        ("LED ON", "LED ON"),
        ("LED OFF", "LED OFF"),
        ("RELAY 1 ON", "RELAY 1 ON"),
        ("RELAY 4 OFF", "RELAY 4 OFF"),
        ("READ_SENSOR TEMP", "READ_SENSOR TEMP"),
        ("READ_SENSOR HUMIDITY", "READ_SENSOR HUMIDITY"),
        ("READ_SENSOR LIGHT", "READ_SENSOR LIGHT"),
        ("READ_SENSOR SOIL", "READ_SENSOR SOIL"),
    ],
)
def test_validate_command_allows_strict_allowlist(raw, expected):
    assert validate_command(raw) == expected


@pytest.mark.parametrize(
    "bad",
    [
        "",
        "   ",
        "REBOOT",
        "RELAY 0 ON",
        "RELAY 5 ON",
        "READ_SENSOR VOLTAGE",
        "PING\nLED ON",
        "PING\r\n",
        "LED ON; rm -rf /",
        "LED ON && STATUS",
        "STATUS | cat /etc/passwd",
        "LED ON\x00",
    ],
)
def test_validate_command_rejects_injection_and_unknown(bad):
    with pytest.raises(ValueError):
        validate_command(bad)


def test_mock_serial_transport_state_transitions(tmp_path):
    audit = AuditLogger(tmp_path / "audit.jsonl")
    ctrl = ArduinoController(transport=MockSerialTransport(), audit_logger=audit)
    status = ctrl.status()
    assert status["mode"] == "simulated"
    assert status["connected"] is True

    policy = _policy_hardware()

    r_ping = ctrl.send_command("PING", policy=policy)
    assert r_ping["ok"] is True
    assert r_ping["response"] == "PONG"

    r_led = ctrl.send_command("LED ON", policy=policy)
    assert r_led["response"] == "OK LED ON"

    r_relay = ctrl.send_command("RELAY 2 ON", policy=policy)
    assert r_relay["response"] == "OK RELAY 2 ON"

    r_stat = ctrl.send_command("STATUS", policy=policy)
    assert "LED=ON" in r_stat["response"]
    assert "2:ON" in r_stat["response"]

    r_temp = ctrl.send_command("READ_SENSOR TEMP", policy=policy)
    assert "SENSOR TEMP" in r_temp["response"]

    events = [e for e in audit.read_all() if e["event"] == "hardware.serial_command"]
    assert len(events) == 5
    assert all(e["status"] == "ok" for e in events)


def test_pyserial_transport_validates_device_port_pattern():
    with pytest.raises(ValueError):
        PySerialTransport("/etc/passwd")
    with pytest.raises(ValueError):
        PySerialTransport("/dev/sda1")
    with pytest.raises(ValueError):
        PySerialTransport("/dev/ttyUSB0;ls")

    t = PySerialTransport("/dev/ttyACM0", baudrate=9600)
    assert t.port == "/dev/ttyACM0"
    assert t.is_open is False


def test_arduino_permission_enforcement_and_api(tmp_path):
    store = DocumentStore(tmp_path / "jarvis.db")
    audit = AuditLogger(tmp_path / "audit.jsonl")

    # Default policy denies hardware serial commands
    ctrl = ArduinoController(transport=MockSerialTransport(), audit_logger=audit)
    with pytest.raises(PermissionDeniedError):
        ctrl.send_command("PING", policy=PermissionPolicy())

    app_default = create_app(document_store=store, audit_logger=audit)
    c_def = TestClient(app_default)

    r_status = c_def.get("/api/hardware/arduino/status")
    assert r_status.status_code == 200
    assert r_status.json()["mode"] == "simulated"
    assert r_status.json()["hardware_serial_enabled"] is False

    r_denied = c_def.post("/api/hardware/arduino/command", json={"command": "PING"})
    assert r_denied.status_code == 403

    # Enabled HARDWARE_SERIAL allows commands via REST and MCP tool
    app_ok = create_app(
        document_store=store,
        audit_logger=audit,
        permission_policy=_policy_hardware(),
    )
    c_ok = TestClient(app_ok)

    r_ping = c_ok.post("/api/hardware/arduino/command", json={"command": "PING"})
    assert r_ping.status_code == 200
    assert r_ping.json()["response"] == "PONG"

    r_bad = c_ok.post("/api/hardware/arduino/command", json={"command": "DROP TABLE"})
    assert r_bad.status_code == 400

    r_mcp = c_ok.post("/api/tools/call", json={"tool": "arduino_command", "arguments": {"command": "READ_SENSOR SOIL"}})
    assert r_mcp.status_code == 200
    assert "SENSOR SOIL" in r_mcp.json()["data"]["response"]


def test_ui_includes_collapsible_tools_panel_and_valid_js():
    html = INDEX_HTML.read_text(encoding="utf-8")
    assert "Local Tools &amp; Scheduler" in html or "Local Tools & Scheduler" in html
    assert "toolsDrawer" in html
    assert "/api/tools" in html
    assert "/api/tasks" in html
    assert "/api/hardware/arduino/status" in html
    assert "\u2014" not in html
    assert not re.search(r"https?://", html)

    scripts = re.findall(r"<script[^>]*>(.*?)<\/script>", html, flags=re.DOTALL)
    assert len(scripts) == 1
    proc = subprocess.run(
        ["node", "--check", "--input-type=commonjs"],
        input=scripts[0],
        text=True,
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0, f"JS syntax error: {proc.stderr}"
