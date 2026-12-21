"""Offline Arduino serial controller with strict command allowlist and simulator."""
from __future__ import annotations

import logging
from pathlib import Path
import re
import threading
import time
from typing import Protocol, runtime_checkable

from ..audit import AuditLogger
from ..security import Permission, PermissionDeniedError, PermissionPolicy, check_permission

log = logging.getLogger("jarvis.arduino")

SERIAL_PORT_PATTERN = re.compile(r"^/dev/tty(ACM|USB|S)[0-9]+$")
_CONTROL_OR_META_RE = re.compile(r"[\x00-\x1f\x7f;|&$\x60<>]")

SIMULATED_NOTICE = (
    "DEMO / SIMULATED MODE: no physical Arduino connected (mock://arduino). "
    "Set JARVIS_ARDUINO_PORT=/dev/ttyACM0 to use real hardware."
)

_ALLOWLIST_PATTERNS = (
    re.compile(r"^PING$"),
    re.compile(r"^STATUS$"),
    re.compile(r"^LED (ON|OFF)$"),
    re.compile(r"^RELAY ([1-4]) (ON|OFF)$"),
    re.compile(r"^READ_SENSOR (TEMP|HUMIDITY|LIGHT|SOIL)$"),
)

ALLOWED_COMMANDS_DOC: tuple[str, ...] = (
    "PING",
    "STATUS",
    "LED ON",
    "LED OFF",
    "RELAY <1-4> ON",
    "RELAY <1-4> OFF",
    "READ_SENSOR <TEMP|HUMIDITY|LIGHT|SOIL>",
)


def validate_command(command: str) -> str:
    """Validate and normalize an Arduino serial command against the strict allowlist."""
    if not isinstance(command, str):
        raise ValueError("Arduino command must be a string")
    if _CONTROL_OR_META_RE.search(command):
        raise ValueError("Arduino command contains disallowed control or shell characters")
    normalized = command.strip().upper()
    if not normalized:
        raise ValueError("Arduino command must not be empty")
    for pattern in _ALLOWLIST_PATTERNS:
        if pattern.match(normalized):
            return normalized
    raise ValueError(f"Arduino command not in allowlist: {normalized!r}")


@runtime_checkable
class SerialTransport(Protocol):
    """Minimal line-oriented serial transport protocol."""

    @property
    def is_open(self) -> bool: ...

    def open(self) -> None: ...

    def close(self) -> None: ...

    def send_line(self, line: str) -> str: ...


class MockSerialTransport:
    """Thread-safe 100% offline Arduino simulator for testing and hardware-free demos."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._open = True
        self.led: str = "OFF"
        self.relays: dict[int, str] = {1: "OFF", 2: "OFF", 3: "OFF", 4: "OFF"}
        self.sensors: dict[str, float | int] = {
            "TEMP": 22.4,
            "HUMIDITY": 48.0,
            "LIGHT": 610,
            "SOIL": 54.0,
        }

    @property
    def is_open(self) -> bool:
        with self._lock:
            return self._open

    def open(self) -> None:
        with self._lock:
            self._open = True

    def close(self) -> None:
        with self._lock:
            self._open = False

    def send_line(self, line: str) -> str:
        cmd = validate_command(line)
        with self._lock:
            if not self._open:
                self._open = True
            if cmd == "PING":
                return "PONG"
            if cmd == "STATUS":
                relay_str = ",".join(f"{k}:{self.relays[k]}" for k in sorted(self.relays))
                return f"STATUS LED={self.led} RELAYS={relay_str}"
            if cmd.startswith("LED "):
                state = cmd.split()[1]
                self.led = state
                return f"OK LED {state}"
            if cmd.startswith("RELAY "):
                _, idx_str, state = cmd.split()
                idx = int(idx_str)
                self.relays[idx] = state
                return f"OK RELAY {idx} {state}"
            if cmd.startswith("READ_SENSOR "):
                sensor = cmd.split()[1]
                val = self.sensors[sensor]
                units = {"TEMP": "C", "HUMIDITY": "%", "LIGHT": "lux", "SOIL": "%"}
                return f"SENSOR {sensor} {val}{units[sensor]}"
            raise ValueError(f"Unsupported command: {cmd!r}")


class PySerialTransport:
    """Real serial transport using pyserial when a Linux tty device is configured."""

    def __init__(self, port: str, baudrate: int = 9600, timeout: float = 2.0) -> None:
        if not isinstance(port, str) or not SERIAL_PORT_PATTERN.match(port):
            raise ValueError(f"Invalid Linux serial device port: {port!r}")
        self.port = port
        self.baudrate = int(baudrate)
        self.timeout = float(timeout)
        self._conn = None

    @property
    def is_open(self) -> bool:
        return bool(self._conn is not None and getattr(self._conn, "is_open", False))

    def open(self) -> None:
        if self.is_open:
            return
        if not Path(self.port).exists():
            raise RuntimeError(
                f"Configured Arduino serial port does not exist: {self.port}. "
                "Connect a physical board or unset JARVIS_ARDUINO_PORT to use DEMO / SIMULATED mode."
            )
        try:
            import serial  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError("pyserial is not installed; install pyserial or unset JARVIS_ARDUINO_PORT for simulated mode") from exc
        self._conn = serial.Serial(self.port, self.baudrate, timeout=self.timeout)

    def close(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            finally:
                self._conn = None

    def send_line(self, line: str) -> str:
        cmd = validate_command(line)
        if not self.is_open:
            self.open()
        assert self._conn is not None
        self._conn.write((cmd + "\n").encode("ascii"))
        raw = self._conn.readline()
        return raw.decode("ascii", errors="replace").strip()


class ArduinoController:
    """Permission-gated offline Arduino serial controller."""

    def __init__(
        self,
        transport: SerialTransport | None = None,
        port: str | None = None,
        baudrate: int = 9600,
        audit_logger: AuditLogger | None = None,
    ) -> None:
        self.baudrate = int(baudrate)
        self.audit_logger = audit_logger
        if transport is not None:
            self.transport = transport
            self.mode = "simulated" if isinstance(transport, MockSerialTransport) else "serial"
            self.port = port or ("mock://arduino" if self.mode == "simulated" else getattr(transport, "port", "serial"))
        elif port:
            self.transport = PySerialTransport(port=port, baudrate=self.baudrate)
            self.mode = "serial"
            self.port = port
        else:
            self.transport = MockSerialTransport()
            self.mode = "simulated"
            self.port = "mock://arduino"

    def status(self) -> dict:
        simulated = self.mode == "simulated"
        hardware_connected = (self.mode == "serial") and bool(self.transport.is_open)
        return {
            "mode": self.mode,
            "port": self.port,
            "baudrate": self.baudrate,
            "connected": self.transport.is_open,
            "simulated": simulated,
            "hardware_connected": hardware_connected,
            "notice": SIMULATED_NOTICE if simulated else None,
            "allowed_commands": list(ALLOWED_COMMANDS_DOC),
        }

    def send_command(
        self,
        command: str,
        policy: PermissionPolicy | None = None,
        audit_logger: AuditLogger | None = None,
    ) -> dict:
        t0 = time.perf_counter()
        audit = audit_logger or self.audit_logger

        if policy is not None:
            try:
                check_permission(policy, Permission.HARDWARE_SERIAL, actor="local_user", audit_logger=audit)
            except PermissionDeniedError:
                elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                if audit is not None:
                    audit.record(
                        "hardware.serial_command",
                        status="denied",
                        command_type="denied",
                        mode=self.mode,
                        elapsed_ms=elapsed_ms,
                    )
                raise

        try:
            normalized = validate_command(command)
        except ValueError as exc:
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            log.warning("arduino command rejected mode=%s error=%s", self.mode, exc)
            if audit is not None:
                audit.record(
                    "hardware.serial_command",
                    status="error",
                    command_type="invalid",
                    mode=self.mode,
                    elapsed_ms=elapsed_ms,
                )
            raise

        command_type = normalized.split()[0]
        response = self.transport.send_line(normalized)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        simulated = self.mode == "simulated"
        hardware_connected = (self.mode == "serial") and bool(self.transport.is_open)
        log.info(
            "arduino command ok mode=%s simulated=%s command_type=%s elapsed_ms=%.2f",
            self.mode,
            simulated,
            command_type,
            elapsed_ms,
        )
        if audit is not None:
            audit.record(
                "hardware.serial_command",
                status="ok",
                command_type=command_type,
                mode=self.mode,
                simulated=simulated,
                elapsed_ms=elapsed_ms,
            )
        return {
            "ok": True,
            "command": normalized,
            "response": response,
            "mode": self.mode,
            "port": self.port,
            "simulated": simulated,
            "hardware_connected": hardware_connected,
            "notice": SIMULATED_NOTICE if simulated else None,
            "elapsed_ms": elapsed_ms,
        }
