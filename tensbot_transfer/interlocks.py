"""Zero-dependency Modbus RTU codec, abstract PLC handshake interlock, and 3-stage fail-closed orchestrator."""
from __future__ import annotations

import struct
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class AbstractPLCMap:
    """Generic logical register addresses for an industrial 3-stage assembly station (sanitized)."""

    coil_cycle_run: int = 0x0000
    coil_clamp_seated: int = 0x0001
    coil_latched_alarm: int = 0x0002
    coil_process_done: int = 0x0003
    coil_remote_enable: int = 0x0010
    coil_stage1_req: int = 0x0011
    coil_stage2_req: int = 0x0012
    coil_stage1_ack: int = 0x0013
    coil_stage2_ack: int = 0x0014
    coil_heartbeat: int = 0x0015
    input_clamp_sensor: int = 0x0000
    input_home_sensor: int = 0x0001
    input_part_present: int = 0x0002
    reg_torque_counter: int = 0x0020


DEFAULT_PLC_MAP = AbstractPLCMap()


class PLCHandshakeError(RuntimeError):
    """PLC handshake timeout, latched alarm, or actuator-bus precondition failure."""


class ModbusRTUError(PLCHandshakeError):
    """Modbus RTU framing, CRC-16, timeout, or exception response error."""


def crc16_modbus(data: bytes) -> int:
    crc = 0xFFFF
    for byte in data:
        crc ^= byte
        for _ in range(8):
            crc = ((crc >> 1) ^ 0xA001) if (crc & 1) else (crc >> 1)
    return crc & 0xFFFF


def append_crc(payload: bytes) -> bytes:
    return payload + struct.pack("<H", crc16_modbus(payload))


def verify_crc(frame: bytes) -> bool:
    return len(frame) >= 4 and crc16_modbus(frame[:-2]) == struct.unpack("<H", frame[-2:])[0]


def _build_req(station: int, fc: int, addr: int, arg: int) -> bytes:
    return append_crc(struct.pack(">BBHH", int(station), int(fc), int(addr), int(arg)))


def build_read_coils(station: int, addr: int, count: int) -> bytes:
    if not (1 <= count <= 2000):
        raise ValueError(f"FC=01 count out of range: {count}")
    return _build_req(station, 0x01, addr, count)


def build_read_discrete_inputs(station: int, addr: int, count: int) -> bytes:
    if not (1 <= count <= 2000):
        raise ValueError(f"FC=02 count out of range: {count}")
    return _build_req(station, 0x02, addr, count)


def build_read_holding(station: int, addr: int, count: int) -> bytes:
    if not (1 <= count <= 125):
        raise ValueError(f"FC=03 count out of range: {count}")
    return _build_req(station, 0x03, addr, count)


def build_write_single_coil(station: int, addr: int, value: bool) -> bytes:
    return _build_req(station, 0x05, addr, 0xFF00 if bool(value) else 0x0000)


def _check_resp(frame: bytes, station: int, fc: int) -> None:
    if len(frame) < 5 or not verify_crc(frame):
        raise ModbusRTUError(f"Invalid Modbus RTU frame/CRC: {frame.hex()}")
    if frame[0] != (station & 0xFF):
        raise ModbusRTUError(f"Station mismatch: expected {station}, got {frame[0]}")
    if frame[1] == ((fc & 0xFF) | 0x80):
        raise ModbusRTUError(f"Modbus exception FC=0x{fc:02X} code=0x{frame[2]:02X}")
    if frame[1] != (fc & 0xFF):
        raise ModbusRTUError(f"Function code mismatch: expected 0x{fc:02X}, got 0x{frame[1]:02X}")


def parse_read_bits_response(frame: bytes, station: int, fc: int, count: int) -> list[bool]:
    _check_resp(frame, station, fc)
    nbytes = (count + 7) // 8
    if frame[2] != nbytes or len(frame) != nbytes + 5:
        raise ModbusRTUError(f"FC=0x{fc:02X} length mismatch: {len(frame)}")
    data = frame[3 : 3 + nbytes]
    return [bool((data[i // 8] >> (i % 8)) & 1) for i in range(count)]


def parse_read_holding_response(frame: bytes, station: int, count: int) -> list[int]:
    _check_resp(frame, station, 0x03)
    if frame[2] != count * 2 or len(frame) != count * 2 + 5:
        raise ModbusRTUError(f"FC=0x03 length mismatch: {len(frame)}")
    return list(struct.unpack(f">{count}H", frame[3 : 3 + count * 2]))


def parse_write_single_coil_response(frame: bytes, station: int, addr: int, value: bool) -> bool:
    _check_resp(frame, station, 0x05)
    exp = 0xFF00 if bool(value) else 0x0000
    if len(frame) != 8 or struct.unpack(">HH", frame[2:6]) != (int(addr), exp):
        raise ModbusRTUError(f"FC=0x05 echo mismatch: {frame.hex()}")
    return True


class ModbusRTUClient:
    """Thread-safe Modbus RTU client accepting an injectable transport factory for offline simulation."""

    def __init__(
        self,
        *,
        station: int = 1,
        timeout_s: float = 0.5,
        serial_factory: Callable[..., Any],
        retries: int = 1,
        plc_map: AbstractPLCMap = DEFAULT_PLC_MAP,
    ) -> None:
        self.station = int(station)
        self.timeout_s = float(timeout_s)
        self._serial_factory = serial_factory
        self.retries = max(0, int(retries))
        self.plc_map = plc_map
        self._lock = threading.RLock()
        self._ser: Any = None

    def open(self) -> Any:
        with self._lock:
            if self._ser is None:
                self._ser = self._serial_factory(timeout=self.timeout_s)
            return self._ser

    def close(self) -> None:
        with self._lock:
            if self._ser is not None:
                try:
                    self._ser.close()
                finally:
                    self._ser = None

    def _read_exact(self, ser: Any, count: int) -> bytes:
        buf, deadline = bytearray(), time.monotonic() + self.timeout_s
        while len(buf) < count:
            if chunk := ser.read(count - len(buf)):
                buf.extend(chunk)
                if len(buf) >= 2 and (buf[1] & 0x80) and count > 5:
                    while len(buf) < 5 and time.monotonic() < deadline:
                        buf.extend(ser.read(5 - len(buf)) or b"")
                    return bytes(buf[:5])
            elif time.monotonic() >= deadline:
                break
        return bytes(buf)

    def _transact(self, req: bytes, expected_len: int) -> bytes:
        raw = b""
        for _ in range(self.retries + 1):
            with self._lock:
                ser = self.open()
                if hasattr(ser, "reset_input_buffer"):
                    ser.reset_input_buffer()
                ser.write(req)
                if hasattr(ser, "flush"):
                    ser.flush()
                raw = self._read_exact(ser, expected_len)
            if len(raw) >= 5 and verify_crc(raw):
                return raw
        raise ModbusRTUError(f"Modbus RTU failed: tx={req.hex()} rx={raw.hex()} (exp {expected_len})")

    def read_coils(self, addr: int, count: int = 1) -> list[bool]:
        return parse_read_bits_response(
            self._transact(build_read_coils(self.station, addr, count), 5 + (count + 7) // 8),
            self.station,
            0x01,
            count,
        )

    def read_discrete_inputs(self, addr: int, count: int = 1) -> list[bool]:
        return parse_read_bits_response(
            self._transact(build_read_discrete_inputs(self.station, addr, count), 5 + (count + 7) // 8),
            self.station,
            0x02,
            count,
        )

    def read_holding_registers(self, addr: int, count: int = 1) -> list[int]:
        return parse_read_holding_response(
            self._transact(build_read_holding(self.station, addr, count), 5 + count * 2),
            self.station,
            count,
        )

    def write_single_coil(self, addr: int, value: bool) -> bool:
        return parse_write_single_coil_response(
            self._transact(build_write_single_coil(self.station, addr, value), 8),
            self.station,
            addr,
            value,
        )

    def read_status_snapshot(self) -> dict[str, int]:
        m = self.plc_map
        with self._lock:
            core = self.read_coils(m.coil_cycle_run, 4)
            rem = self.read_coils(m.coil_remote_enable, 6)
            din = self.read_discrete_inputs(m.input_clamp_sensor, 3)
            torque = self.read_holding_registers(m.reg_torque_counter, 1)[0]
        return {
            "cycle_run": int(core[0]),
            "clamp_seated": int(core[1]),
            "latched_alarm": int(core[2]),
            "process_done": int(core[3]),
            "remote_enable": int(rem[0]),
            "stage1_req": int(rem[1]),
            "stage2_req": int(rem[2]),
            "stage1_ack": int(rem[3]),
            "stage2_ack": int(rem[4]),
            "heartbeat": int(rem[5]),
            "clamp_sensor": int(din[0]),
            "home_sensor": int(din[1]),
            "part_present": int(din[2]),
            "torque_counter": int(torque),
        }


class AbstractCellPLC:
    """High-level 5-stage industrial cell interlock controller over an abstract Modbus RTU map."""

    def __init__(
        self,
        *,
        mode: str = "local",
        client: ModbusRTUClient,
        timeout_s: float = 5.0,
        poll_interval_s: float = 0.01,
        settle_s: float = 0.0,
        heartbeat_interval_s: float = 0.05,
        bus_free_check: Callable[[], bool] | None = None,
        torque_threshold: int = 1000,
    ) -> None:
        if mode not in ("local", "remote"):
            raise ValueError(f"Unsupported PLC mode: {mode}")
        self.mode = mode
        self.client = client
        self.timeout_s = float(timeout_s)
        self.poll_interval_s = max(0.002, float(poll_interval_s))
        self.settle_s = max(0.0, float(settle_s))
        self.heartbeat_interval_s = max(0.01, float(heartbeat_interval_s))
        self.bus_free_check = bus_free_check
        self.torque_threshold = int(torque_threshold)
        self.events: list[dict[str, Any]] = []
        self._torque_baseline: int | None = None
        self._remote_active = False
        self._hb_stop = threading.Event()
        self._hb_thread: threading.Thread | None = None
        self._hb_state = False
        self.heartbeat_count = 0
        self.heartbeat_error: Exception | None = None

    def _record(self, direction: str, token: str, meta: Mapping[str, Any] | None = None) -> None:
        entry: dict[str, Any] = {"ts": round(time.time(), 3), "dir": direction, "token": token, "mode": self.mode}
        if meta:
            entry["meta"] = dict(meta)
        self.events.append(entry)

    def _assert_bus_free(self, token: str) -> None:
        if self.bus_free_check is not None and not self.bus_free_check():
            raise PLCHandshakeError(f"Refused to send {token}: robot actuator bus is NOT free / parked")

    def _snap_checked(self) -> dict[str, int]:
        snap = self.client.read_status_snapshot()
        if int(snap.get("latched_alarm", 0)) != 0:
            raise PLCHandshakeError("PLC_LATCHED_ALARM")
        return snap

    def start_remote_mode(self) -> None:
        if self.mode != "remote" or self._remote_active:
            return
        m = self.client.plc_map
        self.client.write_single_coil(m.coil_remote_enable, True)
        self._hb_stop.clear()
        self._hb_state = True
        self.client.write_single_coil(m.coil_heartbeat, True)
        self.heartbeat_count += 1
        self._remote_active = True
        self._hb_thread = threading.Thread(target=self._heartbeat_loop, name="plc-heartbeat", daemon=True)
        self._hb_thread.start()

    def _heartbeat_loop(self) -> None:
        m = self.client.plc_map
        while not self._hb_stop.wait(self.heartbeat_interval_s):
            try:
                self._hb_state = not self._hb_state
                self.client.write_single_coil(m.coil_heartbeat, self._hb_state)
                self.heartbeat_count += 1
            except Exception as exc:
                self.heartbeat_error = exc
                return

    def close(self) -> None:
        self._hb_stop.set()
        if self._hb_thread is not None:
            self._hb_thread.join(timeout=max(0.5, self.heartbeat_interval_s * 3.0))
            self._hb_thread = None
        self._remote_active = False
        self.client.close()

    def _wait_request_clear(self, req_key: str, ack_addr: int) -> None:
        self.client.write_single_coil(ack_addr, True)
        deadline = time.monotonic() + self.timeout_s
        try:
            while time.monotonic() < deadline:
                if self._snap_checked()[req_key] == 0:
                    return
                time.sleep(self.poll_interval_s)
            raise PLCHandshakeError(f"Timed out waiting for {req_key}==0")
        finally:
            try:
                self.client.write_single_coil(ack_addr, False)
            except Exception:
                pass

    def send_stage1_done(self) -> bool:
        self._assert_bus_free("STAGE1_DONE")
        m = self.client.plc_map
        if self.mode == "remote":
            self.start_remote_mode()
            self._snap_checked()
            self._wait_request_clear("stage1_req", m.coil_stage1_ack)
            self._record("TX", "STAGE1_DONE", {"remote_ack": True})
            return True
        snap = self._snap_checked()
        triggered = False
        if not snap["cycle_run"]:
            self.client.write_single_coil(m.coil_cycle_run, True)
            triggered = True
        self._record("TX", "STAGE1_DONE", {"cycle_run_written": triggered})
        return True

    def wait_ready_stage2(self) -> bool:
        self.start_remote_mode()
        deadline = time.monotonic() + self.timeout_s
        while time.monotonic() < deadline:
            snap = self._snap_checked()
            if snap["stage2_req"] == 1:
                self._record("RX", "READY_STAGE2", {"trigger": "stage2_req"})
                return True
            if self.mode == "local" and snap["cycle_run"] == 1 and (snap["clamp_seated"] == 1 or snap["clamp_sensor"] == 1):
                if self.settle_s > 0.0:
                    end_t = time.monotonic() + self.settle_s
                    while time.monotonic() < end_t:
                        self._snap_checked()
                        time.sleep(min(self.poll_interval_s, max(0.0, end_t - time.monotonic())))
                self._record("RX", "READY_STAGE2", {"trigger": "clamp_seated"})
                return True
            time.sleep(self.poll_interval_s)
        raise PLCHandshakeError(f"Timed out waiting for READY_STAGE2 after {self.timeout_s}s")

    def send_stage2_done(self) -> bool:
        self._assert_bus_free("STAGE2_DONE")
        self.start_remote_mode()
        snap = self._snap_checked()
        self._torque_baseline = snap["torque_counter"]
        if self.mode == "remote":
            self._wait_request_clear("stage2_req", self.client.plc_map.coil_stage2_ack)
        self._record("TX", "STAGE2_DONE", {"torque_baseline": self._torque_baseline})
        return True

    def wait_ready_stage3(self) -> bool:
        self.start_remote_mode()
        deadline, process_seen, trigger = time.monotonic() + self.timeout_s, False, ""
        while time.monotonic() < deadline:
            snap = self._snap_checked()
            if not process_seen:
                if snap["process_done"] == 1:
                    process_seen, trigger = True, "process_done"
                elif snap["torque_counter"] >= self.torque_threshold and (
                    self._torque_baseline is None or snap["torque_counter"] != self._torque_baseline
                ):
                    process_seen, trigger = True, f"torque={snap['torque_counter']}"
            if process_seen and (snap["home_sensor"] == 1 or (snap["cycle_run"] == 0 and snap["clamp_seated"] == 0)):
                self._record("RX", "READY_STAGE3", {"trigger": trigger, "torque_counter": snap["torque_counter"]})
                return True
            time.sleep(self.poll_interval_s)
        raise PLCHandshakeError(f"Timed out waiting for READY_STAGE3 (process_seen={process_seen}) after {self.timeout_s}s")

    def send_stage3_done(self) -> bool:
        self._assert_bus_free("STAGE3_DONE")
        self.start_remote_mode()
        snap = self._snap_checked()
        self._record("TX", "STAGE3_DONE", {"home_sensor": snap["home_sensor"]})
        return True


class MockLinePLC:
    """In-memory line-oriented mock PLC for deterministic fail-closed pipeline testing."""

    def __init__(self, *, bus_free_check: Callable[[], bool] | None = None) -> None:
        self.bus_free_check = bus_free_check
        self.events: list[dict[str, Any]] = []

    def _send(self, token: str) -> bool:
        if self.bus_free_check is not None and not self.bus_free_check():
            raise PLCHandshakeError(f"Refused to send {token}: robot bus is NOT free")
        self.events.append({"dir": "TX", "token": token})
        return True

    def _wait(self, token: str) -> bool:
        self.events.append({"dir": "RX", "token": token})
        return True

    def send_stage1_done(self) -> bool:
        return self._send("STAGE1_DONE")

    def wait_ready_stage2(self) -> bool:
        return self._wait("READY_STAGE2")

    def send_stage2_done(self) -> bool:
        return self._send("STAGE2_DONE")

    def wait_ready_stage3(self) -> bool:
        return self._wait("READY_STAGE3")

    def send_stage3_done(self) -> bool:
        return self._send("STAGE3_DONE")

    def close(self) -> None:
        return None


def _stage_ok(res: Mapping[str, Any]) -> bool:
    return bool(res["ok"]) if "ok" in res else (res.get("status") == "done")


def run_3stage_pipeline(
    *,
    plc: AbstractCellPLC | MockLinePLC,
    bus_id: str,
    stage1_fn: Callable[[], dict[str, Any]],
    stage2_fn: Callable[[], dict[str, Any]],
    stage3_fn: Callable[[], dict[str, Any]],
    stage: str = "all",
    bus_free_fn: Callable[[str], bool] | None = None,
) -> dict[str, Any]:
    """Run Stage 1 -> PLC -> Stage 2 -> PLC -> Stage 3 -> PLC with strict fail-closed interlocks."""
    if stage not in ("1", "2", "3", "all"):
        raise ValueError(f"Unsupported stage selector: {stage}")
    chk_free = (lambda _id: True) if bus_free_fn is None else bus_free_fn
    trace: dict[str, Any] = {
        "bus_id": bus_id,
        "selected_stage": stage,
        "state": "INIT",
        "stage_status": {"stage1": "PENDING", "stage2": "PENDING", "stage3": "PENDING"},
        "stages": {},
        "handshakes": [],
        "ok": False,
        "aborted_at": None,
    }

    plan = (
        ("1", "stage1", stage1_fn, plc.send_stage1_done, "WAIT_PLC_READY_STAGE2", plc.wait_ready_stage2),
        ("2", "stage2", stage2_fn, plc.send_stage2_done, "WAIT_PLC_READY_STAGE3", plc.wait_ready_stage3),
        ("3", "stage3", stage3_fn, plc.send_stage3_done, None, None),
    )
    selected = {"1", "2", "3"} if stage == "all" else {stage}
    for sid, key, fn, send_done, wait_state, wait_next in plan:
        if sid not in selected:
            continue
        tag = key.upper()
        if not chk_free(bus_id):
            trace.update(state="ABORTED", aborted_at=f"PRE_{tag}_BUS_BUSY", handshakes=list(plc.events))
            return trace
        trace["stage_status"][key] = "RUNNING"
        res = fn()
        trace["stages"][key] = res
        if not _stage_ok(res):
            trace["stage_status"][key] = "FAILED"
            trace.update(state="ABORTED", aborted_at=f"{tag}_FAILED", handshakes=list(plc.events))
            return trace
        trace["stage_status"][key] = "DONE"
        if not chk_free(bus_id):
            trace.update(state="ABORTED", aborted_at=f"POST_{tag}_BUS_BUSY", handshakes=list(plc.events))
            return trace
        send_done()
        if stage == "all" and wait_state and wait_next is not None:
            trace["state"] = wait_state
            wait_next()

    trace.update(ok=True, state="COMPLETED", handshakes=list(plc.events))
    return trace
