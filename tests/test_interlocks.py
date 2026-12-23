"""Offline tests for byte-level Modbus RTU CRC-16, abstract PLC interlocks, and fail-closed orchestration."""
from __future__ import annotations

import struct
import unittest

from tensbot_transfer.interlocks import (
    DEFAULT_PLC_MAP,
    AbstractCellPLC,
    MockLinePLC,
    ModbusRTUClient,
    ModbusRTUError,
    PLCHandshakeError,
    append_crc,
    build_read_coils,
    build_write_single_coil,
    crc16_modbus,
    parse_read_bits_response,
    parse_read_holding_response,
    run_3stage_pipeline,
    verify_crc,
)


class _InMemoryModbusSlave:
    """Deterministic in-memory Modbus RTU slave simulating a 3-stage assembly PLC."""

    def __init__(self, *, alarm_latched: bool = False) -> None:
        self.coils: dict[int, bool] = {}
        self.inputs: dict[int, bool] = {}
        self.regs: dict[int, int] = {DEFAULT_PLC_MAP.reg_torque_counter: 420}
        self._rx = bytearray()
        if alarm_latched:
            self.coils[DEFAULT_PLC_MAP.coil_latched_alarm] = True

    def reset_input_buffer(self) -> None:
        self._rx.clear()

    def flush(self) -> None:
        return None

    def close(self) -> None:
        return None

    def write(self, frame: bytes) -> int:
        assert verify_crc(frame), f"Bad request CRC: {frame.hex()}"
        station, fc, addr, arg = struct.unpack(">BBHH", frame[:6])
        if fc in (0x01, 0x02):
            src = self.coils if fc == 0x01 else self.inputs
            nbytes = (arg + 7) // 8
            payload = bytearray(nbytes)
            for i in range(arg):
                if src.get(addr + i, False):
                    payload[i // 8] |= 1 << (i % 8)
            resp = append_crc(struct.pack(">BBB", station, fc, nbytes) + bytes(payload))
        elif fc == 0x03:
            vals = [self.regs.get(addr + i, 0) for i in range(arg)]
            resp = append_crc(struct.pack(">BBB", station, fc, arg * 2) + struct.pack(f">{arg}H", *vals))
        elif fc == 0x05:
            val = arg == 0xFF00
            self.coils[addr] = val
            if addr == DEFAULT_PLC_MAP.coil_cycle_run and val:
                self.coils[DEFAULT_PLC_MAP.coil_clamp_seated] = True
            resp = frame
        else:
            resp = append_crc(struct.pack(">BBB", station, fc | 0x80, 0x01))
        self._rx = bytearray(resp)
        return len(frame)

    def read(self, count: int) -> bytes:
        out = bytes(self._rx[:count])
        del self._rx[:count]
        return out


class TestInterlocksAndModbus(unittest.TestCase):
    def test_crc16_golden_vectors_and_corruption_detection(self) -> None:
        self.assertEqual(crc16_modbus(b"123456789"), 0x4B37)
        req = build_read_coils(1, 0x0000, 4)
        self.assertTrue(verify_crc(req))
        corrupted = req[:-1] + bytes([req[-1] ^ 0xFF])
        self.assertFalse(verify_crc(corrupted))
        with self.assertRaises(ModbusRTUError):
            parse_read_bits_response(corrupted, 1, 0x01, 4)

    def test_modbus_exception_frame_raises(self) -> None:
        exc_frame = append_crc(struct.pack(">BBB", 1, 0x83, 0x02))
        with self.assertRaises(ModbusRTUError):
            parse_read_holding_response(exc_frame, 1, 1)

    def test_abstract_modbus_plc_5_stage_handshake_cycle(self) -> None:
        slave = _InMemoryModbusSlave()
        client = ModbusRTUClient(station=1, serial_factory=lambda **_kw: slave)
        plc = AbstractCellPLC(mode="local", client=client, timeout_s=1.0, poll_interval_s=0.005, bus_free_check=lambda: True)
        try:
            self.assertTrue(plc.send_stage1_done())
            self.assertTrue(plc.wait_ready_stage2())
            self.assertTrue(plc.send_stage2_done())
            slave.regs[DEFAULT_PLC_MAP.reg_torque_counter] = 1070
            slave.coils[DEFAULT_PLC_MAP.coil_cycle_run] = False
            slave.coils[DEFAULT_PLC_MAP.coil_clamp_seated] = False
            self.assertTrue(plc.wait_ready_stage3())
            self.assertTrue(plc.send_stage3_done())
            tokens = [(e["dir"], e["token"]) for e in plc.events]
            self.assertEqual(
                tokens,
                [
                    ("TX", "STAGE1_DONE"),
                    ("RX", "READY_STAGE2"),
                    ("TX", "STAGE2_DONE"),
                    ("RX", "READY_STAGE3"),
                    ("TX", "STAGE3_DONE"),
                ],
            )
        finally:
            plc.close()

    def test_latched_alarm_aborts_immediately(self) -> None:
        slave = _InMemoryModbusSlave(alarm_latched=True)
        client = ModbusRTUClient(station=1, serial_factory=lambda **_kw: slave)
        plc = AbstractCellPLC(mode="local", client=client, timeout_s=0.2, poll_interval_s=0.005)
        try:
            with self.assertRaises(PLCHandshakeError):
                plc.send_stage1_done()
        finally:
            plc.close()

    def test_bus_busy_blocks_plc_trigger(self) -> None:
        plc = MockLinePLC(bus_free_check=lambda: False)
        with self.assertRaises(PLCHandshakeError):
            plc.send_stage1_done()

    def test_stage1_or_stage2_failure_blocks_plc_and_downstream(self) -> None:
        stage3_called = False

        def _s3() -> dict[str, object]:
            nonlocal stage3_called
            stage3_called = True
            return {"status": "done", "ok": True}

        res = run_3stage_pipeline(
            plc=MockLinePLC(bus_free_check=lambda: True),
            bus_id="sim_can0",
            stage1_fn=lambda: {"status": "done", "ok": True},
            stage2_fn=lambda: {"status": "abort", "fault": "ibvs_not_converged"},
            stage3_fn=_s3,
        )
        self.assertFalse(res["ok"])
        self.assertEqual(res["aborted_at"], "STAGE2_FAILED")
        self.assertFalse(stage3_called)
        self.assertNotIn(("TX", "STAGE2_DONE"), [(e["dir"], e["token"]) for e in res["handshakes"]])

    def test_write_single_coil_frame_format(self) -> None:
        frame = build_write_single_coil(1, 0x0010, True)
        self.assertEqual(len(frame), 8)
        self.assertEqual(frame[4:6], b"\xff\x00")
        self.assertTrue(verify_crc(frame))


if __name__ == "__main__":
    unittest.main()
