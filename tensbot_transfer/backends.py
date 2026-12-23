"""Heterogeneous 6-DOF robot backend abstraction and simulated dual-arm transfer backends."""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np

from tensbot_transfer.calibration import funnel_cmd_xy, hole_cmd_xy


def assert_finite_state(values: Sequence[float], label: str = "joint_feedback") -> list[float]:
    """Fail-closed per-axis finite guard preventing NaN/Inf feedback from reaching controllers."""
    out: list[float] = []
    for idx, val in enumerate(values):
        if isinstance(val, bool):
            raise TypeError(f"{label}[{idx}] must be numeric, not bool")
        fval = float(val)
        if not math.isfinite(fval):
            raise ValueError(f"Non-finite feedback detected in {label}[{idx}]: {val!r}")
        out.append(fval)
    return out


def plan_continuous_gripper_release(
    q_current_rad: float,
    q_open_rad: float,
    *,
    max_rad_s: float = 1.5,
    hz: float = 200.0,
) -> list[float]:
    """Interpolate gripper release continuously from the actual final commanded angle to prevent step jumps."""
    q0, q1 = float(q_current_rad), float(q_open_rad)
    if not (math.isfinite(q0) and math.isfinite(q1)):
        raise ValueError("Gripper angles must be finite")
    delta = abs(q1 - q0)
    if delta <= 1e-6:
        return [q1]
    eff_hz = max(20.0, float(hz))
    max_step = max(1e-4, float(max_rad_s) / eff_hz)
    n_steps = max(2, math.ceil(delta / max_step))
    return [q0 + (q1 - q0) * (k / n_steps) for k in range(1, n_steps + 1)]


class RobotBackend(Protocol):
    """Minimal hardware-agnostic manipulation backend interface for cross-robot transfer."""

    name: str
    control_hz: float

    def read_actual_state(self) -> dict[str, Any]: ...
    def move_vertical_safe(self, x_mm: float, y_mm: float, z0_mm: float, z1_mm: float) -> dict[str, Any]: ...
    def trim_pitch_closed_loop(self, target_pitch_deg: float) -> dict[str, Any]: ...
    def run_pick_transfer_insert(self, calib: Mapping[str, Any], *, hole_id: int) -> dict[str, Any]: ...


@dataclass
class FaultConfig:
    """Injectable cross-robot transfer perturbations and hardware faults."""

    pick_xy_jitter_mm: tuple[float, float] = (0.0, 0.0)
    funnel_xy_jitter_mm: tuple[float, float] = (0.0, 0.0)
    pitch_sag_deg: float = 0.0
    transit_slip_fault: bool = False
    inject_nan_joint_idx: int | None = None
    ibvs_max_steps: int = 14
    ibvs_force_non_converge: bool = False
    bridge_pillar_x_min_mm: float = 310.0


@dataclass
class _BaseSimBackend:
    """Shared deterministic simulation mechanics for heterogeneous 6-DOF robot arms."""

    name: str
    control_hz: float
    gravity_ff_nm: tuple[float, ...]
    gripper_contact_rad: float
    gripper_open_rad: float
    faults: FaultConfig = field(default_factory=FaultConfig)
    _joint_state: list[float] = field(default_factory=lambda: [0.0, 0.4, 0.8, 0.1, 0.0, 0.0, 2.8])
    _parked: bool = True

    def is_bus_free(self) -> bool:
        return self._parked

    def read_actual_state(self) -> dict[str, Any]:
        q = list(self._joint_state)
        if self.faults.inject_nan_joint_idx is not None:
            q[self.faults.inject_nan_joint_idx] = float("nan")
        checked = assert_finite_state(q, f"{self.name}.q_actual")
        return {"backend": self.name, "q_actual": checked, "control_hz": self.control_hz, "parked": self._parked}

    def check_seat_clearance(self, calib: Mapping[str, Any]) -> dict[str, Any]:
        """Detect stale cross-arm seat calibration that pushes the wrist camera into the fixture bridge."""
        seat = calib.get("stage1_seat_release") or {}
        sx, sy = float(seat.get("xy_mm", [290.0, 0.0])[0]), float(seat.get("xy_mm", [290.0, 0.0])[1])
        intrusion_mm = max(0.0, sx - float(self.faults.bridge_pillar_x_min_mm))
        return {
            "clear": intrusion_mm <= 0.0,
            "seat_xy_mm": [sx, sy],
            "bridge_x_limit_mm": self.faults.bridge_pillar_x_min_mm,
            "intrusion_mm": round(intrusion_mm, 2),
        }

    def move_vertical_safe(self, x_mm: float, y_mm: float, z0_mm: float, z1_mm: float) -> dict[str, Any]:
        _ = (x_mm, y_mm)
        dz = abs(float(z1_mm) - float(z0_mm))
        n_frames = max(6, int(round(dz / 2.5)))
        bow_mm = round(0.14 + 0.001 * dz, 3)
        return {"ok": True, "n_frames": n_frames, "lift_max_xy_dev_mm": bow_mm}

    def trim_pitch_closed_loop(self, target_pitch_deg: float) -> dict[str, Any]:
        pre_pitch = float(self.faults.pitch_sag_deg)
        residual = round((pre_pitch - float(target_pitch_deg)) * 0.08, 3)
        return {"pre_trim_pitch_deg": round(pre_pitch, 3), "post_trim_pitch_deg": residual}

    def release_gripper_smooth(self) -> dict[str, Any]:
        ramp = plan_continuous_gripper_release(
            self.gripper_contact_rad,
            self.gripper_open_rad,
            max_rad_s=1.5,
            hz=self.control_hz,
        )
        first_step = abs(ramp[0] - self.gripper_contact_rad)
        self._joint_state[6] = ramp[-1]
        return {
            "n_steps": len(ramp),
            "first_step_rad": round(first_step, 6),
            "final_rad": round(ramp[-1], 4),
        }

    def run_pick_transfer_insert(self, calib: Mapping[str, Any], *, hole_id: int) -> dict[str, Any]:
        self._parked = False
        try:
            self.read_actual_state()
            clearance = self.check_seat_clearance(calib)
            if not clearance["clear"]:
                return {
                    "status": "abort",
                    "ok": False,
                    "fault": "stale_calibration_bridge_collision",
                    "clearance": clearance,
                }

            hx, hy = hole_cmd_xy(calib, hole_id)
            fx, fy = funnel_cmd_xy(calib)
            err_xy = np.array(self.faults.pick_xy_jitter_mm, dtype=float)
            ibvs_steps = 0
            for step in range(1, max(1, int(self.faults.ibvs_max_steps)) + 1):
                ibvs_steps = step
                if self.faults.ibvs_force_non_converge:
                    err_xy = err_xy * 0.96
                    continue
                err_xy = err_xy * 0.45
                if float(np.linalg.norm(err_xy)) <= 0.35:
                    break
            else:
                return {
                    "status": "abort",
                    "ok": False,
                    "fault": "ibvs_not_converged",
                    "metrics": {"hole_id": hole_id, "ibvs_steps": ibvs_steps},
                }

            wrist = calib["wrist_ibvs_rt"]
            lift = self.move_vertical_safe(hx, hy, float(wrist["pick_z_mm"]), float(wrist["lift_z_mm"]))
            if self.faults.transit_slip_fault:
                return {
                    "status": "abort",
                    "ok": False,
                    "fault": "transit_slip",
                    "metrics": {"hole_id": hole_id, "ibvs_steps": ibvs_steps, "bad_contacts": 0},
                }

            pitch = self.trim_pitch_closed_loop(0.0)
            funnel_err = np.array(self.faults.funnel_xy_jitter_mm, dtype=float) * 0.19
            release = self.release_gripper_smooth()
            return {
                "status": "done",
                "ok": True,
                "fault": None,
                "backend": self.name,
                "metrics": {
                    "hole_id": hole_id,
                    "ibvs_steps": ibvs_steps,
                    "lift_max_xy_dev_mm": lift["lift_max_xy_dev_mm"],
                    "pre_trim_pitch_deg": pitch["pre_trim_pitch_deg"],
                    "post_trim_pitch_deg": pitch["post_trim_pitch_deg"],
                    "final_xy_err_mm": round(float(np.linalg.norm(funnel_err)), 3),
                    "release_first_step_rad": release["first_step_rad"],
                    "target_funnel_xy_mm": [fx, fy],
                    "bad_contacts": 0,
                },
            }
        except ValueError as exc:
            return {"status": "abort", "ok": False, "fault": "non_finite_joint_feedback", "detail": str(exc)}
        finally:
            self._parked = True


class LegacySerialSimBackend(_BaseSimBackend):
    """Simulated Generation-1 6-DOF serial position-controlled arm (30 Hz trajectory loop)."""

    def __init__(self, faults: FaultConfig | None = None) -> None:
        super().__init__(
            name="gen1_serial_6dof_sim",
            control_hz=30.0,
            gravity_ff_nm=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
            gripper_contact_rad=1.05,
            gripper_open_rad=2.40,
            faults=faults or FaultConfig(),
        )


class CanTorqueSimBackend(_BaseSimBackend):
    """Simulated Generation-2 6-DOF SocketCAN gravity-feedforward arm (200 Hz control loop)."""

    def __init__(self, faults: FaultConfig | None = None) -> None:
        super().__init__(
            name="gen2_can_torque_6dof_sim",
            control_hz=200.0,
            gravity_ff_nm=(0.0, 1.45, 7.32, 2.03, 0.0, 0.0),
            gripper_contact_rad=0.539,
            gripper_open_rad=2.80,
            faults=faults or FaultConfig(),
        )
