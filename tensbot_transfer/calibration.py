"""Zero-dependency cross-field physical invariant calibration store and hand-eye math."""
from __future__ import annotations

import json
import math
import pathlib
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np


def _require_finite_pair(val: Any, name: str) -> tuple[float, float]:
    if not isinstance(val, (list, tuple)) or len(val) != 2:
        raise ValueError(f"{name} must be a 2-element sequence")
    if isinstance(val[0], bool) or isinstance(val[1], bool):
        raise TypeError(f"{name} must contain numeric values, not bool")
    x, y = float(val[0]), float(val[1])
    if not (math.isfinite(x) and math.isfinite(y)):
        raise ValueError(f"{name} must contain finite numbers")
    return x, y


def _validate_wrist_and_funnel(wrist: Mapping[str, Any], funnel: Mapping[str, Any]) -> None:
    u_ref, v_ref = _require_finite_pair(wrist.get("uv_ref"), "wrist_ibvs_rt.uv_ref")
    if not (0.0 < u_ref < 640.0 and 0.0 < v_ref < 480.0):
        raise ValueError(f"wrist_ibvs_rt.uv_ref out of 640x480 bounds: {(u_ref, v_ref)}")
    for key in ("pick_z_mm", "hover_z_mm", "lift_z_mm", "transit_z_mm"):
        if isinstance(wrist.get(key), bool):
            raise TypeError(f"wrist_ibvs_rt.{key} must be numeric, not bool")
    pick_z, hover_z = float(wrist["pick_z_mm"]), float(wrist["hover_z_mm"])
    lift_z, transit_z = float(wrist["lift_z_mm"]), float(wrist["transit_z_mm"])
    if not all(math.isfinite(v) for v in (pick_z, hover_z, lift_z, transit_z)):
        raise ValueError("wrist_ibvs_rt Z heights must be finite")
    if not (pick_z < hover_z < lift_z < transit_z):
        raise ValueError("wrist_ibvs_rt Z ordering must satisfy pick < hover < lift < transit")
    for key in ("x_funnel_mm", "y_funnel_mm", "hover_z_mm", "insert_z_cmd_mm"):
        if isinstance(funnel.get(key), bool) or not math.isfinite(float(funnel[key])):
            raise ValueError(f"funnel_target.{key} must be finite numeric")
    if float(funnel["insert_z_cmd_mm"]) >= float(funnel["hover_z_mm"]):
        raise ValueError("funnel_target.insert_z_cmd_mm must be below hover_z_mm")
    _require_finite_pair(funnel.get("uv_bore_cam1"), "funnel_target.uv_bore_cam1")
    _require_finite_pair(funnel.get("cam1_tip_final_uv"), "funnel_target.cam1_tip_final_uv")


def validate_store(data: Mapping[str, Any]) -> dict[str, Any]:
    """Validate calibration schema types and cross-field physical invariants."""
    if not isinstance(data, Mapping):
        raise TypeError("calibration store must be a mapping")
    for section in ("tray_affine", "wrist_ibvs_rt", "funnel_target", "gripper"):
        if not isinstance(data.get(section), Mapping):
            raise TypeError(f"missing calibration section: {section}")
    holes = data["tray_affine"].get("holes_xy_mm")
    if not isinstance(holes, Mapping) or not holes:
        raise ValueError("tray_affine.holes_xy_mm must be a non-empty mapping")
    for hid, xy in holes.items():
        _require_finite_pair(xy, f"holes_xy_mm[{hid}]")
    _validate_wrist_and_funnel(data["wrist_ibvs_rt"], data["funnel_target"])

    grip = data["gripper"]
    for key in ("open_cmd", "empty_closed", "closed_cmd", "tol_frac"):
        if isinstance(grip.get(key), bool):
            raise TypeError(f"gripper.{key} must be numeric, not bool")
    open_c, empty_c, closed_c = float(grip["open_cmd"]), float(grip["empty_closed"]), float(grip["closed_cmd"])
    tol_f = float(grip["tol_frac"])
    if not all(math.isfinite(v) for v in (open_c, empty_c, closed_c, tol_f)):
        raise ValueError("gripper parameters must be finite")
    if not (open_c < empty_c <= closed_c and 0.0 < tol_f < 0.5):
        raise ValueError("gripper must satisfy open_cmd < empty_closed <= closed_cmd and 0 < tol_frac < 0.5")

    if (seat_rel := data.get("stage1_seat_release")) is not None:
        if not isinstance(seat_rel, Mapping):
            raise TypeError("stage1_seat_release must be a mapping")
        sx, sy = _require_finite_pair(seat_rel.get("xy_mm"), "stage1_seat_release.xy_mm")
        if not (150.0 <= sx <= 450.0 and -150.0 <= sy <= 150.0):
            raise ValueError(f"stage1_seat_release.xy_mm out of workspace bounds: {(sx, sy)}")
        raw_z = seat_rel["release_z_mm"]
        if isinstance(raw_z, bool):
            raise TypeError("stage1_seat_release.release_z_mm must be numeric, not bool")
        rel_z = float(raw_z)
        if not (math.isfinite(rel_z) and 20.0 <= rel_z <= 90.0):
            raise ValueError(f"stage1_seat_release.release_z_mm out of bounds [20, 90]: {rel_z}")
        if (raw_p := seat_rel.get("target_pitch_deg")) is not None:
            if isinstance(raw_p, bool):
                raise TypeError("stage1_seat_release.target_pitch_deg must be numeric, not bool")
            tgt_p = float(raw_p)
            if not (math.isfinite(tgt_p) and -5.0 <= tgt_p <= 8.0):
                raise ValueError(f"stage1_seat_release.target_pitch_deg out of bounds [-5, 8]: {tgt_p}")

    if (mount_cfg := data.get("robot_mount")) is not None:
        if not isinstance(mount_cfg, Mapping):
            raise TypeError("robot_mount must be a mapping")
        bxyz = mount_cfg.get("base_xyz_mm")
        if (
            not isinstance(bxyz, (list, tuple))
            or len(bxyz) != 3
            or any(isinstance(v, bool) or not math.isfinite(float(v)) for v in bxyz)
        ):
            raise ValueError("robot_mount.base_xyz_mm must be 3 finite numbers")
        for key, default_val in (("yaw_deg", 0.0), ("grasp_pitch_deg", 22.0)):
            raw_v = mount_cfg.get(key, default_val)
            if isinstance(raw_v, bool) or not math.isfinite(float(raw_v)):
                raise ValueError(f"robot_mount.{key} must be a finite number")
        raw_go = mount_cfg.get("gripper_open_rad", 2.8)
        raw_gc = mount_cfg.get("gripper_closed_rad", 0.0)
        if isinstance(raw_go, bool) or isinstance(raw_gc, bool):
            raise TypeError("robot_mount gripper radians must be numeric, not bool")
        g_open, g_close = float(raw_go), float(raw_gc)
        if not (math.isfinite(g_open) and math.isfinite(g_close) and abs(g_open - g_close) > 1e-3):
            raise ValueError("robot_mount gripper_open_rad and gripper_closed_rad must be distinct finite radians")
    return dict(data)


def load_store(path: str | pathlib.Path) -> dict[str, Any]:
    """Load and validate a JSON calibration store."""
    raw = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    return validate_store(raw)


def save_store(data: Mapping[str, Any], path: str | pathlib.Path) -> pathlib.Path:
    """Validate and persist a JSON calibration store."""
    validated = validate_store(data)
    target = pathlib.Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(validated, indent=2, sort_keys=True), encoding="utf-8")
    return target


def jacobian_step_xy(
    j_xy_uv_m_per_px: np.ndarray,
    uv: Sequence[float],
    uv_ref: Sequence[float],
    *,
    gain: float = 0.5,
    max_step_m: float = 0.015,
) -> np.ndarray:
    """Compute a norm-clamped 2D XY step (meters) from a 2x2 image Jacobian and pixel error."""
    err = np.array([float(uv[0]) - float(uv_ref[0]), float(uv[1]) - float(uv_ref[1])], dtype=float)
    step = float(gain) * (np.asarray(j_xy_uv_m_per_px, dtype=float) @ err)
    norm = float(np.linalg.norm(step))
    cap = max(0.0, float(max_step_m))
    if norm > cap and norm > 1e-12:
        step *= cap / norm
    return step


def hole_cmd_xy(calib: Mapping[str, Any], hole_id: int) -> tuple[float, float]:
    xy = calib["tray_affine"]["holes_xy_mm"][str(int(hole_id))]
    return float(xy[0]), float(xy[1])


def funnel_cmd_xy(calib: Mapping[str, Any]) -> tuple[float, float]:
    f = calib["funnel_target"]
    return float(f["x_funnel_mm"]), float(f["y_funnel_mm"])


def j_rt_inv_m_per_px(calib: Mapping[str, Any]) -> np.ndarray:
    return np.asarray(calib["wrist_ibvs_rt"]["J_inv_mm_per_px"], dtype=float) / 1000.0


def j_cam1_xy_m_per_px(calib: Mapping[str, Any]) -> np.ndarray:
    return np.asarray(calib["funnel_target"]["J_cam1_xy_uv"], dtype=float) / 1000.0


def compute_yaw_rad(x_mm: float, y_mm: float, calib: Mapping[str, Any] | None = None) -> float:
    base_x, base_y = 0.0, 0.0
    if isinstance(calib, Mapping) and isinstance(calib.get("robot_mount"), Mapping):
        bxyz = calib["robot_mount"].get("base_xyz_mm")
        if isinstance(bxyz, (list, tuple)) and len(bxyz) >= 2:
            base_x, base_y = float(bxyz[0]), float(bxyz[1])
    return math.atan2(float(y_mm) - base_y, float(x_mm) - base_x)


def build_synthetic_calibration(*, seat_xy_mm: tuple[float, float] = (290.0, 0.0)) -> dict[str, Any]:
    """Generate a deterministic, sanitized synthetic benchtop calibration for offline testing."""
    holes: dict[str, list[float]] = {}
    slot = 1
    for row in range(6):
        for col in range(5):
            hx = -140.0 + col * 55.0
            hy = 240.0 + row * 48.0
            holes[str(slot)] = [round(hx, 2), round(hy, 2)]
            slot += 1

    data: dict[str, Any] = {
        "schema": "tensbot_transfer_calib_v1",
        "units": {"length": "mm", "angle": "deg"},
        "tray_affine": {
            "row_pitch_mm": 48.0,
            "col_pitch_mm": 55.0,
            "holes_xy_mm": holes,
        },
        "wrist_ibvs_rt": {
            "uv_ref": [320.0, 110.0],
            "J_inv_mm_per_px": [[0.01, -0.30], [-0.28, -0.02]],
            "hover_z_mm": 120.0,
            "pick_z_mm": 50.0,
            "lift_z_mm": 150.0,
            "transit_z_mm": 360.0,
        },
        "funnel_target": {
            "x_funnel_mm": 285.0,
            "y_funnel_mm": 10.0,
            "hover_z_mm": 335.0,
            "insert_z_cmd_mm": 304.0,
            "uv_bore_cam1": [330.0, 230.0],
            "cam1_tip_final_uv": [330.0, 230.0],
            "J_cam1_xy_uv": [[0.18, 0.0], [0.0, 0.18]],
            "z_thresh_mm": 315.0,
            "max_pitch_deg": 1.2,
        },
        "gripper": {
            "open_cmd": 1000.0,
            "empty_closed": 2100.0,
            "closed_cmd": 2150.0,
            "tol_frac": 0.04,
        },
        "stage1_seat_release": {
            "xy_mm": [float(seat_xy_mm[0]), float(seat_xy_mm[1])],
            "release_z_mm": 44.0,
            "target_pitch_deg": 0.0,
        },
        "robot_mount": {
            "base_xyz_mm": [0.0, 0.0, 10.0],
            "yaw_deg": 0.0,
            "grasp_pitch_deg": 22.0,
            "gripper_open_rad": 2.8,
            "gripper_closed_rad": 0.0,
        },
    }
    return validate_store(data)
