"""Executable T0-T3 Cross-Robot Transfer and Failure-Injection Gauntlet."""
from __future__ import annotations

import json
import math
from typing import Any

import cv2
import numpy as np

from tensbot_transfer.backends import CanTorqueSimBackend, FaultConfig, LegacySerialSimBackend
from tensbot_transfer.calibration import build_synthetic_calibration
from tensbot_transfer.interlocks import MockLinePLC, run_3stage_pipeline
from tensbot_transfer.perception import overhead_tip_step, tray_rim_ibvs_step, verify_settled_insertion


def run_gauntlet() -> dict[str, Any]:
    """Run deterministic T0-T3 transfer and fault-injection benchmark completely offline."""
    calib = build_synthetic_calibration(seat_xy_mm=(290.0, 0.0))

    # T0: Nominal 4-slot verification across both heterogeneous simulated arm generations.
    t0_runs: list[dict[str, Any]] = []
    for backend_cls in (LegacySerialSimBackend, CanTorqueSimBackend):
        backend = backend_cls()
        for hid in (8, 13, 18, 22):
            out = backend.run_pick_transfer_insert(calib, hole_id=hid)
            m = out["metrics"]
            assert out["status"] == "done" and m["bad_contacts"] == 0 and m["lift_max_xy_dev_mm"] < 2.0
            t0_runs.append({"backend": backend.name, "hole_id": hid, **m})

    # T1: Perturbed transfer (XY pick/funnel jitter + -2.5 deg pitch sag -> closed-loop trim).
    t1_backend = CanTorqueSimBackend(
        FaultConfig(pick_xy_jitter_mm=(1.8, -1.5), funnel_xy_jitter_mm=(1.5, -1.5), pitch_sag_deg=-2.5)
    )
    t1_out = t1_backend.run_pick_transfer_insert(calib, hole_id=18)
    m1 = t1_out["metrics"]
    assert t1_out["status"] == "done" and abs(m1["post_trim_pitch_deg"]) <= 0.35 and m1["bad_contacts"] == 0

    # T2: Mid-transit slip fault must abort safely without entering insertion.
    t2_backend = CanTorqueSimBackend(FaultConfig(transit_slip_fault=True))
    t2_out = t2_backend.run_pick_transfer_insert(calib, hole_id=13)
    assert t2_out["status"] == "abort" and t2_out["fault"] == "transit_slip"

    # T3: Cross-robot migration failure-injection suite.
    stale_calib = build_synthetic_calibration(seat_xy_mm=(321.0, 10.8))
    t3_stale = CanTorqueSimBackend().run_pick_transfer_insert(stale_calib, hole_id=13)
    assert t3_stale["status"] == "abort" and t3_stale["fault"] == "stale_calibration_bridge_collision"

    t3_nan = CanTorqueSimBackend(FaultConfig(inject_nan_joint_idx=3)).run_pick_transfer_insert(calib, hole_id=13)
    assert t3_nan["status"] == "abort" and t3_nan["fault"] == "non_finite_joint_feedback"

    t3_ibvs_plc = MockLinePLC()
    t3_ibvs = run_3stage_pipeline(
        plc=t3_ibvs_plc,
        bus_id="sim_can0",
        stage1_fn=lambda: {"status": "done", "ok": True},
        stage2_fn=lambda: CanTorqueSimBackend(
            FaultConfig(pick_xy_jitter_mm=(6.0, -4.0), ibvs_max_steps=10, ibvs_force_non_converge=True)
        ).run_pick_transfer_insert(calib, hole_id=12),
        stage3_fn=lambda: {"status": "done", "ok": True},
    )
    assert t3_ibvs["ok"] is False and t3_ibvs["aborted_at"] == "STAGE2_FAILED"
    assert ("TX", "STAGE2_DONE") not in [(e["dir"], e["token"]) for e in t3_ibvs["handshakes"]]

    # Synthetic perception gates (hex connector rejection + overhead shift cap + post-settle depth/pitch check).
    bgr = np.zeros((480, 640, 3), dtype=np.uint8)
    depth = np.full((480, 640), 175.0, dtype=np.float64)
    cv2.circle(depth, (335, 145), 34, 125.0, -1)
    cv2.circle(depth, (335, 145), 14, 155.0, -1)
    hx = tray_rim_ibvs_step(bgr, depth, [-66.0, 268.0], calib)
    assert not hx["ok"] and hx["reason"] == "REJECT_HEX_CONNECTOR"

    img = np.full((480, 640, 3), 210, dtype=np.uint8)
    cv2.circle(img, (330, 230), 34, (0, 220, 240), -1)
    cv2.rectangle(img, (300, 195), (385, 285), (20, 20, 20), -1)
    tip = overhead_tip_step(img, calib, applied_shift_mm=(0.0, 0.0), max_total_mm=4.0)
    assert math.hypot(tip["dxy_mm"][0], tip["dxy_mm"][1]) <= 4.01

    v_fail = verify_settled_insertion(318.5, -2.8, True, True, calib)
    assert v_fail["inserted"] and not v_fail["depth_ok"] and not v_fail["vertical_ok"]

    return {
        "T0_dual_arm_nominal": {"passed": len(t0_runs), "total": 8},
        "T1_perturbed_transfer": {
            "status": t1_out["status"],
            "pre_trim_pitch_deg": m1["pre_trim_pitch_deg"],
            "post_trim_pitch_deg": m1["post_trim_pitch_deg"],
            "final_xy_err_mm": m1["final_xy_err_mm"],
            "release_first_step_rad": m1["release_first_step_rad"],
            "bad_contacts": m1["bad_contacts"],
        },
        "T2_transit_slip_abort": {"status": t2_out["status"], "fault": t2_out["fault"]},
        "T3_migration_fault_injection": {
            "stale_calibration_blocked": True,
            "nan_feedback_blocked": True,
            "ibvs_fail_blocked_plc": True,
            "hex_connector_rejected": True,
        },
        "GAUNTLET_ALL_PASS": True,
    }


def main() -> None:
    print(json.dumps(run_gauntlet(), indent=2))


if __name__ == "__main__":
    main()
