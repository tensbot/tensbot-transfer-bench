"""Offline cross-robot transfer and failure-injection regression tests."""
from __future__ import annotations

import unittest

from tensbot_transfer.backends import (
    CanTorqueSimBackend,
    FaultConfig,
    LegacySerialSimBackend,
    assert_finite_state,
    plan_continuous_gripper_release,
)
from tensbot_transfer.benchmarks import run_gauntlet
from tensbot_transfer.calibration import build_synthetic_calibration


class TestCrossRobotTransferBenchmarks(unittest.TestCase):
    def test_full_t0_to_t3_gauntlet_passes(self) -> None:
        report = run_gauntlet()
        self.assertTrue(report["GAUNTLET_ALL_PASS"])
        self.assertEqual(report["T0_dual_arm_nominal"]["passed"], 8)
        self.assertLessEqual(abs(report["T1_perturbed_transfer"]["post_trim_pitch_deg"]), 0.35)
        self.assertEqual(report["T2_transit_slip_abort"]["fault"], "transit_slip")
        self.assertTrue(all(report["T3_migration_fault_injection"].values()))

    def test_dual_backend_swap_uses_unified_interface(self) -> None:
        calib = build_synthetic_calibration()
        for backend in (LegacySerialSimBackend(), CanTorqueSimBackend()):
            out = backend.run_pick_transfer_insert(calib, hole_id=18)
            self.assertTrue(out["ok"], f"Backend {backend.name} failed: {out}")
            self.assertTrue(backend.is_bus_free())

    def test_gripper_release_ramp_eliminates_first_frame_step_jump(self) -> None:
        ramp = plan_continuous_gripper_release(0.539, 2.8, max_rad_s=1.5, hz=200.0)
        self.assertLessEqual(abs(ramp[0] - 0.539), 0.008)
        self.assertAlmostEqual(ramp[-1], 2.8, places=6)

    def test_per_axis_nan_and_bool_feedback_blocked(self) -> None:
        with self.assertRaises(ValueError):
            assert_finite_state([0.0, 0.2, float("nan"), 0.0, 0.0, 0.0, 1.0])
        with self.assertRaises(TypeError):
            assert_finite_state([0.0, True, 0.0, 0.0, 0.0, 0.0, 1.0])

    def test_stale_cross_arm_seat_calibration_caught_before_motion(self) -> None:
        stale = build_synthetic_calibration(seat_xy_mm=(321.0, 10.8))
        out = CanTorqueSimBackend().run_pick_transfer_insert(stale, hole_id=13)
        self.assertFalse(out["ok"])
        self.assertEqual(out["fault"], "stale_calibration_bridge_collision")
        self.assertGreater(out["clearance"]["intrusion_mm"], 10.0)

    def test_nan_fault_leaves_backend_safely_parked(self) -> None:
        backend = CanTorqueSimBackend(FaultConfig(inject_nan_joint_idx=4))
        out = backend.run_pick_transfer_insert(build_synthetic_calibration(), hole_id=8)
        self.assertFalse(out["ok"])
        self.assertEqual(out["fault"], "non_finite_joint_feedback")
        self.assertTrue(backend.is_bus_free())


if __name__ == "__main__":
    unittest.main()
