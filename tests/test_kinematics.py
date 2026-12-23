"""Offline unit tests for pure-NumPy 6-DOF kinematics, DLS IK, and vertical trajectory planning."""
from __future__ import annotations

import math
import unittest

import numpy as np

from tensbot_transfer.kinematics import (
    CEILING_MAX_RAD_S,
    ArmKinematics6DOF,
    MountConfig,
    horizontal_rotation_matrix,
)


class TestArmKinematics6DOF(unittest.TestCase):
    def setUp(self) -> None:
        self.kin = ArmKinematics6DOF(MountConfig(x_mm=-60.0, y_mm=-5.5, z_mm=10.0))

    def test_fk_ik_round_trip_across_17_poses(self) -> None:
        rng = np.random.default_rng(42)
        for _ in range(17):
            q_true = np.array(
                [
                    rng.uniform(-1.4, 1.4),
                    rng.uniform(0.5, 2.0),
                    rng.uniform(0.6, 2.0),
                    rng.uniform(-0.8, 0.8),
                    rng.uniform(-0.8, 0.8),
                    rng.uniform(-1.5, 1.5),
                ],
                dtype=float,
            )
            p_m, r_mat, _, _ = self.kin.fk_matrix(q_true)
            sol = self.kin.solve_ik_pose_m(p_m, r_mat, warm_q=q_true + rng.normal(0.0, 0.05, size=6))
            self.assertTrue(sol.success, f"Full-pose IK failed: {sol}")
            self.assertLessEqual(sol.pos_err_mm, 1.5)
            self.assertLessEqual(sol.axis_err_deg, 1.0)

    def test_synthetic_30_slot_tray_and_3_stations_reachable(self) -> None:
        # 6x5 benchtop tray in front of arm + 3 fixed processing stations.
        targets = []
        for row in range(6):
            for col in range(5):
                targets.append([-140.0 + col * 55.0, 260.0 + row * 40.0, 120.0])
        stations = [
            [290.0, 0.0, 110.0],
            [285.0, 10.0, 320.0],
            [55.0, -300.0, 120.0],
        ]
        for xyz in targets + stations:
            sol = self.kin.solve_ik_mm(xyz)
            self.assertTrue(sol.success, f"Target unreachable: {xyz} -> {sol}")
            self.assertLessEqual(sol.pos_err_mm, 1.5)
            self.assertLessEqual(sol.axis_err_deg, 1.0)

    def test_vertical_stroke_maintains_sub_2mm_xy_deviation(self) -> None:
        sol0 = self.kin.solve_ik_mm([290.0, 0.0, 140.0])
        self.assertTrue(sol0.success)
        frames, stats = self.kin.plan_vertical_frames(
            sol0.q_rad,
            290.0,
            0.0,
            140.0,
            60.0,
            approach_az_deg=sol0.approach_az_deg,
            hz=200.0,
        )
        self.assertGreaterEqual(len(frames), 40)
        self.assertLess(stats["max_xy_err_mm"], 2.0)

    def test_quintic_planner_obeys_speed_ceiling(self) -> None:
        q0 = [0.0, 0.6, 1.2, 0.1, 0.0, 0.0]
        q1 = [0.8, 1.4, 1.0, -0.3, 0.4, -0.5]
        frames = self.kin.plan_quintic_joint_frames(q0, q1, max_rad_s=5.0, hz=100.0)
        arr = np.asarray([q0, *frames], dtype=float)
        max_step = float(np.max(np.abs(np.diff(arr, axis=0))))
        max_vel = max_step * 100.0
        self.assertLessEqual(max_vel, CEILING_MAX_RAD_S + 0.05)

    def test_non_finite_joint_angles_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.kin.clamp_q([0.0, float("nan"), 0.5, 0.0, 0.0, 0.0])
        with self.assertRaises(ValueError):
            self.kin.fk_matrix([0.0, 0.5, float("inf"), 0.0, 0.0, 0.0])

    def test_horizontal_rotation_matrix_is_orthonormal(self) -> None:
        r = horizontal_rotation_matrix(35.0, pitch_deg=22.0)
        self.assertAlmostEqual(float(np.linalg.det(r)), 1.0, places=6)
        self.assertLess(float(np.max(np.abs(r.T @ r - np.eye(3)))), 1e-6)
        pitch_deg = -math.degrees(math.asin(float(r[2, 0])))
        self.assertAlmostEqual(pitch_deg, 22.0, places=5)


if __name__ == "__main__":
    unittest.main()
