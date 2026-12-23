"""Offline synthetic RGB-D perception and visual-servoing invariant tests."""
from __future__ import annotations

import math
import unittest

import cv2
import numpy as np

from tensbot_transfer.calibration import build_synthetic_calibration
from tensbot_transfer.perception import (
    background_diff_occupancy_check,
    hex_plane_ibvs_step,
    overhead_tip_step,
    tray_rim_ibvs_step,
    verify_settled_insertion,
)


class TestOfflinePerception(unittest.TestCase):
    def setUp(self) -> None:
        self.calib = build_synthetic_calibration()

    def test_hex_connector_rejected_during_cylinder_stage(self) -> None:
        bgr = np.zeros((480, 640, 3), dtype=np.uint8)
        depth = np.full((480, 640), 175.0, dtype=np.float64)
        cv2.circle(depth, (335, 145), 34, 125.0, -1)
        cv2.circle(depth, (335, 145), 14, 155.0, -1)
        out = tray_rim_ibvs_step(bgr, depth, [-66.0, 268.0], self.calib)
        self.assertFalse(out["ok"])
        self.assertEqual(out["reason"], "REJECT_HEX_CONNECTOR")

    def test_cylinder_rim_depth_fallback_aligns_and_clamps_tangential(self) -> None:
        bgr = np.zeros((480, 640, 3), dtype=np.uint8)
        depth = np.full((480, 640), 180.0, dtype=np.float64)
        cv2.circle(depth, (355, 130), 34, 95.0, -1)
        out = tray_rim_ibvs_step(bgr, depth, [-66.0, 268.0], self.calib, max_tangential_mm=8.0)
        self.assertTrue(out["ok"], f"Expected cylinder detection: {out}")
        self.assertEqual(out["rim_source"], "depth_only")
        self.assertLessEqual(abs(out["dr_dt_mm"][1]), 8.01)

    def test_hex_plane_ibvs_fits_tilted_tray_and_clamps_tangential(self) -> None:
        bgr = np.full((480, 640, 3), 210, dtype=np.uint8)
        v_grid, u_grid = np.mgrid[0:480, 0:640]
        depth = 175.0 + 0.02 * (u_grid - 320.0) + 0.015 * (v_grid - 120.0)
        cv2.circle(depth, (350, 125), 24, 118.0, -1)
        cv2.circle(bgr, (350, 125), 24, (90, 90, 90), -1)
        out = hex_plane_ibvs_step(bgr, depth, [-30.0, 320.0], self.calib, max_tangential_mm=8.0)
        self.assertTrue(out["ok"], f"Expected hex plane target: {out}")
        self.assertLessEqual(abs(out["dr_dt_mm"][1]), 8.01)

    def test_overhead_tip_alignment_respects_cumulative_4mm_cap(self) -> None:
        img = np.full((480, 640, 3), 210, dtype=np.uint8)
        cv2.circle(img, (330, 230), 34, (0, 220, 240), -1)
        cv2.rectangle(img, (300, 195), (385, 285), (20, 20, 20), -1)
        step = overhead_tip_step(img, self.calib, applied_shift_mm=(0.0, 0.0), max_total_mm=4.0)
        self.assertTrue(step["ok"])
        self.assertLessEqual(math.hypot(step["dxy_mm"][0], step["dxy_mm"][1]), 4.01)

    def test_post_settle_verdict_checks_depth_and_verticality(self) -> None:
        bad = verify_settled_insertion(319.0, -2.5, True, True, self.calib)
        self.assertTrue(bad["inserted"])
        self.assertFalse(bad["depth_ok"])
        self.assertFalse(bad["vertical_ok"])

        good = verify_settled_insertion(306.0, -0.25, True, True, self.calib)
        self.assertTrue(good["inserted"] and good["depth_ok"] and good["vertical_ok"])

    def test_exposure_normalized_background_diff_and_mismatch_gate(self) -> None:
        empty = np.full((200, 200), 120, dtype=np.uint8)
        slots = [(40 + 40 * c, 40 + 40 * r) for r in range(3) for c in range(3)]
        # Exposure increased by 1.25x, with one part placed in slot #5.
        live = np.clip(empty.astype(np.float32) * 1.25, 0, 255).astype(np.uint8)
        cv2.circle(live, slots[4], 12, 35, -1)
        res_ok = background_diff_occupancy_check(live, empty, slots)
        self.assertTrue(res_ok["ok"], f"Exposure-normalized diff failed: {res_ok}")
        self.assertEqual(res_ok["occupied_slots"], [5])

        # Global scene mismatch (tray shifted/corrupted) must fail closed.
        corrupted = np.random.default_rng(7).integers(0, 255, size=empty.shape, dtype=np.uint8)
        res_bad = background_diff_occupancy_check(corrupted, empty, slots)
        self.assertFalse(res_bad["ok"])
        self.assertEqual(res_bad["reason"], "BACKGROUND_MISMATCH")


if __name__ == "__main__":
    unittest.main()
