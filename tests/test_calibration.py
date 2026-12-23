"""Offline unit and Hypothesis property-based tests for physical calibration invariants."""
from __future__ import annotations

import copy
import pathlib
import unittest
from tempfile import TemporaryDirectory

from hypothesis import given, settings
from hypothesis import strategies as st

from tensbot_transfer.calibration import (
    build_synthetic_calibration,
    load_store,
    save_store,
    validate_store,
)


class TestCalibrationInvariants(unittest.TestCase):
    def test_synthetic_store_round_trip(self) -> None:
        calib = build_synthetic_calibration()
        with TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "calib.json"
            save_store(calib, path)
            reloaded = load_store(path)
        self.assertEqual(reloaded["schema"], "tensbot_transfer_calib_v1")
        self.assertEqual(len(reloaded["tray_affine"]["holes_xy_mm"]), 30)

    def test_bool_and_nan_rejected_fail_closed(self) -> None:
        base = build_synthetic_calibration()
        bad_bool = copy.deepcopy(base)
        bad_bool["wrist_ibvs_rt"]["uv_ref"] = [True, 110.0]
        with self.assertRaises(TypeError):
            validate_store(bad_bool)

        bad_nan = copy.deepcopy(base)
        bad_nan["tray_affine"]["holes_xy_mm"]["1"] = [float("nan"), 240.0]
        with self.assertRaises(ValueError):
            validate_store(bad_nan)

        bad_seat = copy.deepcopy(base)
        bad_seat["stage1_seat_release"]["release_z_mm"] = False
        with self.assertRaises(TypeError):
            validate_store(bad_seat)

    @settings(max_examples=30, deadline=None)
    @given(
        z_pick=st.floats(min_value=10.0, max_value=400.0, allow_nan=False, allow_infinity=False),
        z_hover=st.floats(min_value=10.0, max_value=400.0, allow_nan=False, allow_infinity=False),
        z_lift=st.floats(min_value=10.0, max_value=400.0, allow_nan=False, allow_infinity=False),
        z_transit=st.floats(min_value=10.0, max_value=400.0, allow_nan=False, allow_infinity=False),
    )
    def test_property_z_height_strict_ordering(
        self, z_pick: float, z_hover: float, z_lift: float, z_transit: float
    ) -> None:
        calib = build_synthetic_calibration()
        calib["wrist_ibvs_rt"].update(
            pick_z_mm=z_pick, hover_z_mm=z_hover, lift_z_mm=z_lift, transit_z_mm=z_transit
        )
        if z_pick < z_hover < z_lift < z_transit:
            self.assertIsInstance(validate_store(calib), dict)
        else:
            with self.assertRaises(ValueError):
                validate_store(calib)

    @settings(max_examples=30, deadline=None)
    @given(
        open_c=st.floats(min_value=0.0, max_value=3000.0, allow_nan=False, allow_infinity=False),
        empty_c=st.floats(min_value=0.0, max_value=3000.0, allow_nan=False, allow_infinity=False),
        closed_c=st.floats(min_value=0.0, max_value=3000.0, allow_nan=False, allow_infinity=False),
        tol_f=st.floats(min_value=-0.2, max_value=0.8, allow_nan=False, allow_infinity=False),
    )
    def test_property_gripper_monotonicity(
        self, open_c: float, empty_c: float, closed_c: float, tol_f: float
    ) -> None:
        calib = build_synthetic_calibration()
        calib["gripper"].update(open_cmd=open_c, empty_closed=empty_c, closed_cmd=closed_c, tol_frac=tol_f)
        if open_c < empty_c <= closed_c and 0.0 < tol_f < 0.5:
            self.assertIsInstance(validate_store(calib), dict)
        else:
            with self.assertRaises(ValueError):
                validate_store(calib)

    @settings(max_examples=30, deadline=None)
    @given(
        u=st.floats(min_value=-50.0, max_value=700.0, allow_nan=False, allow_infinity=False),
        v=st.floats(min_value=-50.0, max_value=550.0, allow_nan=False, allow_infinity=False),
    )
    def test_property_uv_ref_image_bounds(self, u: float, v: float) -> None:
        calib = build_synthetic_calibration()
        calib["wrist_ibvs_rt"]["uv_ref"] = [u, v]
        if 0.0 < u < 640.0 and 0.0 < v < 480.0:
            self.assertIsInstance(validate_store(calib), dict)
        else:
            with self.assertRaises(ValueError):
                validate_store(calib)


if __name__ == "__main__":
    unittest.main()
