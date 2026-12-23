"""Standalone offline multi-view RGB-D perception and eye-in-hand IBVS routines."""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from functools import lru_cache
from typing import Any

import cv2
import numpy as np

from tensbot_transfer.calibration import (
    compute_yaw_rad,
    j_cam1_xy_m_per_px,
    j_rt_inv_m_per_px,
    jacobian_step_xy,
)

TRAY_RIM_ROI = (140, 16, 510, 358)
TRAY_RIM_CENTER_XYXY = (225, 58, 435, 293)
TRAY_RIM_MIN_ARC_SCORE = 0.38

HEX_OPEN_JAW_APERTURE_UV = ((185, 42), (462, 42), (440, 135), (445, 220), (215, 220), (204, 125))
HEX_CALIBRATED_SHAPE = (480, 640)
HEX_PLANE_INLIER_MM = 4.0
HEX_MIN_RELIEF_MM = 3.0 * HEX_PLANE_INLIER_MM
HEX_MIN_COMPONENT_PX = 300

CAM1_JAW_ROI_HALF_UV = (140, 85)
CAM1_JAW_AREA_RANGE = (1500, 28000)


def _rt_to_world_dxy(
    j_rt_uv_m_per_px: np.ndarray,
    uv: tuple[float, float],
    uv_ref: tuple[float, float],
    cur_xy_mm: Sequence[float],
    *,
    gain: float,
    max_step_mm: float,
    max_tangential_mm: float | None = None,
    calib: Mapping[str, Any] | None = None,
) -> tuple[float, float, float, float]:
    step_rt_m = jacobian_step_xy(
        j_rt_uv_m_per_px, uv, uv_ref, gain=float(gain), max_step_m=float(max_step_mm) / 1000.0
    )
    dr_mm, dt_mm = float(step_rt_m[0] * 1000.0), float(step_rt_m[1] * 1000.0)
    if max_tangential_mm is not None:
        cap_t = abs(float(max_tangential_mm))
        dt_mm = max(-cap_t, min(cap_t, dt_mm))
    yaw = compute_yaw_rad(float(cur_xy_mm[0]), float(cur_xy_mm[1]), calib)
    dx_mm = math.cos(yaw) * dr_mm - math.sin(yaw) * dt_mm
    dy_mm = math.sin(yaw) * dr_mm + math.cos(yaw) * dt_mm
    return dx_mm, dy_mm, dr_mm, dt_mm


def _effective_uv_ref(wrist_cfg: Mapping[str, Any], rel_pitch_deg: float = 0.0) -> tuple[float, float]:
    u_ref, v_ref = float(wrist_cfg["uv_ref"][0]), float(wrist_cfg["uv_ref"][1])
    dv_per_deg = float(wrist_cfg.get("dv_per_rel_pitch_deg", 0.0))
    if abs(dv_per_deg) <= 1e-6 or abs(float(rel_pitch_deg)) <= 1e-6:
        return u_ref, v_ref
    return u_ref, max(8.0, min(472.0, v_ref + dv_per_deg * float(rel_pitch_deg)))


@lru_cache(maxsize=2)
def _rim_templates(photo_only: bool) -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray], ...]:
    theta = np.linspace(0.0, 2.0 * math.pi, 64, endpoint=False)
    radii = range(27, 46, 3) if photo_only else range(19, 46, 3)
    templates = []
    for radius in radii:
        for aspect in (0.60, 0.72, 0.84, 0.96):
            height = round(radius * aspect)
            du = np.rint(radius * np.cos(theta)).astype(int)
            dv = np.rint(height * np.sin(theta)).astype(int)
            template = np.zeros((2 * height + 1, 2 * radius + 1), dtype=np.float32)
            np.add.at(template, (dv + height, du + radius), 1.0 / len(theta))
            templates.append((template, du, dv))
    return tuple(templates)


def _rgb_tray_rim(
    bgr_roi: np.ndarray,
    foreground: np.ndarray | None,
    *,
    roi_xyxy: tuple[int, int, int, int] = TRAY_RIM_ROI,
    center_xyxy: tuple[int, int, int, int] = TRAY_RIM_CENTER_XYXY,
) -> tuple[float, float, float, float] | None:
    gray = cv2.cvtColor(cv2.pyrDown(bgr_roi), cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 35, 90)
    distance = cv2.distanceTransform((edges == 0).astype(np.uint8), cv2.DIST_L2, 3)
    support = np.exp(-0.5 * (distance / 1.10) ** 2).astype(np.float32)
    ranking = support
    depth_support = None
    if foreground is not None:
        nearby = cv2.dilate(foreground.astype(np.uint8), np.ones((11, 11), np.uint8))
        depth_support = nearby[::2, ::2]
        ranking = support * (0.35 + 0.65 * depth_support.astype(np.float32))

    x0, y0, _, _ = roi_xyxy
    left, top, right, bottom = center_xyxy
    best = None
    best_score = TRAY_RIM_MIN_ARC_SCORE
    for template, du, dv in _rim_templates(foreground is None):
        radius, height = template.shape[1] // 2, template.shape[0] // 2
        response = cv2.matchTemplate(ranking, template, cv2.TM_CCORR)
        ix0, iy0 = max(0, math.ceil((left - x0) / 2) - radius), max(0, (top - y0) // 2 - height)
        ix1, iy1 = (right - x0) // 2 - radius + 1, (bottom - y0) // 2 - height + 1
        candidates = response[iy0:iy1, ix0:ix1]
        for _ in range(3):
            _, _, _, (offset_x, offset_y) = cv2.minMaxLoc(candidates)
            center_x, center_y = offset_x + ix0 + radius, offset_y + iy0 + height
            pixels = (center_y + dv, center_x + du)
            arcs = support[pixels].reshape(4, -1).mean(axis=1)
            score = float(arcs.mean() * arcs.min())
            if depth_support is not None:
                depth_fraction = float(depth_support[pixels].mean())
                if depth_fraction < 0.25:
                    score = 0.0
                else:
                    score *= 0.5 + 0.5 * depth_fraction
            if score > best_score:
                best_score = score
                best = (float(2 * center_x), float(2 * center_y), float(2 * radius), float(2 * height))
            cv2.circle(candidates, (offset_x, offset_y), 8, 0.0, -1)
    return best


def _depth_tray_rim(foreground: np.ndarray) -> tuple[float, float, float, float] | None:
    contours, _ = cv2.findContours(foreground.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    for contour in sorted(contours, key=cv2.contourArea, reverse=True):
        area = cv2.contourArea(contour)
        if area < 350 or len(contour) < 5:
            continue
        (center_x, center_y), (width, height), _ = cv2.fitEllipse(contour)
        x, y, box_w, box_h = cv2.boundingRect(contour)
        if x == 0 or y == 0 or x + box_w == foreground.shape[1] or y + box_h == foreground.shape[0]:
            continue
        oval_area = math.pi * width * height / 4.0
        if min(width, height) >= 40.0 and max(width, height) <= 180.0 and 0.8 <= area / oval_area <= 1.1:
            return center_x, center_y, float(box_w / 2.0), float(box_h / 2.0)
    return None


def tray_rim_ibvs_step(
    bgr: np.ndarray,
    depth_mm: np.ndarray | None,
    cur_xy_mm: Sequence[float],
    calib: Mapping[str, Any],
    *,
    gain: float = 0.42,
    max_step_mm: float = 15.0,
    max_tangential_mm: float | None = None,
    tol_uv_px: tuple[float, float] = (8.0, 16.0),
    uv_ref: tuple[float, float] | None = None,
    rel_pitch_deg: float = 0.0,
) -> dict[str, Any]:
    """Eye-in-hand RGB-D cylinder rim alignment with depth fallback and hex-connector rejection."""
    if depth_mm is None and uv_ref is None:
        return {"ok": False, "reason": "depth_frame_missing"}
    wrist = calib["wrist_ibvs_rt"]
    raw_roi = wrist.get("tray_roi_xyxy", TRAY_RIM_ROI)
    raw_ctr = wrist.get("tray_center_xyxy", TRAY_RIM_CENTER_XYXY)
    roi_xyxy = (int(raw_roi[0]), int(raw_roi[1]), int(raw_roi[2]), int(raw_roi[3]))
    ctr_xyxy = (int(raw_ctr[0]), int(raw_ctr[1]), int(raw_ctr[2]), int(raw_ctr[3]))
    x0, y0, x1, y1 = roi_xyxy
    roi_d = None if depth_mm is None else np.asarray(depth_mm, dtype=np.float64)[y0:y1, x0:x1]
    fg = None
    if roi_d is not None:
        d_lo, d_hi = (float(v) for v in wrist.get("tray_depth_range_mm", (135.0, 220.0)))
        fg_lo, fg_hi = (float(v) for v in wrist.get("part_depth_range_mm", (58.0, 130.0)))
        min_relief = float(wrist.get("min_part_relief_mm", 35.0))
        tray_samples = roi_d[(roi_d >= d_lo) & (roi_d <= d_hi)]
        d_tray = float(np.median(tray_samples)) if tray_samples.size > 200 else 0.5 * (d_lo + d_hi)
        fg = (roi_d >= fg_lo) & (roi_d <= min(fg_hi, d_tray - min_relief))
        if fg.sum() < 150:
            return {"ok": False, "reason": "depth_fg_not_found", "d_tray": round(d_tray, 1), "fg_px": int(fg.sum())}

    bgr_roi = bgr[y0:y1, x0:x1]
    rim_source = "rgb"
    if np.any(bgr_roi):
        rim = _rgb_tray_rim(bgr_roi, fg, roi_xyxy=roi_xyxy, center_xyxy=ctr_xyxy)
        if rim is None and fg is not None:
            rim = _depth_tray_rim(fg)
            rim_source = "depth_fallback"
    else:
        rim = _depth_tray_rim(fg) if fg is not None else None
        rim_source = "depth_only"
    if rim is None:
        return {"ok": False, "reason": "cylinder_rim_not_found"}

    center_x, center_y, radius_x, radius_y = rim
    u_cyl, v_cyl = center_x + x0, center_y + y0
    d_med, area = None, 0
    gain_eff = float(gain)
    if roi_d is not None and fg is not None:
        yg, xg = np.ogrid[: roi_d.shape[0], : roi_d.shape[1]]
        radial = np.hypot((xg - center_x) / radius_x, (yg - center_y) / radius_y)
        rim_depth = roi_d[(0.70 <= radial) & (radial <= 1.15) & fg]
        if rim_depth.size < 20:
            return {"ok": False, "reason": "cylinder_rim_depth_missing"}
        d_med, area = float(np.median(rim_depth)), int(rim_depth.size)
        core_depth = roi_d[(radial <= 0.45) & (roi_d > 0.0)]
        ref_d = float(wrist.get("nominal_part_depth_mm", 135.0))
        hex_reject_min_d = float(
            wrist.get(
                "hex_reject_min_depth_mm",
                115.0 if fg_hi <= 150.0 else max(ref_d + 12.0, fg_hi - 25.0),
            )
        )
        if core_depth.size >= 20 and d_med >= hex_reject_min_d and float(np.median(core_depth)) - d_med >= 20.0:
            return {"ok": False, "reason": "REJECT_HEX_CONNECTOR", "d_med_mm": round(d_med, 1)}
        gain_eff *= max(0.35, min(1.0, d_med / max(60.0, ref_d)))

    u_jaw, v_jaw = uv_ref if uv_ref is not None else _effective_uv_ref(wrist, rel_pitch_deg)
    err_u, err_v = float(u_cyl - u_jaw), float(v_cyl - v_jaw)
    dx_mm, dy_mm, dr_mm, dt_mm = _rt_to_world_dxy(
        j_rt_inv_m_per_px(calib),
        (u_cyl, v_cyl),
        (u_jaw, v_jaw),
        cur_xy_mm,
        gain=gain_eff,
        max_step_mm=max_step_mm,
        max_tangential_mm=max_tangential_mm,
        calib=calib,
    )
    return {
        "ok": True,
        "converged": abs(err_u) <= float(tol_uv_px[0]) and abs(err_v) <= float(tol_uv_px[1]),
        "uv_cyl": [round(u_cyl, 1), round(v_cyl, 1)],
        "err_uv_px": [round(err_u, 1), round(err_v, 1)],
        "err_px": round(math.hypot(err_u, err_v), 2),
        "d_med_mm": round(d_med, 1) if d_med is not None else None,
        "gain_eff": round(gain_eff, 3),
        "dr_dt_mm": [round(dr_mm, 2), round(dt_mm, 2)],
        "dxy_mm": [round(dx_mm, 2), round(dy_mm, 2)],
        "area_px": int(area),
        "rim_source": rim_source,
    }


def _tray_plane_depth_mm(
    depth_mm: np.ndarray,
    roi_mask: np.ndarray,
    *,
    depth_range_mm: tuple[float, float] = (120.0, 280.0),
) -> np.ndarray | None:
    finite_pos = roi_mask & np.isfinite(depth_mm) & (depth_mm > 0.0)
    tray_band = finite_pos & (depth_mm >= float(depth_range_mm[0])) & (depth_mm <= float(depth_range_mm[1]))
    valid = tray_band if int(np.count_nonzero(tray_band[::4, ::4])) >= 24 else finite_pos
    v, u = np.nonzero(valid[::4, ::4])
    if len(u) < 24:
        return None
    h, w = depth_mm.shape
    samples = depth_mm[4 * v, 4 * u]
    coords = np.column_stack((4 * u / w, 4 * v / h, np.ones(len(u))))
    inv_samples = 1.0 / samples
    best = None
    best_count = max(16, len(samples) // 5)
    for indices in np.random.default_rng(0).integers(len(samples), size=(64, 3)):
        try:
            model = np.linalg.solve(coords[indices], inv_samples[indices])
        except np.linalg.LinAlgError:
            continue
        estimated_inv = coords @ model
        error = np.abs(samples * estimated_inv - 1.0)
        inliers = error <= HEX_PLANE_INLIER_MM * estimated_inv
        count = int(np.count_nonzero(inliers))
        if count > best_count:
            best, best_count = inliers, count
    if best is None:
        return None
    plane, _, rank, _ = np.linalg.lstsq(coords[best], inv_samples[best], rcond=None)
    if rank != 3:
        return None
    v_grid, u_grid = np.ogrid[:h, :w]
    inv_depth = plane[0] * u_grid / w + plane[1] * v_grid / h + plane[2]
    return np.divide(1.0, inv_depth, out=np.full_like(inv_depth, np.nan), where=inv_depth > 0.0)


def hex_plane_ibvs_step(
    bgr: np.ndarray,
    depth_mm: np.ndarray | None,
    cur_xy_mm: Sequence[float],
    calib: Mapping[str, Any],
    *,
    gain: float = 0.42,
    max_step_mm: float = 12.0,
    max_tangential_mm: float = 8.0,
    tol_uv_px: tuple[float, float] = (8.0, 20.0),
    rel_pitch_deg: float = 0.0,
) -> dict[str, Any]:
    """Align to a connector protruding above the RANSAC-fitted tray plane with tangential anti-jam clamp."""
    if depth_mm is None or depth_mm.shape != bgr.shape[:2]:
        return {"ok": False, "reason": "hex_aligned_depth_missing"}
    if depth_mm.shape != HEX_CALIBRATED_SHAPE:
        return {"ok": False, "reason": "hex_depth_calibration_size_mismatch"}
    wrist = calib["wrist_ibvs_rt"]
    aperture_uv = wrist.get("hex_aperture_uv") or HEX_OPEN_JAW_APERTURE_UV
    raw_band = wrist.get("tray_depth_range_mm") or (120.0, 280.0)
    roi_mask = np.zeros(depth_mm.shape, dtype=np.uint8)
    cv2.fillPoly(roi_mask, [np.asarray(aperture_uv, dtype=np.int32)], 1)
    inside = roi_mask.astype(bool)
    d_tray = _tray_plane_depth_mm(depth_mm, inside, depth_range_mm=(float(raw_band[0]), float(raw_band[1])))
    if d_tray is None:
        return {"ok": False, "reason": "hex_tray_plane_not_found"}
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    foreground = (
        inside & (gray < 185) & np.isfinite(depth_mm) & (depth_mm > 0.0) & (d_tray - depth_mm >= HEX_MIN_RELIEF_MM)
    )
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(foreground.astype(np.uint8))
    if num_labels == 1:
        return {"ok": False, "reason": "hex_depth_fg_not_found"}
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    area = int(stats[largest, cv2.CC_STAT_AREA])
    if area < HEX_MIN_COMPONENT_PX:
        return {"ok": False, "reason": "hex_component_too_small", "area_px": area}
    component = labels == largest
    u_hex, v_hex = float(centroids[largest][0]), float(centroids[largest][1])
    u_jaw, v_jaw = _effective_uv_ref(wrist, rel_pitch_deg)
    err_u, err_v = u_hex - u_jaw, v_hex - v_jaw
    dx_mm, dy_mm, dr_mm, dt_mm = _rt_to_world_dxy(
        j_rt_inv_m_per_px(calib),
        (u_hex, v_hex),
        (u_jaw, v_jaw),
        cur_xy_mm,
        gain=gain,
        max_step_mm=max_step_mm,
        max_tangential_mm=max_tangential_mm,
        calib=calib,
    )
    return {
        "ok": True,
        "converged": abs(err_u) <= float(tol_uv_px[0]) and abs(err_v) <= float(tol_uv_px[1]),
        "uv_hex": [round(u_hex, 1), round(v_hex, 1)],
        "err_uv_px": [round(err_u, 1), round(err_v, 1)],
        "dr_dt_mm": [round(dr_mm, 2), round(dt_mm, 2)],
        "dxy_mm": [round(dx_mm, 2), round(dy_mm, 2)],
        "area_px": area,
        "d_med_mm": round(float(np.median(depth_mm[component])), 2),
        "d_tray_mm": round(float(np.median(d_tray[component])), 2),
    }


def detect_overhead_jaw_tips(
    bgr_cam1: np.ndarray,
    *,
    uv_bore: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Detect gripper jaw-tip centroid inside a dynamic ROI around the overhead funnel bore."""
    hsv = cv2.cvtColor(bgr_cam1, cv2.COLOR_BGR2HSV)
    h, w = bgr_cam1.shape[:2]
    cu, cv_c = (float(uv_bore[0]), float(uv_bore[1])) if uv_bore is not None else (330.0, 230.0)
    du, dv = CAM1_JAW_ROI_HALF_UV
    roi_u0, roi_u1 = max(0, round(cu - du)), min(w, round(cu + du))
    roi_v0, roi_v1 = max(0, round(cv_c - dv)), min(h, round(cv_c + dv))
    if int(cv2.inRange(hsv[roi_v0:roi_v1, roi_u0:roi_u1], (15, 90, 90), (40, 255, 255)).sum()) < 200:
        return {"ok": False, "reason": "funnel_roi_missing", "low_conf": True}

    gray = cv2.cvtColor(bgr_cam1[roi_v0:roi_v1, roi_u0:roi_u1], cv2.COLOR_BGR2GRAY)
    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    dark = cv2.morphologyEx(cv2.morphologyEx((gray < 75).astype(np.uint8) * 255, cv2.MORPH_OPEN, k5), cv2.MORPH_CLOSE, k5)
    area = int(np.sum(dark > 0))
    if not (CAM1_JAW_AREA_RANGE[0] <= area <= CAM1_JAW_AREA_RANGE[1]):
        return {"ok": False, "reason": "jaw_tip_area_out_of_range", "area": area, "low_conf": True}

    ys, xs = np.where((cv2.dilate(dark, np.ones((3, 3), np.uint8), iterations=1) > 0) & (gray < 190))
    tips = ys <= float(np.percentile(ys, 35))
    w_px = np.maximum(1.0, 190.0 - gray[ys[tips], xs[tips]].astype(np.float64))
    w_sum = float(np.sum(w_px))
    return {
        "ok": True,
        "uv_tip": [
            round(float(np.sum(w_px * xs[tips]) / w_sum) + roi_u0, 2),
            round(float(np.sum(w_px * ys[tips]) / w_sum) + roi_v0, 2),
        ],
        "area": area,
        "low_conf": False,
    }


def overhead_tip_step(
    bgr_cam1: np.ndarray | None,
    calib: Mapping[str, Any],
    *,
    applied_shift_mm: Sequence[float] = (0.0, 0.0),
    max_total_mm: float = 4.0,
    gain: float = 0.65,
    tol_px: float = 4.0,
) -> dict[str, Any]:
    """Compute a bounded overhead jaw-tip alignment XY step with cumulative shift cap."""
    if bgr_cam1 is None:
        return {"ok": False, "skip": True, "reason": "no_overhead_frame", "converged": True, "dxy_mm": [0.0, 0.0]}
    det = detect_overhead_jaw_tips(bgr_cam1, uv_bore=calib["funnel_target"].get("uv_bore_cam1"))
    if not det.get("ok") or det.get("low_conf"):
        return {"ok": False, "skip": True, "reason": det.get("reason", "low_conf"), "converged": False, "dxy_mm": [0.0, 0.0]}

    u_tip, v_tip = det["uv_tip"]
    u_tgt, v_tgt = calib["funnel_target"]["cam1_tip_final_uv"]
    err_px = math.hypot(u_tip - u_tgt, v_tip - v_tgt)
    if err_px <= tol_px:
        return {"ok": True, "skip": False, "converged": True, "err_px": round(err_px, 2), "dxy_mm": [0.0, 0.0], **det}

    rem_mm = max(0.0, float(max_total_mm) - math.hypot(applied_shift_mm[0], applied_shift_mm[1]))
    if rem_mm <= 0.1:
        return {"ok": True, "skip": False, "converged": True, "err_px": round(err_px, 2), "dxy_mm": [0.0, 0.0], "capped": True, **det}

    step_m = jacobian_step_xy(
        j_cam1_xy_m_per_px(calib), (u_tip, v_tip), (u_tgt, v_tgt), gain=float(gain), max_step_m=rem_mm / 1000.0
    )
    return {
        "ok": True,
        "skip": False,
        "converged": False,
        "err_px": round(err_px, 2),
        "dxy_mm": [round(float(step_m[0] * 1000.0), 2), round(float(step_m[1] * 1000.0), 2)],
        **det,
    }


def verify_settled_insertion(
    z_min_mm: float,
    pitch_med_deg: float,
    pre_centered: bool,
    post_seated_ok: bool,
    calib: Mapping[str, Any],
) -> dict[str, Any]:
    """Post-release, post-settle insertion verdict checking depth and verticality bounds."""
    f = calib["funnel_target"]
    z_thresh, max_pitch = float(f["z_thresh_mm"]), float(f["max_pitch_deg"])
    depth_ok = float(z_min_mm) <= z_thresh
    vertical_ok = abs(float(pitch_med_deg)) <= max_pitch
    return {
        "inserted": bool(post_seated_ok),
        "depth_ok": depth_ok,
        "vertical_ok": vertical_ok,
        "pre_insert_centered": bool(pre_centered),
        "post_seated_ok": bool(post_seated_ok),
        "z_min_mm": round(float(z_min_mm), 2),
        "z_thresh_mm": z_thresh,
        "pitch_med_deg": round(float(pitch_med_deg), 3),
        "max_pitch_deg": max_pitch,
    }


def background_diff_occupancy_check(
    live_gray: np.ndarray,
    empty_gray: np.ndarray,
    slot_centers_uv: Sequence[tuple[int, int]],
    *,
    patch_radius: int = 10,
    max_bg_median_diff: float = 22.0,
    slot_diff_threshold: float = 28.0,
) -> dict[str, Any]:
    """Multiplicative exposure-normalized empty-tray differencing with global background consistency gate."""
    live_f = np.asarray(live_gray, dtype=np.float32)
    empty_f = np.asarray(empty_gray, dtype=np.float32)
    if live_f.shape != empty_f.shape:
        return {"ok": False, "reason": "frame_shape_mismatch", "occupied_slots": []}

    scale = float(np.median(live_f) / max(1.0, float(np.median(empty_f))))
    scale = max(0.5, min(2.0, scale))
    diff = np.abs(live_f - np.clip(empty_f * scale, 0.0, 255.0))

    h, w = diff.shape
    slot_scores: list[float] = []
    for u, v in slot_centers_uv:
        u0, u1 = max(0, int(u) - patch_radius), min(w, int(u) + patch_radius + 1)
        v0, v1 = max(0, int(v) - patch_radius), min(h, int(v) + patch_radius + 1)
        slot_scores.append(float(np.mean(diff[v0:v1, u0:u1])))

    bg_median = float(np.median(slot_scores)) if slot_scores else float(np.median(diff))
    if bg_median > float(max_bg_median_diff):
        return {
            "ok": False,
            "reason": "BACKGROUND_MISMATCH",
            "bg_median_diff": round(bg_median, 2),
            "exposure_scale": round(scale, 3),
            "occupied_slots": [],
        }

    occupied = [idx + 1 for idx, sc in enumerate(slot_scores) if sc >= float(slot_diff_threshold)]
    return {
        "ok": True,
        "bg_median_diff": round(bg_median, 2),
        "exposure_scale": round(scale, 3),
        "occupied_slots": occupied,
    }
