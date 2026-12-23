"""Pure-NumPy 6-DOF kinematics, analytical Jacobian DLS IK, and quintic trajectory planner."""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

DEFAULT_MOUNT_XYZ_MM: tuple[float, float, float] = (0.0, 0.0, 10.0)
DEFAULT_MOUNT_YAW_DEG: float = 0.0
DEFAULT_GRASP_PITCH_DEG: float = 22.0
ADAPTIVE_REL_PITCH_CANDIDATES_DEG: tuple[float, ...] = (
    0.0, 6.0, 13.0, 20.0, 26.0, 32.0, -4.0, -8.0, -12.0, -16.0,
)

SAFE_PARK_Q_RAD: tuple[float, ...] = (-1.0821, 0.0054, -0.0011, 0.0038, 0.0181, -0.1062)

DEFAULT_MAX_RAD_S: float = 0.50
CEILING_MAX_RAD_S: float = 1.00

JOINT_LIMITS_RAD: tuple[tuple[float, float], ...] = (
    (-2.80, 2.80),
    (-0.20, 3.14),
    (-0.20, 3.14),
    (-1.57, 1.57),
    (-1.57, 1.57),
    (-3.14, 3.14),
)

# Open-source 6-DOF reBot Arm B601-RS kinematic chain (Seeed Studio, CERN-OHL-W v2 geometry).
_CHAIN_SPEC: tuple[
    tuple[tuple[float, float, float], tuple[float, float, float, float], tuple[float, float, float] | None],
    ...,
] = (
    ((-0.0003428, -0.0009868, 0.075), (1.0, 0.0, 0.0, 0.0), (0.0, 0.0, -1.0)),
    ((0.020343, 0.027237, 0.07), (0.7071055, -0.7071081, 0.0, 0.0), (0.0, 0.0, 1.0)),
    ((-0.236, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0), (0.0, 0.0, -1.0)),
    ((0.228, -0.072746, 0.0045), (1.0, 0.0, 0.0, 0.0), (0.0, 0.0, -1.0)),
    ((0.087, -0.048, -0.03075), (0.7071055, -0.7071081, 0.0, 0.0), (0.0, 0.0, -1.0)),
    ((0.0365, 0.0, 0.048), (0.7071055, 0.0, 0.7071081, 0.0), (0.0, 0.0, -1.0)),
    ((0.0, 0.0, 0.16621), (-0.0000026, 0.7071055, 0.0000026, 0.7071081), None),
)


def _quat_wxyz_to_rot(quat: Sequence[float]) -> np.ndarray:
    w, x, y, z = (float(v) for v in quat)
    norm = math.sqrt(w * w + x * x + y * y + z * z)
    if norm <= 1e-12:
        return np.eye(3, dtype=float)
    w, x, y, z = w / norm, x / norm, y / norm, z / norm
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=float,
    )


def _rot_z(angle_rad: float) -> np.ndarray:
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=float)


def _quintic(u: float) -> float:
    u_c = max(0.0, min(1.0, float(u)))
    return u_c * u_c * u_c * (10.0 - 15.0 * u_c + 6.0 * u_c * u_c)


def horizontal_rotation_matrix(approach_az_deg: float, pitch_deg: float = DEFAULT_GRASP_PITCH_DEG) -> np.ndarray:
    """World TCP rotation: +X forward tilted downward by pitch_deg, +Z upward."""
    az = math.radians(float(approach_az_deg))
    ca, sa = math.cos(az), math.sin(az)
    cp, sp = math.cos(math.radians(float(pitch_deg))), math.sin(math.radians(float(pitch_deg)))
    x_axis = np.array([ca * cp, sa * cp, -sp], dtype=float)
    z_axis = np.array([ca * sp, sa * sp, cp], dtype=float)
    y_axis = np.cross(z_axis, x_axis)
    y_axis /= np.linalg.norm(y_axis)
    return np.column_stack((x_axis, y_axis, z_axis))


def _orientation_error_so3(r_cur: np.ndarray, r_des: np.ndarray) -> np.ndarray:
    r_err = r_des @ r_cur.T
    skew = 0.5 * (r_err - r_err.T)
    return np.array([skew[2, 1], skew[0, 2], skew[1, 0]], dtype=float)


@dataclass(frozen=True)
class MountConfig:
    """Robot base mount pose in benchtop world frame (mm and deg)."""

    x_mm: float = DEFAULT_MOUNT_XYZ_MM[0]
    y_mm: float = DEFAULT_MOUNT_XYZ_MM[1]
    z_mm: float = DEFAULT_MOUNT_XYZ_MM[2]
    yaw_deg: float = DEFAULT_MOUNT_YAW_DEG
    grasp_pitch_deg: float = DEFAULT_GRASP_PITCH_DEG


@dataclass(frozen=True)
class IkSolution:
    """Result of solving 6-DOF inverse kinematics in world coordinates."""

    success: bool
    q_rad: tuple[float, ...]
    pos_err_mm: float
    axis_err_deg: float
    min_jnt_margin_deg: float
    approach_az_deg: float


class ArmKinematics6DOF:
    """Pure-NumPy 6-DOF FK, analytical Jacobian DLS IK, and quintic trajectory planner."""

    def __init__(self, mount: MountConfig = MountConfig()) -> None:
        self.mount = mount
        self._base_pos_m = np.array([mount.x_mm / 1000.0, mount.y_mm / 1000.0, mount.z_mm / 1000.0], dtype=float)
        self._base_rot = _rot_z(math.radians(mount.yaw_deg))
        self._limits = np.asarray(JOINT_LIMITS_RAD, dtype=float)
        self._link_pos = tuple(np.asarray(pos, dtype=float) for pos, _, _ in _CHAIN_SPEC)
        self._link_rot = tuple(_quat_wxyz_to_rot(quat) for _, quat, _ in _CHAIN_SPEC)
        self._joint_signs = tuple(float(axis[2]) for _, _, axis in _CHAIN_SPEC[:6] if axis is not None)

    def clamp_q(self, q_rad: Sequence[float], *, margin_rad: float = 0.0) -> np.ndarray:
        """Validate 6 finite joint angles and clamp within joint limits."""
        arr = np.asarray(q_rad, dtype=float)
        if arr.shape != (6,):
            raise ValueError(f"Expected 6 joint angles, got shape {arr.shape}")
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Joint angles must be finite, got {q_rad!r}")
        return np.clip(arr, self._limits[:, 0] + margin_rad, self._limits[:, 1] - margin_rad)

    def fk_matrix(self, q_rad: Sequence[float]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Compute world TCP (pos_m, rot_3x3) plus 6 joint origins and world axes."""
        q = np.asarray(q_rad, dtype=float)
        if q.shape != (6,) or not np.all(np.isfinite(q)):
            raise ValueError(f"Expected 6 finite joint angles, got {q_rad!r}")
        p = self._base_pos_m.copy()
        r = self._base_rot.copy()
        origins = np.empty((6, 3), dtype=float)
        axes = np.empty((6, 3), dtype=float)
        for i in range(6):
            p = p + r @ self._link_pos[i]
            r = r @ self._link_rot[i]
            origins[i] = p
            axes[i] = r[:, 2] * self._joint_signs[i]
            r = r @ _rot_z(self._joint_signs[i] * float(q[i]))
        p_tcp = p + r @ self._link_pos[6]
        r_tcp = r @ self._link_rot[6]
        return p_tcp, r_tcp, origins, axes

    def fk_pose_mm(self, q_rad: Sequence[float]) -> list[float]:
        """Return [x_mm, y_mm, z_mm, actual_pitch_deg] in world frame."""
        p_tcp, r_tcp, _, _ = self.fk_matrix(q_rad)
        pitch_deg = -math.degrees(math.asin(max(-1.0, min(1.0, float(r_tcp[2, 0])))))
        return [
            round(float(p_tcp[0] * 1000.0), 3),
            round(float(p_tcp[1] * 1000.0), 3),
            round(float(p_tcp[2] * 1000.0), 3),
            round(pitch_deg, 3),
        ]

    def _dls_single_seed(
        self,
        target_m: np.ndarray,
        r_des: np.ndarray,
        q_init: np.ndarray,
        *,
        limit_margin_rad: float = 0.025,
        max_iters: int = 55,
        pos_tol_m: float = 0.0004,
        rot_tol_rad: float = math.radians(0.4),
    ) -> tuple[np.ndarray, float, float]:
        lo = self._limits[:, 0] + limit_margin_rad
        hi = self._limits[:, 1] - limit_margin_rad
        q = np.clip(q_init.astype(float).copy(), lo, hi)
        lam2 = 0.02 * 0.02
        prev_cost = math.inf
        stall = 0
        j_mat = np.empty((6, 6), dtype=float)

        for _ in range(max_iters):
            p_cur, r_cur, origins, axes = self.fk_matrix(q)
            e_pos = target_m - p_cur
            e_rot = _orientation_error_so3(r_cur, r_des)
            pos_err = float(np.linalg.norm(e_pos))
            rot_err = float(np.linalg.norm(e_rot))
            if pos_err <= pos_tol_m and rot_err <= rot_tol_rad:
                break
            cost = pos_err + 0.1 * rot_err
            if prev_cost - cost < 1e-6:
                stall += 1
                if stall >= 5:
                    break
            else:
                stall = 0
                prev_cost = cost

            for i in range(6):
                j_mat[:3, i] = np.cross(axes[i], p_cur - origins[i])
                j_mat[3:, i] = 0.35 * axes[i]
            err = np.concatenate((e_pos, 0.35 * e_rot))
            dq = j_mat.T @ np.linalg.solve(j_mat @ j_mat.T + lam2 * np.eye(6), err)
            max_step = float(np.max(np.abs(dq)))
            if max_step > 0.42:
                dq *= 0.42 / max_step
            q = np.clip(q + dq, lo, hi)

        p_cur, r_cur, _, _ = self.fk_matrix(q)
        pos_err_m = float(np.linalg.norm(target_m - p_cur))
        z_err_rad = math.acos(float(np.clip(np.dot(r_cur[:, 2], r_des[:, 2]), -1.0, 1.0)))
        return q, pos_err_m, z_err_rad

    def solve_ik_mm(
        self,
        xyz_mm: Sequence[float],
        *,
        pitch_deg: float | None = None,
        approach_az_candidates_deg: Sequence[float] | None = None,
        warm_q: Sequence[float] | None = None,
        limit_margin_rad: float = 0.025,
        pos_tol_mm: float = 1.5,
        axis_tol_deg: float = 1.0,
    ) -> IkSolution:
        """Solve 6-DOF constant-pitch IK in world coordinates (mm)."""
        target_m = np.asarray(xyz_mm, dtype=float) / 1000.0
        eff_pitch = self.mount.grasp_pitch_deg if pitch_deg is None else float(pitch_deg)
        base_yaw_rad = math.radians(self.mount.yaw_deg)
        rad_az_deg = math.degrees(math.atan2(target_m[1] - self._base_pos_m[1], target_m[0] - self._base_pos_m[0]))
        az_cands = (
            tuple(rad_az_deg + d for d in (0, 20, -20, 40, -40, 60, -60, 90, -90, 120, -120, 150, -150, 180))
            if approach_az_candidates_deg is None
            else tuple(float(a) for a in approach_az_candidates_deg)
        )
        lo, hi = self._limits[:, 0], self._limits[:, 1]
        best_ok: IkSolution | None = None
        best_score = -math.inf
        best_fallback: IkSolution | None = None

        def _score(sol: IkSolution) -> float:
            j5_deg = abs(math.degrees(sol.q_rad[4]))
            j6_deg = abs(math.degrees(sol.q_rad[5]))
            az_dev = abs(((sol.approach_az_deg - rad_az_deg + 180.0) % 360.0) - 180.0)
            return min(sol.min_jnt_margin_deg, 25.0) * 1.5 - 1.2 * j5_deg - 0.35 * j6_deg - 0.4 * az_dev

        for az_deg in az_cands:
            r_des = horizontal_rotation_matrix(az_deg, pitch_deg=eff_pitch)
            if warm_q is not None:
                seeds = [np.asarray(warm_q, dtype=float)]
            else:
                w_xy = target_m[:2] - 0.290 * r_des[:2, 0]
                w_az = math.atan2(w_xy[1] - self._base_pos_m[1], w_xy[0] - self._base_pos_m[0])
                j1 = float(np.clip(-((w_az - base_yaw_rad + math.pi) % math.tau - math.pi), lo[0] + 0.05, hi[0] - 0.05))
                j5 = float(np.clip(-((math.radians(az_deg) - w_az + math.pi) % math.tau - math.pi), -1.45, 1.45))
                seeds = [
                    np.array([j1, j2, j3, j4, j5, q6], dtype=float)
                    for q6 in (0.0, math.pi - 0.15, -math.pi + 0.15)
                    for j2, j3, j4 in (
                        (1.2, 1.5, 0.3),
                        (1.8, 1.0, 0.6),
                        (0.7, 1.9, -0.2),
                        (0.4, 2.2, -0.6),
                        (2.1, 0.7, 0.4),
                    )
                ]

            for seed in seeds:
                q, pos_err_m, z_err_rad = self._dls_single_seed(
                    target_m, r_des, seed, limit_margin_rad=limit_margin_rad
                )
                pos_err_mm = pos_err_m * 1000.0
                axis_err_deg = math.degrees(z_err_rad)
                margin_deg = math.degrees(float(np.min(np.minimum(q - lo, hi - q))))
                ok = pos_err_mm <= pos_tol_mm and axis_err_deg <= axis_tol_deg
                cand = IkSolution(
                    success=ok,
                    q_rad=tuple(float(v) for v in q),
                    pos_err_mm=round(pos_err_mm, 3),
                    axis_err_deg=round(axis_err_deg, 3),
                    min_jnt_margin_deg=round(margin_deg, 2),
                    approach_az_deg=round(float(az_deg), 1),
                )
                if ok:
                    sc = -float(np.linalg.norm(q - np.asarray(warm_q, dtype=float))) if warm_q is not None else _score(cand)
                    if best_ok is None or sc > best_score:
                        best_ok = cand
                        best_score = sc
                    if warm_q is not None:
                        return best_ok
                    if abs(math.degrees(q[4])) < 15.0 and abs(math.degrees(q[5])) < 25.0 and margin_deg >= 12.0:
                        return best_ok
                elif best_fallback is None or (cand.pos_err_mm + cand.axis_err_deg) < (
                    best_fallback.pos_err_mm + best_fallback.axis_err_deg
                ):
                    best_fallback = cand
            if best_ok is not None and best_score >= 5.0:
                return best_ok

        if best_ok is not None:
            return best_ok
        if warm_q is not None:
            return self.solve_ik_mm(
                xyz_mm,
                pitch_deg=eff_pitch,
                approach_az_candidates_deg=az_cands,
                warm_q=None,
                limit_margin_rad=limit_margin_rad,
                pos_tol_mm=pos_tol_mm,
                axis_tol_deg=axis_tol_deg,
            )
        assert best_fallback is not None
        return best_fallback

    def solve_ik_pose_m(
        self,
        pos_m: Sequence[float],
        rot_3x3: np.ndarray,
        *,
        warm_q: Sequence[float] | None = None,
        limit_margin_rad: float = 0.025,
        pos_tol_mm: float = 1.5,
        rot_tol_deg: float = 1.0,
    ) -> IkSolution:
        """Solve full 6-DOF pose IK preserving exact 3x3 orientation."""
        target_m = np.asarray(pos_m, dtype=float).reshape(3)
        r_des = np.asarray(rot_3x3, dtype=float).reshape(3, 3)
        if not (np.all(np.isfinite(target_m)) and np.all(np.isfinite(r_des))):
            raise ValueError("IK target position and rotation must be finite")
        lo, hi = self._limits[:, 0], self._limits[:, 1]
        seeds: list[np.ndarray] = []
        if warm_q is not None:
            seeds.append(self.clamp_q(warm_q, margin_rad=limit_margin_rad))
        seeds.extend(
            [
                np.array([0.0, 1.2, 1.5, 0.3, 0.0, 0.0], dtype=float),
                np.array([-1.0, 0.8, 1.4, -0.4, 0.0, 0.0], dtype=float),
                np.array([0.0, 0.5, 1.8, -0.5, 0.0, 0.0], dtype=float),
            ]
        )
        best: IkSolution | None = None
        best_cost = math.inf
        for seed in seeds:
            q, pos_err_m, _ = self._dls_single_seed(target_m, r_des, seed, limit_margin_rad=limit_margin_rad, max_iters=80)
            _, r_cur, _, _ = self.fk_matrix(q)
            trace_val = float(np.clip((np.trace(r_des @ r_cur.T) - 1.0) * 0.5, -1.0, 1.0))
            rot_err_deg = math.degrees(math.acos(trace_val))
            pos_err_mm = pos_err_m * 1000.0
            margin_deg = math.degrees(float(np.min(np.minimum(q - lo, hi - q))))
            ok = pos_err_mm <= pos_tol_mm and rot_err_deg <= rot_tol_deg
            cand = IkSolution(
                success=ok,
                q_rad=tuple(float(v) for v in q),
                pos_err_mm=round(pos_err_mm, 3),
                axis_err_deg=round(rot_err_deg, 3),
                min_jnt_margin_deg=round(margin_deg, 2),
                approach_az_deg=round(math.degrees(math.atan2(float(r_des[1, 0]), float(r_des[0, 0]))), 1),
            )
            cost = pos_err_mm + rot_err_deg
            if ok:
                return cand
            if cost < best_cost:
                best = cand
                best_cost = cost
        assert best is not None
        return best

    def plan_quintic_joint_frames(
        self,
        q_start: Sequence[float],
        q_goal: Sequence[float],
        *,
        max_rad_s: float = DEFAULT_MAX_RAD_S,
        min_dur_s: float = 0.45,
        hz: float = 50.0,
    ) -> list[list[float]]:
        """Generate zero-endpoint-velocity quintic joint frames obeying joint speed caps."""
        p0 = self.clamp_q(q_start)
        p1 = self.clamp_q(q_goal)
        eff_hz = max(10.0, float(hz))
        capped_rad_s = max(0.05, min(CEILING_MAX_RAD_S, float(max_rad_s)))
        max_delta = float(np.max(np.abs(p1 - p0)))
        if max_delta <= 1e-6:
            return [p1.tolist()]
        dur_s = max(float(min_dur_s), (1.875 * max_delta) / capped_rad_s)
        n_steps = max(4, math.ceil(dur_s * eff_hz))
        return [(p0 + (p1 - p0) * _quintic(k / n_steps)).tolist() for k in range(1, n_steps + 1)]

    def plan_vertical_frames(
        self,
        q_start: Sequence[float],
        x_mm: float,
        y_mm: float,
        z0_mm: float,
        z1_mm: float,
        *,
        pitch_deg: float | None = None,
        approach_az_deg: float | None = None,
        max_z_mm_s: float = 70.0,
        max_rad_s: float = DEFAULT_MAX_RAD_S,
        min_dur_s: float = 0.45,
        hz: float = 50.0,
    ) -> tuple[list[list[float]], dict[str, float]]:
        """Plan straight Cartesian vertical stroke with locked azimuth, constant pitch, and speed limits."""
        eff_pitch = self.mount.grasp_pitch_deg if pitch_deg is None else float(pitch_deg)
        seed = np.asarray(q_start, dtype=float)
        if approach_az_deg is None:
            z_tight = min(float(z0_mm), float(z1_mm))
            sol_tight = self.solve_ik_mm([x_mm, y_mm, z_tight], pitch_deg=eff_pitch, warm_q=seed)
            if not sol_tight.success:
                raise ValueError(f"Vertical target unreachable: ({x_mm:.1f}, {y_mm:.1f}, {z_tight:.1f}) mm")
            locked_az = (sol_tight.approach_az_deg,)
        else:
            locked_az = (float(approach_az_deg),)

        dz = float(z1_mm) - float(z0_mm)
        eff_hz = max(10.0, float(hz))
        ik_hz = min(50.0, eff_hz)
        sub_upsample = max(1, round(eff_hz / ik_hz))
        dur_s = max(float(min_dur_s), abs(dz) / max(15.0, float(max_z_mm_s)))
        n_ik_steps = max(6, min(600, math.ceil(dur_s * ik_hz)))
        capped_rad_s = max(0.05, min(CEILING_MAX_RAD_S, float(max_rad_s)))
        max_step_rad = capped_rad_s / eff_hz

        frames: list[list[float]] = []
        max_xy_err = 0.0
        cur = seed.copy()
        for k in range(1, n_ik_steps + 1):
            zk = float(z0_mm) + dz * _quintic(k / n_ik_steps)
            sol = self.solve_ik_mm(
                [x_mm, y_mm, zk],
                pitch_deg=eff_pitch,
                approach_az_candidates_deg=locked_az,
                warm_q=cur,
            )
            if not sol.success:
                raise ValueError(f"Vertical path failed at z={zk:.1f} mm (err={sol.pos_err_mm:.2f} mm)")
            qk = np.asarray(sol.q_rad, dtype=float)
            step_delta = float(np.max(np.abs(qk - cur)))
            sub = max(sub_upsample, math.ceil(step_delta / max_step_rad)) if step_delta > 1e-9 else sub_upsample
            for s_idx in range(1, sub + 1):
                frames.append((cur + (qk - cur) * (s_idx / sub)).tolist())
            fk = self.fk_pose_mm(qk)
            max_xy_err = max(max_xy_err, math.hypot(fk[0] - float(x_mm), fk[1] - float(y_mm)))
            cur = qk

        return frames, {
            "n_frames": float(len(frames)),
            "max_xy_err_mm": round(max_xy_err, 3),
            "approach_az_deg": locked_az[0],
        }
