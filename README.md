# Tensbot Cross-Robot Transfer & Failure-Injection Benchmark (`tensbot-transfer-bench`)

[![CI](https://github.com/tensbot/tensbot-transfer-bench/actions/workflows/ci.yml/badge.svg)](https://github.com/tensbot/tensbot-transfer-bench/actions/workflows/ci.yml)

An offline, deterministic engineering verification suite for **cross-robot industrial manipulation transfer** developed by **Tensbot Intelligent Technology**.

When migrating a working multi-stage robotic assembly stack across heterogeneous 6-DOF robot arms, failures rarely happen inside a single isolated function—they emerge from coupled discrepancies across **kinematics, hand-eye calibration, gripper continuity, eye-in-hand perception, and PLC safety interlocks**. This repository packages our sanitized, hardware-independent core verification algorithms and executable failure-injection tests so reviewers can reproduce every safety invariant and regression completely offline.

## What You Can Reproduce Offline (Zero Hardware, Zero Cloud API)

| Module | Engineering Capability | Failure Modes Caught |
|---|---|---|
| `tensbot_transfer/kinematics.py` | Pure-NumPy 6-DOF FK, analytical Jacobian DLS-IK, full SO(3) pose IK, quintic Cartesian vertical stroke planner | Unreachable targets, joint limit violations, non-finite joint commands, excessive XY vertical lift bow |
| `tensbot_transfer/calibration.py` | Zero-dependency cross-field physical invariant validator + Hypothesis property-based fuzzing | Inverted Z heights (`pick >= hover`), malformed gripper command ranges, `bool`/`NaN`/`Inf` injection, out-of-workspace seat offsets |
| `tensbot_transfer/interlocks.py` | Zero-dependency byte-level CRC-16 Modbus RTU codec + abstract 5-stage PLC handshake + fail-closed 3-stage orchestrator | Corrupted CRC frames, Modbus exceptions, latched PLC alarms, firing PLC while actuator bus is busy, triggering next stage after visual failure |
| `tensbot_transfer/perception.py` | Multi-view offline RGB-D IBVS, RANSAC tray plane filtering, Canny distance-transform rim matching + depth fallback, multiplicative exposure-normalized background differencing | Hex-vs-cylinder part confusion (`REJECT_HEX_CONNECTOR`), global illumination/background shift mismatch, tangential tray jamming (`±8 mm` clamp), excessive overhead correction (`> 4 mm`) |
| `tensbot_transfer/backends.py` & `benchmarks.py` | Dual-arm heterogeneous simulated backends (`gen1_serial_6dof_sim` @ 30 Hz vs `gen2_can_torque_6dof_sim` @ 200 Hz) + `T0–T3` perturbation & fault-injection gauntlet | Stale seat calibration bridge intrusion (`31 mm` offset), gripper release first-frame step discontinuity, per-joint `NaN` feedback, mid-transit workpiece slip, non-converging IBVS halting PLC handshake |

---

## Quick Start (Python 3.11+)

```bash
pip install -r requirements.txt

# 1. Run the full offline unit + Hypothesis property-based test suite
python -m unittest discover -s tests -v

# 2. Run the executable T0-T3 cross-robot transfer & failure-injection gauntlet
python -m tensbot_transfer.benchmarks
```

If `pytest` is installed:

```bash
pytest -v
```

---

## Executable Failure-Injection Scenarios (`T0–T3`)

Running `python -m tensbot_transfer.benchmarks` executes four tiers completely offline against synthetic benchtop fixtures and simulated backends:

- **T0 (Dual-Arm Nominal):** Runs 4 tray slots across both simulated robot generations (`gen1_serial_6dof_sim` and `gen2_can_torque_6dof_sim`), verifying zero bad contacts and `< 2.0 mm` vertical lift bow.
- **T1 (Perturbed Transfer):** Injects pick XY jitter `(1.8, -1.5) mm`, funnel XY jitter `(1.5, -1.5) mm`, and `-2.5°` wrist pitch sag; verifies closed-loop pitch trimming to `<= 0.35°` and continuous gripper release ramp (`<= 0.008 rad` per 200 Hz step).
- **T2 (Transit Slip Fault):** Injects mid-transit workpiece slip and verifies deterministic safe abort (`status == "abort"`, `fault == "transit_slip"`).
- **T3 (Cross-Robot Migration Regressions):** Verifies fail-closed rejection of (a) stale cross-arm seat calibration intruding into fixture clearance, (b) single-axis `NaN` joint feedback, (c) non-converging Stage 2 IBVS preventing `STAGE2_DONE` PLC trigger and Stage 3 execution, and (d) hex-connector misidentification (`REJECT_HEX_CONNECTOR`).

---

## Scope & Sanitization Boundary

This public repository intentionally uses **synthetic benchtop calibrations**, **abstract logical PLC coil/register maps**, and **simulated robot backends** only. Production hardware transport drivers, customer fixture CAD/coordinates, real plant PLC register layouts, raw camera imagery, and proprietary model weights are omitted to protect commercial and laboratory confidentiality.

The 6-DOF kinematic chain geometry in `kinematics.py` follows the open-source **reBot Arm B601-RS** specification (Seeed Studio, CERN-OHL-W v2); all Python code and tests in this repository are original Tensbot implementations released under the **MIT License**.

## Related Tensbot Repositories

- **Physical Workcell Verification:** [`tensbot/tensbot-cell-verification`](https://github.com/tensbot/tensbot-cell-verification)
- **Interactive 3D MuJoCo Simulation Platform:** [`tensbot/tensbot-sim-platform`](https://github.com/tensbot/tensbot-sim-platform)
- **Company Website:** https://tensbot.dev · `engineering@tensbot.dev`
