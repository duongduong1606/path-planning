# L2/L2+ lateral path-planning stack

Deterministic Python closed-loop stack and embedded C11 native path planner unifying Highway Assist (`HWA`), Lane Keep Assist (`LKA`), and Emergency Lane Keeping (`ELK`) with priority arbitration `ELK > LKA > HWA`.

## Summary

- **Goal** — verifiable L2/L2+ lateral planning and control: a hierarchical state machine arbitrates function authority, a constrained Frenet-quintic planner generates $C^2$-continuous trajectories, and an LTV dynamic-bicycle MPC tracks them under physical disturbances and sensor faults.
- **Approach** — 40 Hz `HierarchicalSFM` (`OFF`, `STANDBY`, `ACTIVE`, `DEGRADED`, `FAULT`; parallel lateral/longitudinal regions) → analytic quintic trajectory sampling in Frenet coordinates with mode-specific dynamic budgets and cycle-to-cycle stitching → 200 Hz LTV dynamic-bicycle MPC (preallocated native OSQP warm start, CVXPY reference, feedback fallback) + independent mode-aware safety supervisor → EPS actuator delay and dynamic-bicycle plant.
- **Python closed-loop results** — baseline 18.0 s multi-disturbance run (3,601 samples @ 200 Hz): max lateral error **0.547 m**, RMS **0.276 m**, zero lane departures, planner p99 **1.05 ms**, controller p99 **1.61 ms**, supervisor interventions **0.0 %**, all quality reserves **≥ 20.6 %** (20.6 %–68.8 %). Verified across 23 deterministic scenarios (`S1`–`S17`) and 12 `pytest` suites, with a static HTML/JS scenario viewer.
- **Embedded C11 planner (`c_planner/pp_planner.c`)** — zero-allocation, zero-I/O, caller-owned-state C11 library (`pp_planner 0.12.68`, calibration `baseline-v9`). Evaluated on the 2,085-run ASAM OpenSCENARIO/OpenDRIVE SIL qualification suite (`B0`–`B8`, 6 vehicle profiles `VP-0..VP-5`): passes **B0 Conformance (`C1`, `C2`)**, **B1 Nominal** (922 runs, 0 BLOCKER), **B6 Comfort** (922 runs, 0 BLOCKER), and **B7 Flexibility** (803 runs, 0 BLOCKER), achieving **99.76 % BLOCKER-free execution** (5 BLOCKER, 0 MAJOR, 12 MINOR, 0 runtime faults) with cycle compute time **p95 ≤ 1.0 ms, p99 ≤ 1.58 ms** over 1.70M cycles.

## Run (Python closed loop & Web UI)

```powershell
python -m pip install -e ".[test]"
python -m l2_path_planner run --config configs/baseline.json
pytest -q

# Export all 23 scenarios and launch the interactive viewer
python -m l2_path_planner ui --all --controller feedback
python ui/server.py
```

The default controller backend is a preallocated native OSQP QP with warm start (`--controller feedback` provides a fast linear fallback; `--controller cvxpy` runs the reference formulation). An external mode-aware safety supervisor enforces ≥ 20 % design reserve across lateral acceleration, added acceleration, jerk, steering angle, and steering rate, with intervention fraction capped at ≤ 10 %. Baseline runs write CSV traces, `summary.json`, `kpi_dashboard.png`, and `disturbance_dashboard.png` under `outputs/baseline`.

## Hierarchical SFM behavior planner

`HierarchicalSFM` runs at 40 Hz with top-level states `OFF`, `STANDBY`, `ACTIVE`, `DEGRADED`, and `FAULT`, coordinating two parallel regions:

- **Lateral region** — HWA lane centering, adjacent truck/object lateral offset (up to 0.30 m while keeping boundary clearance ≥ 0.30 m), latched lane change, LKA, ELK (solid line, road edge, oncoming, overtaking), lane-expansion hold, driver override, cooldown, and `PathStatus` completion feedback under `ELK > LKA > HWA` arbitration.
- **Longitudinal region** — cruise, lead-vehicle follow, preview-curvature speed reduction ahead of sharp bends, and emergency braking, publishing `LongitudinalPlan` while consuming `LateralLimits` from the path planner.

Every lateral maneuver is published through `FunctionRequests[3]` and realized via constrained Frenet quintic trajectories rather than direct steering overrides.

## Embedded C11 native planner (`c_planner/`)

`c_planner/pp_planner.c` implements the standalone C11 shared-library interface (`pp_state_size`, `pp_init`, `pp_step`, `pp_version`) with zero dynamic memory allocation, zero runtime file I/O, and zero mutable globals:

- **Signal integrity & latency compensation** — per-bus E2E counter/timestamp monitoring with single-frame resynchronization, camera capture-to-plan ego-motion transformation, lateral step-jump / shape quarantine, single-line width inference, and 1.0 s coasting fallback.
- **Camera–IMU yaw-bias observer & complementary completion filter** — a second-order kinematic observer ($\omega_n = 3.2\text{ rad/s}, \zeta = 0.90$) estimates persistent IMU yaw-rate bias on steady road segments to compensate heading integration and HWA centering trim; a variance-gated complementary filter fuses IMU yaw rate with camera heading during elevated `variance_c1` noise to stabilize LKA/ELK `COMPLETED` transitions.
- **Trajectory generation & continuity** — mode-specific candidate horizon sets, post-outage inward recovery targets, sharp-bend preview $a_y$ floor enforcement, and banded cycle-to-cycle stitching ($\Delta d \le 0.030\text{ m}$, $\Delta\psi \le 0.004\text{ rad}$, $\Delta\kappa \le 0.00024\text{ m}^{-1}$).


