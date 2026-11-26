# Hybrid Neural + Constrained iLQR (CILQR) Lateral Planner

Zero-allocation C11 hybrid lateral planner combining the Multi-Horizon Gated SiLU TCN (`254,442` parameters, 5 waypoints `[0.5..2.5 s]` + $\sigma_y$) with a nonlinear **Augmented Lagrangian Constrained iLQR (`CILQR`)** solver inside the 40 Hz `HFSM` (`ELK > LKA > HWA`) framework.

## Summary

- **Goal** — enforce nonlinear kinematic bicycle dynamics, first-order EPS actuator lag, lateral acceleration/steering limits, and 2D ellipsoidal obstacle avoidance directly in the HWA trajectory optimizer without sacrificing neural human-like path placement.
- **Nonlinear CILQR solver (`c_tcn_planner/neural_cilqr_opt.c`)** — 5D Frenet + actuator-lag state $x = [s, d, \psi, \delta, \delta_{\text{cmd}}]^\top$, scalar steering-rate control $u = \dot{\delta}_{\text{cmd}}$, horizon $N = 30$ ($\Delta t = 0.1\text{ s}$, 3.0 s), 4 outer AL $\times$ 5 inner iLQR iterations with Levenberg–Marquardt regularization, backtracking line search, and shifted warm-start. Enforces 6 box constraints (`d`, `a_y`, `delta`), control bounds, and smooth 2D obstacle barriers (`CILQR_MAX_OBJECTS = 8`).
- **SIL Qualification (2,085 runs, `B0`–`B8`, `VP-0..VP-5`)** — passes **B0 Conformance (`C1`, `C2`)**, **B1 Nominal** (922 runs, 0 BLOCKER), **B6 Comfort** (922 runs, 0 BLOCKER), and **B7 Flexibility** (803 runs, 0 BLOCKER), achieving **99.76 % BLOCKER-free execution** (**5 BLOCKER, 0 MAJOR, 12 MINOR**) with cycle compute **p95 ≤ 2.51 ms, p99 ≤ 3.98 ms** over 1.70M cycles.
- **5-Pillar Holistic C11 Scorecard** — **comma2k19** (`n = 964`): FDE **1.3266 m** (vs HFSM 1.5145 m), 5-wp ADE **1.6446 m**, `ay_smooth` **2.9767**, latency **375.7 µs mean / 583.2 µs p99**. **nuPlan** (4 cities): Las Vegas **0.3235 m**, Singapore **0.4104 m**, Boston **0.6349 m**, Pittsburgh **0.4952 m**. **Lane Faults** (`n = 110`): Noisy FDE **1.5811 m**, Drift **0.8155 m**. **Object Noise** (`n = 501`): Noisy FDE **0.5263 m**, Drift **0.0369 m**.

## Key files & checks

- `c_tcn_planner/neural_cilqr_opt.c` / `.h`: pure C11 zero-malloc AL-iLQR solver (`neural_cilqr_solve`).
- `c_tcn_planner/pp_planner_hfsm_tcn.c`: 40 Hz HFSM + strided C11 TCN + CILQR integration.
- `eval_holistic_scorecard.py`: 5-pillar C11 DLL benchmark against `HFSM` and `Unified QP`.
- `tests/test_cilqr.c`, `tests/run_targeted_sil.py`: unit & targeted SIL verification.
