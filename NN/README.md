# Learned multi-horizon lateral-planning pipeline

Reproducible multi-domain training, evaluation, and embedded C11 / Pure-NumPy deployment pipeline for predicting a 2.5 s multi-horizon ego-frame trajectory profile and uncertainty:

```text
[y_T, y_dot_T, y_ddot_T, log_sigma_y, y_0.5s, y_1.0s, y_1.5s, y_2.0s]
```

The runtime input combines a causal `40 x 20` history buffer sampled at 20 Hz (16 ego/lane features + 4 tactical context features) with a `[4 x 7]` surrounding 3D object tensor. For closed-loop execution, neural predictions feed a zero-allocation C11 Vehicle-Aware Convex Frenet QP (`c_tcn_planner/`) or a 40 Hz Pure-NumPy hybrid adapter (`tcn_runtime.py`).

## Summary

- **Goal** — learn natural multi-actor lateral trajectory placement and calibrated uncertainty from real-world driving while guaranteeing vehicle-footprint, actuator-delay, and $C^2$ kinematic constraints in closed loop.
- **Data (~1.8M training windows)** — route-separated **comma2k19** highway segments (407 segments, 26/5/6 train/val/test routes, human-only filtered), **nuPlan** multi-city logs (`prepare_nuplan_dataset.py`: 4 cities, 1.37M training + 623,774 validation windows with HD-map cubics and 3D LiDAR boxes), and closed-loop **DAgger** boundary-recovery rollouts (`prepare_dagger_dataset.py`, 367k windows).
- **Architecture (`LateralPlanningTCN`, 254,442 parameters)** — 4 dilated causal residual blocks with Gated SiLU activations (`channels = [48, 64, 96, 96]`, `dilations = [1, 2, 4, 8]`, kernel 3, causal `ChannelLayerNorm`, receptive field 61), Current-State Skip connection, Permutation-Invariant Object Set-Encoder (shared MLP + masked max-pooling, 32-D), MLP head `[128, 64, 32] -> 8`, and EMA weights (`0.996`). Trained with multi-horizon Gaussian NLL, confidence-weighted lane feasibility, differentiable clothoid rollout physics, and 4-mode sensor fault injection (`physics_closed_loop.py`).
- **Perception audit (290 annotated comma2k19 frames)** — fine-tuned Polar R-CNN (`epoch 15`) reaches **86.55 %** both-lane recall (+11.55 pp over CULane pre-trained 75.00 %), **3.34 px** median pixel error (−67.9 %), **16.01 px** p95 error (−75.6 %), and **0.047 m / 0.372 m** geometric MAE at 10 m / 30 m.
- **Offline multi-dataset evaluation** — **comma2k19 Held-Out Test** (67,726 windows, 6 routes): 5-waypoint ADE **0.1623 m** (MAE `[0.0559, 0.0978, 0.1414, 0.2066, 0.3099] m` at `0.5..2.5 s`), 2.5 s FDE **0.3099 m** (stay-lane FDE **0.2743 m**, −68.1 % vs 0.8596 m lane-center quintic), Heading MAE **0.0154 rad**, `coverage_90` **94.34 %** (within 85–95 % target).
- **Embedded C11 Fast+Comfort QP & 5-Pillar Scorecard (`c_tcn_planner/`)** — strided L1-cache-friendly C11 TCN (`causal_conv1d_strided`) + Vehicle-Aware Convex Frenet QP (`Projected Gauss-Seidel`, 120 sweeps over 31 horizon points, $C^2$ initial velocity/acceleration continuity, convex $a_y$ & comfort-jerk hinges, and $C^1$ 2D obstacle repulsion potential). On the 5-pillar C11 DLL scorecard (`eval_holistic_scorecard.py`): **comma2k19** FDE **1.3178 m** (5-wp ADE **1.6253 m**, latency **396.9 µs mean / 498.8 µs p99**); **nuPlan** 4 cities FDE: Las Vegas **0.3002 m**, Singapore **0.3494 m**, Boston **0.5315 m**, Pittsburgh **0.4277 m**; **Lane Faults** noisy FDE **1.5385 m** (drift **0.8307 m**); **Object Noise** noisy FDE **0.4520 m** (drift **0.0215 m**). On the 2,085-run ASAM OpenSCENARIO/OpenDRIVE SIL suite (`B0`–`B8`, `VP-0..VP-5`), passes **B0 Conformance (`C1`, `C2`)**, **B1 Nominal** (922 runs, 0 BLOCKER), **B6 Comfort** (922 runs, 0 BLOCKER), and **B7 Flexibility** (803 runs, 0 BLOCKER) with **10 BLOCKER, 0 MAJOR, 12 MINOR** and cycle compute **p95 ≤ 2.51 ms, p99 ≤ 3.98 ms** over 1.70M cycles.

## Install

```powershell
python -m pip install -r requirements.txt
```

Lane perception uses the official Polar R-CNN ResNet18 CULane checkpoint at `models/polarrcnn_culane_r18.pth` (SHA-256 `7c537ab1dded83ea9bace02d3b6f79d6b44e36b2768f4fe919a47996a540dd05`) with upstream code at `third_party/PolarRCNN`. The comma2k19-adapted checkpoint is stored at `models/polarrcnn_comma_finetuned_e15.pth` (SHA-256 `63d0ae1651f024b7a40b9bda05490c4bfe6bbeac62d994a73b611a3c05600e8b`), fine-tuning FPN/RPN/ROI heads on the route-separated audit split (236/23/31 frames).

## End-to-end workflow

From `C:\Users\PC\Path_planning\NN`:

```powershell
# 1. Decode manual control state & run Polar R-CNN lane extraction on comma2k19
python decode_controls.py --openpilot-root C:\path\to\compatible\openpilot
python prepare_lanes.py --model models\polarrcnn_comma_finetuned_e15.pth
python build_dataset.py

# 2. Prepare multi-domain nuPlan (20-feature + 3D objects) and DAgger recovery datasets
python prepare_nuplan_dataset.py --nuplan-root data\nuplan --db-subdir data\cache\train --output data\processed_nuplan_train_sg
python prepare_dagger_dataset.py

# 3. Train Multi-Horizon Gated SiLU TCN + Object Set-Encoder with physics & fault losses
python train_model.py --model tcn --activation silu --gated --current-state-skip `
  --use-object-encoder --multi-horizon --enable-aux-head `
  --lane-loss-weight 1.0 --lane-margin 0.25 --apex-loss-weight 0.50 `
  --rollout-loss-weight 0.35 --noise-consistency-weight 0.45 --fault-prob 0.15 `
  --output artifacts/tcn_v10_multihorizon

# 4. Export Pure-NumPy runtime (.npz) and zero-allocation C11 static weights
python -c "from tcn_runtime import export_runtime_bundle; export_runtime_bundle('artifacts/tcn_v10_multihorizon/tcn.pt', 'artifacts/tcn_v10_multihorizon/normalization.json')"
python export_c_tcn.py --bundle artifacts/tcn_v10_multihorizon/lateral_tcn_runtime.npz --out-dir c_tcn_planner
python build_hfsm_tcn_planner.py --prefix libpp_hfsm_tcn_v10_opt --version-tag hfsm-tcn-v4-pure

# 5. Evaluate in Python 40 Hz LTV-MPC closed loop or export ONNX / MATLAB
python eval_hfsm_tcn.py
python export_onnx.py artifacts/tcn_v10_multihorizon/tcn.pt
```

## Fixed contracts

- **History features (`40 x 20` @ 20 Hz)** — 16 core left-positive features (`left_c0..c3`, `right_c0..c3`, `left_confidence`, `right_confidence`, `speed_mps`, `yaw_rate_rps`, `lateral_accel_mps2`, `steering_angle_rad`, `steering_rate_rps`, `perception_validity`) + 4 context channels (`maneuver_intent`, `target_offset_m`, `left_actor_clearance_m`, `right_actor_clearance_m`); backward-compatible with `40 x 16` checkpoints.
- **Object set (`4 x 7`)** — ego-frame `[x, y, vx, vy, length, width, valid]` encoded via a permutation-invariant shared MLP + masked max-pooling.
- **Coordinate convention** — `y(x) = c0 + c1*x + c2*x^2 + c3*x^3`, `x` forward and `y` left in metres (`tcn_runtime.py` and `c_tcn_planner/` handle sign/unit conversion for right-positive host planners).
- **Split & normalization** — strict route-level split (`26/5/6` routes on comma2k19, seed `2026`; city/log-separated split on nuPlan) with train-only feature clipping and standardization (`normalization.json`).
- **Embedded C11 compliance (`c_tcn_planner/`)** — zero `malloc/free` (all state inside `pp_state_size()`), zero runtime file I/O (`static const float` arrays in `tcn_weights.c`), zero mutable globals, clean `gcc -std=c11 -O2 -Wall -Wextra` build.

## Tests & standalone MATLAB diagnostics

Run the Python test suites (7 unit/integration modules under `tests/` plus physics/fault tests):

```powershell
python -m pytest -q -p no:cacheprovider
```

Standalone model-only MATLAB closed-loop diagnostics (kinematic bicycle without Frenet QP or HFSM safety gating) remain reproducible via:

```powershell
python export_matlab_tcn.py artifacts\tcn_lane_safe\tcn.pt
matlab -batch "addpath('matlab'); validate_tcn_parity('artifacts/tcn_lane_safe/lateral_tcn_weights.mat'); run_tcn_closed_loop_scenarios;"
```

