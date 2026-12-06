# ELK_LKA — Dedicated 40 Hz Dual-Branch Observer & C11 LKA/ELK Planner

Dedicated 40 Hz (`T = 80 = 2.0 s`) Lane Keep Assist (`LKA`) and Emergency Lane Keeping (`ELK`) branch pairing the dual-branch neural state/fault observer **`ELKLKANetV2`** (`194,212` parameters) with the deterministic zero-allocation C11 planner **`libpp_lka_elk.dll`** (`c_tcn_planner/pp_planner_lka_elk.c`).

## Summary

- **Dataset (`ELK_LKA_data/unified_v2`)** — **10,362 segments**, **6,292,179 anchors** (`train: 4,583,281`, `val: 1,497,734`, `test: 211,164`, `0` NaN/Inf, `0` route leakage) across `nuPlan` (5.53M), `comma2k19` (506k), and `procedural_vn_40hz` (254k), weighted toward `departure_recovery` (56.74%), `width_change_ramp_toll` (34.31%), `lane_loss_ghost` (4.06%), cut-off zones (13.77%), and mixed traffic.
- **Observer Architecture (`nn_v2/model.py`, `194,212` params, ~4.3M MACs/tick)**:
  - **Slow Full-History Branch (`80 → 40`, `C = 80`)**: Causal stride-2 stem + 5 Gated Depthwise-Separable Dilated Residual TCN blocks (`d = [1, 2, 4, 8, 16]`).
  - **Fast 40 Hz Local Transient Branch (`16 ticks = 0.4 s`, `C = 48`)**: Full 40 Hz resolution (no stride) to capture cut-off lateral velocity (`|v_lat| < 0.15 m/s`), road-edge steps, and ghost lines.
  - **Grouped Mixed-Traffic Object Encoder (`K = 12, F = 9 → 4L/4R/4F`)**: Shared PointNet MLP (`9 → 48 → 48`) with masked max-pooling per spatial group.
  - **20 Multi-Task Outputs**: `[d_center, v_lat, psi_lane]`, `log_sigma[3]`, `clean_center_y[0..50 m]`, `clean_lane_width`, safe corridor `[safe_d_min, safe_d_max]`, `yaw_bias_est`, and 5 fault logits.
- **Offline Test Accuracy (`44,755` test samples)**:
  - `d_mae = 1.57 cm` (`p95 = 4.79 cm`), `v_lat_mae = 0.0824 m/s`, `psi_mae = 0.087 deg`, `cy_mae = 10.42 cm`, `width_mae = 4.86 cm`, `corr_mae = 7.13 cm`, `yaw_bias_mae = 0.00073 rad/s`.
  - Cut-off classification: **`cutoff_acc = 93.67%`** (`F1 = 0.8971`); `lane_loss F1 = 0.9922`, `ramp_split_or_toll F1 = 0.9652`.
- **SIL Qualification (`regression-c-v9`, `libpp_lka_elk.dll`, B0 Conformance = PASS)**:
  - **16 Dedicated LKA/ELK Families (`S4–S17`, 954 runs)**: **937 / 954 (`98.22%`)**; **13 / 16 families at 100.0%** (`S4b, S6, S6b, S7, S8, S8b, S8c, S9, S10, S11, S13, S16, S17`), `S5 = 99.19%` (122/123), `S4 = 97.39%` (149/153), `S12 = 76.92%` (40/52) — all 17 in-scope failures are `PP-SWR-032`.
  - **Full `regression-c-v9` Suite (2,085 runs)**: **2,066 / 2,085 (`99.09%`)**.

## Key Files & Checks

- `nn_v2/model.py`: `ELKLKANetV2` PyTorch implementation.
- `c_tcn_planner/pp_planner_lka_elk.c`: Pure C11 zero-malloc LKA/ELK planner integrated with `ELKLKANetV2` weights (`build/planner_win/libpp_lka_elk.dll`).
- `tests/run_internal_lka_elk_benchmark.py`: Run 16 LKA/ELK families or `--all` (full 2,085-run suite).
- `tests/verify_tcn_v2_c11.py`: PyTorch vs C11 numerical parity verification.
