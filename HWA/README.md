# HWA — Dedicated 40 Hz Holistic Neural + CILQR Highway Assist Planner

Dedicated 40 Hz (`T = 80 = 2.0 s`) Highway Assist (`HWA`) branch combining a multi-task **Holistic HWA TCN** (`Holistic v2`, `Nano v3`, and production **`Nano v4` — 151,674 params**) with a nonlinear 5D **Augmented Lagrangian Constrained iLQR (`AL-CILQR`)** solver, deterministic HFSM arbitration, and shared Lead-Follow fallback (`common_planner/pp_lead_follow.h`).

## Summary

- **Dataset (`unified_hwa`)** — **9,094 segments** (**51.98M frames @ 40 Hz**, **5,680,631 anchors**, `0` NaN/Inf) across `comma2k19` (2,009), `nuPlan` 4 cities (5,393), `procedural_hwa` (1,620), and `benchmark_hwa` (72).
- **Architecture (`models/holistic_hwa_tcn.py`)** — 40 Hz causal stem (`80 → 40`), 4 Gated Dilated TCN blocks (`d = [1, 2, 4, 8]`), 40 Hz current-state skip, **ACC Target Breadcrumb Encoder**, **Role-Tagged Surround Object Encoder** (`Left [0:4] / Right [4:8] / Front [8:12]`), and 30 multi-task outputs (5 waypoints + uncertainty, clean centerline, 6-class LCC mode, auxiliary offsets/gates, and 6 anomaly logits).
- **Model Progression**:
  - **`HWA Holistic v2 (Full)`**: Offline `wp_mae = 0.0793 m`, `FDE = 0.1707 m`, `mode_acc = 98.43%`, `ay_smooth = 2.7972` (smoothest), `Obj Noise Drift = 0.0336 m`, C11 latency `463.7 µs` mean / `661.9 µs` p99.
  - **`HWA Nano v3 (Distill)`**: Offline `wp_mae = 0.0905 m`, `mode_acc = 98.37%`, C11 latency `235.4 µs` mean / `432.8 µs` p99 (`~2×` faster).
  - **`HWA Nano v4 (Production SWC v4.0.0 / v4.1.0-opt)`**: `151,674` params distilled with `v11` KD + symmetry & synthetic fault augmentation; packaged as standalone C11 **`release/SWC_HWA_Planner_v4.0.0/`** with full V-Model ASPICE docs (`01_SRS`–`09_Hardware_Benchmark`).
- **Production Verification (`SWC_HWA_Planner v4.0.0` & `v4.1.0-opt`)**:
  - **C11 Unit & SWC Verification**: **35 / 35 PASS (`100%`)**, `0` compiler warnings (`-Wall -Wextra -Wpedantic`), bitwise deterministic (`memcmp == 0`), `0 B` heap / `.data` / `.bss`.
  - **Stratified All-Family SIL (`regression-c-v9`, 141 runs / 47 families)**: **136 / 141 (`96.45%`)**, **45 / 47 families 100%** (identical for FP32 & INT8).
  - **500-Seed Closed-Loop Monte Carlo (`realtime_sim`)**: **418 / 500 (`83.6%`)** FP32 and **420 / 500 (`84.0%`)** INT8 (`6/10` scenarios `≥ 98%`).
  - **Hardware Benchmark & ECU Projection (`v4.1.0-opt`)**:
    - Host (`-O3` Portable): **`441.6 µs`** mean / **`1,107.9 µs`** cold WCET (**`2.99×`** faster than `v4.0.0` baseline `1,319.5 µs`), **`54.35 KB`** total RAM (`22.66 KB` state + `31.69 KB` static stack).
    - **NVIDIA DRIVE Orin-N/X (1× Cortex-A78AE @ 2.0 GHz)**: **`1.28 ms`** nominal / **`3.35 ms`** conservative WCET (**`5.1% / 13.4%`** CPU @ 40 Hz, `0%` GPU) — **PASS**.
    - **TI TDA4VM (1× Cortex-A72 @ 2.0 GHz)**: **`1.66 ms`** nominal / **`4.36 ms`** WCET (**`6.6% / 17.4%`** CPU) — **PASS**.
    - **INT8 Quantization (`-DHWA_WEIGHTS_INT8=1`)**: Weights `.rodata` compressed **`3.67×`** (`593.1 KB → 161.6 KB`, fits L2 cache), cold WCET **`913.4 µs`**, `0%` SIL pass-rate drop.

## Key Files

- `models/holistic_hwa_tcn.py`, `train_hwa_tcn.py`, `train_hwa_distill.py`: PyTorch training & knowledge distillation.
- `export_hwa_c_tcn.py`, `c_tcn_planner/`: Pure C11 inference, weights, AL-CILQR, and HFSM integration.
- `release/SWC_HWA_Planner_v4.0.0/`: Standalone production release package (`CMakeLists.txt`, `build.ps1`, `bin/`, `docs/01..09`, `evidence/`, `benchmark/`, `tools/quantize_weights_int8.py`, `MANIFEST.sha256`).
- `tests/benchmark_hwa_internal.py`: Internal 5-pillar & targeted SIL benchmark runner.
