# Step 6 — Integration & System Verification Report (IVR)

- **SWC Under Test**: `SWC_HWA_Planner` v4.0.0 (`bin/libpp_hwa_nano_v4_cilqr.dll`, `-O3 -march=native`)
- **ASPICE Process**: SWE.5 (Software Integration & Integration Test) & SWE.6 (Software Qualification Test)

---

## 1. Integration Levels Verified

| Level | Scope | Environment | Result |
|---|---|---|---|
| **SWU Integration** | SWU-1 -> SWU-2 -> SWU-3 -> SWU-4 -> SWU-5 dataflow, timing, state coordination | Native C11 Harness (`tests/test_swc_unit_verification.c`) | **35 / 35 PASS (`100%`)** |
| **SWC Verification (SIL)** | All 47 requirement & fault families of `regression-c-v9` (`F01..F23`, `G01`, `S1..S19`) | Closed-Loop SIL (`tests/run_release_sil_smoke.py`, `141` stratified runs) | **136 / 141 PASS (`96.45%`)**, **45 / 47 families 100%** |
| **System Verification (Monte Carlo)** | 10 real-world & fault scenarios × 50 random seeds (`500` worlds) | `realtime_sim` 40 Hz Closed-Loop Physics | **418 / 500 PASS (`83.6%`)**, **6 / 10 scenarios >= 98%** |
| **Timing & Footprint** | Real-time 40 Hz budget (`25.0 ms`), caller-owned RAM (`< 32 KB`) | Single-thread Windows x86-64 (`-O3 -march=native`) | **Mean `1.214 ms`, WCET `1.716 ms`**, RAM **`23,208 B`** |

---

## 2. Stratified All-Family SIL Verification (`regression-c-v9`)

Evidence file: `evidence/sil_stratified_v4_nano.json` (`141` runs across all `47` scenario families, `3` runs/family, `118.5 s` wall time):

- **Overall Pass Rate**: **`136 / 141` (`96.45%`)**
- **100% Passing Families (`45 / 47`)**:
  - All 22 Fault Injection Families (`F01`–`F08`, `F10`–`F23`): **`66 / 66` (`100%`)**
  - General / Geometry (`G01`): **`3 / 3` (`100%`)**
  - Highway, Curve, LKA, ELK, Override, Lead-Follow, Narrow Lane (`S1, S1b, S2, S4, S4b, S5, S6, S6b, S7, S8, S8b, S8c, S9, S10, S11, S12, S13, S14, S15, S16, S17, S19`): **`66 / 66` (`100%`)**
  - **Zero violations** on `PP-SWR-002`, `PP-SWR-004`, `PP-SWR-006`, `PP-SWR-018`, `PP-SWR-090`, `PP-SWR-092`, `PP-SWR-102`, `PP-SWR-146`.
- **Failing Families (`2 / 47`, `5 / 141` runs)**:
  - `S3` (`0/3`): `S3-a-VP-0`, `S3-a-VP-1`, `S3-a-VP-2` -> `PP-SWR-055`, `PP-SWR-056`, `PP-SWR-058`
  - `S3b` (`1/3`): `S3b-a-VP-0`, `S3b-a-VP-1` -> `PP-SWR-056`
  - **Root Cause**: Adjacent big-vehicle (`S3/S3b`) lateral offset in `0–1 s` is more conservative in `v4-Nano` (`use_poly_residual = False`) than the strict `PP-SWR-055/056/058` threshold; logged as **KL-06** in Step 7 for v4.1.0 calibration/retraining.

---

## 3. 500-Seed Closed-Loop System Verification (`realtime_sim`)

Evidence files: `evidence/multiseed_500_v4_nano.json` & `.csv` (`500` worlds = 10 scenarios × 50 seeds, physical `t=0` spawn, `VP-0..VP-5`):

| Scenario | Pass / 50 | Pass Rate | Notes / Root-Cause Classification |
|---|---|---|---|
| `nominal_highway` | **50 / 50** | **100%** | Nominal straight highway centering |
| `nominal_curve` | **50 / 50** | **100%** | Nominal curved highway tracking |
| `lcc_line_fault` | **50 / 50** | **100%** | Single lane-line loss resilience |
| `lka_drift_straight` | **50 / 50** | **100%** | Straight-road LKA drift recovery |
| `lcc_truck_pass` | **49 / 50** | **98%** | Dynamic adjacent heavy-vehicle pass |
| `elk_mixed_45m` | **49 / 50** | **98%** | Mixed ELK road-edge / oncoming intervention |
| `lka_drift_curve` | **44 / 50** | **88%** | 6 fails at low friction `mu = 0.64–0.79` (KL-03) |
| `elk_widening_lane` | **38 / 50** | **76%** | Rapid asymmetric widening gore zone (KL-02) |
| `lcc_both_lines_lost` | **32 / 50** | **64%** | Intentional fail-safe disengage (`0` coll, `0.0 m` excess; KL-04) |
| `lcc_curvature_error` | **6 / 50** | **12%** | Severe camera `c2` sign-flip not yet fused into SWU-1 corridor (KL-01) |
| **TOTAL** | **418 / 500** | **83.6%** | `coll=2`, `inv=18`, `d_max_mean=0.583 m`, `d_rms=0.290 m` |

---

## 4. End-to-End Timing & Determinism Verification

- **Single-thread 200-step benchmark (`-O3 -march=native`)**:
  - Mean step time: **`1.214 ms`** (`4.86%` of 40 Hz `25.0 ms` budget)
  - Worst-case (WCET) step time: **`1.716 ms`** (`6.86%` of 40 Hz `25.0 ms` budget)
- **Bitwise determinism**: Dual-instance `pp_step()` over 200 dynamic ticks -> **`0` byte difference (`memcmp == 0`)**.
- **Interface & state coordination**: All output headers (`trajectory`, `path_status`, `lateral_limits`) verified for monotonic modulo-256 counters, consistent `lateral_limit_reached` flags, and `0.1 s` trajectory grid alignment.
