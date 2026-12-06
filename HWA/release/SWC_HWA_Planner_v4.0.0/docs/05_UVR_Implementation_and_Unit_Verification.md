# Step 5 — Implementation & Unit Verification Report (UVR)

- **SWC**: `SWC_HWA_Planner` v4.0.0 (`pp_version() = "pp_planner 4.0.0 commit hwa-v4-nano-cilqr-lead-follow calibration hwa-v4-nano-151k"`)
- **Compiler / Toolchain**: GCC 15.2.0 (`x86_64-w64-mingw32`, MSYS2 Rev8), `gcov` 15.2.0, `-std=c11 -O3 -march=native`
- **ASPICE Process**: SWE.4 (Software Unit Verification)

---

## 1. Build Artifacts & Coding Standard / MISRA-C Compliance

### 1.1 Standalone Build Verification
Built cleanly from `include/` and `src/` with zero external relative dependencies via `build.ps1` / `CMakeLists.txt`:
- Shared library: `bin/libpp_hwa_nano_v4_cilqr.dll` (`892,622` bytes)
- Static library: `bin/libpp_hwa_nano_v4_cilqr.a` (`825,148` bytes)
- State RAM (`pp_state_size()`): **`23,208` bytes (`22.66 KB < 32 KB` limit)**
- ROM / Flash weights (`hwa_tcn_weights.c`): **`151,820` `const float` = `593.0 KB`**

### 1.2 Static Analysis & Coding Convention Review
Command executed:
```powershell
gcc -std=c11 -fsyntax-only -Wall -Wextra -Wpedantic -Wstrict-prototypes \
    -DHWA_USE_HOLISTIC_TCN -DTCN_USE_CILQR \
    -Iinclude -Isrc src/pp_planner_hfsm_tcn.c src/hwa_tcn_inference.c src/neural_cilqr_opt.c
```
- **Result**: **0 errors, 0 warnings** (logged in `evidence/static_analysis.log`).
- **Key Embedded / MISRA-C Safety Properties Verified**:
  - Strict ISO C11 (`-std=c11 -Wpedantic`), explicit prototypes (`-Wstrict-prototypes`).
  - **Zero dynamic allocation**: No `malloc`, `calloc`, `realloc`, or `free` in any `src/*.c` or `src/*.h` file.
  - **Zero mutable globals**: 100% re-entrant caller-owned `planner_state_t` (`8`-byte aligned).
  - **Zero file I/O or OS clock calls**: All time comes strictly from `inputs->t0_us`.
  - **Bounded loops & deterministic FP32**: Fixed loop bounds in TCN (`T=80`, `C=52`) and AL-CILQR (`N=30`, bounded outer/inner iterations).
  - *Note*: Formal MISRA-C:2012 Rule checker (e.g., Polyspace / Coverity / PC-lint Plus) is recommended prior to ASIL-B/C production SOP; GCC pedantic + zero-malloc + re-entrancy establishes baseline C-sample readiness.

---

## 2. Unit Test & Back-to-Back Parity Results

### 2.1 C11 Unit & SWC Verification Suite (`tests/test_swc_unit_verification.c`)
- **Pass Rate**: **`35 / 35` PASSED (`100.0%`), `0` FAILED** (full log in `evidence/unit_test_results.txt`).
- **Requirement Coverage (Unit Level)**: `13 / 13` (`100%` of `HWA-SWR-001..013` linked and executed).

| Test Group | Checks | Result | Key Observed Metric |
|---|---|---|---|
| **UT-01** API, Footprint & Init | 9 | PASS | `pp_state_size() = 23,208 B < 32 KB`; uninit `trajectory_sent == false` |
| **UT-02** SWU-1 Input Monitor & Faults | 3 | PASS | Stale speed, invalid requests, NaN lane/edge -> `path_valid == false` |
| **UT-03** SWU-2 HFSM Arbitration | 4 | PASS | `ELK > LKA > HWA`; override `|y0| <= 15 mm`; narrow lane flagged |
| **UT-04** SWU-3 Holistic TCN-v4 Core | 5 | PASS | Bitwise deterministic; straight-center bias `< 0.7 cm` (`< 5 cm` limit) |
| **UT-05** SWU-4 Nonlinear AL-CILQR | 4 | PASS | Converges to center; truck nudge inside lane; steering bounds satisfied |
| **UT-06/07** SWU-5 Contract & Scenarios | 8 | PASS | 31 pts, `0.1 s` grid, `rear_wheel=0`, curve `R=350 m`, single-line & blind disengage |
| **UT-08** Timing & Determinism | 2 | PASS | Bitwise `memcmp == 0`; **mean `1.214 ms`, max (WCET) `1.716 ms`** (budget `25.0 ms`) |

### 2.2 PyTorch-to-C11 Back-to-Back Numerical Parity
- Verified `HolisticHwaTCN` (PyTorch FP32) vs. `hwa_tcn_predict_raw()` (C11 FP32) across all 30 raw output channels:
  - **Max absolute difference**: **`2.86e-06`** (acceptance threshold `< 1.0e-04`) -> **PASS**.
  - **Zero-road-edge straight-center probe**: `wp5 = [+0.0026, +0.0060, +0.0065, +0.0024, -0.0072] m` (`< 0.7 cm` across full `2.5 s` horizon).

---

## 3. Code Coverage Measurement (`gcov -b`)

Measured using `gcc -std=c11 -O0 --coverage` running `tests/test_swc_unit_verification.c` (full output in `evidence/coverage_summary.txt`):

| Source File | SWU Mapping | Lines Executed | Branches Executed | Assessment |
|---|---|---|---|---|
| `src/hwa_tcn_inference.c` | SWU-3 (Neural Core) | **85.21%** (`219 / 257`) | **81.25%** (`130 / 160`) | **>= 80% target met** |
| `src/neural_cilqr_opt.c` | SWU-4 (AL-CILQR) | **92.25%** (`643 / 697`) | **96.13%** (`348 / 362`) | **>= 80% target met** |
| `src/pp_planner_hfsm_tcn.c` | SWU-1 / 2 / 5 | **75.61%** (`1262 / 1669`) | **71.71%** (`1374 / 1916`) | Uncovered branches are rare fault-quarantine & lead-follow paths covered in Step 6 Full SIL |
| `src/pp_lead_follow.h` | SWU-1 (Lead-Follow) | **25.61%** (`73 / 285`) | **31.09%** (`74 / 238`) | Exercised at integration level by 2,085-run SIL & 500-seed `lcc_both_lines_lost` |
| **Total (Unit Harness Only)** | **All SWUs** | **75.55%** (`2197 / 2908`) | — | Core algorithmic SWUs (SWU-3, SWU-4) exceed **85%–92%** |
