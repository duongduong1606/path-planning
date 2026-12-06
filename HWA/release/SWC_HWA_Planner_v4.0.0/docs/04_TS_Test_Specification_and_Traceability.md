# Step 4 — Test Specification & Requirement-to-Test Traceability (TDD)

- **SWC**: `SWC_HWA_Planner` v4.0.0
- **Test Suites**:
  - **C11 Unit & SWC Verification Harness**: `tests/test_swc_unit_verification.c` (35 assertions across UT-01..UT-08)
  - **PyTorch-to-C11 Parity Test**: `tests/test_hwa_c_parity.py`
  - **Full SIL Regression Suite**: `regression-c-v9` (`2,085` runs across all `PP-SWR-*` requirements)
  - **Closed-Loop Monte Carlo Suite**: `benchmark_realtime_multiseed.py` (`500` worlds = 10 scenarios × 50 seeds)

---

## 1. Unit & SWC Verification Test Cases (Given / When / Then)

| Test ID | Target SWU | Category | Given (Input + State + Params) | When | Expected Output / Behavior (Then) | Linked Req |
|---|---|---|---|---|---|---|
| **UT-01a** | API / Init | Boundary & Invalid | `memory == NULL`, `size < pp_state_size()`, `cfg == NULL`, `wheelbase <= 0`, `width > 2.5 m`, `cg > wheelbase` | `pp_init()` called | Returns `BAD_ARGUMENT` or `BAD_VEHICLE_CONFIG`; `pp_state_size() < 32768`; `pp_version()` non-empty. | HWA-SWR-001, HWA-SWR-012 |
| **UT-01b** | API / Init | Failure Safety | Zeroed (uninitialized) state buffer + valid nominal 40 Hz inputs | `pp_step()` called | `trajectory_sent == false`, `path_status.path_valid == false`. | HWA-SWR-001 (PP-SWR-146) |
| **UT-02a** | SWU-1 | Timeout / Stale | Initialized SWC; `speed.rx_us = t0_us - 100 ms` (`> 60 ms` timeout) | `pp_step()` called | `path_status.path_valid == false`, `active_function == NONE`. | HWA-SWR-002 |
| **UT-02b** | SWU-1 | Invalid Header | Fresh initialized SWC; `function_requests.header.valid == false` | `pp_step()` called | `path_status.path_valid == false`, `active_function == NONE`. | HWA-SWR-002 |
| **UT-02c** | SWU-1 | Invalid Numerics | Fresh initialized SWC; `lines[1..2].c0 = NAN`, `road_edges[0..1].c0 = NAN` | `pp_step()` called | `path_status.path_valid == false`, `active_function == NONE`, no NaN crash. | HWA-SWR-002 |
| **UT-03a** | SWU-2 | State Transition | Warm HWA state + concurrent `HWA=REQ, LKA=REQ, ELK=REQ` with `side=RIGHT` | `pp_step()` called | `active_function == PP_ACTIVE_FUNCTION_ELK` (strict priority `ELK > LKA > HWA`). | HWA-SWR-003 |
| **UT-03b** | SWU-2 | Driver Override | Warm HWA state + `driver_override == true` | `pp_step()` called | `path_valid == true`, `|points[0].pose.y| <= 0.016 m` (attached to ego). | HWA-SWR-010 |
| **UT-03c** | SWU-2 | Boundary Width | Vehicle `width = 2.05 m`, valid lane `width = 2.55 m` (`free_space = 0.25 < 0.30 m`) | `pp_step()` called | `path_status.lane_too_narrow == true`. | HWA-SWR-003 |
| **UT-04a** | SWU-3 | Numerical & Symmetry | Straight centered `obs[34]` (`L1=+1.8, R1=-1.8, v=25, road_edges=0`), 20 ticks | `hwa_tcn_step()` called on 2 instances | Bitwise identical outputs; `|wp5[0]|, |wp5[4]| < 0.05 m`; `log_sigma_y in [-4.5, 2.0]`; `anom_probs in [0, 1]`. | HWA-SWR-004 |
| **UT-04b** | SWU-3 | Back-to-Back Parity | Random & real evaluation tensors fed to PyTorch `HolisticHwaTCN` and C11 `hwa_tcn_predict_raw()` | Compare all 30 raw outputs | Max absolute difference `< 1e-4` (verified `2.86e-6`). | HWA-SWR-004 |
| **UT-05a** | SWU-4 | Nominal Convergence | `d0 = 0.40 m`, `v = 25 m/s`, `lw = 3.6 m`, `tcn_y_wp -> 0` | `neural_cilqr_solve()` | `iters > 0`, `|d[30]| < |d0|`, finite trajectory, `|delta| <= max_wheel_angle`. | HWA-SWR-005 |
| **UT-05b** | SWU-4 | Obstacle Avoidance | Ego `d0 = 0`, adjacent truck on left (`d = +3.3 m, w = 2.5 m`) | `neural_cilqr_solve()` | Nudges right (`-0.75 m < d[15] < 0.0 m`) within lane corridor. | HWA-SWR-005 |
| **UT-06** | SWU-5 | Output Contract | 60 ticks straight highway HWA (`v = 25 m/s`, `lw = 3.6 m`) | `pp_step()` × 60 | 31 pts (`0.1 s` grid), `rear_wheel_angle == 0`, monotonic mod-256 counter, `observed_horizon_s in [0.5, 3.0]`, `|y(3s)| < 0.15 m`. | HWA-SWR-006, HWA-SWR-007 |
| **UT-07b** | SWC | Curve Tracking | 40 ticks curved highway `R = 350 m` (`c2 = 1/700`), `v = 25 m/s` | `pp_step()` × 40 | `path_valid == true` on all 40 ticks. | HWA-SWR-007 |
| **UT-07c** | SWC | Fault Tolerance | Right lane line `R1` transitions to `LOST` on curve | `pp_step()` called | `path_valid == true` using `L1 + remembered_width`. | HWA-SWR-008 |
| **UT-07d** | SWC | Fail-Safe Disengage | Both lines & road edges `LOST` for 120 ticks (`3.0 s > 2.5 s` hold) | `pp_step()` × 120 | Disengages fail-safely: `path_valid == false`, `active_function == NONE`. | HWA-SWR-009 |
| **UT-08** | SWC | Timing & Determinism | 200 ticks dynamic sinusoidal lane on two independent state buffers | `pp_step()` × 200 | Bitwise `memcmp == 0`; single-thread mean `< 10 ms`, WCET `< 25 ms`. | HWA-SWR-011 |

---

## 2. Requirement-to-Test Traceability Matrix

| Req ID | Description | Unit Test(s) | Integration / System Test(s) | Status |
|---|---|---|---|---|
| **HWA-SWR-001** | Init validation & uninit safety | UT-01a, UT-01b | SIL `PP-SWR-146` | VERIFIED |
| **HWA-SWR-002** | Input monitor, timeout, NaN, E2E | UT-02a, UT-02b, UT-02c | SIL Input Fault cases | VERIFIED |
| **HWA-SWR-003** | HFSM priority, latches, narrow lane | UT-03a, UT-03c | SIL `PP-SWR-090/092`, 500-seed ELK/LKA | VERIFIED |
| **HWA-SWR-004** | Holistic TCN-v4 accuracy & symmetry | UT-04a, UT-04b | PyTorch-to-C11 parity (`2.86e-6`) | VERIFIED |
| **HWA-SWR-005** | Nonlinear AL-CILQR dynamics & barriers | UT-05a, UT-05b | SIL `PP-SWR-006`, 500-seed `lcc_truck_pass` | VERIFIED |
| **HWA-SWR-006** | Trajectory output contract & continuity | UT-06 | SIL `PP-SWR-018/102` | VERIFIED |
| **HWA-SWR-007** | Nominal straight & curve highway HWA | UT-06, UT-07b | 500-seed `nominal_highway` (50/50), `nominal_curve` (50/50) | VERIFIED |
| **HWA-SWR-008** | Single-line loss resilience | UT-07c | 500-seed `lcc_line_fault` (50/50) | VERIFIED |
| **HWA-SWR-009** | Both-lines-lost coast & fail-safe disengage | UT-07d | 500-seed `lcc_both_lines_lost` (`0` coll, `0.0 m` excess) | VERIFIED |
| **HWA-SWR-010** | Driver override continuity attachment | UT-03b | SIL override recovery cases | VERIFIED |
| **HWA-SWR-011** | 40 Hz real-time timing & determinism | UT-08 | Single-thread WCET (`1.716 ms < 25 ms`) | VERIFIED |
| **HWA-SWR-012** | State RAM `< 32 KB`, zero malloc | UT-01a | Symbol audit & `pp_state_size() = 23,208 B` | VERIFIED |
| **HWA-SWR-013** | C11 strict static analysis clean | Static Analysis | `evidence/static_analysis.log` (`0` warnings) | VERIFIED |
