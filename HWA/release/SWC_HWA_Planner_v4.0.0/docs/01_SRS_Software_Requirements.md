# Step 1 — Software Requirements Specification (SRS)

- **SWC Name**: `SWC_HWA_Planner` (Highway Assist / Lane Centering Control + LKA/ELK Lateral Path Planner)
- **Version**: `4.0.0` (`HWA v4-Nano` 151,674-param Holistic TCN + Nonlinear AL-CILQR + Deterministic HFSM)
- **Reference Standards**: UN ECE R79 (Annex 6), QCVN 09:2015/BGTVT, Internal ICD Sections 4–6 (`pp_planner.h`, `pp_types.h`), ASPICE SWE.1
- **Execution Environment**: Pure C11 (`-std=c11`), FP32, zero dynamic memory allocation (`no malloc/free`), no file I/O, no system clock reads, no mutable globals.

---

## 1. Mission & Responsibility of the SWC

`SWC_HWA_Planner` computes a kinematically feasible, smooth, and safety-bounded 3.0-second lateral trajectory (`31` points at `0.1 s` step) at **40 Hz (`25 ms` cycle)** in the vehicle `BASE_LINK` coordinate frame (rear-axle center, `x` forward, `y` left, `z` up).

Its core responsibilities are:
1. **Highway Lane Centering (HWA / LCC)**: Maintain smooth lateral centering on straight and curved highways, dynamically nudging away from adjacent heavy vehicles (trucks) while staying inside legal lane boundaries.
2. **Safety Interventions (LKA / ELK)**: Arbitrate and execute higher-priority Lane Keeping Assist (LKA) and Emergency Lane Keeping (ELK — solid line, road edge, oncoming, overtaking) interventions with latched completion logic.
3. **Sensor Fault & Anomaly Resilience**: Detect and gracefully handle single-line loss, prolonged both-lines-lost (lead-follow / coasting / fail-safe disengage), input timeouts, E2E counter jumps, NaN/Inf corruption, and asymmetric lane widening.
4. **Lateral Speed Limiting**: Publish previewed curve speed limits (`pp_lateral_limits_t`) and `lateral_limit_reached` status to longitudinal control.

---

## 2. Software Requirements & Acceptance Criteria

### 2.1 Functional Requirements

| Req ID | Ref | Requirement Statement | Acceptance Criteria |
|---|---|---|---|
| **HWA-SWR-001** | PP-SWR-146 | `pp_init()` shall validate non-NULL state buffer (`>= pp_state_size()`), non-NULL `pp_vehicle_config_t`, positive kinematic dimensions, `vehicle_width <= 2.50 m`, and `rear_axle_to_cg <= wheelbase`. Until `pp_init()` returns `PP_INIT_RESULT_OK`, `pp_step()` shall never set `trajectory_sent = true`. | Rejects all invalid init args with exact `pp_init_result_t`; uninitialized `pp_step()` outputs `trajectory_sent == false`, `path_valid == false`. |
| **HWA-SWR-002** | ICD 4, 5.1–5.7 | `pp_step()` shall monitor freshness (`rx_us` timeout), E2E counter delta (`<= MAX_DELTA_COUNTER` mod 256), `header.valid`, and numeric finiteness (`isfinite`) for all 8 input channels (`lane_model`, `object_list`, `imu`, `steering`, `speed`, `vehicle_state`, `function_requests`, `longitudinal_plan`). | Stale speed (`> 60 ms`), invalid `function_requests`, or total NaN lane/road-edge input results in `path_valid == false`, `active_function == NONE`, zero NaN in outputs. |
| **HWA-SWR-003** | ICD 5.6, PP-SWR-092 | HFSM arbitration shall enforce strict priority `ELK > LKA > HWA > NONE`. LKA/ELK shall latch until completion criteria (`V_LAT_END`, `HEADING_END_RAD`, `T_END_HOLD_US`) or cancel/override. `lane_too_narrow` shall be flagged whenever `0.5 * (lane_width - vehicle_width) < 0.30 m`. | Concurrent ELK+LKA+HWA request selects `ELK`; narrow lane (`2.55 m` vs `2.05 m` vehicle) sets `lane_too_narrow == true`. |
| **HWA-SWR-004** | Design Intent | The embedded Holistic TCN (`HWA v4-Nano`, 151,674 params) shall predict 5-horizon lateral waypoints `wp5[0..4]` (`0.5..2.5 s`), `y_dot_T`, `y_ddot_T`, uncertainty `log_sigma_y`, `clean_center_y[5]`, `mode_logits[6]`, and `anom_probs[6]` deterministically in C11 FP32. | C11 vs PyTorch max abs diff `< 1e-4` (achieved `2.86e-6`); straight-center zero-road-edge bias `< 0.05 m` (achieved `< 0.008 m`); `log_sigma_y in [-4.5, 2.0]`; `anom_probs in [0, 1]`. |
| **HWA-SWR-005** | PP-SWR-006 | The nonlinear AL-CILQR optimizer shall compute a dynamically feasible 5D Frenet + actuator-lag trajectory respecting vehicle width clearance, `max_wheel_angle`, `max_steering_wheel_rate`, lateral acceleration `ay_limit`, jerk limit, and sharp-bend preview floor (`aysmax - epsilon`). | Trajectory finite; `|delta| <= max_wheel_angle`; converges toward lane center; nudges away from adjacent truck while staying inside lane; `0` sharp-bend `PP-SWR-006` violations. |
| **HWA-SWR-006** | ICD 6.1–6.3, PP-SWR-018, PP-SWR-102 | Every valid cycle shall output 31 trajectory points (`t = 0.0..3.0 s`, `dt = 0.1 s`), `rear_wheel_angle_rad == 0`, monotonic modulo-256 counters, cycle-to-cycle stitching continuity (`<= 30 mm`, `<= 4 mrad`, `<= 2.4e-4 1/m`), and `observed_horizon_s in [0, 3.0]`. | All 31 points satisfy time grid, `rear_wheel_angle == 0`, monotonic counter, finite pose/curvature, and continuity bounds. |
| **HWA-SWR-007** | Functional | Under nominal straight and curved (`R >= 250 m`) highway driving, HWA shall maintain `path_valid == true` and keep ego centered within lane boundaries without collision. | 100% pass on `nominal_highway` (50/50) and `nominal_curve` (50/50) in 500-seed closed-loop Monte Carlo. |

### 2.2 Abnormal & Fault-Handling Requirements

| Req ID | Abnormal Condition | Required SWC Behavior | Acceptance Criteria |
|---|---|---|---|
| **HWA-SWR-008** | Single lane line lost (`L1` or `R1` `LOST`) | Reconstruct missing boundary using surviving line + `remembered_width`; maintain smooth HWA without step jump. | `path_valid == true`; 100% pass on `lcc_line_fault` (50/50). |
| **HWA-SWR-009** | Both lane lines lost | Engage lead-follow (`pp_lead_follow.h`) if valid lead target exists, or coast up to `T_COAST_US` (`1.0 s`) / integrity hold (`2.5 s`). Beyond blind distance/time limits, disengage fail-safely (`path_valid = false`, `active_function = NONE`). | Zero collisions and `0.0 m` lane excess during blind disengage; clean disengage after `> 2.5 s` total loss. |
| **HWA-SWR-010** | Driver override (`driver_override == true`) | Preserve stitched trajectory continuity while translating `points[0].pose.y` within `[-0.015, +0.015] m` of ego to prevent re-engagement jerk after manual lane change. | `|points[0].pose.y| <= 0.016 m` during override; smooth post-override recovery window (`4.0 s`). |

### 2.3 Performance, Timing, Footprint & Safety Requirements

| Req ID | Category | Requirement Statement | Acceptance Criteria |
|---|---|---|---|
| **HWA-SWR-011** | Timing / Determinism | `pp_step()` shall execute deterministically (bitwise identical outputs for identical inputs/states) within the 40 Hz real-time budget (`25.0 ms`), targeting mean `< 5.0 ms` and WCET `< 15.0 ms` on single-thread x86-64. | Bitwise `memcmp == 0` across dual instances; measured single-thread mean `1.214 ms`, max `1.716 ms`. |
| **HWA-SWR-012** | Memory / Safety | Caller-owned state size `pp_state_size()` shall be `< 32,768 bytes` (`32 KB`), aligned to `8 bytes`, with `0` heap allocations (`malloc`/`calloc`/`realloc`/`free`) inside the SWC. | `pp_state_size() == 23,208 B` (`22.66 KB < 32 KB`); zero heap symbols in `src/`. |
| **HWA-SWR-013** | Static Quality | SWC C11 source files shall compile cleanly under `-std=c11 -Wall -Wextra -Wpedantic -Wstrict-prototypes` with zero warnings and zero errors. | `0` warnings, `0` errors logged in `evidence/static_analysis.log`. |
