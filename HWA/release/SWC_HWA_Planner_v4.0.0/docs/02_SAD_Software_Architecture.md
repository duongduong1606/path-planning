# Step 2 — Software Architecture & Interface Design (SAD)

- **SWC**: `SWC_HWA_Planner` v4.0.0
- **Public Header**: `include/pp_planner.h`, `include/pp_types.h`
- **ASPICE Process**: SWE.2 (Software Architectural Design)

---

## 1. SWC External Interface Specification

### 1.1 Public C11 API (`include/pp_planner.h`)

| Function | Signature | Lifecycle / Rate | Description |
|---|---|---|---|
| `pp_state_size` | `size_t pp_state_size(void)` | Startup / Anytime | Returns exact caller-owned RAM size (`23,208` bytes, 8-byte aligned). |
| `pp_init` | `pp_init_result_t pp_init(void *state, size_t state_size, const pp_vehicle_config_t *vehicle_config)` | Once at startup | Zeroes state, validates config, initializes TCN/CILQR/HFSM states, writes `PP_MAGIC`. |
| `pp_step` | `void pp_step(void *state, const pp_planner_inputs_t *inputs, pp_ego_motion_fn ego_motion, void *ego_motion_context, pp_planner_outputs_t *outputs)` | Cyclic **40 Hz (`25 ms`)** | Executes full 5-SWU pipeline at `inputs->t0_us`; fills every field of `outputs`. |
| `pp_version` | `const char *pp_version(void)` | Anytime | Returns R79 Annex 6 3.3.5 build & calibration ID string. |

### 1.2 SWC Inputs (`pp_planner_inputs_t` + `ego_motion` callback)

| Channel | Type | Rate | Timeout (`us`) | Max Age (`us`) | Max `Δcounter` | Coordinate / Notes |
|---|---|---|---|---|---|---|
| `t0_us` | `uint64_t` | 40 Hz | — | — | — | Cycle timestamp `[us]` |
| `lane_model` | `pp_received_lane_model_t` | 20 Hz | `150,000` | `250,000` | `3` | 4 lines (`L2,L1,R1,R2`), 2 road edges, `BASE_LINK` |
| `object_list` | `pp_received_object_list_t` | 20 Hz | `150,000` | `250,000` | `3` | Up to 32 objects, `BASE_LINK` |
| `imu` | `pp_received_imu_signals_t` | 100 Hz | `30,000` | — | — | `yaw_rate_rps`, `accel_x`, `accel_y` |
| `steering` | `pp_received_steering_signals_t` | 100 Hz | `30,000` | — | — | `steering_wheel_angle_rad`, `rate_rps` |
| `speed` | `pp_received_speed_signals_t` | 50 Hz | `60,000` | — | — | `speed_mps`, `direction` |
| `vehicle_state` | `pp_received_vehicle_state_estimate_t` | 50 Hz | `60,000` | `30,000` | `4` | `lateral_velocity`, `variance`, `slip_angle` |
| `function_requests` | `pp_received_function_requests_t` | 40 Hz | `75,000` | `45,000` | `4` | `requests[3]` (HWA, LKA, ELK), `driver_override` |
| `longitudinal_plan` | `pp_received_longitudinal_plan_t` | 40 Hz | `75,000` | `45,000` | `4` | 31 points `(v, a)` on `0.1 s` grid, `target_id` |
| `ego_motion` | `pp_ego_motion_fn` (sync callback) | On-demand | — | `500,000` window | — | True planar motion `(dx, dy, dyaw)` from `t1` to `t2` |

### 1.3 SWC Outputs (`pp_planner_outputs_t`)

| Output | Flag | Type | Rate | Key Fields |
|---|---|---|---|---|
| Trajectory | `trajectory_sent` | `pp_trajectory_t` | 40 Hz | `header`, `points[31]` (`t=0..3s`, pose, `v_lon`, `v_lat`, `a`, `yaw_rate`, `kappa`, `delta_f`, `delta_r=0`), `observed_horizon_s` |
| Path Status | `path_status_sent` | `pp_path_status_t` | 40 Hz | `path_valid`, `active_function`, `lka_phase`, `elk_phase`, `lateral_limit_reached`, `lane_too_narrow` |
| Lateral Limits | `lateral_limits_sent` | `pp_lateral_limits_t` | 40 Hz | `v_max`, `distance` to `kappa_max`, `lateral_limit_reached` |

### 1.4 Internal State (`planner_state_t` = `23,208 B` caller-owned RAM)

- **Lifecycle & Counters**: `magic` (`0x50504C4E`), `vehicle`, `trajectory_counter`, `status_counter`, `limits_counter`.
- **Input Monitors & Caches**: 8 `input_monitor_t` + 8 last-accepted message caches.
- **Lane & Lead-Follow Memory**: `lane`, `remembered_width`, `lane_c0_bias`, `follow_active`, `follow_hist[FOLLOW_HIST_MAX]`, `no_marking_dist_m`, `follow_dist_m`.
- **HFSM & Intervention State**: `active`, `previous_active`, `lka_phase`, `elk_phase`, latches, `stable_since_us`, `override_recovery_until_us`.
- **Neural History Ring Buffers (`hwa_tcn_state_t`)**: `obs_ring[80][34]`, `acc_ring[80][10]`, `surr_ring[8][12][10]`, temporal LPF `filt_d_wp[5]`, `last_out`.
- **CILQR Warm-Start (`cilqr_warm_start_t`)**: `u_prev[30]`, `delta_prev`, `delta_cmd_prev`, `sbend_hold_ticks`.
- **Trajectory Continuity**: `previous` (`pp_trajectory_t`), `previous_t0_us`.

### 1.5 Parameters: Fixed vs. Runtime Calibration

| Category | Parameters | Source / Mutability |
|---|---|---|
| **Fixed Architectural / Physical Constants** | `PP_PLANNER_PERIOD_US = 25000`, `PP_TRAJECTORY_POINTS = 31`, `HWA_HISTORY_STEPS = 80`, `HWA_NUM_OBS = 34`, `HWA_MAX_OBJECTS = 12`, `CILQR_HORIZON_STEPS = 30`, `PP_MAX_VEHICLE_WIDTH_M = 2.5 m`, neural weights (`151,820` `const float` in `.rodata` = `593.0 KB`) | Compile-time `const` / `#define` (immutable in ROM/Flash) |
| **Vehicle-Specific Parameters (Startup)** | `wheelbase`, `rear_axle_to_cg`, `vehicle_width`, `steering_ratio`, `max_wheel_angle`, `max_steering_wheel_rate`, `actuator_delay` | Passed via `pp_vehicle_config_t` at `pp_init()` |
| **Calibration / Tuning Parameters** | `CONF_EGO (0.50)`, `T_COAST_US (1.0 s)`, `T_INTEGRITY_HOLD_US (2.5 s)`, `T_TRUCK_HOLD_US (3.0 s)`, `FREE_SPACE_MIN (0.30 m)`, `GAP_TRUCK_MIN (1.20 m)`, `CONTINUITY_D_M (0.030 m)`, `HWA_TCN_INFER_PERIOD (1 or 2)`, CILQR weights (`Q_d, Q_psi, R_u`, barrier weights) | Calibrated per vehicle platform (see Step 7 Calibration Sheet) |

---

## 2. SWU Decomposition

The SWC is decomposed into **5 independently verifiable Software Units (SWUs)** with strict unidirectional dataflow inside every 40 Hz cycle:

```mermaid
flowchart LR
    IN["pp_planner_inputs_t\n(40 Hz)"] --> SWU1["SWU-1\nInput Monitor &\nLane/Lead-Follow Fusion"]
    SWU1 --> SWU2["SWU-2\nHFSM Arbiter &\nIntervention Manager"]
    SWU1 --> SWU3["SWU-3\nHolistic TCN-v4\nNeural Inference"]
    SWU2 --> SWU4["SWU-4\nNonlinear AL-CILQR\nTrajectory Optimizer"]
    SWU3 --> SWU4
    SWU2 --> SWU5["SWU-5\nTrajectory Stitcher &\nSafety Output Clamps"]
    SWU4 --> SWU5
    SWU5 --> OUT["pp_planner_outputs_t\n(Trajectory, PathStatus, LateralLimits)"]
```

| SWU ID | Name | Source Files | Primary Responsibility | Inputs | Outputs | Rate |
|---|---|---|---|---|---|---|
| **SWU-1** | Input Monitor & Lane Fusion | `src/pp_planner_hfsm_tcn.c`, `src/pp_lead_follow.h` | E2E freshness/counter checks, lane polynomial validation, single-line reconstruction, lead-follow fallback, IMU/curvature sanity. | Raw `pp_planner_inputs_t`, `ego_motion` | Normalized inputs, `lane_reference_t`, `path_valid` | 40 Hz |
| **SWU-2** | HFSM & Intervention Arbiter | `src/pp_planner_hfsm_tcn.c` | Priority arbitration (`ELK > LKA > HWA`), intervention phase & latch management, completion checks, `driver_override` handling, mode limits. | `lane_reference_t`, `function_requests`, `path_valid` | `active_function`, `lka_phase`, `elk_phase`, `(ay_lim, added_lim, jerk_lim)` | 40 Hz |
| **SWU-3** | Holistic TCN-v4 Neural Inference | `src/hwa_tcn_inference.h/.c`, `src/hwa_tcn_weights.h/.c` | 34-dim ego/lane + 12×10 role-tagged object ring-buffer packing and FP32 multi-branch TCN forward pass (`151,674` params). | `obs[34]`, `objs12[12][10]` | `hwa_tcn_output_t` (`wp5`, `clean_center_y`, `mode`, `anom_probs`, `log_sigma_y`) | 40 Hz (or 20 Hz via `INFER_PERIOD=2`) |
| **SWU-4** | Nonlinear AL-CILQR Optimizer | `src/neural_cilqr_opt.h/.c` | 30-step Augmented-Lagrangian iLQR over 5D Frenet + EPS actuator-lag dynamics with neural waypoint reference, corridor & 2D BEV truck barriers. | `neural_cilqr_input_t`, `cilqr_warm_start_t` | `neural_cilqr_output_t` (`s, d, psi, delta, kappa, ay`) | 40 Hz |
| **SWU-5** | Trajectory Stitcher & Safety Output | `src/pp_planner_hfsm_tcn.c` | Candidate selection, cycle-to-cycle stitching (`30 mm / 4 mrad`), steering-rate & curvature continuity clamps, `PP-SWR-006` floor, ICD packing. | Optimal candidate, `previous` trajectory, `lane` | `pp_planner_outputs_t` (`trajectory`, `path_status`, `lateral_limits`) | 40 Hz |
