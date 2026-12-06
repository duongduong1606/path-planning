# Step 3 — Software Detailed Design (SDD)

- **SWC**: `SWC_HWA_Planner` v4.0.0
- **ASPICE Process**: SWE.3 (Software Detailed Design and Unit Construction)

---

## 1. SWU-1: Input Monitor & Lane / Lead-Follow Fusion

### 1.1 Algorithm & Logic
1. **E2E Input Normalization (`normalized_inputs`)**:
   - Each of the 8 input channels maintains an `input_monitor_t` (`have_seen`, `have_counter`, `last_accepted_rx_us`, `last_counter`) and a cached last-valid message.
   - A newly received message is accepted iff: `present == true`, `header.valid == true`, `(t0_us - rx_us) <= TIMEOUT_US`, `(t0_us - stamp_us) <= MAX_AGE_US`, and modulo-256 counter step `1 <= Δctr <= MAX_DELTA_COUNTER` (after initial sync).
   - Transient single-frame corruption falls back to the cached valid message until the channel timeout expires; expired channels are marked invalid.
2. **Lane Reference Fusion (`pp_follow_resolve_lane` / `build_lane`)**:
   - Validates `L1` (`lines[1]`) and `R1` (`lines[2]`) polynomials (`c0..c3` finite, `confidence >= CONF_EGO (0.50)`, `status != LOST`).
   - **Both measured**: Computes `center = 0.5 * (L1 + R1)`, `width = L1.c0 - R1.c0`, updates `remembered_width`.
   - **Single line lost**: Reconstructs missing boundary via surviving line `± remembered_width` (`inferred = true`).
   - **Both lines lost**:
     - If valid lead target (`target_id`) exists within `pp_lead_follow.h` entry/maintain gates, tracks lead-vehicle history breadcrumb (`follow_hist[]`) up to configured blind distance.
     - Otherwise coasts previous motion-compensated lane up to `T_COAST_US = 1.0 s` (`T_INTEGRITY_HOLD_US = 2.5 s` on integrity quarantine). Beyond limit, sets `lane.valid = false` (fail-safe disengage).
3. **Fault / Invalid-Signal Handling**:
   - All floating-point inputs checked with `isfinite()`. Any NaN/Inf on all lane and road-edge polynomials forces `lane.valid = false`, which forces `path_valid = false` and `active_function = NONE`.

---

## 2. SWU-2: HFSM Arbiter & Intervention Manager

### 2.1 State Machine Diagram

```mermaid
stateDiagram-v2
    [*] --> UNINIT
    UNINIT --> NONE : pp_init() == OK
    NONE --> HWA : path_valid && HWA==REQUEST
    NONE --> LKA : path_valid && LKA==REQUEST && trusted_side
    NONE --> ELK : path_valid && ELK==REQUEST && trusted_side_or_edge
    HWA --> LKA : LKA==REQUEST (higher priority)
    HWA --> ELK : ELK==REQUEST (highest priority)
    LKA --> ELK : ELK==REQUEST (highest priority)
    LKA --> NONE : completion(V_LAT_END, HEADING_END, T_END_HOLD) || !path_valid
    ELK --> NONE : completion || !path_valid
    HWA --> NONE : HWA!=REQUEST || !path_valid
```

### 2.2 Arbitration & Completion Rules
- **Priority**: `ELK > LKA > HWA > NONE`.
- **PP-SWR-092 Entry Gate**: LKA (and non-road-edge ELK) is blocked if the lane line on `request.side` is not trusted (`status == LOST` or low confidence).
- **Completion (`completion`)**: LKA/ELK latches `ACTIVE -> COMPLETED` once ego lateral velocity `|v_lat| <= V_LAT_END (0.10 m/s)`, heading error `<= HEADING_END_RAD (0.5 deg)`, and added lateral acceleration `<= AY_ADD_END (0.20 m/s^2)` are held continuously for `T_END_HOLD_US = 500 ms`.
- **Mode Limits (`mode_limits`)**: Supplies per-mode `(ay_limit, added_limit, jerk_limit)` to SWU-4 and SWU-5.
- **Driver Override**: Sets `override_recovery_until_us = t0_us + 4.0 s` on falling edge; while active, keeps trajectory point 0 attached to ego (`|y0| <= 15 mm`).

---

## 3. SWU-3: Holistic TCN-v4 Neural Inference (`HWA v4-Nano`)

### 3.1 Input Packing (40 Hz)
- **34-dim Ego/Lane Vector (`obs[0..33]`)**:
  - `0..3`: `L1 [c0, c1, c2, c3]`; `4..7`: `R1 [c0, c1, c2, c3]`
  - `8..13`: `L1/R1` confidence, status, line type
  - `14..21`: Left/Right road edge `[c0, c1, c2, conf]`
  - `22..24`: `lane_width`, `lane_width_rate`, `lane_age_s`
  - `25..27`: `ego_dx`, `ego_dy`, `ego_dyaw` over `25 ms` (from `ego_motion` callback)
  - `28..32`: `v_mps`, `yaw_rate_rps`, `accel_y_mps2`, `steering_wheel_angle_rad`, `steering_wheel_rate_rps`
  - `33`: `acc_target_valid` flag
- **12 Role-Tagged Objects (`objs12[12][10]`)**: Surrounding vehicles sorted into fixed semantic slots (`ACC_SLOT = 8`), each with 10 features `(x, y, vx, vy, heading, length, width, exist_prob, rel_lane, valid)`.

### 3.2 Network Architecture (`151,674` FP32 params, `593.0 KB` `.rodata`)
1. **Ego/Lane Temporal Branch**: Input clip + Z-score normalization -> 4-layer causal dilated 1D TCN (`channels = [52, 52, 52, 52]`, `T = 80` steps = `2.0 s` @ 40 Hz, GroupNorm + SiLU).
2. **ACC Lead Temporal Branch**: 3-layer causal dilated 1D TCN (`acc_ch = 20`) over `acc_ring[80][10]`.
3. **Temporal Surrounding Object Encoder**: 4-frame temporal stack (`t, t-2, t-4, t-6` @ 40 Hz) over 12 slots -> per-slot MLP (`obj_emb = 20`) + attention/max-pool fusion.
4. **Fusion Trunk & Multi-Task Heads (`trunk_dim = 112`, `HWA_USE_POLY_RESIDUAL = 0`)**:
   - Trajectory head (8): `wp5[0..4]` (`y` at `0.5..2.5 s`), `y_dot_T`, `y_ddot_T`, `log_sigma_y` (clamped `[-4.5, 2.0]`).
   - Clean Center head (6): `clean_center_y[0..4]` at `x = [0, 10, 20, 35, 50] m`, `clean_lane_width`.
   - Mode head (6): `mode_logits[0..5]` -> `mode_id`.
   - Aux head (4): `desired_offset_m`, `opp_lane_blocked_prob`, `lf_entry_ok_prob`, `lf_maintain_ok_prob`.
   - Anomaly head (6): `anom_probs[0..5]` (sigmoid probabilities).
- **Decoupled Polynomial Residual (`HWA_USE_POLY_RESIDUAL = 0`)**: Prevents raw corrupted camera `c2` from bypassing the neural trunk into `wp5`.
- **Assumptions & Boundary Conditions**: Zero-filled ring buffer at startup (`count < 80`) pads early frames with the oldest valid observation; all activations finite; `HWA_TCN_INFER_PERIOD` defaults to `1` (40 Hz) and may be set to `2` (20 Hz) for ultra-low-power ECUs.

---

## 4. SWU-4: Nonlinear AL-CILQR Trajectory Optimizer

### 4.1 5D Frenet + Actuator-Lag Dynamics (`dt = 0.1 s`, `N = 30` steps = `3.0 s`)
State vector $x_k = [s_k,\; d_k,\; \psi_k,\; \delta_k,\; \delta_{\text{cmd},k}]^T$, control $u_k = \dot{\delta}_{\text{cmd},k}$:
- Longitudinal progress: $s_{k+1} = s_k + v_k \Delta t$
- Lateral Frenet offset: $d_{k+1} = d_k + v_k \sin(\psi_k) \Delta t$
- Relative heading: $\psi_{k+1} = \psi_k + v_k \left(\frac{\tan \delta_k}{L} - \frac{\kappa_{\text{road}}(s_k)\cos\psi_k}{1 - \kappa_{\text{road}}(s_k) d_k}\right)\Delta t$
- First-order EPS actuator lag: $\delta_{k+1} = \delta_k + \frac{\Delta t}{\tau_{\text{act}}}(\delta_{\text{cmd},k} - \delta_k)$
- Commanded wheel angle: $\delta_{\text{cmd},k+1} = \delta_{\text{cmd},k} + u_k \Delta t$

### 4.2 Augmented Lagrangian Constraints & Warm Start
- **Tracking Cost**: Smoothly blends neural `wp5[0..4]` (weighted by inverse variance $\sigma_y^{-2}$ and damped by `anom_probs`) with lane centerline reference, plus yaw, steering, steering-rate, and jerk regularization.
- **Hard Inequality Barriers**:
  - Road/lane corridor `[d_min[k], d_max[k]]` accounting for `0.5 * vehicle_width_m`.
  - Up to `CILQR_MAX_OBJECTS = 8` 2D BEV surrounding obstacles (dynamic longitudinal projection `x + vx * t`).
  - Steering angle `|delta| <= max_wheel_angle_rad`, steering rate `|u| <= max_steering_wheel_rate_rps / steering_ratio`, and lateral acceleration `|v^2 * kappa| <= ay_limit_mps2`.
- **Warm Start (`cilqr_warm_start_t`)**: Shifts previous `u_prev[1..29]` by one step (`dt`) for fast deterministic convergence (`<= 25` outer/inner iterations, zero heap allocation).

---

## 5. SWU-5: Trajectory Stitcher & Safety Output Clamps

1. **Candidate Stitching (`stitch`)**: Projects previous cycle's trajectory into current `BASE_LINK` via `ego_motion` and constrains cycle-to-cycle jump at `t = 0` within `CONTINUITY_D_M (30 mm)`, `CONTINUITY_YAW_RAD (4 mrad)`, and `CONTINUITY_KAPPA (2.4e-4 1/m)`.
2. **Final Safety Clamps**:
   - `enforce_final_steering_rate()` — enforces `max_steering_wheel_rate` across all 31 points.
   - `enforce_final_curvature_continuity()` — prevents step curvature discontinuities.
   - `recover_small_hwa_floor_loss()` — guarantees `PP-SWR-006` sharp-bend preview floor (`aysmax - epsilon`).
3. **ICD Output Packing**: Fills `pp_trajectory_t` (`rear_wheel_angle_rad = 0.0f`, `observed_horizon_s`), `pp_path_status_t` (`lane_too_narrow`, `lateral_limit_reached`), and `pp_lateral_limits_t` (`v_max = sqrt(ay_soft / peak_kappa)`), incrementing modulo-256 counters.
