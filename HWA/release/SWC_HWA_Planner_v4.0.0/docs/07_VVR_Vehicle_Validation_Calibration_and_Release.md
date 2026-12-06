# Step 7 — Vehicle Validation Plan, Calibration Sheet, Known Limitations & Release Evidence

- **SWC**: `SWC_HWA_Planner` v4.0.0 (`HWA v4-Nano` 151k + Nonlinear AL-CILQR + HFSM)
- **Target Maturity**: **C-Sample / Closed-Track & HIL/Vehicle-in-the-Loop Ready**
- **ASPICE Process**: SYS.5 / Release Readiness

---

## 1. Vehicle Validation Test Plan (Controlled Track & Public Highway)

Before road release, the SWC shall be validated in closed proving-ground testing followed by controlled highway trials:

| Test Group | Protocol / Reference | Objective & Pass Criteria |
|---|---|---|
| **VV-01 Straight & Curved Highway Centering** | UN ECE R79 (ACSF-B1) | Smooth lane centering at `60–130 km/h`, `R >= 250 m`; zero oscillation; peak `|ay| <= 3.0 m/s^2`; lateral jerk `<= 2.5 m/s^3`; `d_rms <= 0.15 m`. |
| **VV-02 Adjacent Heavy Vehicle Pass** | Internal Comfort & Safety | Passing a `2.5 m` wide truck in adjacent lane nudges ego `0.15–0.35 m` away from truck while maintaining `>= 0.30 m` margin to opposite boundary. |
| **VV-03 LKA / ELK Interventions** | Euro NCAP LSS (LKA, ELK-Solid, ELK-RoadEdge, ELK-Oncoming) | Timely intervention on `0.2–0.6 m/s` drift; max overshoot within Euro NCAP threshold; clean `ACTIVE -> COMPLETED` latch release (`T_END_HOLD = 0.5 s`). |
| **VV-04 Driver Override & Re-Engagement** | UN ECE R79 5.6.2 | Manual steering override produces zero torque fight; re-engagement after manual lane change exhibits `<= 30 mm` lateral jump and smooth `4.0 s` recovery. |
| **VV-05 Sensor Degradation & Takeover** | ISO 26262 / SOTIF | Single-line drop maintains smooth HWA; prolonged both-lines-lost (`> 2.5 s` / beyond lead-follow limit) triggers clean `path_valid = false` handover request to HMI. |
| **VV-06 Low-Friction Curve Drift (`mu ~ 0.65`)** | Wet Asphalt Proving Ground | Verify LKA/ELK curve recovery respects tire friction envelope without yaw instability. |

> **Regression Rule after Tuning**: Any calibration parameter modified during vehicle tuning MUST be re-verified against:
> 1. `tests/test_swc_unit_verification.c` (`35/35` PASS, `0` regressions)
> 2. Full SIL suite `regression-c-v9` (`2,085` runs)
> 3. 500-seed closed-loop Monte Carlo suite (`benchmark_realtime_multiseed.py`)

---

## 2. Final Calibration Parameter Sheet

### 2.1 Vehicle-Specific Startup Config (`pp_vehicle_config_t`)

| Parameter | Unit | Nominal Reference (`VP-1`) | Valid Range | Notes |
|---|---|---|---|---|
| `wheelbase` | `m` | `2.85` | `> 0.0` | Rear-to-front axle distance |
| `rear_axle_to_cg` | `m` | `1.42` | `(0, wheelbase]` | CG longitudinal offset |
| `vehicle_width` | `m` | `2.05` | `(0, 2.50]` | Including mirrors (QCVN 09:2015) |
| `steering_ratio` | `-` | `15.0` | `> 0.0` | Steering wheel to road wheel ratio |
| `max_wheel_angle` | `rad` | `0.55` | `> 0.0` | Mechanical road-wheel lock |
| `max_steering_wheel_rate` | `rad/s` | `6.0` | `> 0.0` | EPS rate capability |
| `actuator_delay` | `s` | `0.08` | `>= 0.0` | First-order EPS lag `tau_act` |

### 2.2 Runtime / Build Calibration Parameters

| Parameter | Default Value | Tuning Guidance |
|---|---|---|
| `HWA_TCN_INFER_PERIOD` | `1` (40 Hz) | Set to `2` (20 Hz neural + 40 Hz CILQR) on lower-clock ARM Cortex-R52/A53 ECUs to halve neural CPU load. |
| `CONF_EGO` | `0.50` | Minimum lane-line confidence for measured status. |
| `T_COAST_US` / `T_INTEGRITY_HOLD_US` | `1.0 s` / `2.5 s` | Blind coasting and integrity-quarantine hold durations before fail-safe disengage. |
| `T_TRUCK_HOLD_US` | `3.0 s` | Hold timer after passing an adjacent truck to prevent premature snap-back. |
| `FREE_SPACE_MIN` | `0.30 m` | Half-margin threshold triggering `path_status.lane_too_narrow`. |
| `GAP_TRUCK_MIN` | `1.20 m` | Lateral clearance threshold for truck offset activation. |
| `CONTINUITY_D_M / YAW / KAPPA` | `30 mm / 4 mrad / 2.4e-4` | Cycle-to-cycle trajectory stitcher limits (`PP-SWR-102`). |

---

## 3. Known Limitations & Mitigations

| ID | Known Limitation | Root Cause & Current Evidence | Recommended Mitigation |
|---|---|---|---|
| **KL-01** | **Severe Camera Curvature Sign-Flip (`lcc_curvature_error`: `6/50` in 500-seed MC)** | `v4-Nano`'s `clean_center_y` head detects flipped `c2`, but SWU-1/SWU-4 currently build the Frenet corridor and `ay` clamp from raw `lane->center.c[2]`. | Require upstream perception/fusion `c2` plausibility filter, or add a strictly gated IMU-kinematic consistency monitor (`|v*yr - v^2*2*c2|` sustained) in SWU-1 in v4.1.0. |
| **KL-02** | **Asymmetric Widening Lane (`elk_widening_lane`: `38/50` in 500-seed MC)** | Rapid asymmetric boundary expansion causes centerline shift before widening stabilizes. | Retain `anom_probs[2,3]` damping (ablation-verified `+9/50` gain); flag wide ramp/gore zones upstream via map/perception. |
| **KL-03** | **Low-Friction Curve Drift Recovery (`lka_drift_curve`: `44/50` in 500-seed MC)** | 6/50 fails occur at low friction (`mu = 0.64–0.79`) under comfort `added_limit` ceiling. | Couple upstream road-friction estimate (`mu`) to longitudinal speed-limit preview (`v_max`). |
| **KL-04** | **Prolonged Blind Road (`lcc_both_lines_lost`: `32/50` pass, `18/50` safe disengage)** | Intentional fail-safe behavior: beyond `pp_lead_follow.h` blind-distance cap (`<= 70 m`), SWC disengages cleanly (`0` collisions, `0.0 m` lane excess). | Expected behavior per ISO 26262 / R79; vehicle HMI must issue takeover request on `path_valid == false`. |
| **KL-05** | **Formal MISRA-C:2012 Tooling** | Verified with GCC `-std=c11 -Wall -Wextra -Wpedantic -Wstrict-prototypes` (`0` warnings), but commercial MISRA-C:2012 static checker (Polyspace/Coverity) not yet run. | Run commercial MISRA-C:2012 audit prior to ASIL-B/C SOP. |
| **KL-06** | **Adjacent Big-Vehicle Offset (`S3/S3b` SIL: `PP-SWR-055/056/058`, `5/141` runs)** | `v4-Nano` neural `wp5` offset during close-gap (`< 1.2 m`) adjacent truck approach is slightly slower/smaller in `0–1 s` than strict `PP-SWR-055/056/058` bounds (while passing `49/50` in closed-loop `lcc_truck_pass`). | Blend `raw_truck_off` floor in SWU-4/SWU-5 or upweight `S3/S3b` truck-offset samples in v4.1.0. |

---

## 4. Release Evidence & Deliverable Manifest

All build artifacts, test logs, verification reports, and SHA-256 integrity hashes are delivered inside `release/SWC_HWA_Planner_v4.0.0/`:
- `include/` — Public ICD headers (`pp_planner.h`, `pp_types.h`)
- `src/` — Standalone C11 sources (`pp_planner_hfsm_tcn.c`, `hwa_tcn_inference.h/.c`, `hwa_tcn_weights.h/.c`, `neural_cilqr_opt.h/.c`, `pp_lead_follow.h`)
- `bin/` — Prebuilt `libpp_hwa_nano_v4_cilqr.dll` & `libpp_hwa_nano_v4_cilqr.a`
- `tests/` — Standalone C11 Unit & SWC Verification harness (`test_swc_unit_verification.c`) & stratified SIL runner (`run_release_sil_smoke.py`)
- `docs/` — Full 7-Step V-Model Engineering Package (`01_SRS` through `07_VVR`)
- `evidence/` — Raw static analysis log, unit test log, `gcov` coverage report, Stratified all-family SIL JSON (`sil_stratified_v4_nano.json`, `141` runs across `47` families), 500-seed Monte Carlo CSV/JSON
- `MANIFEST.sha256` — Cryptographic SHA-256 checksums for every delivered file
