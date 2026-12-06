"""Realistic 40 Hz (T=80) Procedural Departure, VN Road-Anomaly & Mixed-Traffic Generator.

Directly solves both core problems for Unified LKA/ELK:
  Problem 1 — Dense Lane Departure & Recovery Coverage:
    - Slow / medium / aggressive ELK drifts (0.15..1.50 m/s)
    - Curve outward drift & curve inward drift on R = 75..1000 m & S-bends
    - Smooth closed-loop recovery crossing exact cut-off zone (|d| < 0.10 m, |v_lat| < 0.15 m/s)
    - Negative samples (gentle in-lane weaving) to prevent false activation

  Problem 2 — Vietnam Road Geometry, Perception Faults & Mixed Traffic:
    - Dynamic lane width change (narrowing 3.7->2.6 m, widening 3.2->4.8 m)
    - Toll plaza fan-out (rapid widening + fading markings + concrete island barriers)
    - Highway exit/merge ramp (diverging single boundary / gore area)
    - Road-edge outward jump (+0.35..+1.50 m step/drift)
    - Partial & full lane loss (0.3..2.2 s) + confidence decay + ghost snap
    - Vietnam mixed traffic (2..6 weaving motorbikes + wide trucks/cars + oncoming + barriers)
    - Exact 20 Hz ZOH perception + `lane_age_s` paired with native 40 Hz chassis/ego-motion
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np

from data_pipeline.schema_v2 import (
    CLEAN_CENTER_X_M,
    CUTOFF_ABS_D_M,
    CUTOFF_ABS_VLAT_MPS,
    DEFAULT_DATA_ROOT,
    DT_S,
    HISTORY_STEPS,
    MAX_OBJECTS,
    NUM_GT_FEATURES,
    NUM_OBS_FEATURES,
    OBJ_CLASS_BARRIER_CONE,
    OBJ_CLASS_CAR,
    OBJ_CLASS_MOTO_BIKE,
    OBJ_CLASS_TRUCK_BUS,
    OBJ_FEATURES,
    OBS_IDX,
    SCENARIO_BUCKETS,
    pack_objects_grouped,
    write_segment_h5,
)
from data_pipeline.vehicle_kinematics_sim import (
    DynamicBicycle40Hz,
    VehicleParams,
    VehicleState,
    lane_center_cubic_in_ego,
)


def _load_calibration(data_root: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    noise_path = data_root / "calibration" / "comma2k19_noise_profile.json"
    anom_path = data_root / "calibration" / "vn_anomaly_profiles.json"
    noise = json.loads(noise_path.read_text(encoding="utf-8")) if noise_path.exists() else {}
    anom = json.loads(anom_path.read_text(encoding="utf-8")) if anom_path.exists() else {}
    return noise, anom


class RoadProfile:
    """Continuous clothoid / S-bend / variable-width road geometry parameterized by arc-length s."""

    def __init__(self, scenario: str, rng: np.random.Generator) -> None:
        self.scenario = scenario
        self.base_width = float(rng.uniform(2.85, 3.85))
        if scenario == "sharp_curve_sbend":
            self.base_width = float(rng.uniform(2.75, 3.50))

        # Curvature profile: piecewise smooth kappa(s)
        self.s_curve_start = float(rng.uniform(25.0, 65.0))
        self.s_ramp_len = float(rng.uniform(25.0, 55.0))
        self.s_flip = self.s_curve_start + float(rng.uniform(60.0, 120.0))
        sign = float(rng.choice([-1.0, 1.0]))

        if scenario == "sharp_curve_sbend":
            r_curve = float(rng.uniform(75.0, 320.0))
            self.k1 = sign / r_curve
            self.is_sbend = bool(rng.random() < 0.50)
            self.k2 = -sign / float(rng.uniform(90.0, 350.0)) if self.is_sbend else self.k1
        elif scenario in ("departure_recovery", "road_edge_jump"):
            if rng.random() < 0.65:
                r_curve = float(rng.uniform(140.0, 800.0))
                self.k1 = sign / r_curve
            else:
                self.k1 = 0.0
            self.is_sbend = bool(rng.random() < 0.25)
            self.k2 = -0.8 * self.k1 if self.is_sbend else self.k1
        else:
            self.k1 = sign / float(rng.uniform(250.0, 1500.0)) if rng.random() < 0.55 else 0.0
            self.is_sbend = False
            self.k2 = self.k1

        # Road-edge nominal clearance beyond lane markings
        self.left_edge_gap = float(rng.uniform(0.30, 1.10))
        self.right_edge_gap = float(rng.uniform(0.30, 1.10))

        # Dynamic width / toll / ramp parameters
        self.anom_subtype = "none"
        self.s_anom_start = float(rng.uniform(45.0, 95.0))
        self.anom_len = float(rng.uniform(40.0, 95.0))
        self.anom_side = float(rng.choice([-1.0, 1.0]))  # +1 left, -1 right
        self.width_target = self.base_width
        self.ramp_diverge_c1 = 0.0

        if scenario == "width_change_ramp_toll":
            self.anom_subtype = str(rng.choice(["funnel_narrow", "urban_widen", "toll_fanout", "highway_ramp"]))
            if self.anom_subtype == "funnel_narrow":
                self.base_width = float(rng.uniform(3.45, 3.85))
                self.width_target = float(rng.uniform(2.60, 2.95))
            elif self.anom_subtype == "urban_widen":
                self.base_width = float(rng.uniform(2.90, 3.30))
                self.width_target = float(rng.uniform(4.20, 4.80))
            elif self.anom_subtype == "toll_fanout":
                self.width_target = float(rng.uniform(5.80, 9.00))
            elif self.anom_subtype == "highway_ramp":
                self.ramp_diverge_c1 = float(rng.uniform(0.045, 0.125))

    def eval_kappa(self, s: float) -> tuple[float, float]:
        """Return (kappa(s), dkappa_ds(s))."""
        if s < self.s_curve_start:
            return 0.0, 0.0
        if s < self.s_curve_start + self.s_ramp_len:
            u = (s - self.s_curve_start) / self.s_ramp_len
            k = self.k1 * (3 * u * u - 2 * u * u * u)
            dk = self.k1 * (6 * u - 6 * u * u) / self.s_ramp_len
            return k, dk
        if not self.is_sbend or s < self.s_flip:
            return self.k1, 0.0
        if s < self.s_flip + self.s_ramp_len:
            u = (s - self.s_flip) / self.s_ramp_len
            k = self.k1 + (self.k2 - self.k1) * (3 * u * u - 2 * u * u * u)
            dk = (self.k2 - self.k1) * (6 * u - 6 * u * u) / self.s_ramp_len
            return k, dk
        return self.k2, 0.0

    def eval_width_and_obs_distortion(self, s: float) -> tuple[float, float, float, float, float]:
        """Return (true_width, obs_left_dc0, obs_left_dc1, obs_right_dc0, obs_right_dc1)."""
        if self.anom_subtype == "none" or s < self.s_anom_start:
            return self.base_width, 0.0, 0.0, 0.0, 0.0
        u = float(np.clip((s - self.s_anom_start) / self.anom_len, 0.0, 1.0))
        smooth_u = 3 * u * u - 2 * u * u * u
        if self.anom_subtype in ("funnel_narrow", "urban_widen"):
            w = self.base_width + (self.width_target - self.base_width) * smooth_u
            dw_ds = (self.width_target - self.base_width) * (6 * u - 6 * u * u) / self.anom_len
            return w, 0.0, 0.5 * dw_ds, 0.0, -0.5 * dw_ds
        if self.anom_subtype == "toll_fanout":
            # True ego lane stays ~3.5 m, but painted outer/guide lines fan out rapidly
            extra = (self.width_target - self.base_width) * smooth_u
            dextra = (self.width_target - self.base_width) * (6 * u - 6 * u * u) / self.anom_len
            return self.base_width, 0.5 * extra, 0.5 * dextra, -0.5 * extra, -0.5 * dextra
        if self.anom_subtype == "highway_ramp":
            # One side diverges linearly as exit/merge gore area while true lane continues smoothly
            ramp_off = self.ramp_diverge_c1 * (s - self.s_anom_start)
            ramp_off = min(ramp_off, 3.8)
            if self.anom_side > 0:
                return self.base_width, ramp_off, self.ramp_diverge_c1, 0.0, 0.0
            return self.base_width, 0.0, 0.0, -ramp_off, -self.ramp_diverge_c1
        return self.base_width, 0.0, 0.0, 0.0, 0.0


class TrafficActor:
    """Dynamic road user (motorbike, car, truck, oncoming vehicle, or barrier) in Frenet coords."""

    def __init__(
        self,
        s_rel: float,
        d_base: float,
        vx_abs: float,
        length: float,
        width: float,
        class_id: int,
        weave_amp: float = 0.0,
        weave_freq: float = 0.0,
        weave_phase: float = 0.0,
        cut_in_rate: float = 0.0,
    ) -> None:
        self.s_rel = s_rel
        self.d_base = d_base
        self.d = d_base
        self.vy = 0.0
        self.vx_abs = vx_abs
        self.length = length
        self.width = width
        self.class_id = class_id
        self.weave_amp = weave_amp
        self.weave_freq = weave_freq
        self.weave_phase = weave_phase
        self.cut_in_rate = cut_in_rate

    def step(self, ego_vx: float, t_s: float, dt: float) -> None:
        self.s_rel += (self.vx_abs - ego_vx) * dt
        prev_d = self.d
        self.d = self.d_base + self.weave_amp * math.sin(2.0 * math.pi * self.weave_freq * t_s + self.weave_phase)
        if abs(self.cut_in_rate) > 1e-4 and -5.0 <= self.s_rel <= 22.0:
            self.d_base += self.cut_in_rate * dt
            self.d_base = float(np.clip(self.d_base, -4.5, 4.5))
        self.vy = (self.d - prev_d) / max(dt, 1e-3)


def _spawn_vn_traffic(
    scenario: str, ego_vx: float, lane_w: float, rng: np.random.Generator
) -> list[TrafficActor]:
    actors: list[TrafficActor] = []
    half_w = 0.5 * lane_w

    # Always spawn some background traffic on mixed_motorbike_squeeze, and 45% on other scenarios
    if scenario != "mixed_motorbike_squeeze" and rng.random() > 0.45:
        return actors

    # 1. Vietnam motorbike cluster (2..6 bikes weaving near right or left lane boundary)
    if scenario == "mixed_motorbike_squeeze" or rng.random() < 0.65:
        n_motos = int(rng.integers(2, 7)) if scenario == "mixed_motorbike_squeeze" else int(rng.integers(1, 4))
        moto_side = float(rng.choice([-1.0, 1.0], p=[0.70, 0.30]))  # right side more common in VN
        for m in range(n_motos):
            d_m = moto_side * (half_w + float(rng.uniform(-0.35, 1.15)))
            actors.append(TrafficActor(
                s_rel=float(rng.uniform(-8.0, 35.0)),
                d_base=d_m,
                vx_abs=max(4.0, ego_vx + float(rng.uniform(-7.0, 3.0))),
                length=float(rng.uniform(1.80, 2.15)),
                width=float(rng.uniform(0.65, 0.85)),
                class_id=OBJ_CLASS_MOTO_BIKE,
                weave_amp=float(rng.uniform(0.12, 0.42)),
                weave_freq=float(rng.uniform(0.25, 0.65)),
                weave_phase=float(rng.uniform(0.0, 2.0 * math.pi)),
                cut_in_rate=-moto_side * float(rng.uniform(0.0, 0.35)) if (m == 0 and rng.random() < 0.4) else 0.0,
            ))

    # 2. Adjacent car / wide truck / oncoming vehicle
    if rng.random() < 0.75:
        side = float(rng.choice([-1.0, 1.0]))
        is_truck = bool(rng.random() < 0.45)
        is_oncoming = bool(side > 0 and rng.random() < 0.30)  # oncoming on left in right-hand traffic
        w_veh = float(rng.uniform(2.35, 2.58)) if is_truck else float(rng.uniform(1.80, 2.05))
        l_veh = float(rng.uniform(8.0, 13.5)) if is_truck else float(rng.uniform(4.2, 5.1))
        vx_veh = -float(rng.uniform(10.0, 22.0)) if is_oncoming else max(5.0, ego_vx + float(rng.uniform(-5.0, 4.0)))
        s_init = float(rng.uniform(35.0, 75.0)) if is_oncoming else float(rng.uniform(-12.0, 28.0))
        d_veh = side * (half_w + 0.5 * w_veh + float(rng.uniform(0.10, 0.90)))
        actors.append(TrafficActor(
            s_rel=s_init,
            d_base=d_veh,
            vx_abs=vx_veh,
            length=l_veh,
            width=w_veh,
            class_id=OBJ_CLASS_TRUCK_BUS if is_truck else OBJ_CLASS_CAR,
        ))

    # 3. Toll island / construction barriers or cones
    if scenario == "width_change_ramp_toll" or (scenario == "mixed_motorbike_squeeze" and rng.random() < 0.30):
        b_side = float(rng.choice([-1.0, 1.0]))
        for k in range(3):
            actors.append(TrafficActor(
                s_rel=float(rng.uniform(25.0, 55.0)) + k * 5.0,
                d_base=b_side * (half_w + float(rng.uniform(0.15, 0.65))),
                vx_abs=0.0,
                length=1.2,
                width=0.6,
                class_id=OBJ_CLASS_BARRIER_CONE,
            ))

    return actors


def generate_episode(
    ep_id: int,
    scenario: str,
    split: str,
    out_dir: Path,
    rng: np.random.Generator,
    noise_cal: dict[str, Any],
) -> dict[str, Any]:
    """Simulate one 40 Hz closed-loop episode (360..480 ticks = 9..12 s) and write HDF5 v2."""
    n40 = int(rng.integers(360, 481))
    vparams = VehicleParams.sample_random(rng)
    sim = DynamicBicycle40Hz(vparams)
    road = RoadProfile(scenario, rng)

    # Speed distribution per scenario
    if scenario == "sharp_curve_sbend":
        vx = float(rng.uniform(10.0, 24.0))
    elif scenario == "width_change_ramp_toll" and road.anom_subtype == "toll_fanout":
        vx = float(rng.uniform(8.0, 18.0))
    elif scenario == "mixed_motorbike_squeeze":
        vx = float(rng.uniform(8.0, 22.0))
    else:
        vx = float(rng.uniform(12.0, 34.0))

    # Initial state
    st = VehicleState(
        s=0.0,
        d=float(rng.uniform(-0.25, 0.25)),
        psi=float(rng.uniform(-0.015, 0.015)),
        vx=vx,
    )

    # Departure & Recovery profile (Problem 1!)
    drift_start_t = float(rng.uniform(2.2, 4.0))
    drift_dur_t = float(rng.uniform(1.2, 2.6))
    drift_side = float(rng.choice([-1.0, 1.0]))
    if scenario == "departure_recovery":
        # Full spectrum: slow (0.20), medium (0.55), aggressive ELK (1.15 m/s)
        drift_target_vlat = drift_side * float(rng.uniform(0.20, 1.35))
        max_drift_d = 0.5 * road.base_width - 0.5 * vparams.vehicle_width_m + float(rng.uniform(-0.05, 0.45))
    elif scenario in ("road_edge_jump", "lane_loss_ghost", "width_change_ramp_toll", "mixed_motorbike_squeeze"):
        # 65% also drift so TCN learns simultaneous departure + fault handling!
        if rng.random() < 0.65:
            drift_target_vlat = drift_side * float(rng.uniform(0.25, 0.95))
            max_drift_d = 0.5 * road.base_width - 0.5 * vparams.vehicle_width_m + 0.25
        else:
            drift_target_vlat = 0.0
            max_drift_d = 0.25
    elif scenario == "sharp_curve_sbend":
        # Outward or inward curve drift
        drift_target_vlat = drift_side * float(rng.uniform(0.25, 0.90))
        max_drift_d = 0.5 * road.base_width - 0.5 * vparams.vehicle_width_m + 0.30
    else:
        # clean_cruise: gentle in-lane weaving only
        drift_target_vlat = 0.0
        max_drift_d = 0.22

    weave_amp = float(rng.uniform(0.05, 0.20)) if scenario == "clean_cruise" else 0.0
    weave_freq = float(rng.uniform(0.15, 0.35))

    # Perception fault schedule (Problem 2!)
    ss = noise_cal.get("steady_state_jitter", {})
    sig_c0 = float(ss.get("c0_std_m_median", 0.045)) * float(rng.uniform(0.7, 1.8))
    sig_c1 = float(ss.get("c1_std_rad_median", 0.0045)) * float(rng.uniform(0.7, 1.8))
    sig_c2 = float(ss.get("c2_std_inv_m_median", 0.00035)) * float(rng.uniform(0.7, 1.8))

    # IMU yaw-rate bias on 25% of episodes
    yaw_bias = float(rng.uniform(-0.015, 0.015)) if rng.random() < 0.25 else 0.0

    # Fault event timing
    fault_start_t = float(rng.uniform(2.5, 5.5))
    fault_dur_t = float(rng.uniform(0.35, 2.00))
    edge_jump_side = float(rng.choice([-1.0, 1.0]))
    edge_jump_mag = float(rng.uniform(0.35, 1.50))
    loss_mode = str(rng.choice(["left_only", "right_only", "both_full", "ghost_snap"]))
    ghost_jump_m = float(rng.choice([-1.0, 1.0])) * float(rng.uniform(0.35, 1.25))

    actors = _spawn_vn_traffic(scenario, vx, road.base_width, rng)

    obs = np.zeros((n40, NUM_OBS_FEATURES), dtype=np.float32)
    objs = np.zeros((n40, MAX_OBJECTS, OBJ_FEATURES), dtype=np.float32)
    gt = np.zeros((n40, NUM_GT_FEATURES), dtype=np.float32)

    # Cached 20 Hz perception frame (ZOH every 2 ticks)
    phase = int(rng.integers(0, 2))
    cached_perc = np.zeros(23, dtype=np.float32)
    cached_objs = np.zeros((MAX_OBJECTS, OBJ_FEATURES), dtype=np.float32)
    last_good_l = np.array([0.5 * road.base_width, 0.0, 0.0, 0.0], dtype=np.float32)
    last_good_r = np.array([-0.5 * road.base_width, 0.0, 0.0, 0.0], dtype=np.float32)

    recovering = False
    overshoot_bias = float(rng.uniform(-0.18, 0.18)) if rng.random() < 0.30 else 0.0

    for t in range(n40):
        t_s = t * DT_S
        kappa, dkappa = road.eval_kappa(st.s)
        true_w, ol_dc0, ol_dc1, or_dc0, or_dc1 = road.eval_width_and_obs_distortion(st.s)

        # ---- Driver + LKA/ELK Recovery Controller (speed-scheduled, phase-margin safe with EPS lag) ----
        v_lat_true = st.vx * math.sin(st.psi) + st.vy * math.cos(st.psi)
        ff_delta = math.atan(vparams.wheelbase_m * kappa)
        # Speed-scheduled heading gain + yaw-rate damping (constant ~2.4 rad/s bandwidth across 8..34 m/s)
        vx_eff = max(st.vx, 6.0)
        kp_psi = min(0.95, 2.4 * vparams.wheelbase_m / vx_eff)
        kd_r = 0.28 * vparams.wheelbase_m / vx_eff
        r_err = st.yaw_rate - st.vx * kappa

        if abs(drift_target_vlat) > 0.05 and drift_start_t <= t_s < drift_start_t + drift_dur_t and not recovering:
            # Active departure drift phase
            if abs(st.d) >= max_drift_d:
                recovering = True
            psi_des = float(np.clip(drift_target_vlat / vx_eff, -0.11, 0.11))
            delta_cmd = ff_delta + kp_psi * (psi_des - st.psi) - kd_r * r_err
        elif abs(drift_target_vlat) > 0.05 and (t_s >= drift_start_t + drift_dur_t or recovering):
            # Smooth LKA/ELK recovery back toward lane center (passing through |d|<0.10, |v_lat|<0.15!)
            recovering = True
            d_ref = overshoot_bias * math.exp(-max(0.0, t_s - (drift_start_t + drift_dur_t)) / 1.4)
            kp_d = 0.065
            kd_d = 0.28
            psi_des = float(np.clip(-kp_d * (st.d - d_ref) - kd_d * v_lat_true / vx_eff, -0.10, 0.10))
            delta_cmd = ff_delta + kp_psi * (psi_des - st.psi) - kd_r * r_err
        else:
            # Normal centering / gentle in-lane weaving
            d_ref = weave_amp * math.sin(2.0 * math.pi * weave_freq * t_s)
            psi_des = float(np.clip(-0.055 * (st.d - d_ref) - 0.22 * v_lat_true / vx_eff, -0.07, 0.07))
            delta_cmd = ff_delta + kp_psi * (psi_des - st.psi) - kd_r * r_err
        delta_cmd = float(np.clip(delta_cmd, -0.32, 0.32))

        st, ego_dx, ego_dy, ego_dyaw = sim.step(st, delta_cmd, kappa, dt=DT_S)
        v_lat_true = st.vx * math.sin(st.psi) + st.vy * math.cos(st.psi)

        # Advance traffic actors
        for act in actors:
            act.step(st.vx, t_s, DT_S)

        # ---- Ground-Truth Clean Geometry ----
        cm = lane_center_cubic_in_ego(st.d, st.psi, kappa, dkappa)
        clean_l = cm.copy()
        clean_r = cm.copy()
        clean_l[0] += 0.5 * true_w
        clean_r[0] -= 0.5 * true_w
        clean_y5 = (cm[0] + cm[1] * CLEAN_CENTER_X_M + cm[2] * CLEAN_CENTER_X_M**2 + cm[3] * CLEAN_CENTER_X_M**3).astype(np.float32)

        # ---- Active Fault Flags ----
        f_edge_jump = 0.0
        f_width_anom = 1.0 if (true_w < 2.85 or true_w > 4.35 or abs(ol_dc0 - or_dc0) > 0.35) else 0.0
        f_lane_loss = 0.0
        f_ghost_snap = 0.0
        f_ramp_toll = 1.0 if (road.anom_subtype in ("toll_fanout", "highway_ramp") and st.s >= road.s_anom_start) else 0.0

        in_fault_win = (fault_start_t <= t_s <= fault_start_t + fault_dur_t)

        # ---- 20 Hz Perception Update (ZOH on alternate 40 Hz ticks) ----
        is_new_perc = ((t + phase) % 2 == 0) or (t == 0)
        if is_new_perc:
            obs_l = clean_l.copy()
            obs_r = clean_r.copy()
            obs_l[0] += ol_dc0 + float(rng.normal(0.0, sig_c0))
            obs_l[1] += ol_dc1 + float(rng.normal(0.0, sig_c1))
            obs_l[2] += float(rng.normal(0.0, sig_c2))
            obs_r[0] += or_dc0 + float(rng.normal(0.0, sig_c0))
            obs_r[1] += or_dc1 + float(rng.normal(0.0, sig_c1))
            obs_r[2] += float(rng.normal(0.0, sig_c2))

            l_conf = float(np.clip(rng.normal(0.92, 0.05), 0.65, 1.0))
            r_conf = float(np.clip(rng.normal(0.92, 0.05), 0.65, 1.0))
            l_stat, r_stat = 0.0, 0.0  # MEASURED

            # Road edges
            le = np.array([clean_l[0] + road.left_edge_gap + float(rng.normal(0.0, 0.06)), clean_l[1], clean_l[2]], dtype=np.float32)
            re = np.array([clean_r[0] - road.right_edge_gap + float(rng.normal(0.0, 0.06)), clean_r[1], clean_r[2]], dtype=np.float32)
            le_conf, re_conf = 0.85, 0.85

            # Inject scenario-specific perception faults
            if scenario == "road_edge_jump" and in_fault_win:
                f_edge_jump = 1.0
                if edge_jump_side > 0:
                    le[0] += edge_jump_mag
                else:
                    re[0] -= edge_jump_mag
            elif scenario == "lane_loss_ghost" and in_fault_win:
                if loss_mode == "left_only":
                    f_lane_loss = 1.0
                    obs_l = last_good_l.copy()
                    l_conf, l_stat = 0.05, 2.0
                elif loss_mode == "right_only":
                    f_lane_loss = 1.0
                    obs_r = last_good_r.copy()
                    r_conf, r_stat = 0.05, 2.0
                elif loss_mode == "both_full":
                    f_lane_loss = 1.0
                    obs_l = last_good_l.copy()
                    obs_r = last_good_r.copy()
                    l_conf, r_conf = 0.0, 0.0
                    l_stat, r_stat = 2.0, 2.0
                elif loss_mode == "ghost_snap":
                    f_ghost_snap = 1.0
                    if rng.random() < 0.5:
                        obs_l[0] += ghost_jump_m
                    else:
                        obs_r[0] += ghost_jump_m
            elif scenario == "lane_loss_ghost" and (fault_start_t - 0.25 <= t_s < fault_start_t):
                # Realistic pre-dropout confidence decay!
                decay = max(0.15, (fault_start_t - t_s) / 0.25)
                l_conf *= decay
                r_conf *= decay

            # Toll plaza markings fade partway through fan-out
            if road.anom_subtype == "toll_fanout" and st.s > road.s_anom_start + 25.0:
                f_lane_loss = 1.0
                l_conf *= 0.25
                r_conf *= 0.25
                l_stat, r_stat = 1.0, 1.0  # PREDICTED

            if l_stat < 1.5:
                last_good_l = obs_l.copy()
            if r_stat < 1.5:
                last_good_r = obs_r.copy()

            meas_w = float(np.clip(obs_l[0] - obs_r[0], 1.6, 9.8))
            cached_perc[0:4] = obs_l
            cached_perc[4:8] = obs_r
            cached_perc[8:10] = [l_conf, r_conf]
            cached_perc[10:12] = [l_stat, r_stat]
            cached_perc[12:14] = [1.0 if scenario == "sharp_curve_sbend" else 0.0, 1.0 if scenario == "road_edge_jump" else 0.0]
            cached_perc[14:17] = le
            cached_perc[17] = le_conf
            cached_perc[18:21] = re
            cached_perc[21] = re_conf
            cached_perc[22] = meas_w

            # Objects with Camera+Radar noise & motorbike track flicker
            ego_obj_dicts = []
            for act in actors:
                if act.s_rel < -22.0 or act.s_rel > 68.0:
                    continue
                # 15% track flicker for motorbikes, 5% for cars
                flicker_p = 0.15 if act.class_id == OBJ_CLASS_MOTO_BIKE else 0.05
                if rng.random() < flicker_p:
                    continue
                y_ego = act.d - st.d + float(rng.normal(0.0, 0.10 + 0.006 * abs(act.s_rel)))
                x_ego = act.s_rel + float(rng.normal(0.0, 0.20 + 0.012 * abs(act.s_rel)))
                ego_obj_dicts.append({
                    "x": x_ego,
                    "y": y_ego,
                    "vx_rel": (act.vx_abs - st.vx) + float(rng.normal(0.0, 0.25)),
                    "vy_rel": act.vy + float(rng.normal(0.0, 0.25)),
                    "length": max(0.5, act.length + float(rng.normal(0.0, 0.25))),
                    "width": max(0.4, act.width + float(rng.normal(0.0, 0.12))),
                    "heading": 0.0 if act.vx_abs >= 0 else math.pi,
                    "class_id": act.class_id,
                    "valid": 1.0,
                })
            cached_objs = pack_objects_grouped(ego_obj_dicts, ego_lane_center_y=float(cm[0]))

        # ---- Assemble 40 Hz Observation Frame ----
        obs[t, 0:23] = cached_perc
        obs[t, OBS_IDX["lane_age_s"]] = 0.0 if is_new_perc else DT_S
        obs[t, OBS_IDX["ego_dx"]] = ego_dx
        obs[t, OBS_IDX["ego_dy"]] = ego_dy
        obs[t, OBS_IDX["ego_dyaw"]] = ego_dyaw
        obs[t, OBS_IDX["speed_mps"]] = st.vx + float(rng.normal(0.0, 0.05))
        obs[t, OBS_IDX["yaw_rate_rps"]] = st.yaw_rate + yaw_bias + float(rng.normal(0.0, 0.003))
        obs[t, OBS_IDX["lat_accel_mps2"]] = st.lat_accel + float(rng.normal(0.0, 0.05))
        obs[t, OBS_IDX["steering_wheel_angle_rad"]] = st.delta_wheel * vparams.steering_ratio + float(rng.normal(0.0, 0.005))
        objs[t] = cached_objs

        # ---- Compute True Safe Corridor [safe_d_min, safe_d_max] ----
        half_ego = 0.5 * vparams.vehicle_width_m
        safe_d_max = max(0.0, 0.5 * true_w - half_ego - 0.12)
        safe_d_min = -safe_d_max
        for act in actors:
            if -6.0 <= act.s_rel <= 22.0:
                if act.d > 0:
                    safe_d_max = min(safe_d_max, max(-0.25, act.d - 0.5 * act.width - half_ego - 0.35))
                else:
                    safe_d_min = max(safe_d_min, min(0.25, act.d + 0.5 * act.width + half_ego + 0.35))

        in_cutoff = 1.0 if (abs(st.d) < CUTOFF_ABS_D_M and abs(v_lat_true) < CUTOFF_ABS_VLAT_MPS) else 0.0
        gt[t, 0] = st.d
        gt[t, 1] = v_lat_true
        gt[t, 2] = st.psi
        gt[t, 3:8] = clean_y5
        gt[t, 8] = true_w
        gt[t, 9] = safe_d_min
        gt[t, 10] = safe_d_max
        gt[t, 11] = yaw_bias
        gt[t, 12] = f_edge_jump
        gt[t, 13] = f_width_anom
        gt[t, 14] = f_lane_loss
        gt[t, 15] = f_ghost_snap
        gt[t, 16] = f_ramp_toll
        gt[t, 17] = in_cutoff
        gt[t, 18] = float(SCENARIO_BUCKETS[scenario])

    # Dense anchors after 2.0 s warm-up (every 4 ticks = 0.1 s)
    anchors = np.arange(HISTORY_STEPS, n40 - 1, 4, dtype=np.int32)
    h5_rel = Path(split) / f"proc_{scenario}_{ep_id:05d}.h5"
    write_segment_h5(
        out_dir / h5_rel,
        obs_seq=obs,
        objects=objs,
        gt_clean=gt,
        anchors=anchors,
        meta={
            "source": "procedural_vn_40hz",
            "scenario": scenario,
            "anom_subtype": road.anom_subtype,
            "route_id": f"proc_{ep_id:05d}",
            "split": split,
        },
    )
    return {
        "hdf5": str(h5_rel).replace("\\", "/"),
        "route_id": f"proc_{ep_id:05d}",
        "source": "procedural_vn_40hz",
        "scenario": scenario,
        "split": split,
        "num_anchors": int(len(anchors)),
        "cutoff_anchors": int(np.sum(gt[anchors, 17] > 0.5)),
    }


def generate_dataset(
    out_dir: Path = DEFAULT_DATA_ROOT / "procedural_vn_v2",
    num_episodes: int = 1200,
    seed: int = 2026,
    data_root: Path = DEFAULT_DATA_ROOT,
) -> Path:
    t0 = time.time()
    rng = np.random.default_rng(seed)
    noise_cal, _ = _load_calibration(data_root)

    # Balanced distribution emphasizing Problem 1 (departure/recovery) & Problem 2 (VN faults & mixed traffic)
    scenario_weights = [
        ("departure_recovery", 0.26),
        ("width_change_ramp_toll", 0.18),
        ("lane_loss_ghost", 0.16),
        ("road_edge_jump", 0.12),
        ("mixed_motorbike_squeeze", 0.14),
        ("sharp_curve_sbend", 0.08),
        ("clean_cruise", 0.06),
    ]
    names = [s[0] for s in scenario_weights]
    probs = [s[1] for s in scenario_weights]

    print(f"[Generator] Generating {num_episodes} 40 Hz closed-loop episodes -> {out_dir}")
    rows: list[dict[str, Any]] = []
    for ep_id in range(num_episodes):
        # Deterministic episode-level split (75% train, 12.5% val, 12.5% test)
        r = ep_id % 8
        split = "train" if r < 6 else ("val" if r == 6 else "test")
        scen = str(rng.choice(names, p=probs))
        rec = generate_episode(ep_id, scen, split, out_dir, rng, noise_cal)
        rows.append(rec)
        if (ep_id + 1) % 200 == 0 or (ep_id + 1) == num_episodes:
            tot_a = sum(x["num_anchors"] for x in rows)
            print(f"  {ep_id+1}/{num_episodes} episodes -> {tot_a} anchors ({time.time()-t0:.1f}s)", flush=True)

    manifest = out_dir / "manifest_procedural.csv"
    out_dir.mkdir(parents=True, exist_ok=True)
    with manifest.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"[Generator] Done! Manifest saved to {manifest}")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="40 Hz Procedural Departure + VN Fault & Mixed-Traffic Generator.")
    parser.add_argument("--output", type=Path, default=DEFAULT_DATA_ROOT / "procedural_vn_v2")
    parser.add_argument("--episodes", type=int, default=1200)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    args = parser.parse_args()
    generate_dataset(args.output, args.episodes, args.seed, args.data_root)


if __name__ == "__main__":
    main()
