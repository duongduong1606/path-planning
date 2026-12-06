"""50-Seed Monte Carlo Closed-Loop Benchmark on realtime_sim (10 Scenarios):
HWA v3-Nano + CILQR vs TCN v11 + CILQR on identical seeded worlds.

Does NOT modify realtime_sim; subclasses RealtimeSimEngine to inject:
  - Randomized vehicle profiles (VP-0..VP-5)
  - Randomized initial states (v_ego, init_d, init_v_lat) & road geometry (sign, width, curvature)
  - Randomized event trigger times & durations (wind, bank, faults, curves, widening, loss zones)
  - Randomized surrounding traffic count (cars, trucks, motorbikes) & behaviors
    (cruise, accel_decel, lane_drift, overtake_fast, slow_adjacent)
  - Seeded AR(1) correlated camera lane & object perception noise
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import pathlib
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from typing import Any

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
HWA_ROOT = pathlib.Path(__file__).resolve().parents[1]
BENCH_ROOT = ROOT / "Path-planning-for-the-L2-lateral-feature"
for p in (str(ROOT), str(BENCH_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from realtime_sim.scenarios import (  # noqa: E402
    SCENARIOS,
    VEHICLE_PROFILES,
    ScenarioDef,
    SimObject,
)
from realtime_sim.sim_engine import RealtimeSimEngine, _clamp, _wrap_angle  # noqa: E402
from interfaces import (  # noqa: E402
    CancelReason,
    ElkReason,
    FunctionRequest,
    LaneLine,
    LineStatus,
    LineType,
    Object,
    RequestState,
    RoadEdge,
    RoadEdgeType,
    Side,
)

DURATION_S = 15.0
TICKS = int(round(DURATION_S / RealtimeSimEngine.DT))  # 600 ticks @ 40 Hz
OUT_JSON = HWA_ROOT / "artifacts" / "realtime_multiseed_nano_vs_v11.json"
OUT_CSV = HWA_ROOT / "artifacts" / "realtime_multiseed_nano_vs_v11.csv"


@dataclass
class TrafficBehavior:
    obj_id: int
    mode: str  # "cruise" | "accel_decel" | "lane_drift" | "overtake_fast" | "slow_adjacent"
    base_d: float
    base_v: float
    amp_d: float = 0.0
    freq_d: float = 0.25
    phase_d: float = 0.0
    amp_v: float = 0.0
    freq_v: float = 0.25
    phase_v: float = 0.0


@dataclass
class SeedWorldConfig:
    scenario_key: str
    seed: int
    vehicle_profile: str
    variants: dict[str, str]
    v_ego: float
    init_d: float
    init_v_lat: float
    lane_width_base: float
    left_type: str
    right_type: str
    base_mu: float
    curv_sign: float
    curv_scale: float
    curv_start_s: float
    curv_len_s: float
    curv_phase: float
    disturbance_profiles: list[dict[str, Any]]
    # Scenario-specific randomized event timing/amplitude
    fault_side: str = "left"
    fault_start_s: float = 2.5
    fault_dur_s: float = 5.0
    fault_jump_m: float = 0.50
    c2_err_start_s: float = 55.0
    c2_err_len_s: float = 110.0
    c2_err_mult_a: float = -0.8
    c2_err_mult_b: float = 2.4
    widen_side: str = "right"
    widen_start_s: float = 110.0
    widen_ramp_s: float = 55.0
    widen_extra_m: float = 1.90
    mixed_side: str = "right"
    mixed_flicker_s: float = 0.45
    mixed_phase_s: float = 0.0
    lost_start_s: float = 25.0
    lost_len_s: float = 60.0
    lead_maneuver_t: float = 2.0
    lead_shift_m: float = 0.65
    lead_sign: float = 1.0
    # Traffic
    initial_objects: list[SimObject] = field(default_factory=list)
    behaviors: dict[int, TrafficBehavior] = field(default_factory=dict)
    n_extra_traffic: int = 0
    # Perception noise scales (AR(1))
    noise_c0_std: float = 0.025
    noise_c1_std: float = 0.002
    noise_c2_std: float = 8e-5
    noise_obj_x_std: float = 0.12
    noise_obj_y_std: float = 0.05


def generate_seed_config(scenario_key: str, seed: int) -> SeedWorldConfig:
    """Deterministically build a physically valid, diverse world config for (scenario_key, seed)."""
    sc = SCENARIOS[scenario_key]
    sc_idx = list(SCENARIOS.keys()).index(scenario_key)
    rng = np.random.default_rng(20260000 + sc_idx * 1000 + seed)

    vp = VEHICLE_PROFILES[seed % len(VEHICLE_PROFILES)]
    variants = dict(sc.default_variants)

    # Cover all scenario variants evenly across seeds
    if scenario_key == "lcc_truck_pass":
        others = ["empty", "car", "truck"]
        widths = ["3.50m", "2.95m (Narrow)"]
        variants["other_side"] = others[seed % len(others)]
        variants["lane_width"] = widths[(seed // len(others)) % len(widths)]
    elif scenario_key == "lcc_line_fault":
        variants["fault_mode"] = ["jump", "loss"][seed % 2]
    elif scenario_key == "lcc_both_lines_lost":
        variants["lead_behavior"] = ["shift_left", "weave", "straight"][seed % 3]

    # Speed, initial offset, lane width, friction
    v_scale = float(rng.uniform(0.85, 1.15))
    v_ego = float(np.clip(sc.v_ego * v_scale, 10.0, 32.0))
    if scenario_key == "lcc_both_lines_lost":
        v_ego = float(rng.uniform(11.0, 16.0))  # ODD <= 60 km/h (16.67 m/s)

    if scenario_key == "lcc_truck_pass":
        lw = float(rng.uniform(2.90, 3.08)) if "2.95" in variants["lane_width"] else float(rng.uniform(3.35, 3.75))
    elif scenario_key == "elk_mixed_45m":
        lw = float(rng.uniform(3.05, 3.30))
    else:
        lw = float(np.clip(sc.lane_width_base + rng.uniform(-0.20, 0.25), 3.15, 3.85))

    if scenario_key in ("lka_drift_curve", "lka_drift_straight"):
        drift_sign = float(rng.choice([-1.0, 1.0]))
        _vp_w_map = {"VP-0": 1.90, "VP-1": 2.05, "VP-2": 2.11, "VP-3": 2.21, "VP-4": 2.25, "VP-5": 2.50}
        vp_w = _vp_w_map.get(vp, 2.05)
        max_phys_init_d = max(0.20, 0.5 * (lw - vp_w) - 0.12)
        raw_init_d = float(rng.uniform(0.38, 0.56))
        init_d = drift_sign * min(raw_init_d, max_phys_init_d)
        init_v_lat = drift_sign * float(rng.uniform(0.26, 0.44))
    else:
        init_d = float(np.clip(sc.init_d + rng.uniform(-0.14, 0.14), -0.25, 0.25))
        init_v_lat = float(rng.uniform(-0.07, 0.07))

    if scenario_key == "lka_drift_curve":
        base_mu = float(rng.uniform(0.58, 0.85))
    elif scenario_key == "lka_drift_straight":
        base_mu = float(rng.uniform(0.75, 1.00))
    else:
        base_mu = float(rng.uniform(0.75, 1.00))

    # Line types (preserve solid/dashed semantics on ELK scenarios)
    left_type, right_type = sc.left_type, sc.right_type
    if scenario_key in ("nominal_highway", "nominal_curve", "lcc_line_fault", "lcc_curvature_error"):
        if rng.random() < 0.5:
            left_type, right_type = right_type, left_type

    # Road curvature & randomized event onset
    curv_sign = float(rng.choice([-1.0, 1.0]))
    curv_scale = float(rng.uniform(0.75, 1.25))
    curv_start_s = float(rng.uniform(35.0, 130.0)) if scenario_key == "nominal_highway" else float(rng.uniform(25.0, 85.0))
    curv_len_s = float(rng.uniform(95.0, 175.0)) if scenario_key == "nominal_highway" else float(rng.uniform(80.0, 140.0))
    curv_phase = float(rng.uniform(0.0, 2.0 * math.pi))

    # Randomized disturbance profiles (timing, duration, direction, magnitude)
    dist_profiles: list[dict[str, Any]] = []
    if scenario_key == "nominal_highway":
        dist_profiles.append(
            {
                "type": "crosswind",
                "start_s": float(rng.uniform(1.5, 9.5)),
                "duration_s": float(rng.uniform(2.0, 5.5)),
                "peak_wind_mps": float(rng.uniform(3.5, 11.5)),
                "direction": float(rng.choice([-1.0, 1.0])),
                "turbulence_intensity": float(rng.uniform(0.08, 0.22)),
            }
        )
    elif scenario_key == "nominal_curve":
        dist_profiles.append(
            {
                "type": "road_bank",
                "start_s": float(rng.uniform(0.5, 5.5)),
                "duration_s": float(rng.uniform(5.0, 11.0)),
                "peak_angle_deg": float(rng.uniform(0.5, 1.8)),
                "direction": float(rng.choice([-1.0, 1.0])),
            }
        )
        if rng.random() < 0.45:
            dist_profiles.append(
                {
                    "type": "crosswind",
                    "start_s": float(rng.uniform(2.0, 9.0)),
                    "duration_s": float(rng.uniform(2.0, 4.5)),
                    "peak_wind_mps": float(rng.uniform(3.0, 8.0)),
                    "direction": float(rng.choice([-1.0, 1.0])),
                    "turbulence_intensity": 0.12,
                }
            )
    elif scenario_key == "lka_drift_straight":
        wind_dir = 1.0 if init_d >= 0.0 else -1.0
        dist_profiles.append(
            {
                "type": "crosswind",
                "start_s": float(rng.uniform(0.2, 3.5)),
                "duration_s": float(rng.uniform(3.0, 6.5)),
                "peak_wind_mps": float(rng.uniform(14.0, 23.0)),
                "direction": wind_dir,
                "turbulence_intensity": float(rng.uniform(0.12, 0.25)),
            }
        )
    else:
        # Occasional realistic crosswind or bank on other scenarios too
        if rng.random() < 0.45:
            dist_profiles.append(
                {
                    "type": "crosswind",
                    "start_s": float(rng.uniform(2.0, 10.0)),
                    "duration_s": float(rng.uniform(2.0, 4.5)),
                    "peak_wind_mps": float(rng.uniform(3.0, 8.5)),
                    "direction": float(rng.choice([-1.0, 1.0])),
                    "turbulence_intensity": 0.12,
                }
            )

    # Scenario-specific randomized event timing & parameters
    fault_side = str(rng.choice(["left", "right"]))
    fault_start_s = float(rng.uniform(1.5, 8.5))
    fault_dur_s = float(rng.uniform(2.5, 6.0))
    fault_jump_m = float(rng.choice([-1.0, 1.0])) * float(rng.uniform(0.35, 0.65))

    c2_err_start_s = float(rng.uniform(25.0, 105.0))
    c2_err_len_s = float(rng.uniform(65.0, 135.0))
    c2_err_mult_a = float(rng.uniform(-1.0, -0.4))
    c2_err_mult_b = float(rng.uniform(1.8, 2.8))

    widen_side = str(rng.choice(["right", "left"]))
    widen_start_s = float(rng.uniform(55.0, 145.0))
    widen_ramp_s = float(rng.uniform(35.0, 75.0))
    widen_extra_m = float(rng.uniform(1.40, 2.20))

    mixed_side = str(rng.choice(["right", "left"]))
    mixed_flicker_s = float(rng.uniform(0.25, 0.75))
    mixed_phase_s = float(rng.uniform(0.0, mixed_flicker_s))

    lost_start_s = float(rng.uniform(15.0, 75.0))
    lost_len_s = float(rng.uniform(45.0, 72.0))
    lead_maneuver_t = float(rng.uniform(1.2, 5.5))
    lead_shift_m = float(rng.uniform(0.42, 0.72))
    lead_sign = float(rng.choice([-1.0, 1.0]))

    # Build base scenario objects + randomize them + add random extra surrounding traffic
    objs: list[SimObject] = []
    behaviors: dict[int, TrafficBehavior] = {}

    if scenario_key == "lcc_truck_pass":
        truck_side = float(rng.choice([1.0, -1.0]))
        truck_d = truck_side * (lw - float(rng.uniform(0.28, 0.45)))
        truck_s0 = float(rng.uniform(-18.0, 16.0))
        truck_v = v_ego + float(rng.uniform(1.5, 4.2)) if truck_s0 < 0.0 else v_ego - float(rng.uniform(1.2, 3.8))
        truck_v = float(np.clip(truck_v, 12.0, 32.0))
        objs.append(SimObject(10, "truck", truck_s0, truck_d, truck_v, float(rng.uniform(10.5, 13.0)), float(rng.uniform(2.45, 2.60))))
        behaviors[10] = TrafficBehavior(10, "lane_drift", truck_d, truck_v, amp_d=float(rng.uniform(0.05, 0.14)), freq_d=float(rng.uniform(0.2, 0.5)), phase_d=float(rng.uniform(0, 6.28)))
        other = variants.get("other_side", "empty")
        if other == "car":
            od = -truck_side * (lw - float(rng.uniform(0.20, 0.38)))
            ov = v_ego + float(rng.uniform(-1.5, 1.5))
            objs.append(SimObject(11, "car", float(rng.uniform(-4.0, 14.0)), od, ov, 4.6, 1.88))
            behaviors[11] = TrafficBehavior(11, "cruise", od, ov, amp_v=float(rng.uniform(0.3, 1.0)), freq_v=0.3, phase_v=float(rng.uniform(0, 6.28)))
        elif other == "truck":
            od = -truck_side * (lw - float(rng.uniform(0.30, 0.42)))
            ov = v_ego + float(rng.uniform(-1.2, 1.5))
            objs.append(SimObject(11, "truck", float(rng.uniform(-4.0, 12.0)), od, ov, 11.5, 2.55))
            behaviors[11] = TrafficBehavior(11, "cruise", od, ov, amp_v=0.4, freq_v=0.25, phase_v=float(rng.uniform(0, 6.28)))
    elif scenario_key == "elk_mixed_45m":
        msign = -1.0 if mixed_side == "right" else 1.0
        n_motos = int(rng.integers(1, 5))
        for m_i in range(n_motos):
            ms = 14.0 + m_i * float(rng.uniform(18.0, 32.0))
            md = msign * float(rng.uniform(lw * 0.5 + 0.55, lw * 0.5 + 1.05))
            mv = float(rng.uniform(11.0, 17.5))
            oid = 21 + m_i
            objs.append(SimObject(oid, "motorbike", ms, md, mv, 2.1, 0.78))
            behaviors[oid] = TrafficBehavior(oid, "lane_drift", md, mv, amp_d=float(rng.uniform(0.08, 0.22)), freq_d=float(rng.uniform(0.3, 0.8)), phase_d=float(rng.uniform(0, 6.28)))
    elif scenario_key == "lcc_both_lines_lost":
        objs.append(SimObject(31, "car", float(rng.uniform(17.0, 24.0)), 0.0, v_ego, 4.6, 1.85))

    # Add randomized extra surrounding traffic (0..5 vehicles) with diverse behaviors
    n_extra = int(rng.integers(0, 6))
    next_id = 100
    for _ in range(n_extra):
        # Choose lane: adjacent left (+1), adjacent right (-1), or ahead in ego lane (0)
        if scenario_key == "lcc_both_lines_lost":
            lane_choice = int(rng.choice([-1, 1]))  # keep ego lane exclusively for ACC target 31
        else:
            lane_choice = int(rng.choice([-1, 0, 1], p=[0.40, 0.20, 0.40]))

        # Avoid crowding mixed motorbike lane or widening lane awkwardly
        if scenario_key == "elk_mixed_45m" and ((mixed_side == "right" and lane_choice == -1) or (mixed_side == "left" and lane_choice == 1)):
            lane_choice = -lane_choice

        kind = str(rng.choice(["car", "truck", "motorbike"], p=[0.65, 0.25, 0.10]))
        if lane_choice == 0 and kind == "motorbike":
            kind = "car"
        length, width = {
            "car": (float(rng.uniform(4.3, 4.9)), float(rng.uniform(1.80, 1.95))),
            "truck": (float(rng.uniform(9.5, 13.0)), float(rng.uniform(2.40, 2.58))),
            "motorbike": (2.1, 0.78),
        }[kind]

        if lane_choice == 0:
            s0 = float(rng.uniform(35.0, 105.0))
            d0 = float(rng.uniform(-0.20, 0.20))
            bmode = str(rng.choice(["cruise", "accel_decel", "lane_drift"]))
            v0 = float(np.clip(v_ego + rng.uniform(-2.5, 3.0), 10.0, 32.0))
        else:
            s0 = float(rng.uniform(-28.0, 95.0))
            # Place safely in adjacent lane with realistic clearance from ego lane boundary
            min_adj_d = 0.5 * lw + 0.5 * width + 0.45
            d0 = float(lane_choice) * float(rng.uniform(max(lw, min_adj_d), max(lw + 0.35, min_adj_d + 0.45)))
            bmode = str(rng.choice(["cruise", "accel_decel", "lane_drift", "overtake_fast", "slow_adjacent"]))
            if bmode == "overtake_fast":
                v0 = float(np.clip(v_ego + rng.uniform(2.5, 6.5), 12.0, 36.0))
            elif bmode == "slow_adjacent":
                v0 = float(np.clip(v_ego - rng.uniform(2.5, 6.0), 8.0, 30.0))
            else:
                v0 = float(np.clip(v_ego + rng.uniform(-2.0, 2.5), 10.0, 32.0))

        # Ensure no initial overlap with existing traffic objects
        conflict = False
        for ex_o in objs:
            if abs(ex_o.d_world - d0) < 0.5 * (ex_o.width + width) + 0.5 and abs(ex_o.s - s0) < 0.5 * (ex_o.length + length) + 8.0:
                conflict = True
                break
        if conflict:
            continue

        oid = next_id
        next_id += 1
        objs.append(SimObject(oid, kind, s0, d0, v0, length, width))
        amp_d = float(rng.uniform(0.12, 0.32)) if bmode == "lane_drift" else float(rng.uniform(0.0, 0.08))
        amp_v = float(rng.uniform(1.2, 3.2)) if bmode == "accel_decel" else float(rng.uniform(0.2, 0.8))
        behaviors[oid] = TrafficBehavior(
            obj_id=oid,
            mode=bmode,
            base_d=d0,
            base_v=v0,
            amp_d=amp_d,
            freq_d=float(rng.uniform(0.20, 0.65)),
            phase_d=float(rng.uniform(0.0, 2.0 * math.pi)),
            amp_v=amp_v,
            freq_v=float(rng.uniform(0.20, 0.55)),
            phase_v=float(rng.uniform(0.0, 2.0 * math.pi)),
        )

    return SeedWorldConfig(
        scenario_key=scenario_key,
        seed=seed,
        vehicle_profile=vp,
        variants=variants,
        v_ego=v_ego,
        init_d=init_d,
        init_v_lat=init_v_lat,
        lane_width_base=lw,
        left_type=left_type,
        right_type=right_type,
        base_mu=base_mu,
        curv_sign=curv_sign,
        curv_scale=curv_scale,
        curv_start_s=curv_start_s,
        curv_len_s=curv_len_s,
        curv_phase=curv_phase,
        disturbance_profiles=dist_profiles,
        fault_side=fault_side,
        fault_start_s=fault_start_s,
        fault_dur_s=fault_dur_s,
        fault_jump_m=fault_jump_m,
        c2_err_start_s=c2_err_start_s,
        c2_err_len_s=c2_err_len_s,
        c2_err_mult_a=c2_err_mult_a,
        c2_err_mult_b=c2_err_mult_b,
        widen_side=widen_side,
        widen_start_s=widen_start_s,
        widen_ramp_s=widen_ramp_s,
        widen_extra_m=widen_extra_m,
        mixed_side=mixed_side,
        mixed_flicker_s=mixed_flicker_s,
        mixed_phase_s=mixed_phase_s,
        lost_start_s=lost_start_s,
        lost_len_s=lost_len_s,
        lead_maneuver_t=lead_maneuver_t,
        lead_shift_m=lead_shift_m,
        lead_sign=lead_sign,
        initial_objects=objs,
        behaviors=behaviors,
        n_extra_traffic=len(objs),
    )


class SeededRealtimeSimEngine(RealtimeSimEngine):
    """RealtimeSimEngine subclass driven by SeedWorldConfig without modifying realtime_sim."""

    def __init__(self, engine_key: str) -> None:
        self.cfg: SeedWorldConfig | None = None
        self.noise_rng = np.random.default_rng(0)
        self._n_c0 = 0.0
        self._n_c1 = 0.0
        self._n_c2 = 0.0
        super().__init__()
        self.set_hwa_engine(engine_key)

    def _road_kappa(self, s: float) -> float:
        cfg = self.cfg
        if cfg is None:
            return 0.0
        key = cfg.scenario_key
        if key == "nominal_highway":
            if s < cfg.curv_start_s:
                return 0.0
            u = min(1.0, (s - cfg.curv_start_s) / max(cfg.curv_len_s, 10.0))
            return cfg.curv_sign * cfg.curv_scale * 0.0007 * math.sin(u * math.pi)
        if key == "nominal_curve":
            return cfg.curv_sign * cfg.curv_scale * 0.0014 * math.sin(s / max(cfg.curv_len_s * 0.75, 55.0) + cfg.curv_phase)
        if key == "lcc_curvature_error":
            if s < cfg.curv_start_s:
                return 0.0
            u = min(1.0, (s - cfg.curv_start_s) / max(cfg.curv_len_s, 10.0))
            return cfg.curv_sign * cfg.curv_scale * 0.0015 * math.sin(u * math.pi)
        if key == "lka_drift_curve":
            return cfg.curv_sign * cfg.curv_scale * (1.0 / 450.0)
        return 0.0

    def reset_with_seed_config(self, cfg: SeedWorldConfig, force_hwa_on: bool = True) -> None:
        self.cfg = cfg
        sc_idx = list(SCENARIOS.keys()).index(cfg.scenario_key)
        self.noise_rng = np.random.default_rng(90000000 + sc_idx * 1000 + cfg.seed)
        self._n_c0 = 0.0
        self._n_c1 = 0.0
        self._n_c2 = 0.0

        self.scenario_key = cfg.scenario_key
        self.vehicle_profile = cfg.vehicle_profile
        self.variants = dict(cfg.variants)
        self.hwa_enabled = True if force_hwa_on else SCENARIOS[cfg.scenario_key].default_hwa_on

        self.t_s = 0.0
        self.s_m = 0.0
        self.v_ego = cfg.v_ego
        self.v_cruise = cfg.v_ego
        self.a_lon = 0.0
        self.acc_target_id = 0
        self.lead_gap_m = None

        self.road_x = 0.0
        self.road_y = 0.0
        self.road_yaw = 0.0
        init_kappa = self._road_kappa(0.0)

        self.plant.reset(
            profile_name=cfg.vehicle_profile,
            speed_mps=cfg.v_ego,
            init_d=cfg.init_d,
            init_vlat=cfg.init_v_lat,
            init_kappa=init_kappa,
            disturbance_profiles=cfg.disturbance_profiles,
            base_mu=cfg.base_mu,
        )
        self.bridge.reset(self.plant.vehicle_cfg)

        rx, ry, rpsi = self.plant.bicycle.rear_axle()
        self.bridge.prefill_ego_history(self.v_ego, rx, ry, rpsi)

        self.d_center = cfg.init_d
        self.psi_rel = _wrap_angle(rpsi - self.road_yaw)
        self.v_lat = cfg.init_v_lat
        self.ay_mps2 = self.plant.bicycle.a_y

        self.elk_mode = "SCANNING"
        self.elk_active_timer = 0.0
        self.elk_cutoff_flash = 0.0
        self.elk_side = Side.NONE
        self.nudge_timer = 0.0
        self.nudge_dir = 0.0

        self.prev_raw_widen_hw = cfg.lane_width_base * 0.5
        self.remembered_width = cfg.lane_width_base
        self.mixed_lock_active = (cfg.scenario_key == "elk_mixed_45m")
        self.objects = [
            SimObject(o.obj_id, o.kind, o.s, o.d_world, o.v_s, o.length, o.width)
            for o in cfg.initial_objects
        ]

        # Pre-warm C11 buffers using seeded geometry
        sc_proxy = ScenarioDef(
            key=cfg.scenario_key,
            category=SCENARIOS[cfg.scenario_key].category,
            title="",
            description="",
            default_hwa_on=self.hwa_enabled,
            v_ego=cfg.v_ego,
            init_d=cfg.init_d,
            init_v_lat=cfg.init_v_lat,
            lane_width_base=cfg.lane_width_base,
            left_type=cfg.left_type,
            right_type=cfg.right_type,
            base_mu=cfg.base_mu,
        )
        self._prewarm_c11_buffers(sc_proxy, init_kappa)

    def _lane_geometry(self, s: float) -> tuple[float, float, float, float | None]:
        cfg = self.cfg
        assert cfg is not None
        kappa = self._road_kappa(s)
        hw = cfg.lane_width_base * 0.5
        if cfg.scenario_key == "elk_widening_lane":
            extra = 0.0
            if s > cfg.widen_start_s:
                extra = cfg.widen_extra_m * _clamp((s - cfg.widen_start_s) / max(cfg.widen_ramp_s, 5.0), 0.0, 1.0)
            if cfg.widen_side == "right":
                return hw, hw + extra, kappa, None
            return hw + extra, hw, kappa, None
        if cfg.scenario_key == "elk_mixed_45m":
            moto_w = 1.35
            if cfg.mixed_side == "right":
                return hw, hw + moto_w, kappa, -hw
            return hw + moto_w, hw, kappa, hw
        return hw, hw, kappa, None

    def _update_frenet_from_bicycle(self) -> None:
        rx, ry, rpsi = self.plant.bicycle.rear_axle()
        for _ in range(4):
            dx = rx - self.road_x
            dy = ry - self.road_y
            ds = dx * math.cos(self.road_yaw) + dy * math.sin(self.road_yaw)
            kappa_s = self._road_kappa(self.s_m + 0.5 * ds)
            self.road_x += ds * math.cos(self.road_yaw + 0.5 * kappa_s * ds)
            self.road_y += ds * math.sin(self.road_yaw + 0.5 * kappa_s * ds)
            self.road_yaw = _wrap_angle(self.road_yaw + kappa_s * ds)
            self.s_m += ds
        dx = rx - self.road_x
        dy = ry - self.road_y
        self.d_center = -math.sin(self.road_yaw) * dx + math.cos(self.road_yaw) * dy
        self.psi_rel = _wrap_angle(rpsi - self.road_yaw)
        vy_rear = self.plant.bicycle.rear_axle_lateral_velocity()
        self.v_lat = self.v_ego * math.sin(self.psi_rel) + vy_rear * math.cos(self.psi_rel)
        self.ay_mps2 = self.plant.bicycle.a_y

    def step_seeded(self) -> dict[str, Any]:
        cfg = self.cfg
        assert cfg is not None
        t_us = 1_500_000 + int(round(self.t_s * 1_000_000))
        rx_now, ry_now, rpsi_now = self.plant.bicycle.rear_axle()
        self.bridge.record_ego_pose(t_us, rx_now, ry_now, rpsi_now)

        # Advance traffic according to seeded behaviors
        for obj in self.objects:
            if cfg.scenario_key == "lcc_both_lines_lost" and obj.obj_id == 31:
                obj.s = self.s_m + 20.0
                obj.v_s = self.v_ego
                lbeh = cfg.variants.get("lead_behavior", "shift_left")
                if self.t_s < cfg.lead_maneuver_t or lbeh == "straight":
                    obj.d_world = 0.0
                elif lbeh == "shift_left":
                    u = _clamp((self.t_s - cfg.lead_maneuver_t) / 4.5, 0.0, 1.0)
                    obj.d_world = cfg.lead_sign * cfg.lead_shift_m * 0.5 * (1.0 - math.cos(math.pi * u))
                elif lbeh == "weave":
                    obj.d_world = cfg.lead_sign * cfg.lead_shift_m * math.sin(2.0 * math.pi * (self.t_s - cfg.lead_maneuver_t) / 9.0)
            else:
                beh = cfg.behaviors.get(obj.obj_id)
                if beh is not None:
                    v_now = max(6.0, beh.base_v + beh.amp_v * math.sin(beh.freq_v * self.t_s + beh.phase_v))
                    obj.v_s = v_now
                    obj.s += v_now * self.DT
                    obj.d_world = beh.base_d + beh.amp_d * math.sin(beh.freq_d * self.t_s + beh.phase_d)
                else:
                    obj.s += obj.v_s * self.DT

                if abs(obj.d_world) < 1.0:
                    if obj.s - self.s_m < 10.0:
                        obj.s = self.s_m + 70.0
                    elif obj.s - self.s_m > 135.0:
                        obj.s = self.s_m + 85.0
                else:
                    if obj.s - self.s_m < -45.0:
                        obj.s = self.s_m + (95.0 if obj.v_s <= self.v_ego else -35.0)
                    elif obj.s - self.s_m > 130.0:
                        obj.s = self.s_m + (-35.0 if obj.v_s > self.v_ego else 95.0)

        # Update ACC (IDM)
        self.a_lon, self.acc_target_id, self.lead_gap_m = self._compute_acc_idm()
        self.v_ego = _clamp(self.v_ego + self.a_lon * self.DT, 5.0, self.v_cruise + 0.5)
        self.plant.speed_mps = self.v_ego

        true_left_hw, true_right_hw, true_kappa, mixed_div_d = self._lane_geometry(self.s_m)
        true_c2 = 0.5 * true_kappa

        # Correlated AR(1) camera noise (rho = 0.85)
        rho = 0.85
        scale = math.sqrt(1.0 - rho * rho)
        self._n_c0 = rho * self._n_c0 + scale * float(self.noise_rng.normal(0.0, cfg.noise_c0_std))
        self._n_c1 = rho * self._n_c1 + scale * float(self.noise_rng.normal(0.0, cfg.noise_c1_std))
        self._n_c2 = rho * self._n_c2 + scale * float(self.noise_rng.normal(0.0, cfg.noise_c2_std))

        raw_left_c0 = true_left_hw - self.d_center + self._n_c0
        raw_right_c0 = -true_right_hw - self.d_center + self._n_c0
        left_status = LineStatus.MEASURED
        right_status = LineStatus.MEASURED
        raw_c2 = true_c2 + self._n_c2

        # Randomized event triggers
        both_lines_lost = (
            cfg.scenario_key == "lcc_both_lines_lost"
            and cfg.lost_start_s <= self.s_m <= (cfg.lost_start_s + cfg.lost_len_s)
        )
        if both_lines_lost:
            left_status = LineStatus.LOST
            right_status = LineStatus.LOST
            raw_left_c0 = 0.0
            raw_right_c0 = 0.0

        if cfg.scenario_key == "lcc_line_fault":
            fmode = cfg.variants.get("fault_mode", "jump")
            in_win = cfg.fault_start_s <= self.t_s <= (cfg.fault_start_s + cfg.fault_dur_s)
            if in_win:
                if fmode == "loss":
                    if cfg.fault_side == "left":
                        left_status = LineStatus.LOST
                        raw_left_c0 = 0.0
                    else:
                        right_status = LineStatus.LOST
                        raw_right_c0 = 0.0
                else:
                    half = cfg.fault_start_s + 0.5 * cfg.fault_dur_s
                    jump = cfg.fault_jump_m if self.t_s < half else -0.85 * cfg.fault_jump_m
                    if cfg.fault_side == "left":
                        raw_left_c0 += jump
                    else:
                        raw_right_c0 += jump

        if cfg.scenario_key == "lcc_curvature_error":
            if cfg.c2_err_start_s <= self.s_m <= (cfg.c2_err_start_s + cfg.c2_err_len_s):
                mid = cfg.c2_err_start_s + 0.5 * cfg.c2_err_len_s
                raw_c2 = (cfg.c2_err_mult_a if self.s_m < mid else cfg.c2_err_mult_b) * true_c2 + self._n_c2

        road_edge_unstable = False
        if cfg.scenario_key == "elk_widening_lane":
            w_hw = true_right_hw if cfg.widen_side == "right" else true_left_hw
            dw_dt = (w_hw - self.prev_raw_widen_hw) / self.DT
            if w_hw > (cfg.lane_width_base * 0.5 + 0.30) or abs(dw_dt) > 0.20:
                road_edge_unstable = True
            self.prev_raw_widen_hw = w_hw

        if cfg.scenario_key == "elk_mixed_45m" and mixed_div_d is not None:
            flicker = int((self.t_s + cfg.mixed_phase_s) / max(cfg.mixed_flicker_s, 0.1)) % 2 == 1
            if cfg.mixed_side == "right":
                raw_right_c0 = (-true_right_hw if flicker else mixed_div_d) - self.d_center + self._n_c0
            else:
                raw_left_c0 = (true_left_hw if flicker else mixed_div_d) - self.d_center + self._n_c0

        raw_c1 = -math.tan(self.psi_rel) + self._n_c1
        if left_status == LineStatus.LOST or right_status == LineStatus.LOST:
            raw_width = self.remembered_width
            width_remembered = True
        else:
            raw_width = max(0.0, raw_left_c0 - raw_right_c0)
            width_remembered = False

        l_type = LineType.SOLID if cfg.left_type == "solid" else LineType.DASHED
        r_type = LineType.SOLID if cfg.right_type == "solid" else LineType.DASHED
        left_lost = left_status == LineStatus.LOST
        right_lost = right_status == LineStatus.LOST
        cam_var = (0.03 ** 2, 0.002 ** 2, 0.0, 0.0)
        zero_var = (0.0, 0.0, 0.0, 0.0)

        left_line = LaneLine(
            c0=0.0 if left_lost else raw_left_c0,
            c1=0.0 if left_lost else raw_c1,
            c2=0.0 if left_lost else raw_c2,
            c3=0.0,
            variance=zero_var if left_lost else cam_var,
            view_range_start=0.0,
            view_range_end=0.0 if left_lost else 80.0,
            confidence=0.0 if left_lost else 1.0,
            type=l_type,
            crossable=(l_type == LineType.DASHED),
            status=left_status,
            predicted_duration=0.0,
        )
        right_line = LaneLine(
            c0=0.0 if right_lost else raw_right_c0,
            c1=0.0 if right_lost else raw_c1,
            c2=0.0 if right_lost else raw_c2,
            c3=0.0,
            variance=zero_var if right_lost else cam_var,
            view_range_start=0.0,
            view_range_end=0.0 if right_lost else 80.0,
            confidence=0.0 if right_lost else 1.0,
            type=r_type,
            crossable=(r_type == LineType.DASHED),
            status=right_status,
            predicted_duration=0.0,
        )
        le_unstable = road_edge_unstable and cfg.widen_side == "left"
        re_unstable = road_edge_unstable and cfg.widen_side == "right"
        true_left_edge_c0 = (true_left_hw - self.d_center + self._n_c0) + 0.6
        true_right_edge_c0 = (-true_right_hw - self.d_center + self._n_c0) - 0.6
        left_edge = RoadEdge(
            c0=0.0 if both_lines_lost else true_left_edge_c0,
            c1=0.0 if both_lines_lost else raw_c1,
            c2=0.0 if both_lines_lost else raw_c2,
            c3=0.0,
            variance=zero_var if both_lines_lost else cam_var,
            view_range_start=0.0,
            view_range_end=0.0 if both_lines_lost else 80.0,
            confidence=0.0 if both_lines_lost else (0.35 if le_unstable else 1.0),
            type=RoadEdgeType.GUARDRAIL,
            status=LineStatus.LOST if both_lines_lost else (LineStatus.PREDICTED if le_unstable else LineStatus.MEASURED),
            predicted_duration=0.0,
        )
        right_edge = RoadEdge(
            c0=0.0 if both_lines_lost else true_right_edge_c0,
            c1=0.0 if both_lines_lost else raw_c1,
            c2=0.0 if both_lines_lost else raw_c2,
            c3=0.0,
            variance=zero_var if both_lines_lost else cam_var,
            view_range_start=0.0,
            view_range_end=0.0 if both_lines_lost else 80.0,
            confidence=0.0 if both_lines_lost else (0.35 if re_unstable else 1.0),
            type=RoadEdgeType.CURB,
            status=LineStatus.LOST if both_lines_lost else (LineStatus.PREDICTED if re_unstable else LineStatus.MEASURED),
            predicted_duration=0.0,
        )

        # Objects with perception noise + exact 2D clearance check
        c_objs: list[Object] = []
        c_psi, s_psi = math.cos(self.psi_rel), math.sin(self.psi_rel)
        ego_len = 4.6
        ego_w = self.plant.profile.width_with_mirrors
        min_clear = 999.0
        for obj in self.objects:
            dx = obj.s - self.s_m
            dy = obj.d_world - self.d_center
            long_gap = abs(dx) - 0.5 * (obj.length + ego_len)
            lat_gap = abs(dy) - 0.5 * (obj.width + ego_w)
            if long_gap <= 0.0 and lat_gap <= 0.0:
                clear = max(long_gap, lat_gap)
            else:
                clear = math.hypot(max(0.0, long_gap), max(0.0, lat_gap))
            if clear < min_clear:
                min_clear = clear

            nx = float(self.noise_rng.normal(0.0, cfg.noise_obj_x_std))
            ny = float(self.noise_rng.normal(0.0, cfg.noise_obj_y_std))
            bx = c_psi * dx + s_psi * dy + nx
            by = -s_psi * dx + c_psi * dy + ny
            bvx = obj.v_s * c_psi
            bvy = -obj.v_s * s_psi
            c_objs.append(
                Object(
                    id=obj.obj_id,
                    x=bx,
                    y=by,
                    vx=bvx,
                    vy=bvy,
                    heading=-self.psi_rel,
                    length=obj.length,
                    width=obj.width,
                    existence_probability=0.95,
                )
            )

        # ELK solid-line safety net (LKA suppressed while HWA is ON)
        eff_half_w = cfg.lane_width_base * 0.5
        ego_half_w = ego_w * 0.5
        d_margin = max(0.35, eff_half_w - ego_half_w)
        cutoff_ready = (abs(self.d_center) < 0.10) and (abs(self.v_lat) < 0.15)
        d_future = self.d_center + self.v_lat * 0.65
        need_intervention = (
            (self.d_center > 0.45 and self.v_lat > 0.12)
            or (self.d_center > d_margin - 0.05)
            or (self.d_center < -0.45 and self.v_lat < -0.12)
            or (self.d_center < -(d_margin - 0.05))
            or (abs(d_future) > d_margin + 0.05)
        )
        if self.elk_cutoff_flash > 0.0:
            self.elk_cutoff_flash = max(0.0, self.elk_cutoff_flash - self.DT)
        if self.hwa_enabled and self.elk_mode == "LKA":
            self.elk_mode = "SCANNING"
            self.elk_active_timer = 0.0
            self.elk_side = Side.NONE
        if self.elk_mode in ("LKA", "ELK"):
            self.elk_active_timer += self.DT
            if self.elk_active_timer >= 0.35 and cutoff_ready:
                self.elk_mode = "CUT_OFF"
                self.elk_cutoff_flash = 0.9
                self.elk_active_timer = 0.0
                self.elk_side = Side.NONE
        else:
            if need_intervention:
                cand_side = Side.LEFT if (self.d_center >= 0.0 or d_future >= 0.0) else Side.RIGHT
                is_solid = (cand_side == Side.LEFT and cfg.left_type == "solid") or (
                    cand_side == Side.RIGHT and cfg.right_type == "solid"
                )
                if is_solid:
                    self.elk_side = cand_side
                    self.elk_mode = "ELK"
                    self.elk_active_timer = 0.0
                elif not self.hwa_enabled:
                    self.elk_side = cand_side
                    self.elk_mode = "LKA"
                    self.elk_active_timer = 0.0
            elif self.elk_cutoff_flash <= 0.0:
                self.elk_mode = "SCANNING"

        lka_req = FunctionRequest(
            state=RequestState.REQUEST if self.elk_mode == "LKA" else RequestState.STANDBY,
            side=self.elk_side if self.elk_mode == "LKA" else Side.NONE,
            tlc=0.35 if self.elk_mode == "LKA" else 5.0,
            elk_reason=ElkReason.NONE,
            cancel_reason=CancelReason.NONE,
        )
        elk_req = FunctionRequest(
            state=RequestState.REQUEST if self.elk_mode == "ELK" else RequestState.STANDBY,
            side=self.elk_side if self.elk_mode == "ELK" else Side.NONE,
            tlc=0.25 if self.elk_mode == "ELK" else 5.0,
            elk_reason=ElkReason.SOLID_LINE if self.elk_mode == "ELK" else ElkReason.NONE,
            cancel_reason=CancelReason.NONE,
        )

        c_res = self.bridge.step(
            t_us=t_us,
            v_x=self.v_ego,
            v_lat=self.plant.bicycle.rear_axle_lateral_velocity(),
            yaw_rate=self.plant.bicycle.state.r,
            accel_y=self.ay_mps2,
            steer_wheel_rad=self.plant.eps.angle,
            steer_rate_rps=self.plant.eps.rate,
            left_line=left_line,
            right_line=right_line,
            left_edge=left_edge,
            right_edge=right_edge,
            lane_width=raw_width,
            width_remembered=width_remembered,
            objects=c_objs,
            hwa_enabled=self.hwa_enabled,
            lka_request=lka_req,
            elk_request=elk_req,
            a_lon=self.a_lon,
            acc_target_id=31 if cfg.scenario_key == "lcc_both_lines_lost" else self.acc_target_id,
        )

        if self.elk_mode in ("LKA", "ELK"):
            active_function = self.elk_mode
            active_traj_obj = c_res.elk_traj if c_res.elk_path_valid else None
        elif self.hwa_enabled:
            active_function = "HWA"
            active_traj_obj = c_res.hwa_traj if c_res.hwa_path_valid else None
        else:
            active_function = "NONE"
            active_traj_obj = None

        # Step 200 Hz LTV-MPC + 1 ms RK4 DynamicBicycle
        dt_ctrl = self.DT / self.CTRL_SUBSTEPS
        for sub in range(self.CTRL_SUBSTEPS):
            sub_t = self.t_s + (sub + 1) * dt_ctrl
            sub_us = 1_500_000 + int(round(sub_t * 1_000_000))
            kappa_ff = self._road_kappa(self.s_m + self.v_ego * 0.15)
            self.plant.step_substep(
                t_s=sub_t,
                now_us=sub_us,
                dt_s=dt_ctrl,
                active_fn_name=active_function,
                active_traj=active_traj_obj,
                road_kappa=kappa_ff,
                d_center=self.d_center,
                psi_rel=self.psi_rel,
                v_lat_road=self.v_lat,
                manual_nudge_wheel_rad=0.0,
            )
            self._update_frenet_from_bicycle()

        self.t_s += self.DT

        # Compute excess beyond true ego lane boundary (m)
        d_excess = max(0.0, abs(self.d_center) - (eff_half_w - ego_half_w))
        return {
            "d_center": self.d_center,
            "d_excess": d_excess,
            "ay": self.ay_mps2,
            "steer_deg": math.degrees(self.plant.eps.angle),
            "hwa_valid": c_res.hwa_path_valid,
            "hwa_ms": c_res.hwa_compute_ms,
            "elk_active": active_function in ("LKA", "ELK"),
            "min_clear": min_clear,
        }


# Worker-local cached engines to avoid reloading DLLs 500 times
_WORKER_ENGINES: dict[str, SeededRealtimeSimEngine] = {}


def _run_one_seed(args: tuple[str, int, list[str]]) -> list[dict[str, Any]]:
    scenario_key, seed, engines = args
    cfg = generate_seed_config(scenario_key, seed)
    results: list[dict[str, Any]] = []

    for eng_key in engines:
        sim = _WORKER_ENGINES.get(eng_key)
        if sim is None:
            sim = SeededRealtimeSimEngine(eng_key)
            _WORKER_ENGINES[eng_key] = sim

        sim.reset_with_seed_config(cfg, force_hwa_on=True)
        d_vals = []
        excess_vals = []
        ay_vals = []
        jerk_vals = []
        steer_vals = []
        ms_vals = []
        hwa_invalid = 0
        elk_ticks = 0
        min_clear = 999.0
        prev_ay = sim.ay_mps2

        for _ in range(TICKS):
            st = sim.step_seeded()
            d_vals.append(float(st["d_center"]))
            excess_vals.append(float(st["d_excess"]))
            ay = float(st["ay"])
            ay_vals.append(abs(ay))
            jerk_vals.append(abs((ay - prev_ay) / RealtimeSimEngine.DT))
            prev_ay = ay
            steer_vals.append(abs(float(st["steer_deg"])))
            ms_vals.append(float(st["hwa_ms"]))
            if not st["hwa_valid"]:
                hwa_invalid += 1
            if st["elk_active"]:
                elk_ticks += 1
            if st["min_clear"] < min_clear:
                min_clear = float(st["min_clear"])

        d_arr = np.asarray(d_vals, dtype=np.float64)
        ms_arr = np.asarray(ms_vals, dtype=np.float64)
        d_abs_max = float(np.max(np.abs(d_arr)))
        d_rms = float(np.sqrt(np.mean(d_arr * d_arr)))
        max_excess = float(max(excess_vals))
        dep_ticks = int(sum(1 for x in excess_vals if x > 0.05))
        ay_max = float(max(ay_vals))
        jerk_max = float(max(jerk_vals))
        steer_max = float(max(steer_vals))
        collision = min_clear <= 0.0

        # Pass criteria (stricter for normal/LCC; slightly wider ay allowance for extreme LKA recovery)
        ay_lim = 4.2 if scenario_key in ("lka_drift_curve", "lka_drift_straight") else 3.5
        # For lcc_both_lines_lost, ego follows lead up to ~0.72 m inside lane, so allow excess <= 0.15 m
        exc_lim = 0.15 if scenario_key in ("lcc_both_lines_lost", "lka_drift_curve", "lka_drift_straight") else 0.08
        passed = (not collision) and (hwa_invalid == 0) and (max_excess <= exc_lim) and (ay_max <= ay_lim)

        fail_reasons = []
        if collision:
            fail_reasons.append("COLLISION")
        if hwa_invalid > 0:
            fail_reasons.append(f"HWA_INVALID({hwa_invalid})")
        if max_excess > exc_lim:
            fail_reasons.append(f"LANE_DEP({max_excess:.2f}m)")
        if ay_max > ay_lim:
            fail_reasons.append(f"HIGH_AY({ay_max:.2f})")

        results.append(
            {
                "engine": eng_key,
                "scenario": scenario_key,
                "seed": seed,
                "vp": cfg.vehicle_profile,
                "variants": json.dumps(cfg.variants, sort_keys=True),
                "v_ego": round(cfg.v_ego, 2),
                "init_d": round(cfg.init_d, 3),
                "lane_w": round(cfg.lane_width_base, 2),
                "mu": round(cfg.base_mu, 2),
                "n_traffic": cfg.n_extra_traffic,
                "d_abs_max_m": round(d_abs_max, 4),
                "d_rms_m": round(d_rms, 4),
                "d_end_m": round(float(d_arr[-1]), 4),
                "max_lane_excess_m": round(max_excess, 4),
                "lane_dep_ticks": dep_ticks,
                "ay_max_mps2": round(ay_max, 3),
                "jerk_max_mps3": round(jerk_max, 2),
                "steer_max_deg": round(steer_max, 2),
                "min_clear_m": round(min_clear, 3),
                "collision": collision,
                "hwa_invalid_ticks": hwa_invalid,
                "elk_ticks": elk_ticks,
                "hwa_ms_mean": round(float(ms_arr.mean()), 3),
                "hwa_ms_p95": round(float(np.percentile(ms_arr, 95)), 3),
                "passed": passed,
                "fail_reasons": "|".join(fail_reasons),
            }
        )
    return results


def summarize_results(rows: list[dict[str, Any]], engines: list[str]) -> dict[str, Any]:
    summary: dict[str, Any] = {"overall": {}, "by_scenario": {}, "worst_seeds": {}}
    for eng in engines:
        erows = [r for r in rows if r["engine"] == eng]
        n = len(erows)
        n_pass = sum(1 for r in erows if r["passed"])
        n_coll = sum(1 for r in erows if r["collision"])
        n_inv = sum(1 for r in erows if r["hwa_invalid_ticks"] > 0)
        n_elk = sum(1 for r in erows if r["elk_ticks"] > 0)
        summary["overall"][eng] = {
            "total_runs": n,
            "passed": n_pass,
            "pass_rate_pct": round(100.0 * n_pass / max(n, 1), 2),
            "collisions": n_coll,
            "runs_with_hwa_invalid": n_inv,
            "runs_with_elk_override": n_elk,
            "d_abs_max_mean": round(float(np.mean([r["d_abs_max_m"] for r in erows])), 4),
            "d_abs_max_p95": round(float(np.percentile([r["d_abs_max_m"] for r in erows], 95)), 4),
            "d_rms_mean": round(float(np.mean([r["d_rms_m"] for r in erows])), 4),
            "ay_max_p95": round(float(np.percentile([r["ay_max_mps2"] for r in erows], 95)), 3),
            "hwa_ms_mean": round(float(np.mean([r["hwa_ms_mean"] for r in erows])), 3),
            "hwa_ms_p95": round(float(np.percentile([r["hwa_ms_p95"] for r in erows], 95)), 3),
        }

        worst = sorted(erows, key=lambda r: (r["passed"], -r["max_lane_excess_m"], -r["d_abs_max_m"]))[:15]
        summary["worst_seeds"][eng] = worst

    for sc_key in SCENARIOS:
        summary["by_scenario"][sc_key] = {}
        for eng in engines:
            srows = [r for r in rows if r["engine"] == eng and r["scenario"] == sc_key]
            n = len(srows)
            n_pass = sum(1 for r in srows if r["passed"])
            dmax = [r["d_abs_max_m"] for r in srows]
            drms = [r["d_rms_m"] for r in srows]
            ay = [r["ay_max_mps2"] for r in srows]
            exc = [r["max_lane_excess_m"] for r in srows]
            summary["by_scenario"][sc_key][eng] = {
                "n": n,
                "passed": n_pass,
                "pass_rate_pct": round(100.0 * n_pass / max(n, 1), 1),
                "collisions": sum(1 for r in srows if r["collision"]),
                "hwa_inv_runs": sum(1 for r in srows if r["hwa_invalid_ticks"] > 0),
                "elk_runs": sum(1 for r in srows if r["elk_ticks"] > 0),
                "d_max_mean": round(float(np.mean(dmax)), 3),
                "d_max_p95": round(float(np.percentile(dmax, 95)), 3),
                "d_max_worst": round(float(np.max(dmax)), 3),
                "d_rms_mean": round(float(np.mean(drms)), 3),
                "d_rms_p95": round(float(np.percentile(drms, 95)), 3),
                "excess_max": round(float(np.max(exc)), 3),
                "ay_p95": round(float(np.percentile(ay, 95)), 2),
                "ay_worst": round(float(np.max(ay)), 2),
            }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=50)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--engines", nargs="+", default=["nano_v3", "tcn_v11"])
    args = parser.parse_args()

    work = [(sc_key, seed, args.engines) for sc_key in SCENARIOS for seed in range(args.seeds)]
    total_pairs = len(work)
    print(
        f"=== Multi-Seed realtime_sim Benchmark: {len(SCENARIOS)} scenarios x {args.seeds} seeds "
        f"x {len(args.engines)} engines ({total_pairs * len(args.engines)} total runs, workers={args.workers}) ===",
        flush=True,
    )

    t0 = time.perf_counter()
    all_rows: list[dict[str, Any]] = []
    done = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for res_list in ex.map(_run_one_seed, work, chunksize=4):
            all_rows.extend(res_list)
            done += 1
            if done % 50 == 0 or done == total_pairs:
                elapsed = time.perf_counter() - t0
                print(f"  [{done:3d}/{total_pairs} seed-worlds] elapsed={elapsed:.1f}s", flush=True)

    elapsed = time.perf_counter() - t0
    summary = summarize_results(all_rows, args.engines)
    summary["elapsed_s"] = round(elapsed, 1)
    summary["seeds_per_scenario"] = args.seeds

    OUT_JSON.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    with OUT_CSV.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)

    print(f"\n=== OVERALL SUMMARY ({elapsed:.1f}s) ===", flush=True)
    for eng, m in summary["overall"].items():
        print(
            f"  {eng:8s}: PASS={m['passed']}/{m['total_runs']} ({m['pass_rate_pct']}%) | "
            f"coll={m['collisions']} inv={m['runs_with_hwa_invalid']} elk={m['runs_with_elk_override']} | "
            f"d_max_mean={m['d_abs_max_mean']:.3f}m p95={m['d_abs_max_p95']:.3f}m | "
            f"d_rms={m['d_rms_mean']:.3f}m | ay_p95={m['ay_max_p95']:.2f} | "
            f"hwa={m['hwa_ms_mean']:.3f}ms (p95={m['hwa_ms_p95']:.3f}ms)",
            flush=True,
        )

    print("\n=== PER-SCENARIO BREAKDOWN (nano_v3 vs tcn_v11) ===", flush=True)
    for sc_key, sc_data in summary["by_scenario"].items():
        line = f"  {sc_key:20s}:"
        for eng in args.engines:
            m = sc_data[eng]
            line += (
                f" | {eng} PASS={m['passed']:2d}/{m['n']} ({m['pass_rate_pct']:5.1f}%) "
                f"dmax={m['d_max_mean']:.3f}/{m['d_max_p95']:.3f}/{m['d_max_worst']:.3f} "
                f"rms={m['d_rms_mean']:.3f} ay95={m['ay_p95']:.2f}"
            )
        print(line, flush=True)

    print(f"\nSaved JSON -> {OUT_JSON}\nSaved CSV  -> {OUT_CSV}", flush=True)


if __name__ == "__main__":
    main()
