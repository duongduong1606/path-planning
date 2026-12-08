"""Professional 40 Hz / 200 Hz closed-loop simulation engine:
- 2 separated C11 planners: HWA (Holistic/Nano + CILQR) & ELK/LKA (Dual-Branch Observer)
- OSQP 200 Hz LTV-MPC + Safety Supervisor tracking C11 Trajectory outputs
- 1 ms RK4 DynamicBicycle + EPS actuator + Crosswind/RoadBank/Friction disturbances
"""

from __future__ import annotations

import math
import threading
import time

from realtime_sim.c_bridge import DualC11Bridge, HWA_ENGINES
from realtime_sim.physics_and_mpc import ClosedLoopPlantAndMPC
from realtime_sim.scenarios import SCENARIOS, VEHICLE_PROFILES, SimObject, build_scenario_objects, road_curvature_at

from interfaces import (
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


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def _wrap_angle(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


class RealtimeSimEngine:
    """Thread-safe 40 Hz simulation engine with 200 Hz LTV-MPC & 1 ms RK4 DynamicBicycle."""

    DT = 0.025  # 40 Hz planner period
    CTRL_SUBSTEPS = 5  # 200 Hz LTV-MPC & EPS period (5 ms)

    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.bridge = DualC11Bridge()
        self.plant = ClosedLoopPlantAndMPC("VP-0", 24.0)
        self.scenario_key = "nominal_highway"
        self.vehicle_profile = "VP-0"
        self.variants: dict[str, str] = {}
        self.hwa_enabled = True
        self.reset(self.scenario_key)

    def reset(
        self,
        scenario_key: str | None = None,
        variants: dict[str, str] | None = None,
        vehicle_profile: str | None = None,
    ) -> None:
        with self.lock:
            if scenario_key is not None and scenario_key in SCENARIOS:
                self.scenario_key = scenario_key
            if vehicle_profile is not None and vehicle_profile in VEHICLE_PROFILES:
                self.vehicle_profile = vehicle_profile
            sc = SCENARIOS[self.scenario_key]
            if variants is not None:
                self.variants = dict(variants)
            else:
                self.variants = dict(sc.default_variants)

            self.hwa_enabled = sc.default_hwa_on
            self.t_s = 0.0
            self.s_m = 0.0
            self.v_ego = sc.v_ego
            self.v_cruise = sc.v_ego
            self.a_lon = 0.0
            self.acc_target_id = 0
            self.lead_gap_m: float | None = None

            self.road_x = 0.0
            self.road_y = 0.0
            self.road_yaw = 0.0
            init_kappa = road_curvature_at(self.scenario_key, 0.0)

            self.plant.reset(
                profile_name=self.vehicle_profile,
                speed_mps=self.v_ego,
                init_d=sc.init_d,
                init_vlat=sc.init_v_lat,
                init_kappa=init_kappa,
                disturbance_profiles=sc.disturbance_profiles,
                base_mu=sc.base_mu,
            )
            self.bridge.reset(self.plant.vehicle_cfg)

            rx, ry, rpsi = self.plant.bicycle.rear_axle()
            self.bridge.prefill_ego_history(self.v_ego, rx, ry, rpsi)

            self.d_center = sc.init_d
            self.psi_rel = _wrap_angle(rpsi - self.road_yaw)
            self.v_lat = sc.init_v_lat
            self.ay_mps2 = self.plant.bicycle.a_y

            self.elk_mode = "SCANNING"  # "SCANNING" | "LKA" | "ELK" | "CUT_OFF"
            self.elk_active_timer = 0.0
            self.elk_cutoff_flash = 0.0
            self.elk_side = Side.NONE
            self.nudge_timer = 0.0
            self.nudge_dir = 0.0

            self.prev_raw_right_w = sc.lane_width_base * 0.5
            self.remembered_width = sc.lane_width_base
            self.mixed_lock_active = (self.scenario_key == "elk_mixed_45m")
            self.objects: list[SimObject] = build_scenario_objects(self.scenario_key, self.variants, self.s_m)

            # Pre-warm C11 TCN ring-buffers at initial state so t=0 has no cold-start transient
            self._prewarm_c11_buffers(sc, init_kappa)

            hw = sc.lane_width_base * 0.5
            self.last_snapshot = self._build_snapshot(
                edge_flags=[], cycle_ms=0.0, road_edge_unstable=False, hwa_offset=0.0,
                raw_left_c0=hw, raw_right_c0=-hw, raw_c2=0.5 * init_kappa, true_c2=0.5 * init_kappa,
                true_left_hw=hw, true_right_hw=hw, mixed_div_d=None,
                hwa_traj=[], elk_traj=[], active_traj=[], active_function="NONE",
                cutoff_ready=True, vis_objs=[], hwa_compute_ms=0.0, elk_compute_ms=0.0,
                hwa_path_valid=False, elk_path_valid=False,
                dyn_info={"crosswind_mps": 0.0, "aero_force_n": 0.0, "bank_deg": 0.0, "mu": sc.base_mu, "slip_deg": 0.0},
            )

    def _prewarm_c11_buffers(self, sc, init_kappa: float) -> None:
        hw = sc.lane_width_base * 0.5
        c1 = -math.tan(self.psi_rel)
        c2 = 0.5 * init_kappa
        lt = LineType.SOLID if sc.left_type == "solid" else LineType.DASHED
        rt = LineType.SOLID if sc.right_type == "solid" else LineType.DASHED
        cam_var = (0.03 ** 2, 0.002 ** 2, 0.0, 0.0)
        ll = LaneLine(hw - self.d_center, c1, c2, 0.0, cam_var, 0.0, 80.0, 1.0, lt, lt == LineType.DASHED, LineStatus.MEASURED, 0.0)
        rl = LaneLine(-hw - self.d_center, c1, c2, 0.0, cam_var, 0.0, 80.0, 1.0, rt, rt == LineType.DASHED, LineStatus.MEASURED, 0.0)
        le = RoadEdge(hw - self.d_center + 0.6, c1, c2, 0.0, cam_var, 0.0, 80.0, 1.0, RoadEdgeType.GUARDRAIL, LineStatus.MEASURED, 0.0)
        re = RoadEdge(-hw - self.d_center - 0.6, c1, c2, 0.0, cam_var, 0.0, 80.0, 1.0, RoadEdgeType.CURB, LineStatus.MEASURED, 0.0)
        sb = FunctionRequest(RequestState.STANDBY, Side.NONE, 5.0, ElkReason.NONE, CancelReason.NONE)
        rx, ry, rpsi = self.plant.bicycle.rear_axle()
        vy_rear = self.plant.bicycle.rear_axle_lateral_velocity()
        self.bridge.ego_hist.clear()
        # Seed prior poses before k=0 so ego_motion(t_w - 25ms, t_w) has valid physical history at k=0
        for k_pre in range(-4, 0):
            t_pre = 1_000_000 + k_pre * 25_000
            dt_back = (20 - k_pre) * 0.025
            xw = rx - self.v_ego * dt_back * math.cos(rpsi)
            yw = ry - self.v_ego * dt_back * math.sin(rpsi)
            self.bridge.record_ego_pose(t_pre, xw, yw, rpsi)
        # Populate contiguous history ending at t=1_475_000 (25 ms before first real step at t=1_500_000)
        for k in range(20):
            t_w = 1_000_000 + k * 25_000
            dt_back = (20 - k) * 0.025
            xw = rx - self.v_ego * dt_back * math.cos(rpsi)
            yw = ry - self.v_ego * dt_back * math.sin(rpsi)
            self.bridge.record_ego_pose(t_w, xw, yw, rpsi)
            self.bridge.step(
                t_us=t_w, v_x=self.v_ego, v_lat=vy_rear,
                yaw_rate=self.plant.bicycle.state.r, accel_y=self.plant.bicycle.a_y,
                steer_wheel_rad=self.plant.eps.angle, steer_rate_rps=0.0,
                left_line=ll, right_line=rl, left_edge=le, right_edge=re,
                lane_width=sc.lane_width_base, width_remembered=False, objects=[],
                hwa_enabled=self.hwa_enabled, lka_request=sb, elk_request=sb,
            )

    def set_hwa_enabled(self, enabled: bool) -> None:
        with self.lock:
            self.hwa_enabled = bool(enabled)
            # Suppress LKA whenever HWA is enabled (UN R79 arbitration: avoid HWA vs LKA conflict)
            if self.hwa_enabled and self.elk_mode == "LKA":
                self.elk_mode = "SCANNING"
                self.elk_active_timer = 0.0
                self.elk_side = Side.NONE

    def set_vehicle_profile(self, profile: str) -> None:
        with self.lock:
            if profile in VEHICLE_PROFILES:
                self.reset(self.scenario_key, self.variants, profile)

    def set_hwa_engine(self, engine_key: str) -> None:
        with self.lock:
            if engine_key in HWA_ENGINES:
                self.bridge.set_hwa_engine(engine_key)
                self.reset(self.scenario_key, self.variants, self.vehicle_profile)

    def set_cilqr_tuning(self, tuning: dict[str, float]) -> None:
        with self.lock:
            self.bridge.apply_cilqr_tuning(tuning)
            if isinstance(self.last_snapshot, dict):
                self.last_snapshot["cilqr_tuning"] = {k: round(v, 4) for k, v in self.bridge.cilqr_tuning.items()}
                self.last_snapshot["cilqr_tuning_supported"] = self.bridge.supports_cilqr_tuning()

    def reset_cilqr_tuning(self) -> None:
        with self.lock:
            self.bridge.reset_cilqr_tuning()
            if isinstance(self.last_snapshot, dict):
                self.last_snapshot["cilqr_tuning"] = {k: round(v, 4) for k, v in self.bridge.cilqr_tuning.items()}
                self.last_snapshot["cilqr_tuning_supported"] = self.bridge.supports_cilqr_tuning()

    def set_variants(self, variants: dict[str, str]) -> None:
        with self.lock:
            merged = dict(self.variants)
            merged.update(variants)
            self.reset(self.scenario_key, merged, self.vehicle_profile)

    def trigger_nudge(self, direction: float) -> None:
        with self.lock:
            self.nudge_dir = 1.0 if direction >= 0 else -1.0
            self.nudge_timer = 0.55

    def _lane_geometry(self, s: float) -> tuple[float, float, float, float | None]:
        sc = SCENARIOS[self.scenario_key]
        kappa = road_curvature_at(self.scenario_key, s)
        if self.scenario_key == "lcc_truck_pass":
            lw = 2.95 if "2.95" in self.variants.get("lane_width", "3.50m") else 3.50
            return lw * 0.5, lw * 0.5, kappa, None
        if self.scenario_key == "elk_widening_lane":
            extra = 0.0
            if s > 110.0:
                extra = 1.90 * _clamp((s - 110.0) / 55.0, 0.0, 1.0)
            return 1.75, 1.75 + extra, kappa, None
        if self.scenario_key == "elk_mixed_45m":
            return 1.575, 2.925, kappa, -1.575
        hw = sc.lane_width_base * 0.5
        return hw, hw, kappa, None

    def _update_frenet_from_bicycle(self) -> None:
        rx, ry, rpsi = self.plant.bicycle.rear_axle()
        for _ in range(4):
            dx = rx - self.road_x
            dy = ry - self.road_y
            ds = dx * math.cos(self.road_yaw) + dy * math.sin(self.road_yaw)
            kappa_s = road_curvature_at(self.scenario_key, self.s_m + 0.5 * ds)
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

    def _compute_acc_idm(self) -> tuple[float, int, float | None]:
        """Intelligent Driver Model (IDM) ACC for longitudinal safe-gap following."""
        ego_len = 4.6
        ego_w = self.plant.profile.width_with_mirrors
        best_lead: SimObject | None = None
        best_gap = 1e9
        for obj in self.objects:
            dx = obj.s - self.s_m
            if dx <= -1.0 or dx > 120.0:
                continue
            lat_sep = abs(obj.d_world - self.d_center)
            corridor_half = 0.5 * (obj.width + ego_w) + 0.25
            # In mixed 4.5m lane, motorbikes in the right strip (-2.2m) stay outside ego's 3.15m corridor
            if self.scenario_key == "elk_mixed_45m" and obj.kind == "motorbike":
                continue
            if lat_sep < corridor_half:
                gap = dx - 0.5 * (obj.length + ego_len)
                if gap < best_gap:
                    best_gap = gap
                    best_lead = obj

        v = max(self.v_ego, 0.1)
        v0 = max(self.v_cruise, 1.0)
        a_max = 1.6
        b_comf = 2.4
        free_term = 1.0 - (v / v0) ** 4
        if best_lead is None:
            return _clamp(a_max * free_term, -3.5, a_max), 0, None

        dv = v - best_lead.v_s
        s0 = 8.0
        t_headway = 1.55
        s_star = s0 + max(0.0, v * t_headway + (v * dv) / (2.0 * math.sqrt(a_max * b_comf)))
        safe_gap = max(best_gap, 1.0)
        a_idm = a_max * (free_term - (s_star / safe_gap) ** 2)
        return _clamp(a_idm, -4.5, a_max), best_lead.obj_id, round(best_gap, 2)

    def step(self) -> dict:
        with self.lock:
            t_start = time.perf_counter_ns()
            sc = SCENARIOS[self.scenario_key]
            # Stamp at current simulation time BEFORE stepping plant, and record current ego pose first
            t_us = 1_500_000 + int(round(self.t_s * 1_000_000))
            rx_now, ry_now, rpsi_now = self.plant.bicycle.rear_axle()
            self.bridge.record_ego_pose(t_us, rx_now, ry_now, rpsi_now)

            # Advance traffic safely without colliding or teleporting onto Ego
            for obj in self.objects:
                if self.scenario_key == "lcc_both_lines_lost" and obj.obj_id == 31:
                    # Keep lead vehicle 20m ahead inside Lead-Follow ODD (v<=60km/h, |d|<=0.65m, |vy|<=0.35m/s)
                    obj.s = self.s_m + 20.0
                    obj.v_s = self.v_ego
                    lbeh = self.variants.get("lead_behavior", "shift_left")
                    if self.t_s < 2.0 or lbeh == "straight":
                        obj.d_world = 0.0
                    elif lbeh == "shift_left":
                        u = _clamp((self.t_s - 2.0) / 4.5, 0.0, 1.0)
                        obj.d_world = 0.65 * 0.5 * (1.0 - math.cos(math.pi * u))
                    elif lbeh == "weave":
                        obj.d_world = 0.65 * math.sin(2.0 * math.pi * (self.t_s - 2.0) / 10.0)
                elif abs(obj.d_world) < 1.0:
                    v_mod = obj.v_s + 0.6 * math.sin(0.25 * self.t_s + obj.obj_id)
                    obj.s += v_mod * self.DT
                    # Keep in-lane lead vehicle ahead; never wrap behind ego into a rear-end collision
                    if obj.s - self.s_m < 8.0:
                        obj.s = self.s_m + 65.0
                    elif obj.s - self.s_m > 135.0:
                        obj.s = self.s_m + 85.0
                else:
                    obj.s += obj.v_s * self.DT
                    if obj.s - self.s_m < -40.0:
                        obj.s = self.s_m + (90.0 if obj.v_s <= self.v_ego else -32.0)
                    elif obj.s - self.s_m > 125.0:
                        obj.s = self.s_m + (-32.0 if obj.v_s > self.v_ego else 90.0)

            # Update longitudinal ACC (IDM)
            self.a_lon, self.acc_target_id, self.lead_gap_m = self._compute_acc_idm()
            self.v_ego = _clamp(self.v_ego + self.a_lon * self.DT, 5.0, self.v_cruise + 0.5)
            self.plant.speed_mps = self.v_ego

            true_left_hw, true_right_hw, true_kappa, mixed_div_d = self._lane_geometry(self.s_m)
            true_c2 = 0.5 * true_kappa

            edge_flags: list[str] = []
            raw_left_c0 = true_left_hw - self.d_center
            raw_right_c0 = -true_right_hw - self.d_center
            left_status = LineStatus.MEASURED
            right_status = LineStatus.MEASURED
            raw_c2 = true_c2

            # 60 m no-marking zone (s in [25m, 85m]: 30m entry + 30m follow, then markings return)
            both_lines_lost = (self.scenario_key == "lcc_both_lines_lost" and 25.0 <= self.s_m <= 85.0)
            if both_lines_lost:
                left_status = LineStatus.LOST
                right_status = LineStatus.LOST
                raw_left_c0 = 0.0
                raw_right_c0 = 0.0
                edge_flags.append("BOTH_LINES_LOST (60m GAP)")

            if self.scenario_key == "lcc_line_fault":
                fmode = self.variants.get("fault_mode", "jump")
                if fmode == "loss" and 3.0 <= (self.t_s % 12.0) <= 8.0:
                    left_status = LineStatus.LOST
                    raw_left_c0 = 0.0
                    edge_flags.append("LEFT_LINE_LOST")
                elif fmode == "jump" and 2.5 <= (self.t_s % 12.0) <= 8.5:
                    jump = 0.52 if ((self.t_s % 12.0) < 5.5) else -0.45
                    raw_left_c0 += jump
                    edge_flags.append(f"PERCEPTION_LINE_JUMP ({jump:+.2f}m)")

            if self.scenario_key == "lcc_curvature_error" and 55.0 <= self.s_m <= 175.0:
                raw_c2 = -0.8 * true_c2 if (self.s_m % 80.0) < 40.0 else 2.4 * true_c2
                edge_flags.append("CURVATURE_EST_MISMATCH")

            road_edge_unstable = False
            if self.scenario_key == "elk_widening_lane":
                dw_dt = (true_right_hw - self.prev_raw_right_w) / self.DT
                if true_right_hw > 2.05 or abs(dw_dt) > 0.20:
                    road_edge_unstable = True
                    edge_flags.append("WIDENING_EDGE_UNSTABLE -> KEEP_CENTER")
            self.prev_raw_right_w = true_right_hw

            if self.scenario_key == "elk_mixed_45m" and mixed_div_d is not None:
                flicker = int(self.t_s / 0.45) % 2 == 1
                raw_right_c0 = (-2.925 if flicker else mixed_div_d) - self.d_center
                self.mixed_lock_active = False
                edge_flags.append("MIXED_4.5M_FLICKER_RAW")

            # Pass 100% RAW perception directly into C11 DLLs (zero Python pre-filtering or reconstruction)
            raw_c1 = -math.tan(self.psi_rel)
            if left_status == LineStatus.LOST and right_status == LineStatus.LOST:
                raw_width = self.remembered_width
                width_remembered = True
            elif left_status == LineStatus.LOST or right_status == LineStatus.LOST:
                raw_width = self.remembered_width
                width_remembered = True
            else:
                raw_width = max(0.0, raw_left_c0 - raw_right_c0)
                width_remembered = False

            l_type = LineType.SOLID if sc.left_type == "solid" else LineType.DASHED
            r_type = LineType.SOLID if sc.right_type == "solid" else LineType.DASHED

            left_lost = (left_status == LineStatus.LOST)
            right_lost = (right_status == LineStatus.LOST)
            cam_var = (0.03 ** 2, 0.002 ** 2, 0.0, 0.0)
            zero_var = (0.0, 0.0, 0.0, 0.0)

            left_line = LaneLine(
                c0=0.0 if left_lost else raw_left_c0,
                c1=0.0 if left_lost else raw_c1,
                c2=0.0 if left_lost else raw_c2,
                c3=0.0, variance=zero_var if left_lost else cam_var,
                view_range_start=0.0, view_range_end=0.0 if left_lost else 80.0,
                confidence=0.0 if left_lost else 1.0,
                type=l_type, crossable=(l_type == LineType.DASHED),
                status=left_status, predicted_duration=0.0,
            )
            right_line = LaneLine(
                c0=0.0 if right_lost else raw_right_c0,
                c1=0.0 if right_lost else raw_c1,
                c2=0.0 if right_lost else raw_c2,
                c3=0.0, variance=zero_var if right_lost else cam_var,
                view_range_start=0.0, view_range_end=0.0 if right_lost else 80.0,
                confidence=0.0 if right_lost else 1.0,
                type=r_type, crossable=(r_type == LineType.DASHED),
                status=right_status, predicted_duration=0.0,
            )
            true_left_edge_c0 = (true_left_hw - self.d_center) + 0.6
            true_right_edge_c0 = (-true_right_hw - self.d_center) - 0.6
            left_edge = RoadEdge(
                c0=0.0 if both_lines_lost else true_left_edge_c0,
                c1=0.0 if both_lines_lost else raw_c1,
                c2=0.0 if both_lines_lost else raw_c2,
                c3=0.0, variance=zero_var if both_lines_lost else cam_var,
                view_range_start=0.0, view_range_end=0.0 if both_lines_lost else 80.0,
                confidence=0.0 if both_lines_lost else 1.0,
                type=RoadEdgeType.GUARDRAIL,
                status=LineStatus.LOST if both_lines_lost else LineStatus.MEASURED,
                predicted_duration=0.0,
            )
            right_edge = RoadEdge(
                c0=0.0 if both_lines_lost else true_right_edge_c0,
                c1=0.0 if both_lines_lost else raw_c1,
                c2=0.0 if both_lines_lost else raw_c2,
                c3=0.0,
                variance=zero_var if both_lines_lost else cam_var,
                view_range_start=0.0, view_range_end=0.0 if both_lines_lost else 80.0,
                confidence=0.0 if both_lines_lost else (0.35 if road_edge_unstable else 1.0),
                type=RoadEdgeType.CURB,
                status=LineStatus.LOST if both_lines_lost else (LineStatus.PREDICTED if road_edge_unstable else LineStatus.MEASURED),
                predicted_duration=0.0,
            )

            c_objs: list[Object] = []
            vis_objs: list[dict] = []
            c_psi, s_psi = math.cos(self.psi_rel), math.sin(self.psi_rel)
            for obj in self.objects:
                dx = obj.s - self.s_m
                dy = obj.d_world - self.d_center
                # Rotate object position & velocity into Ego BASE_LINK (matches sim/sensors/object_sensor.py)
                bx = c_psi * dx + s_psi * dy
                by = -s_psi * dx + c_psi * dy
                bvx = obj.v_s * c_psi
                bvy = -obj.v_s * s_psi
                c_objs.append(
                    Object(
                        id=obj.obj_id, x=bx, y=by, vx=bvx, vy=bvy,
                        heading=-self.psi_rel, length=obj.length, width=obj.width, existence_probability=0.95,
                    )
                )
                vis_objs.append(
                    {
                        "id": obj.obj_id, "kind": obj.kind, "s_rel": round(dx, 3),
                        "d_world": round(obj.d_world, 3), "v_s": round(obj.v_s, 2),
                        "length": obj.length, "width": obj.width,
                    }
                )

            eff_half_w = (true_left_hw + true_right_hw) * 0.5
            ego_half_w = self.plant.profile.width_with_mirrors * 0.5
            d_margin = max(0.35, eff_half_w - ego_half_w)
            cutoff_ready = (abs(self.d_center) < 0.10) and (abs(self.v_lat) < 0.15)

            d_future = self.d_center + self.v_lat * 0.65
            moving_outward_left = (self.d_center > 0.45 and self.v_lat > 0.12) or (self.d_center > d_margin - 0.05)
            moving_outward_right = (self.d_center < -0.45 and self.v_lat < -0.12) or (self.d_center < -(d_margin - 0.05))
            need_intervention = moving_outward_left or moving_outward_right or (abs(d_future) > d_margin + 0.05)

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
                    is_solid = (cand_side == Side.LEFT and sc.left_type == "solid") or (
                        cand_side == Side.RIGHT and sc.right_type == "solid"
                    )
                    if is_solid:
                        # ELK remains armed as emergency solid-line / road-edge safety net
                        self.elk_side = cand_side
                        self.elk_mode = "ELK"
                        self.elk_active_timer = 0.0
                    elif not self.hwa_enabled:
                        # LKA is disabled while HWA is ON to prevent HWA vs LKA conflict
                        self.elk_side = cand_side
                        self.elk_mode = "LKA"
                        self.elk_active_timer = 0.0
                elif self.elk_cutoff_flash <= 0.0:
                    self.elk_mode = "SCANNING"

            lka_req = FunctionRequest(
                state=RequestState.REQUEST if self.elk_mode == "LKA" else RequestState.STANDBY,
                side=self.elk_side if self.elk_mode == "LKA" else Side.NONE,
                tlc=0.35 if self.elk_mode == "LKA" else 5.0,
                elk_reason=ElkReason.NONE, cancel_reason=CancelReason.NONE,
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
                acc_target_id=31 if self.scenario_key == "lcc_both_lines_lost" else self.acc_target_id,
            )

            if self.hwa_enabled and not c_res.hwa_path_valid:
                edge_flags.append("HWA_PATH_INVALID_DISENGAGED")

            hwa_offset = 0.0
            # Pure raw C11 trajectory visualization (no anchoring, no bias masking, no Python overrides)
            hwa_traj_xy = [[round(x, 3), round(y, 3)] for x, y in c_res.hwa_traj_xy] if (self.hwa_enabled and c_res.hwa_traj_xy) else []
            elk_traj_xy = [[round(x, 3), round(y, 3)] for x, y in c_res.elk_traj_xy] if self.elk_mode in ("LKA", "ELK") else []
            if hwa_traj_xy:
                hwa_offset = round(float(hwa_traj_xy[min(10, len(hwa_traj_xy) - 1)][1]) + self.d_center, 3)

            if self.elk_mode in ("LKA", "ELK"):
                active_function = self.elk_mode
                active_traj_obj = c_res.elk_traj if c_res.elk_path_valid else None
                active_traj_xy = elk_traj_xy
            elif self.hwa_enabled:
                active_function = "HWA"
                active_traj_obj = c_res.hwa_traj if c_res.hwa_path_valid else None
                active_traj_xy = hwa_traj_xy
            else:
                active_function = "NONE"
                active_traj_obj = None
                active_traj_xy = []

            dt_ctrl = self.DT / self.CTRL_SUBSTEPS
            dyn_info = {}
            for sub in range(self.CTRL_SUBSTEPS):
                sub_t = self.t_s + (sub + 1) * dt_ctrl
                sub_us = 1_500_000 + int(round(sub_t * 1_000_000))
                nudge_rad = 0.0
                if self.nudge_timer > 0.0:
                    nudge_rad = self.nudge_dir * 0.035
                    self.nudge_timer = max(0.0, self.nudge_timer - dt_ctrl)
                kappa_ff = road_curvature_at(self.scenario_key, self.s_m + self.v_ego * 0.15)
                dyn_info = self.plant.step_substep(
                    t_s=sub_t,
                    now_us=sub_us,
                    dt_s=dt_ctrl,
                    active_fn_name=active_function,
                    active_traj=active_traj_obj,
                    road_kappa=kappa_ff,
                    d_center=self.d_center,
                    psi_rel=self.psi_rel,
                    v_lat_road=self.v_lat,
                    manual_nudge_wheel_rad=nudge_rad,
                )
                self._update_frenet_from_bicycle()
                true_kappa = road_curvature_at(self.scenario_key, self.s_m)

            self.t_s += self.DT
            cycle_ms = (time.perf_counter_ns() - t_start) / 1e6

            snap = self._build_snapshot(
                edge_flags=edge_flags,
                cycle_ms=cycle_ms,
                road_edge_unstable=road_edge_unstable,
                hwa_offset=hwa_offset,
                raw_left_c0=raw_left_c0,
                raw_right_c0=raw_right_c0,
                raw_c2=raw_c2,
                true_c2=true_c2,
                true_left_hw=true_left_hw,
                true_right_hw=true_right_hw,
                mixed_div_d=mixed_div_d,
                hwa_traj=hwa_traj_xy,
                elk_traj=elk_traj_xy,
                active_traj=active_traj_xy,
                active_function=active_function,
                cutoff_ready=cutoff_ready,
                vis_objs=vis_objs,
                hwa_compute_ms=c_res.hwa_compute_ms,
                elk_compute_ms=c_res.elk_compute_ms,
                hwa_path_valid=c_res.hwa_path_valid,
                elk_path_valid=c_res.elk_path_valid,
                dyn_info=dyn_info,
                left_line_lost=(left_status == LineStatus.LOST),
                right_line_lost=(right_status == LineStatus.LOST),
            )
            self.last_snapshot = snap
            return snap

    def _build_snapshot(
        self,
        edge_flags: list[str],
        cycle_ms: float,
        road_edge_unstable: bool,
        hwa_offset: float,
        raw_left_c0: float,
        raw_right_c0: float,
        raw_c2: float,
        true_c2: float,
        true_left_hw: float,
        true_right_hw: float,
        mixed_div_d: float | None,
        hwa_traj: list[list[float]],
        elk_traj: list[list[float]],
        active_traj: list[list[float]],
        active_function: str,
        cutoff_ready: bool,
        vis_objs: list[dict],
        hwa_compute_ms: float,
        elk_compute_ms: float,
        hwa_path_valid: bool,
        elk_path_valid: bool,
        dyn_info: dict,
        left_line_lost: bool = False,
        right_line_lost: bool = False,
    ) -> dict:
        sc = SCENARIOS[self.scenario_key]
        mpc_d = self.plant.last_mpc_diag
        return {
            "t_s": round(self.t_s, 3),
            "s_m": round(self.s_m, 2),
            "v_ego": round(self.v_ego, 2),
            "a_lon": round(self.a_lon, 2),
            "acc_mode": "FOLLOW" if self.acc_target_id > 0 else "CRUISE",
            "lead_gap_m": self.lead_gap_m,
            "d_center": round(self.d_center, 4),
            "v_lat": round(self.v_lat, 4),
            "psi_deg": round(math.degrees(self.psi_rel), 2),
            "steer_deg": round(math.degrees(self.plant.delta_wheel_actual), 2),
            "steer_cmd_deg": round(math.degrees(self.plant.delta_wheel_cmd), 2),
            "ay_mps2": round(self.ay_mps2, 3),
            "slip_deg": round(float(dyn_info.get("slip_deg", 0.0)), 2),
            "crosswind_mps": round(float(dyn_info.get("crosswind_mps", 0.0)), 2),
            "aero_force_n": round(float(dyn_info.get("aero_force_n", 0.0)), 1),
            "bank_deg": round(float(dyn_info.get("bank_deg", 0.0)), 2),
            "mu": round(float(dyn_info.get("mu", sc.base_mu)), 2),
            "vehicle_profile": self.vehicle_profile,
            "vehicle_profiles": VEHICLE_PROFILES,
            "hwa_engine": self.bridge.hwa_engine_key,
            "hwa_enabled": self.hwa_enabled,
            "cilqr_tuning": {k: round(v, 4) for k, v in self.bridge.cilqr_tuning.items()},
            "cilqr_tuning_supported": self.bridge.supports_cilqr_tuning(),
            "elk_scanning": True,
            "elk_active_mode": self.elk_mode,
            "active_function": active_function,
            "cutoff_ready": cutoff_ready,
            "edge_flags": edge_flags,
            "road_edge_unstable": road_edge_unstable,
            "mixed_lane_locked": self.mixed_lock_active,
            "hwa_offset_m": round(hwa_offset, 3),
            "raw_left_c0": round(raw_left_c0, 3),
            "raw_right_c0": round(raw_right_c0, 3),
            "raw_c2": round(raw_c2, 6),
            "true_c2": round(true_c2, 6),
            "true_left_w": round(true_left_hw, 3),
            "true_right_w": round(true_right_hw, 3),
            "mixed_divider_d": mixed_div_d,
            "left_type": sc.left_type,
            "right_type": sc.right_type,
            "left_line_lost": left_line_lost,
            "right_line_lost": right_line_lost,
            "hwa_traj": hwa_traj,
            "elk_traj": elk_traj,
            "active_traj": active_traj,
            "hwa_path_valid": hwa_path_valid,
            "elk_path_valid": elk_path_valid,
            "hwa_compute_ms": hwa_compute_ms,
            "elk_compute_ms": elk_compute_ms,
            "mpc_solver": mpc_d.solver,
            "mpc_status": mpc_d.status,
            "mpc_solve_ms": round(mpc_d.solve_time_ms, 3),
            "supervisor_limited": mpc_d.supervisor_limited,
            "objects": vis_objs,
            "scenario_key": self.scenario_key,
            "scenario_title": sc.title,
            "scenario_desc": sc.description,
            "variants": self.variants,
            "hwa_version": self.bridge.hwa_version,
            "elk_version": self.bridge.elk_version,
            "cycle_ms": round(cycle_ms, 2),
        }
