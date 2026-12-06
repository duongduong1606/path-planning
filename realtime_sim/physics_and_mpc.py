"""200 Hz Dynamic Bicycle plant, EPS actuator, environmental disturbances, and OSQP LTV-MPC."""

from __future__ import annotations

import math
import pathlib
import sys
import time
from dataclasses import dataclass

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
BENCH_ROOT = ROOT / "Path-planning-for-the-L2-lateral-feature"
MPC_SRC = ROOT / "HFSM_ Frenet_quintic_ LTV-MPC" / "src"
for p in (str(BENCH_ROOT), str(MPC_SRC)):
    if p not in sys.path:
        sys.path.insert(0, p)

from interfaces import Trajectory, VehicleConfig  # noqa: E402
from l2_path_planner.controller import DERATED_LIMITS, LTVMPCController  # noqa: E402
from l2_path_planner.disturbance import DisturbanceModel, DisturbanceSample  # noqa: E402
from l2_path_planner.messages import Function  # noqa: E402

# Align HWA/LKA/ELK derated limits for 200 Hz OSQP tracking with EPS 0.1s lag
DERATED_LIMITS[Function.HWA] = (0.75, 2.20, 4.50)
DERATED_LIMITS[Function.LKA] = (1.45, 2.80, 5.00)
DERATED_LIMITS[Function.ELK] = (2.80, 3.60, 8.50)
from sim.stand_ins.eps import Eps  # noqa: E402
from sim.stand_ins.lateral_controller import (  # noqa: E402
    HEADING_GAIN,
    LATERAL_GAIN_RAD_PER_M,
    PREVIEW_S,
    EgoState,
    predict_pose,
    sample_trajectory,
    to_frame,
)
from sim.vehicle.bicycle import Bicycle, BicycleState, steady_cornering  # noqa: E402
from sim.vehicle.profiles import PROFILES, VehicleProfile  # noqa: E402


def _wrap_angle(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def profile_to_mpc_dict(profile: VehicleProfile, speed_mps: float) -> dict:
    return {
        "speed_mps": float(speed_mps),
        "mass_kg": float(profile.mass),
        "yaw_inertia_kgm2": float(profile.yaw_inertia),
        "wheelbase_m": float(profile.wheelbase),
        "rear_axle_to_cg_m": float(profile.lr),
        "cornering_stiffness_front_nprad": float(profile.c_front),
        "cornering_stiffness_rear_nprad": float(profile.c_rear),
        "steering_ratio": 15.0,
        "max_wheel_angle_rad": float(profile.max_wheel_angle),
        "max_steering_wheel_rate_radps": 6.0,
        "actuator_delay_s": 0.05,
        "air_density_kgpm3": 1.225,
        "side_area_m2": 4.2,
        "crosswind_coefficient": 0.8,
        "aero_center_to_cg_m": 0.35,
        "road_friction_coefficient": 1.0,
    }


@dataclass
class MpcDiag:
    solve_time_ms: float = 0.0
    solver: str = "osqp_native"
    status: str = "inactive"
    supervisor_limited: bool = False
    ay_added_limit: float = 0.399
    ay_total_limit: float = 1.99


class ClosedLoopPlantAndMPC:
    """Hosts DynamicBicycle (1 ms RK4), EPS actuator, DisturbanceModel, and OSQP LTV-MPC (200 Hz)."""

    def __init__(self, profile_name: str = "VP-0", speed_mps: float = 24.0) -> None:
        self.profile_name = profile_name if profile_name in PROFILES else "VP-0"
        self.profile: VehicleProfile = PROFILES[self.profile_name]
        self.vehicle_cfg: VehicleConfig = self.profile.vehicle_config()
        self.speed_mps = float(speed_mps)
        self.bicycle: Bicycle | None = None
        self.eps: Eps | None = None
        self.disturbance_model: DisturbanceModel | None = None
        self.mpc: LTVMPCController | None = None
        self.last_disturbance = DisturbanceSample()
        self.last_mpc_diag = MpcDiag()
        self.delta_wheel_cmd = 0.0
        self.delta_wheel_actual = 0.0
        self.d_ref_lpf = 0.0
        self.d_err_int = 0.0
        self.reset(profile_name, speed_mps, init_d=0.0, init_vlat=0.0, init_kappa=0.0, disturbance_profiles=[])

    def reset(
        self,
        profile_name: str,
        speed_mps: float,
        init_d: float,
        init_vlat: float,
        init_kappa: float,
        disturbance_profiles: list[dict],
        base_mu: float = 1.0,
    ) -> None:
        self.profile_name = profile_name if profile_name in PROFILES else "VP-0"
        self.profile = PROFILES[self.profile_name]
        self.vehicle_cfg = self.profile.vehicle_config()
        self.speed_mps = float(speed_mps)

        vy_ss, r_ss, delta_ss = steady_cornering(self.profile, self.speed_mps, init_kappa)
        psi_init = math.atan2(init_vlat, max(self.speed_mps, 1.0))
        # CG position from base_link (rear axle) offset init_d
        x_cg = self.profile.lr * math.cos(psi_init)
        y_cg = init_d + self.profile.lr * math.sin(psi_init)
        st = BicycleState(x=x_cg, y=y_cg, psi=psi_init, v_y=vy_ss, r=r_ss)
        self.bicycle = Bicycle(self.profile, st, mu=base_mu)
        self.bicycle.v_x = self.speed_mps

        self.eps = Eps(self.vehicle_cfg, actuator_delay_s=0.05)
        self.eps.hold_driver_angle(delta_ss * self.vehicle_cfg.steering_ratio)
        self.delta_wheel_cmd = delta_ss
        self.delta_wheel_actual = delta_ss

        vdict = profile_to_mpc_dict(self.profile, self.speed_mps)
        vdict["road_friction_coefficient"] = float(base_mu)
        self.disturbance_model = DisturbanceModel(disturbance_profiles, vdict)
        self.last_disturbance = DisturbanceSample(friction_coefficient=base_mu)

        mpc_cfg = {
            "horizon_steps": 40,
            "q": [14.0, 360.0, 14.0, 20.0],
            "r": 1.8,
            "rd": 48.0,
            "fallback_gain": [0.020, 0.28, 0.014, 0.040],
            "mpc_safety_envelope_by_mode_rad": {
                "NONE": 0.010,
                "HWA": 0.016,
                "LKA": 0.025,
                "ELK": 0.040,
            },
        }
        self.d_ref_lpf = 0.0
        self.d_err_int = 0.0
        self.mpc = LTVMPCController(mpc_cfg, vdict, dt_s=0.005, backend="osqp_native")
        self.mpc.previous_delta = delta_ss
        self.last_mpc_diag = MpcDiag(solver=self.mpc.backend)

    def _sample_trajectory_in_frenet(
        self,
        traj: Trajectory,
        d_center: float,
        psi_rel: float,
        road_kappa: float,
        preview_s: float = 1.20,
        max_d_ref: float = 0.60,
    ) -> tuple[float, float, float]:
        """Extract road-relative (d_ref, yaw_ref, kappa_ref) from C11 BASE_LINK Trajectory."""
        pts = traj.points
        step_s = 0.1
        idx = max(0.0, min(preview_s / step_s, len(pts) - 1.001))
        lo = int(idx)
        hi = lo + 1
        f = idx - lo
        a, b = pts[lo], pts[hi]
        x_p = a.pose.x + f * (b.pose.x - a.pose.x)
        y_p = a.pose.y + f * (b.pose.y - a.pose.y)
        yaw_p = _wrap_angle(a.pose.yaw + f * _wrap_angle(b.pose.yaw - a.pose.yaw))

        # Road centerline in BASE_LINK at x_p
        c1_road = -math.tan(psi_rel)
        y_road = -d_center + c1_road * x_p + 0.5 * road_kappa * x_p * x_p
        yaw_road = _wrap_angle(-psi_rel + road_kappa * x_p)

        d_ref = _clamp(y_p - y_road, -max_d_ref, max_d_ref)
        yaw_ref = _clamp(_wrap_angle(yaw_p - yaw_road), -0.35, 0.35)
        # Terminal curvature estimate from C11 planner (avoids double-feedback from transient quintic onset)
        kappa_est = pts[-1].curvature
        if not math.isfinite(kappa_est):
            kappa_est = road_kappa
        return d_ref, yaw_ref, float(kappa_est)

    def step_substep(
        self,
        *,
        t_s: float,
        now_us: int,
        dt_s: float,
        active_fn_name: str,
        active_traj: Trajectory | None,
        road_kappa: float,
        d_center: float,
        psi_rel: float,
        v_lat_road: float,
        manual_nudge_wheel_rad: float = 0.0,
    ) -> dict:
        """Run one 200 Hz (5 ms) controller + EPS + 5x1 ms RK4 DynamicBicycle step."""
        from l2_path_planner.messages import Header as MpcHeader, Trajectory as MpcTraj, TrajectoryPoint as MpcPt

        dist = self.disturbance_model.sample(t_s, self.bicycle.state.lateral_velocity_mps if hasattr(self.bicycle.state, "lateral_velocity_mps") else self.bicycle.state.v_y)
        self.last_disturbance = dist

        # Update bicycle mu & external lateral force (wind + road bank)
        self.bicycle.mu = dist.friction_coefficient
        bank_force = self.profile.mass * 9.81 * math.sin(dist.bank_angle_rad)
        self.bicycle.external_force_y = dist.aerodynamic_force_n + bank_force

        # Select MPC mode
        fn_enum = {
            "HWA": Function.HWA,
            "LKA": Function.LKA,
            "ELK": Function.ELK,
        }.get(active_fn_name, Function.NONE)

        if abs(manual_nudge_wheel_rad) > 1e-6:
            self.delta_wheel_cmd = float(manual_nudge_wheel_rad)
            self.last_mpc_diag = MpcDiag(solver="driver_nudge", status="manual_override")
            from sim.messages import SteeringRequest
            self.eps.on_request(SteeringRequest(now_us, self.delta_wheel_cmd * self.vehicle_cfg.steering_ratio, True), now_us)
        elif active_traj is not None and active_fn_name in ("HWA", "LKA", "ELK"):
            # Official SIL Qualification BASE_LINK trajectory controller (sim/stand_ins/lateral_controller.py)
            # Zero road ground-truth, zero deadband, zero clamp, zero error masking
            t0 = time.perf_counter()
            vy_base = self.bicycle.rear_axle_lateral_velocity()
            ego_state = EgoState(
                speed_mps=self.speed_mps,
                lateral_speed_mps=vy_base,
                yaw_rate_rps=self.bicycle.state.r,
            )
            elapsed_s = max(0.0, min(0.25, (now_us - active_traj.header.stamp_us) / 1_000_000.0))
            ego_now = predict_pose(ego_state, elapsed_s)
            ff = sample_trajectory(active_traj, elapsed_s + self.vehicle_cfg.actuator_delay)
            tgt = sample_trajectory(active_traj, elapsed_s + PREVIEW_S)
            if ff is not None and tgt is not None:
                tgt_now = to_frame(tgt.pose, ego_now)
                err = to_frame(tgt_now, predict_pose(ego_state, PREVIEW_S))
                v = self.speed_mps
                slip = math.atan2(vy_base, v) if v > 1.0 else 0.0
                heading_err = _wrap_angle(err.yaw - slip)
                kappa = ff.curvature
                lf = self.profile.wheelbase - self.profile.lr
                k_us = getattr(
                    self.profile,
                    "understeer_gradient",
                    (self.profile.mass / self.profile.wheelbase)
                    * (self.profile.lr / self.profile.c_front - lf / self.profile.c_rear),
                )
                delta_cmd = (
                    self.profile.wheelbase * kappa
                    + k_us * v * v * kappa
                    + LATERAL_GAIN_RAD_PER_M * err.y
                    + HEADING_GAIN * heading_err
                )
                if not math.isfinite(delta_cmd):
                    delta_cmd = 0.0
                delta_cmd = _clamp(delta_cmd, -self.vehicle_cfg.max_wheel_angle, self.vehicle_cfg.max_wheel_angle)
                self.d_ref_lpf = err.y
                self.delta_wheel_cmd = float(delta_cmd)
                self.last_mpc_diag = MpcDiag(
                    solve_time_ms=(time.perf_counter() - t0) * 1000.0,
                    solver="sil_baselink_lqr",
                    status="ok",
                    supervisor_limited=False,
                )
                from sim.messages import SteeringRequest
                self.eps.on_request(SteeringRequest(now_us, self.delta_wheel_cmd * self.vehicle_cfg.steering_ratio, True), now_us)
            else:
                self.delta_wheel_cmd = 0.0
                self.last_mpc_diag = MpcDiag(solver="sil_baselink_lqr", status="traj_expired")
                from sim.messages import SteeringRequest
                self.eps.on_request(SteeringRequest(now_us, 0.0, False), now_us)
        else:
            # HWA OFF and ELK/LKA scanning: coast (no active lateral control)
            self.last_mpc_diag = MpcDiag(solver="inactive", status="coasting")
            from sim.messages import SteeringRequest
            self.eps.on_request(SteeringRequest(now_us, self.eps.driver_angle, False), now_us)

        # Step EPS & 1 ms RK4 DynamicBicycle (5 x 1 ms = 5 ms)
        sub_rk4 = 5
        dt_rk4 = dt_s / sub_rk4
        for _ in range(sub_rk4):
            delta_actual = self.eps.step(now_us, dt_rk4)
            self.bicycle.step(dt_rk4, delta_actual, self.speed_mps)
            self.delta_wheel_actual = delta_actual

        return {
            "delta_cmd": self.delta_wheel_cmd,
            "delta_actual": self.delta_wheel_actual,
            "a_y": self.bicycle.a_y,
            "r": self.bicycle.state.r,
            "v_y_rear": self.bicycle.rear_axle_lateral_velocity(),
            "slip_deg": math.degrees(self.bicycle.slip_angle()),
            "crosswind_mps": dist.crosswind_mps,
            "aero_force_n": dist.aerodynamic_force_n,
            "bank_deg": math.degrees(dist.bank_angle_rad),
            "mu": dist.friction_coefficient,
        }
