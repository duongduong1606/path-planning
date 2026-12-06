"""40 Hz 2-DOF Dynamic Bicycle Model + EPS Actuator Delay for realistic LKA/ELK episodes.

Conventions (matching `interfaces/pp_types.h` BASE_LINK):
  - x forward, y left, yaw counter-clockwise (left-positive)
  - d > 0 : ego is to the LEFT of road centerline
  - psi > 0 : ego heading points to the LEFT of road tangent
  - kappa > 0 : road curves to the LEFT
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np


@dataclass
class VehicleParams:
    wheelbase_m: float = 2.82
    lf_m: float = 1.25
    lr_m: float = 1.57
    mass_kg: float = 1750.0
    iz_kgm2: float = 2900.0
    cf_n_per_rad: float = 95000.0
    cr_n_per_rad: float = 105000.0
    steering_ratio: float = 15.0
    max_wheel_angle_rad: float = 0.45
    max_steer_wheel_rate_rps: float = 6.0
    eps_tau_s: float = 0.11  # Realistic EPS lag (80..150 ms)
    vehicle_width_m: float = 1.92

    @classmethod
    def sample_random(cls, rng: np.random.Generator) -> "VehicleParams":
        wb = float(rng.uniform(2.65, 3.05))
        lf = wb * float(rng.uniform(0.42, 0.48))
        lr = wb - lf
        mass = float(rng.uniform(1450.0, 2200.0))
        return cls(
            wheelbase_m=wb,
            lf_m=lf,
            lr_m=lr,
            mass_kg=mass,
            iz_kgm2=mass * (wb * 0.46) ** 2,
            cf_n_per_rad=float(rng.uniform(80000.0, 115000.0)),
            cr_n_per_rad=float(rng.uniform(90000.0, 125000.0)),
            steering_ratio=float(rng.uniform(13.5, 16.5)),
            eps_tau_s=float(rng.uniform(0.08, 0.15)),
            vehicle_width_m=float(rng.uniform(1.82, 2.08)),
        )


@dataclass
class VehicleState:
    s: float = 0.0
    d: float = 0.0
    psi: float = 0.0
    vx: float = 20.0
    vy: float = 0.0
    yaw_rate: float = 0.0
    delta_wheel: float = 0.0
    lat_accel: float = 0.0


class DynamicBicycle40Hz:
    """Semi-implicit Euler 2-DOF dynamic bicycle model stepped at 40 Hz (with 4 substeps)."""

    def __init__(self, params: VehicleParams) -> None:
        self.p = params

    def step(
        self,
        st: VehicleState,
        delta_wheel_cmd: float,
        kappa_road: float,
        dt: float = 0.025,
        substeps: int = 4,
    ) -> tuple[VehicleState, float, float, float]:
        """Advance state by dt; return (new_state, ego_dx, ego_dy, ego_dyaw)."""
        p = self.p
        h = dt / substeps
        max_wheel_rate = p.max_steer_wheel_rate_rps / p.steering_ratio

        s, d, psi = st.s, st.d, st.psi
        vx = max(st.vx, 2.0)
        vy, r, delta = st.vy, st.yaw_rate, st.delta_wheel

        ego_dx = 0.0
        ego_dy = 0.0
        ego_dyaw = 0.0
        ay_last = 0.0

        for _ in range(substeps):
            # EPS first-order actuator lag + rate & angle saturation
            cmd = float(np.clip(delta_wheel_cmd, -p.max_wheel_angle_rad, p.max_wheel_angle_rad))
            ddelta = (cmd - delta) / max(p.eps_tau_s, 0.02)
            ddelta = float(np.clip(ddelta, -max_wheel_rate, max_wheel_rate))
            delta = float(np.clip(delta + ddelta * h, -p.max_wheel_angle_rad, p.max_wheel_angle_rad))

            # Tire slip angles & linear lateral tire forces (with mild tanh saturation)
            alpha_f = delta - math.atan2(vy + p.lf_m * r, vx)
            alpha_r = -math.atan2(vy - p.lr_m * r, vx)
            fy_f = p.cf_n_per_rad * 0.14 * math.tanh(alpha_f / 0.14)
            fy_r = p.cr_n_per_rad * 0.14 * math.tanh(alpha_r / 0.14)

            ay_body = (fy_f * math.cos(delta) + fy_r) / p.mass_kg
            vy_dot = ay_body - vx * r
            r_dot = (p.lf_m * fy_f * math.cos(delta) - p.lr_m * fy_r) / p.iz_kgm2

            vy += vy_dot * h
            r += r_dot * h
            ay_last = ay_body

            # Local base_link displacement
            ego_dx += vx * h
            ego_dy += vy * h
            ego_dyaw += r * h

            # Frenet curvilinear progress along road centerline
            denom = max(1.0 - kappa_road * d, 0.25)
            s_dot = (vx * math.cos(psi) - vy * math.sin(psi)) / denom
            d_dot = vx * math.sin(psi) + vy * math.cos(psi)
            psi_dot = r - kappa_road * s_dot

            s += s_dot * h
            d += d_dot * h
            psi += psi_dot * h

        new_st = VehicleState(
            s=s, d=d, psi=psi, vx=vx, vy=vy,
            yaw_rate=r, delta_wheel=delta, lat_accel=ay_last,
        )
        return new_st, ego_dx, ego_dy, ego_dyaw


def lane_center_cubic_in_ego(
    d: float, psi: float, kappa: float, dkappa_ds: float
) -> np.ndarray:
    """Exact local cubic y_center(x) = c0 + c1*x + c2*x^2 + c3*x^3 in ego base_link."""
    c0 = -d
    c1 = -math.tan(float(np.clip(psi, -0.45, 0.45)))
    c2 = 0.5 * kappa
    c3 = dkappa_ds / 6.0
    return np.array([c0, c1, c2, c3], dtype=np.float32)
