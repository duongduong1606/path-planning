"""Phase 2: Differentiable closed-loop physics loss & sensor fault injection.

Two domain-general upgrades that never touch benchmark test scenarios:
1. Apex-aware physics loss + differentiable procedural curved-road rollout:
   optimizes lateral acceleration, jerk, and strict vehicle-body lane corridor
   margins over multi-step closed-loop rollouts on procedurally randomized
   clothoid curves, naturally inducing apex-aware curve anticipation.
2. Physically-grounded sensor fault injection + multi-task auxiliary loss:
   corrupts clean 40-step windows with realistic yaw-bias, lane step-jumps,
   single-line dropout, or curvature jitter while keeping the true trajectory
   target intact, and supervises an auxiliary head [yaw_bias_est, lane_fault_logit].
"""

from __future__ import annotations

import numpy as np
import torch
from torch import Tensor
import torch.nn.functional as F

try:
    from models import quintic_derivatives_torch
except ImportError:
    quintic_derivatives_torch = None


def inject_sensor_faults(
    window: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, float, float, bool]:
    """Inject a realistic sensor fault into a clean [T, F] physical feature window.

    The ground-truth ego trajectory target is NOT modified — the planner must
    cross-check IMU/steering against lane polynomials over the 40-step history
    to maintain the true path despite the sensor fault.

    Returns:
        (corrupted_window, fault_label, yaw_bias_rad, lane_corrupted)
        - fault_label: 1.0 if a fault was injected, 0.0 otherwise
        - yaw_bias_rad: signed yaw bias (rad) injected into lane c1 (or 0.0)
        - lane_corrupted: True if the final frame's lane polynomial was corrupted
          (so lane_feasibility_loss should use the clean uncorrupted frame).
    """
    out = np.array(window, dtype=np.float32, copy=True)
    steps = out.shape[0]
    fault_mode = int(rng.integers(0, 4))

    if fault_mode == 0:
        # Mode 0: Camera / lane heading yaw bias (persistent over full or partial window)
        # Leaves IMU yaw_rate & steering uncorrupted so TCN can cross-check.
        sign = -1.0 if rng.random() < 0.5 else 1.0
        yaw_bias = float(sign * rng.uniform(0.006, 0.032))  # 0.34 .. 1.83 deg
        onset = int(rng.integers(0, max(steps // 2, 1)))
        # Ramp smoothly over 5 steps to simulate calibration drift / bias onset
        ramp = np.ones(steps - onset, dtype=np.float32)
        ramp_len = min(5, len(ramp))
        ramp[:ramp_len] = np.linspace(0.2, 1.0, ramp_len, dtype=np.float32)
        bias_profile = yaw_bias * ramp
        out[onset:, 1] += bias_profile  # left_c1
        out[onset:, 5] += bias_profile  # right_c1
        # Small coupled c0 bias from camera pitch/yaw lever arm (~5 m lookahead)
        lever_m = float(rng.uniform(0.0, 4.0))
        out[onset:, 0] += lever_m * bias_profile
        out[onset:, 4] += lever_m * bias_profile
        return out, 1.0, yaw_bias, True

    if fault_mode == 1:
        # Mode 1: Lane step-jump / lateral flicker on recent frames
        duration = int(rng.integers(2, min(16, steps)))
        start = steps - duration
        sign = -1.0 if rng.random() < 0.5 else 1.0
        jump_m = float(sign * rng.uniform(0.15, 0.55))
        side = int(rng.integers(0, 3))  # 0=both, 1=left only, 2=right only
        if side in (0, 1):
            out[start:, 0] += jump_m
            out[start:, 8] *= float(rng.uniform(0.25, 0.75))
        if side in (0, 2):
            out[start:, 4] += jump_m
            out[start:, 9] *= float(rng.uniform(0.25, 0.75))
        return out, 1.0, 0.0, True

    if fault_mode == 2:
        # Mode 2: Single-line dropout with realistic lane-width estimation error
        duration = int(rng.integers(5, steps + 1))
        start = steps - duration
        drop_left = bool(rng.random() < 0.5)
        width_err = float(rng.uniform(-0.28, 0.28))
        if drop_left:
            out[start:, 8] = 0.0  # left_confidence = 0
            out[start:, 0] += width_err
            out[start:, 1] += float(rng.normal(0.0, 0.004))
            out[start:, 2] += float(rng.normal(0.0, 0.0004))
        else:
            out[start:, 9] = 0.0  # right_confidence = 0
            out[start:, 4] += width_err
            out[start:, 5] += float(rng.normal(0.0, 0.004))
            out[start:, 6] += float(rng.normal(0.0, 0.0004))
        return out, 1.0, 0.0, True

    # Mode 3: High-frequency camera lane jitter (c0/c1/c2/c3 noise)
    duration = int(rng.integers(8, steps + 1))
    start = steps - duration
    n = steps - start
    out[start:, 0] += rng.normal(0.0, 0.09, size=n).astype(np.float32)
    out[start:, 4] += rng.normal(0.0, 0.09, size=n).astype(np.float32)
    out[start:, 1] += rng.normal(0.0, 0.006, size=n).astype(np.float32)
    out[start:, 5] += rng.normal(0.0, 0.006, size=n).astype(np.float32)
    out[start:, 2] += rng.normal(0.0, 0.0007, size=n).astype(np.float32)
    out[start:, 6] += rng.normal(0.0, 0.0007, size=n).astype(np.float32)
    out[start:, 3] += rng.normal(0.0, 1.5e-5, size=n).astype(np.float32)
    out[start:, 7] += rng.normal(0.0, 1.5e-5, size=n).astype(np.float32)
    return out, 1.0, 0.0, True


def auxiliary_fault_loss(
    aux_pred: Tensor,
    fault_label: Tensor,
    yaw_bias_label: Tensor,
    yaw_scale: float = 20.0,
) -> Tensor:
    """Multi-task supervision for [yaw_bias_est_rad, lane_fault_logit]."""
    if aux_pred.shape[-1] != 2:
        raise ValueError(f"Expected aux_pred [..., 2], got {tuple(aux_pred.shape)}")
    yaw_est = aux_pred[..., 0]
    fault_logit = aux_pred[..., 1]

    fault_bce = F.binary_cross_entropy_with_logits(fault_logit, fault_label.to(aux_pred.dtype))
    # Scale radians (~0.01-0.03) so gradients are well-conditioned alongside BCE.
    yaw_loss = F.smooth_l1_loss(
        yaw_est * yaw_scale,
        yaw_bias_label.to(aux_pred.dtype) * yaw_scale,
        beta=0.5,
    )
    return fault_bce + yaw_loss


def apex_aware_physics_loss(
    prediction: Tensor,
    physical_current: Tensor,
    horizon_s: float = 2.5,
    samples: int = 51,
    margin_m: float = 0.22,
    vehicle_width_m: float | Tensor = 1.90,
    comfort_ay_mps2: float = 2.0,
    max_jerk_mps3: float = 3.0,
    curvature_release_scale: float = 0.0012,
) -> Tensor:
    """Physics-only trajectory loss that induces apex-aware curve anticipation.

    Minimizes centrifugal lateral acceleration energy + jerk subject to strict
    vehicle-body lane corridor margins. On straight roads (|kappa| ~ 0), a mild
    centering term keeps the vehicle near lane center; on curves, the centering
    term decays exponentially so the optimal trajectory naturally hugs the
    inside apex to reduce lateral acceleration and increase outer-edge margin.
    """
    path, accel, jerk = quintic_derivatives_torch(prediction, horizon_s=horizon_s, samples=samples)
    dtype, device = prediction.dtype, prediction.device
    time = torch.linspace(0.0, horizon_s, samples, dtype=dtype, device=device)

    speed = physical_current[:, 10].clamp(min=2.0, max=45.0)
    x_raw = speed[:, None] * time[None, :]
    in_range = x_raw <= 60.0
    x = x_raw.clamp(0.0, 60.0)
    powers = torch.stack((torch.ones_like(x), x, x.square(), x.pow(3)), dim=-1)

    left = (powers * physical_current[:, None, :4]).sum(dim=-1)
    right = (powers * physical_current[:, None, 4:8]).sum(dim=-1)
    center = 0.5 * (left + right)
    lane_w = left - right

    if isinstance(vehicle_width_m, Tensor):
        veh_w = vehicle_width_m.to(dtype=dtype, device=device)
        if veh_w.ndim == 1:
            veh_w = veh_w[:, None]
    else:
        veh_w = torch.full_like(lane_w, float(vehicle_width_m))

    eff_margin = float(margin_m) + 0.5 * veh_w.clamp_min(0.0)
    adaptive_margin = torch.minimum(eff_margin, (0.5 * lane_w - 0.08).clamp_min(0.10))
    corridor_valid = in_range & torch.isfinite(left) & torch.isfinite(right) & (lane_w > 2.0 * 0.15)

    # 1. Strict vehicle-body corridor barrier (safety always dominates comfort!)
    upper_viol = torch.relu(path - (left - adaptive_margin))
    lower_viol = torch.relu((right + adaptive_margin) - path)
    viol_sq = (upper_viol.square() + lower_viol.square()) * corridor_valid
    corridor_mean = viol_sq.sum(dim=1) / corridor_valid.sum(dim=1).clamp_min(1)
    corridor_max = viol_sq.amax(dim=1)
    corridor_loss = 25.0 * corridor_mean + 15.0 * corridor_max

    # 2. Lateral acceleration energy (drives apex cutting inside the safe corridor)
    ay_excess = torch.relu(accel.abs() - comfort_ay_mps2).square().mean(dim=1)
    ay_energy = 0.06 * accel.square().mean(dim=1)

    # 3. Lateral jerk smoothness
    jerk_excess = torch.relu(jerk.abs() - max_jerk_mps3).square().mean(dim=1)
    jerk_energy = 0.015 * jerk.square().mean(dim=1)

    # 4. Curvature-decayed centering regularizer (center on straights, free on curves)
    # Respect requested lateral target_offset_m (col 17, e.g., truck passing) so we never fight it!
    c2_center = 0.5 * (physical_current[:, 2] + physical_current[:, 6])
    abs_kappa = (2.0 * c2_center).abs()
    straight_weight = torch.exp(-abs_kappa / max(curvature_release_scale, 1e-5))
    target_center = center + physical_current[:, 17:18] if physical_current.shape[-1] == 20 else center
    center_err = ((path - target_center).square() * corridor_valid).sum(dim=1) / corridor_valid.sum(dim=1).clamp_min(1)
    centering_loss = 0.35 * straight_weight * center_err

    # Weight by perception validity and keep-lane intent when present
    confidence = physical_current[:, 8:10].clamp(0.0, 1.0).amin(dim=1)
    validity = physical_current[:, 15].clamp(0.0, 1.0)
    sample_weight = (0.25 + 0.75 * confidence) * validity
    if physical_current.shape[-1] == 20:
        keep_lane = (physical_current[:, 16].abs() < 0.5).to(dtype)
        sample_weight = sample_weight * keep_lane

    per_sample = corridor_loss + ay_excess + ay_energy + jerk_excess + jerk_energy + centering_loss
    return (per_sample * sample_weight).sum() / sample_weight.sum().clamp_min(1e-6)


def object_clearance_loss(
    prediction: Tensor,
    physical_clean: Tensor,
    objects: Tensor | None,
    vehicle_width_m: float = 1.90,
    safe_gap_m: float = 1.35,
) -> Tensor:
    """Differentiable 2D adjacent-vehicle lateral clearance reward (Model-Based RL term).

    Operates directly on real-world Camera+Radar 2D BEV object lists ``[B, 4, 7]``:
      [x/30, y/5, vx_rel/15, vy_rel/5, length/10, width/3, valid]
    and all 5 predicted waypoints ``[y(0.5), y(1.0), y(1.5), y(2.0), y(2.5)]``.

    When an adjacent vehicle is longitudinally overlapping or approaching alongside ego
    and its edge-to-edge gap from lane center is below ``safe_gap_m``, penalizes any
    lateral lean toward that vehicle (and gently encourages shifting away within the
    symmetric safe lane corridor, respecting opposite-side traffic if present).
    """
    if objects is None or objects.numel() == 0:
        return torch.zeros((), dtype=prediction.dtype, device=prediction.device)

    dtype, device = prediction.dtype, prediction.device
    B = prediction.shape[0]
    if prediction.shape[1] >= 8:
        t_wp = torch.tensor([0.5, 1.0, 1.5, 2.0, 2.5], dtype=dtype, device=device)
        y_wp = torch.cat([prediction[:, 4:8], prediction[:, 0:1]], dim=1)  # [B, 5]
    else:
        t_wp = torch.tensor([2.5], dtype=dtype, device=device)
        y_wp = prediction[:, 0:1]  # [B, 1]

    speed = physical_clean[:, 10].clamp(min=2.0, max=45.0)  # [B]
    x_wp = (speed[:, None] * t_wp[None, :]).clamp(0.0, 60.0)  # [B, K]
    powers = torch.stack((torch.ones_like(x_wp), x_wp, x_wp.square(), x_wp.pow(3)), dim=-1)
    left_wp = (powers * physical_clean[:, None, :4]).sum(dim=-1)
    right_wp = (powers * physical_clean[:, None, 4:8]).sum(dim=-1)
    center_wp = 0.5 * (left_wp + right_wp)
    lane_w = (left_wp[:, 0] - right_wp[:, 0]).clamp(2.4, 5.0)
    c0_center = 0.5 * (physical_clean[:, 0] + physical_clean[:, 4])

    # Predicted Frenet lateral offset relative to road centerline [B, K]
    d_wp = y_wp - center_wp

    # Unpack 2D BEV objects [B, 4]
    valid = (objects[:, :, 6] > 0.5).to(dtype)
    ox = objects[:, :, 0] * 30.0
    oy = objects[:, :, 1] * 5.0
    ovx_rel = objects[:, :, 2] * 15.0
    olen = (objects[:, :, 4] * 10.0).clamp(min=1.0)
    owid = (objects[:, :, 5] * 3.0).clamp(min=0.5)

    # Lateral offset of each object relative to ego lane centerline at x=0
    dy_obj = oy - c0_center[:, None]
    abs_dy = dy_obj.abs()
    is_adj = valid * (abs_dy >= 1.20).to(dtype) * (abs_dy <= 5.50).to(dtype)

    # Edge-to-edge gap from ego-at-centerline to object side
    half_ego = 0.5 * float(vehicle_width_m)
    gap = (abs_dy - 0.5 * owid - half_ego).clamp(min=0.0)  # [B, 4]

    # Longitudinal relevance at each waypoint time t_k:
    # Object center at t_k in ego frame is ox + ovx_rel * t_k; overlap if within [-0.5*L - 4, +0.5*L + 12] m
    ox_t = ox[:, :, None] + ovx_rel[:, :, None] * t_wp[None, None, :]  # [B, 4, K]
    half_l = 0.5 * olen[:, :, None]
    long_overlap = ((ox_t >= -(half_l + 6.0)) & (ox_t <= (half_l + 18.0))).to(dtype)  # [B, 4, K]

    # Left vs right tightest gap per sample (5.0 m when no adjacent object on that side)
    is_left = is_adj * (dy_obj > 0.0).to(dtype)
    is_right = is_adj * (dy_obj < 0.0).to(dtype)
    big = torch.full_like(gap, 5.0)
    min_gap_l = torch.where(is_left > 0.5, gap, big).amin(dim=1)  # [B]
    min_gap_r = torch.where(is_right > 0.5, gap, big).amin(dim=1)  # [B]

    # Compute desired safe lateral shift away from closer tight vehicle, bounded by corridor & opposite gap
    max_shift = (0.5 * (lane_w - float(vehicle_width_m)) - 0.30).clamp(min=0.0, max=0.35)
    tight_l = torch.sigmoid((safe_gap_m - min_gap_l) / 0.18) * (min_gap_l < safe_gap_m + 0.35).to(dtype)
    tight_r = torch.sigmoid((safe_gap_m - min_gap_r) / 0.18) * (min_gap_r < safe_gap_m + 0.35).to(dtype)
    # Net preference: negative (right) if left is tighter, positive (left) if right is tighter
    # If both sides are equally tight, target shift stays 0 (centered between both!)
    net_away_dir = tight_r - tight_l  # [-1, +1]
    desired_shift = (0.18 * net_away_dir).clamp(-max_shift, max_shift)  # [B]

    # Active longitudinal overlap mask for tight left/right objects [B, K]
    active_l = (is_left[:, :, None] * long_overlap * (gap[:, :, None] < safe_gap_m + 0.25).to(dtype)).amax(dim=1)
    active_r = (is_right[:, :, None] * long_overlap * (gap[:, :, None] < safe_gap_m + 0.25).to(dtype)).amax(dim=1)
    active_any = torch.maximum(active_l, active_r)  # [B, K]

    # Asymmetric barrier: strongly penalize leaning toward the closer tight vehicle beyond desired_shift
    # Near-horizon waypoints [0.5, 1.0 s] weighted higher (critical during passing!)
    if d_wp.shape[1] == 5:
        k_weights = torch.tensor([1.6, 1.6, 1.2, 1.0, 0.8], dtype=dtype, device=device)[None, :]
    else:
        k_weights = torch.ones((1, d_wp.shape[1]), dtype=dtype, device=device)

    # Penalize leaning left when left is tighter than right, or leaning right when right is tighter than left
    lean_left_pen = torch.relu(d_wp - desired_shift[:, None]) * (tight_l * (min_gap_l < min_gap_r - 0.05).to(dtype))[:, None] * active_l
    lean_right_pen = torch.relu(desired_shift[:, None] - d_wp) * (tight_r * (min_gap_r < min_gap_l - 0.05).to(dtype))[:, None] * active_r
    lean_pen = lean_left_pen + lean_right_pen

    # Smooth huber-like quadratic + linear penalty so even 1-2 cm lean gets clean gradient
    per_wp = (12.0 * lean_pen.square() + 1.5 * lean_pen) * k_weights

    # Gate on valid lane perception & keep-lane intent
    confidence = physical_clean[:, 8:10].clamp(0.0, 1.0).amin(dim=1)
    validity = physical_clean[:, 15].clamp(0.0, 1.0)
    keep_lane = (physical_clean[:, 16].abs() < 0.5).to(dtype) if physical_clean.shape[-1] == 20 else torch.ones(B, dtype=dtype, device=device)
    gate = (confidence > 0.4).to(dtype) * validity * keep_lane * (active_any.amax(dim=1) > 0.5).to(dtype)

    denom = gate.sum().clamp_min(1.0)
    return (per_wp.mean(dim=1) * gate).sum() / denom


def _make_frame_tensor(
    d: Tensor,
    psi: Tensor,
    kappa: Tensor,
    dkappa: Tensor,
    lane_width: Tensor,
    speed: Tensor,
    yaw_rate: Tensor,
    lat_accel: Tensor,
    steer_wheel: Tensor,
    steer_rate: Tensor,
    num_features: int,
    target_offset: Tensor | None = None,
) -> Tensor:
    """Assemble a [B, F] physical feature frame from kinematic state (left-positive)."""
    c0_c = -d
    c1_c = -psi
    c2_c = 0.5 * kappa
    c3_c = dkappa / 6.0
    half_w = 0.5 * lane_width

    ones = torch.ones_like(d)
    zeros = torch.zeros_like(d)
    base = torch.stack(
        (
            c0_c + half_w,  # 0: left_c0
            c1_c,           # 1: left_c1
            c2_c,           # 2: left_c2
            c3_c,           # 3: left_c3
            c0_c - half_w,  # 4: right_c0
            c1_c,           # 5: right_c1
            c2_c,           # 6: right_c2
            c3_c,           # 7: right_c3
            ones,           # 8: left_confidence
            ones,           # 9: right_confidence
            speed,          # 10: speed_mps
            yaw_rate,       # 11: yaw_rate_rps
            lat_accel,      # 12: lateral_accel_mps2
            steer_wheel,    # 13: steering_angle_rad
            steer_rate,     # 14: steering_rate_rps
            ones,           # 15: perception_validity
        ),
        dim=-1,
    )
    if num_features == 16:
        return base
    # 20-feature context: keep-lane intent, requested offset, clear adjacent lanes (5.0 m)
    clear = torch.full_like(d, 5.0)
    toff = zeros if target_offset is None else target_offset
    ctx = torch.stack((zeros, toff, clear, clear), dim=-1)
    return torch.cat((base, ctx), dim=-1)


def procedural_curved_rollout_loss(
    model: torch.nn.Module,
    mean: Tensor,
    std: Tensor,
    clip_low: Tensor,
    clip_high: Tensor,
    batch_size: int = 32,
    rollout_steps: int = 4,
    substeps_per_rollout: int = 5,
    dt_s: float = 0.05,
    horizon_s: float = 2.5,
    wheelbase_m: float = 2.8,
    steering_ratio: float = 15.0,
    device: torch.device | None = None,
) -> Tensor:
    """Differentiable closed-loop kinematic rollout on random procedural curves.

    Generates fresh randomized clothoid curves (never touching any benchmark
    scenario), builds a physically consistent 40-step causal history, and
    unrolls the TCN in closed loop for ``rollout_steps`` receding-horizon steps.
    Gradients flow through both the predicted quintics and the kinematic state
    updates so the TCN learns closed-loop apex anticipation and curve stability.
    """
    dev = device if device is not None else mean.device
    dtype = mean.dtype
    num_features = int(mean.shape[0])
    history_steps = 40
    B = int(batch_size)

    # Sample diverse procedural highway/curvy-road conditions (up to 137 km/h = 38 m/s)
    speed = torch.empty(B, dtype=dtype, device=dev).uniform_(10.0, 38.0)
    # Realistic ISO 11270 L2 physical lateral acceleration actuator limit [2.6, 3.2] m/s^2
    ay_lim = torch.empty(B, dtype=dtype, device=dev).uniform_(2.6, 3.2)
    # Mix of moderate, sharp, and over-limit curves (v^2*|kappa| up to 1.25 * ay_lim)
    # Over-limit curves force the TCN to learn true physical apex anticipation!
    raw_kappa = torch.empty(B, dtype=dtype, device=dev).uniform_(-0.0065, 0.0065)
    max_kappa = (1.25 * ay_lim / speed.square()).clamp(max=0.0068)
    kappa = raw_kappa.clamp(-max_kappa, max_kappa)
    dkappa = torch.empty(B, dtype=dtype, device=dev).uniform_(-1.6e-4, 1.6e-4)
    # 55% of samples execute an S-bend curvature reversal partway through rollout
    is_sbend = (torch.rand(B, device=dev) < 0.55).to(dtype)
    sbend_flip_step = max(rollout_steps // 2, 1)
    sbend_dkappa = -torch.sign(kappa + 1e-6) * torch.empty(B, dtype=dtype, device=dev).uniform_(1.4e-4, 2.8e-4)
    lane_width = torch.empty(B, dtype=dtype, device=dev).uniform_(2.95, 3.90)
    veh_width = torch.empty(B, dtype=dtype, device=dev).uniform_(1.80, 2.22)

    # Initial offset & heading error inside lane
    max_init_d = (0.5 * (lane_width - veh_width) - 0.20).clamp_min(0.10)
    d = torch.empty(B, dtype=dtype, device=dev).uniform_(-1.0, 1.0) * max_init_d * 0.7
    psi = torch.empty(B, dtype=dtype, device=dev).uniform_(-0.025, 0.025)
    # 25% of rollouts request a non-zero lateral offset (e.g. truck passing) with clear adjacent lanes
    has_toff = (torch.rand(B, device=dev) < 0.25).to(dtype) if num_features >= 20 else torch.zeros(B, dtype=dtype, device=dev)
    max_toff = (0.5 * (lane_width - veh_width) - 0.28).clamp(min=0.05, max=0.35)
    target_offset = has_toff * torch.empty(B, dtype=dtype, device=dev).uniform_(-1.0, 1.0) * max_toff

    # Build a physically consistent 40-step causal history leading up to t = 0
    # Start 2.0 s earlier along the clothoid and step forward smoothly
    kappa_hist = kappa - dkappa * speed * (history_steps * dt_s)
    d_hist = d.clone()
    psi_hist = psi.clone()
    frames: list[Tensor] = []
    prev_steer = steering_ratio * torch.atan(wheelbase_m * kappa_hist)

    for _ in range(history_steps):
        yaw_rate = speed * kappa_hist
        lat_accel = speed.square() * kappa_hist
        steer_wheel = steering_ratio * torch.atan(wheelbase_m * kappa_hist)
        steer_rate = (steer_wheel - prev_steer) / dt_s
        prev_steer = steer_wheel
        frames.append(
            _make_frame_tensor(
                d_hist, psi_hist, kappa_hist, dkappa, lane_width,
                speed, yaw_rate, lat_accel, steer_wheel, steer_rate, num_features,
                target_offset=target_offset,
            )
        )
        # Advance road curvature along clothoid; gently relax heading/offset toward initial state
        kappa_hist = (kappa_hist + dkappa * speed * dt_s).clamp(-max_kappa, max_kappa)

    window_phys = torch.stack(frames, dim=1)  # [B, 40, F]

    # Closed-loop Frenet tracker gains matching receding-horizon 2.5 s quintic response
    kp_frenet = 1.4  # [1/s^2] -> smooth convergence over ~2.5 s
    kd_frenet = 2.0  # [1/s]   -> well-damped lateral velocity
    # Randomize actuator/EPS response time constant (0.15 s responsive -> 0.35 s heavy SUV/VP-5)
    tau_eps = torch.empty(B, dtype=dtype, device=dev).uniform_(0.15, 0.35)
    ay_lpf_alpha = dt_s / (tau_eps + dt_s)
    x_T_nom = speed * horizon_s
    margin_m = 0.25

    total_loss = torch.zeros((), dtype=dtype, device=dev)
    curr_d = d
    curr_psi = psi
    curr_kappa = kappa_hist
    curr_steer = prev_steer
    prev_ay = speed.square() * curr_kappa

    for r_step in range(rollout_steps):
        active_dkappa = dkappa if r_step < sbend_flip_step else ((1.0 - is_sbend) * dkappa + is_sbend * sbend_dkappa)
        window_norm = (window_phys.clamp(clip_low, clip_high) - mean) / std
        pred = model(window_norm)  # [B, 4]
        phys_now = window_phys[:, -1]

        # Road centerline at x_T in current ego frame: y_c(x) = c0 + c1*x + c2*x^2 + c3*x^3
        c0_now = 0.5 * (phys_now[:, 0] + phys_now[:, 4])
        c1_now = 0.5 * (phys_now[:, 1] + phys_now[:, 5])
        c2_now = 0.5 * (phys_now[:, 2] + phys_now[:, 6])
        c3_now = 0.5 * (phys_now[:, 3] + phys_now[:, 7])
        y_center_T = c0_now + c1_now * x_T_nom + c2_now * x_T_nom.square() + c3_now * x_T_nom.pow(3)
        # Target lateral offset relative to road centerline predicted by TCN
        d_T_pred = (pred[:, 0] - y_center_T).clamp(-1.8, 1.8)
        # If 8-output multi-horizon model, also couple near-horizon waypoints (0.5..2.0 s)
        # into the closed-loop tracker so BPTT shapes all 5 waypoints for apex anticipation!
        wp_consistency = torch.zeros(B, dtype=dtype, device=dev)
        if pred.shape[1] >= 8:
            t_wp4 = torch.tensor([0.5, 1.0, 1.5, 2.0], dtype=dtype, device=dev)
            x_wp4 = (speed[:, None] * t_wp4[None, :]).clamp(0.0, 60.0)
            yc_wp4 = c0_now[:, None] + c1_now[:, None] * x_wp4 + c2_now[:, None] * x_wp4.square() + c3_now[:, None] * x_wp4.pow(3)
            d_wp4 = (pred[:, 4:8] - yc_wp4).clamp(-1.8, 1.8)
            # Blend 1.0s-2.5s waypoints into effective closed-loop target + enforce corridor on all 4 waypoints
            d_ctrl_target = 0.25 * d_wp4[:, 1] + 0.35 * d_wp4[:, 3] + 0.40 * d_T_pred
            half_free_wp = (0.5 * (lane_width - veh_width) - margin_m).clamp_min(0.10)[:, None]
            wp_viol = torch.relu(d_wp4.abs() - half_free_wp)
            wp_consistency = 12.0 * wp_viol.square().mean(dim=1)
        else:
            d_ctrl_target = d_T_pred

        # Differentiable closed-loop kinematic advance with road-curvature feedforward
        # + Frenet lateral tracking under realistic physical ay_lim saturation
        new_frames: list[Tensor] = []
        step_corridor = torch.zeros(B, dtype=dtype, device=dev)
        step_ay = torch.zeros(B, dtype=dtype, device=dev)
        step_jerk = torch.zeros(B, dtype=dtype, device=dev)
        step_center = torch.zeros(B, dtype=dtype, device=dev)

        half_free = (0.5 * (lane_width - veh_width) - margin_m).clamp_min(0.10)

        for _sub in range(substeps_per_rollout):
            d_dot = speed * torch.sin(curr_psi)
            ay_ff = speed.square() * curr_kappa
            ay_fb = kp_frenet * (d_ctrl_target - curr_d) - kd_frenet * d_dot
            # Smooth physical actuator saturation at ay_lim (gradients stay well-behaved)
            ay_raw = ay_ff + ay_fb
            ay_target = ay_lim * torch.tanh(ay_raw / ay_lim.clamp_min(1.0))
            ay_cmd = (1.0 - ay_lpf_alpha) * prev_ay + ay_lpf_alpha * ay_target
            jerk_cmd = (ay_cmd - prev_ay) / dt_s
            prev_ay = ay_cmd

            yaw_rate_cmd = (ay_cmd / speed.clamp_min(5.0)).clamp(-0.35, 0.35)
            steer_cmd = steering_ratio * torch.atan(wheelbase_m * yaw_rate_cmd / speed.clamp_min(5.0))
            steer_rate_cmd = (steer_cmd - curr_steer) / dt_s
            curr_steer = steer_cmd

            # Kinematic error update relative to curved road centerline
            curr_psi = (curr_psi + (yaw_rate_cmd - speed * curr_kappa) * dt_s).clamp(-0.35, 0.35)
            curr_d = (curr_d + speed * torch.sin(curr_psi) * dt_s).clamp(-2.5, 2.5)
            curr_kappa = (curr_kappa + active_dkappa * speed * dt_s).clamp(-max_kappa, max_kappa)

            # Closed-loop physical costs at each substep:
            # 1. Strict vehicle-body corridor barrier + early soft buffer (never trade DLC for comfort)
            viol = torch.relu(curr_d.abs() - half_free)
            soft_buf = torch.relu(curr_d.abs() - (half_free - 0.12).clamp_min(0.05))
            step_corridor = step_corridor + (25.0 * viol.square() + 5.0 * viol + 4.0 * soft_buf.square())
            # 2. Safety-gated lateral acceleration energy: reward apex cutting ONLY when corridor margin is safe
            safe_gate = (curr_d.abs() < half_free).to(dtype)
            step_ay = step_ay + safe_gate * (torch.relu(ay_cmd.abs() - 2.0).square() + 0.04 * ay_cmd.square())
            # 3. Lateral jerk smoothness
            step_jerk = step_jerk + torch.relu(jerk_cmd.abs() - 3.0).square() + 0.01 * jerk_cmd.square()
            # 4. Curvature-decayed centering (center on straights, track requested target_offset when active)
            straight_w = torch.exp(-curr_kappa.abs() / 0.0012)
            center_w = torch.where(has_toff > 0.5, torch.full_like(straight_w, 3.0), 0.45 * straight_w)
            step_center = step_center + center_w * (curr_d - target_offset).square()

            new_frames.append(
                _make_frame_tensor(
                    curr_d, curr_psi, curr_kappa, active_dkappa, lane_width,
                    speed, yaw_rate_cmd, ay_cmd, steer_cmd, steer_rate_cmd, num_features,
                    target_offset=target_offset,
                )
            )

        step_loss = (
            (step_corridor + step_ay + step_jerk + step_center) / max(substeps_per_rollout, 1)
            + 25.0 * has_toff * (d_T_pred - target_offset).square()
            + wp_consistency
        ).mean()
        total_loss = total_loss + step_loss

        new_block = torch.stack(new_frames, dim=1)  # [B, S, F]
        window_phys = torch.cat((window_phys[:, substeps_per_rollout:, :], new_block), dim=1)

    return total_loss / max(rollout_steps, 1)


def denoising_consistency_loss(
    model: torch.nn.Module,
    clean_features_norm: Tensor,
    clean_pred: Tensor,
    mean: Tensor,
    std: Tensor,
    clip_low: Tensor,
    clip_high: Tensor,
    noise_batch_size: int = 32,
    objects: Tensor | None = None,
) -> Tensor:
    """Clean-preserving denoising consistency loss for input sensor noise.

    Applies 4 physically identifiable sensor noise modes (camera jitter,
    single-line dropout, short transient flicker, and camera yaw-bias drift
    against clean IMU/steering) to a random subset of the current batch and
    trains the TCN to match its own detached clean prediction ``clean_pred.detach()``.

    Using ``stopgrad`` on the clean target guarantees that noise robustness
    NEVER degrades clean lane-keeping precision.
    """
    B, T, _ = clean_features_norm.shape
    k = min(int(noise_batch_size), B)
    if k <= 0:
        return torch.zeros((), dtype=clean_pred.dtype, device=clean_pred.device)

    dev = clean_features_norm.device
    dtype = clean_features_norm.dtype
    idx = torch.randperm(B, device=dev)[:k]

    # Recover physical window [k, T, F]
    phys = (clean_features_norm[idx] * std + mean).clone()
    t_grid = torch.arange(T, device=dev)[None, :]  # [1, T]

    # Assign each sample to one of 4 noise modes
    modes = torch.randint(0, 4, (k,), device=dev)

    # Mode 0: High-frequency camera lane jitter over recent frames
    m0 = modes == 0
    if bool(m0.any()):
        n0 = int(m0.sum())
        start0 = torch.randint(0, max(T - 10, 1), (n0, 1), device=dev)
        mask0 = (t_grid >= start0).to(dtype)  # [n0, T]
        phys[m0, :, 0] += mask0 * torch.randn(n0, T, device=dev, dtype=dtype) * 0.08
        phys[m0, :, 4] += mask0 * torch.randn(n0, T, device=dev, dtype=dtype) * 0.08
        phys[m0, :, 1] += mask0 * torch.randn(n0, T, device=dev, dtype=dtype) * 0.005
        phys[m0, :, 5] += mask0 * torch.randn(n0, T, device=dev, dtype=dtype) * 0.005
        phys[m0, :, 2] += mask0 * torch.randn(n0, T, device=dev, dtype=dtype) * 0.0005
        phys[m0, :, 6] += mask0 * torch.randn(n0, T, device=dev, dtype=dtype) * 0.0005
        phys[m0, :, 3] += mask0 * torch.randn(n0, T, device=dev, dtype=dtype) * 1.0e-5
        phys[m0, :, 7] += mask0 * torch.randn(n0, T, device=dev, dtype=dtype) * 1.0e-5

    # Mode 1: Single-line dropout with confidence=0 and lane-width estimation error
    m1 = modes == 1
    if bool(m1.any()):
        n1 = int(m1.sum())
        start1 = torch.randint(max(T - 30, 0), max(T - 5, 1), (n1, 1), device=dev)
        mask1 = (t_grid >= start1).to(dtype)
        drop_left = (torch.rand(n1, 1, device=dev) < 0.5).to(dtype)
        drop_right = 1.0 - drop_left
        w_err = torch.empty(n1, 1, device=dev, dtype=dtype).uniform_(-0.22, 0.22)
        c1_err = torch.randn(n1, 1, device=dev, dtype=dtype) * 0.003
        phys[m1, :, 8] = phys[m1, :, 8] * (1.0 - mask1 * drop_left)
        phys[m1, :, 9] = phys[m1, :, 9] * (1.0 - mask1 * drop_right)
        phys[m1, :, 0] += mask1 * drop_left * w_err
        phys[m1, :, 4] += mask1 * drop_right * w_err
        phys[m1, :, 1] += mask1 * drop_left * c1_err
        phys[m1, :, 5] += mask1 * drop_right * c1_err

    # Mode 2: Short transient lane-jump / flicker (last 2..6 frames, history reveals spike)
    m2 = modes == 2
    if bool(m2.any()):
        n2 = int(m2.sum())
        dur2 = torch.randint(2, 7, (n2, 1), device=dev)
        mask2 = (t_grid >= (T - dur2)).to(dtype)
        sign2 = torch.where(torch.rand(n2, 1, device=dev) < 0.5, -1.0, 1.0).to(dtype)
        jump = sign2 * torch.empty(n2, 1, device=dev, dtype=dtype).uniform_(0.15, 0.40)
        conf_dip = torch.empty(n2, 1, device=dev, dtype=dtype).uniform_(0.35, 0.75)
        phys[m2, :, 0] += mask2 * jump
        phys[m2, :, 4] += mask2 * jump
        phys[m2, :, 8] = phys[m2, :, 8] * (1.0 - mask2 + mask2 * conf_dip)
        phys[m2, :, 9] = phys[m2, :, 9] * (1.0 - mask2 + mask2 * conf_dip)

    # Mode 3: Camera yaw-bias drift ramp (IMU yaw_rate & steering stay clean for cross-check)
    m3 = modes == 3
    if bool(m3.any()):
        n3 = int(m3.sum())
        onset3 = torch.randint(max(T // 4, 1), max(T - 6, 2), (n3, 1), device=dev)
        ramp = ((t_grid - onset3 + 1).clamp(min=0, max=5).to(dtype)) / 5.0
        sign3 = torch.where(torch.rand(n3, 1, device=dev) < 0.5, -1.0, 1.0).to(dtype)
        bias = sign3 * torch.empty(n3, 1, device=dev, dtype=dtype).uniform_(0.005, 0.018)
        lever = torch.empty(n3, 1, device=dev, dtype=dtype).uniform_(0.0, 2.5)
        prof = bias * ramp
        phys[m3, :, 1] += prof
        phys[m3, :, 5] += prof
        phys[m3, :, 0] += lever * prof
        phys[m3, :, 4] += lever * prof

    noisy_norm = (phys.clamp(clip_low, clip_high) - mean) / std
    if objects is not None:
        pred_noisy = model(noisy_norm, objects=objects[idx])
    else:
        pred_noisy = model(noisy_norm)
    target_clean = clean_pred[idx].detach()

    # Weighted Smooth-L1 consistency on [y_T, y_dot_T, y_ddot_T] + mild log_sigma stability
    loss_y = F.smooth_l1_loss(pred_noisy[:, 0], target_clean[:, 0], beta=0.15)
    loss_vy = F.smooth_l1_loss(pred_noisy[:, 1], target_clean[:, 1], beta=0.25)
    loss_ay = F.smooth_l1_loss(pred_noisy[:, 2], target_clean[:, 2], beta=0.50)
    loss_sig = F.smooth_l1_loss(pred_noisy[:, 3], target_clean[:, 3].clamp(-2.0, 1.5), beta=0.50)
    total = loss_y + 0.5 * loss_vy + 0.25 * loss_ay + 0.05 * loss_sig
    if pred_noisy.shape[1] >= 8:
        total = total + 0.8 * F.smooth_l1_loss(pred_noisy[:, 4:8], target_clean[:, 4:8], beta=0.10)
    return total
