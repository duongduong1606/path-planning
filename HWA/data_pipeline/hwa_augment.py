"""Zero-disk-overhead On-the-Fly Augmentation & Fault Synthesizer for HWA (LCC).

Operates on raw physical windows:
  - obs     : [T=80, 34] float32
  - objects : [T=80, 12, 10] float32
  - gt_hwa  : [24] float32

Includes:
  1. Exact left-right mirror invariance (lanes, edges, objects Left<->Right, Slot 8 ACC, GT wp5 & anomaly flags)
  2. Closed-loop initial lateral/heading perturbation (dy, dyaw)
  3. 8 calibrated perception & geometry fault modes (updating the 6 `anom_*` flags while keeping clean wp5 intact!)
  4. Range-dependent Camera+Radar object noise + rear-view length occlusion
"""

from __future__ import annotations

import numpy as np

from data_pipeline.schema_hwa import (
    ACC_TARGET_SLOT,
    CLEAN_CENTER_X_M,
    DT_S,
    GT_IDX,
    LCC_MODE_TRUCK_AVOID_LEFT,
    LCC_MODE_TRUCK_AVOID_RIGHT,
    OBJ_IDX,
    OBS_IDX,
    WP5_TIMES,
)


def mirror_hwa_window(
    obs: np.ndarray,
    objects: np.ndarray,
    gt_hwa: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact left-right mirror of (obs [T,34], objects [T,12,10], gt_hwa [24])."""
    o = np.array(obs, dtype=np.float32, copy=True)
    obj = np.array(objects, dtype=np.float32, copy=True)
    gt = np.array(gt_hwa, dtype=np.float32, copy=True)

    # 1. Swap left/right lane cubics & negate y
    lp = o[:, 0:4].copy()
    o[:, 0:4] = -o[:, 4:8]
    o[:, 4:8] = -lp
    # Swap conf, status, type
    o[:, [8, 9]] = o[:, [9, 8]]
    o[:, [10, 11]] = o[:, [11, 10]]
    o[:, [12, 13]] = o[:, [13, 12]]
    # Swap road edges & negate c0..c2 (keep conf positive)
    le = o[:, 14:18].copy()
    re = o[:, 18:22].copy()
    o[:, 14:17] = -re[:, 0:3]; o[:, 17] = re[:, 3]
    o[:, 18:21] = -le[:, 0:3]; o[:, 21] = le[:, 3]
    # Negate lateral ego-motion & chassis signals
    o[:, OBS_IDX["ego_dy"]] = -o[:, OBS_IDX["ego_dy"]]
    o[:, OBS_IDX["ego_dyaw"]] = -o[:, OBS_IDX["ego_dyaw"]]
    o[:, OBS_IDX["yaw_rate_rps"]] = -o[:, OBS_IDX["yaw_rate_rps"]]
    o[:, OBS_IDX["lat_accel_mps2"]] = -o[:, OBS_IDX["lat_accel_mps2"]]
    o[:, OBS_IDX["steering_wheel_angle_rad"]] = -o[:, OBS_IDX["steering_wheel_angle_rad"]]
    o[:, OBS_IDX["steering_wheel_rate_rps"]] = -o[:, OBS_IDX["steering_wheel_rate_rps"]]

    # 2. Objects: swap Left (0..3) <-> Right (4..7), keep Slot 8 (ACC) & 9..11; negate y, vy, heading
    left_slots = obj[:, 0:4, :].copy()
    obj[:, 0:4, :] = obj[:, 4:8, :]
    obj[:, 4:8, :] = left_slots
    obj[:, :, OBJ_IDX["y_m"]] = -obj[:, :, OBJ_IDX["y_m"]]
    obj[:, :, OBJ_IDX["vy_rel_mps"]] = -obj[:, :, OBJ_IDX["vy_rel_mps"]]
    obj[:, :, OBJ_IDX["heading_rad"]] = -obj[:, :, OBJ_IDX["heading_rad"]]

    # 3. Ground Truth: negate wp5, y_dot_T, y_ddot_T, clean_center_y, desired_offset_m
    gt[0:7] = -gt[0:7]
    gt[7:12] = -gt[7:12]
    gt[GT_IDX["desired_offset_m"]] = -gt[GT_IDX["desired_offset_m"]]
    mode = int(round(float(gt[GT_IDX["lcc_mode_id"]])))
    if mode == LCC_MODE_TRUCK_AVOID_LEFT:
        gt[GT_IDX["lcc_mode_id"]] = float(LCC_MODE_TRUCK_AVOID_RIGHT)
    elif mode == LCC_MODE_TRUCK_AVOID_RIGHT:
        gt[GT_IDX["lcc_mode_id"]] = float(LCC_MODE_TRUCK_AVOID_LEFT)
    # Swap asym_widen_left <-> asym_widen_right
    wl = gt[GT_IDX["anom_asym_widen_left"]]
    gt[GT_IDX["anom_asym_widen_left"]] = gt[GT_IDX["anom_asym_widen_right"]]
    gt[GT_IDX["anom_asym_widen_right"]] = wl
    return o, obj, gt


def perturb_hwa_window(
    obs: np.ndarray,
    objects: np.ndarray,
    gt_hwa: np.ndarray,
    delta_y: float,
    delta_yaw: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply ego lateral/heading perturbation (dy, dyaw) and shift recovery GT consistently."""
    o = np.array(obs, dtype=np.float32, copy=True)
    obj = np.array(objects, dtype=np.float32, copy=True)
    gt = np.array(gt_hwa, dtype=np.float32, copy=True)

    dy = np.float32(delta_y)
    dyaw = np.float32(delta_yaw)
    o[:, 0] -= dy; o[:, 4] -= dy
    o[:, 1] -= dyaw; o[:, 5] -= dyaw
    o[:, 14] -= dy; o[:, 18] -= dy
    o[:, 15] -= dyaw; o[:, 19] -= dyaw

    valid_m = obj[:, :, OBJ_IDX["valid"]] > 0.5
    if np.any(valid_m):
        ox = obj[:, :, OBJ_IDX["x_m"]]
        obj[:, :, OBJ_IDX["y_m"]] = np.where(valid_m, obj[:, :, OBJ_IDX["y_m"]] - dy - dyaw * ox, 0.0)
        obj[:, :, OBJ_IDX["heading_rad"]] = np.where(valid_m, obj[:, :, OBJ_IDX["heading_rad"]] - dyaw, 0.0)

    spd = float(max(abs(o[-1, OBS_IDX["speed_mps"]]), 1.0))
    gt[0:5] -= dy + dyaw * np.float32(spd) * WP5_TIMES
    gt[5] -= np.float32(spd) * dyaw
    gt[7:12] -= dy + dyaw * CLEAN_CENTER_X_M
    return o, obj, gt


def inject_hwa_lane_faults(
    obs: np.ndarray,
    gt_hwa: np.ndarray,
    rng: np.random.Generator,
    noise_profile: dict[str, float] | None = None,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Inject 1 of 8 realistic HWA perception/geometry faults on-the-fly.

    Clean trajectory target `gt_hwa[0:13]` is NOT corrupted so the neural planner learns
    to reject perception anomalies using temporal history, IMU/steering, and opposite boundary!
    Updates `gt_hwa[18:24]` anomaly flags accordingly.
    """
    o = np.array(obs, dtype=np.float32, copy=True)
    gt = np.array(gt_hwa, dtype=np.float32, copy=True)
    steps = o.shape[0]
    mode = int(rng.integers(0, 8))

    c0_s = float((noise_profile or {}).get("c0_jitter_std_m", 0.045))
    c1_s = float((noise_profile or {}).get("c1_jitter_std_rad", 0.004))
    c2_s = float((noise_profile or {}).get("c2_jitter_std_inv_m", 0.0004))

    if mode == 0:
        # 0: Single-side lane dropout (left or right)
        dur = int(rng.integers(10, steps + 1))
        st = steps - dur
        drop_left = bool(rng.random() < 0.5)
        w_err = float(rng.uniform(-0.25, 0.25))
        if drop_left:
            o[st:, OBS_IDX["left_conf"]] = 0.0
            o[st:, OBS_IDX["left_status"]] = 2.0
            o[st:, 0] += w_err
        else:
            o[st:, OBS_IDX["right_conf"]] = 0.0
            o[st:, OBS_IDX["right_status"]] = 2.0
            o[st:, 4] += w_err
        gt[GT_IDX["anom_single_side_loss"]] = 1.0

    elif mode == 1:
        # 1: Both-side lane dropout (triggers Lead-Follow awareness when ACC valid)
        dur = int(rng.integers(12, min(steps, 60)))
        st = steps - dur
        o[st:, OBS_IDX["left_conf"]] = 0.0; o[st:, OBS_IDX["right_conf"]] = 0.0
        o[st:, OBS_IDX["left_status"]] = 2.0; o[st:, OBS_IDX["right_status"]] = 2.0
        gt[GT_IDX["anom_both_lane_loss"]] = 1.0

    elif mode == 2:
        # 2: Asymmetric 1-sided lane widening (exit ramp / merge flare)
        dur = int(rng.integers(20, steps + 1))
        st = steps - dur
        flare = float(rng.uniform(0.9, 2.2))
        ramp = np.linspace(0.0, flare, dur, dtype=np.float32)
        widen_left = bool(rng.random() < 0.5)
        if widen_left:
            o[st:, 0] += ramp
            o[st:, 1] += flare / 45.0
            gt[GT_IDX["anom_asym_widen_left"]] = 1.0
        else:
            o[st:, 4] -= ramp
            o[st:, 5] -= flare / 45.0
            gt[GT_IDX["anom_asym_widen_right"]] = 1.0
        o[st:, OBS_IDX["measured_lane_width"]] = np.clip(o[st:, 0] - o[st:, 4], 1.5, 10.0)
        o[st:, OBS_IDX["lane_width_rate"]] = float(flare / max(dur * DT_S, 0.1))

    elif mode == 3:
        # 3: Lane narrowing (work zone / pinch)
        dur = int(rng.integers(20, steps + 1))
        st = steps - dur
        squeeze = float(rng.uniform(0.5, 1.0))
        ramp = np.linspace(0.0, 0.5 * squeeze, dur, dtype=np.float32)
        o[st:, 0] -= ramp
        o[st:, 4] += ramp
        o[st:, OBS_IDX["measured_lane_width"]] = np.clip(o[st:, 0] - o[st:, 4], 1.5, 10.0)
        o[st:, OBS_IDX["lane_width_rate"]] = float(-squeeze / max(dur * DT_S, 0.1))
        gt[GT_IDX["anom_lane_narrowing"]] = 1.0

    elif mode == 4:
        # 4: Ghost-line snap / flicker
        dur = int(rng.integers(8, min(steps, 48)))
        st = steps - dur
        jump = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.30, 0.75))
        mask = (np.arange(dur) % 6) < 3
        side_l = bool(rng.random() < 0.5)
        if side_l:
            o[st:, 0] += np.where(mask, jump, 0.0)
            o[st:, OBS_IDX["left_conf"]] *= 0.45
        else:
            o[st:, 4] += np.where(mask, jump, 0.0)
            o[st:, OBS_IDX["right_conf"]] *= 0.45
        gt[GT_IDX["anom_ghost_or_mixed_noise"]] = 1.0

    elif mode == 5:
        # 5: Camera yaw bias (c1 biased, IMU yaw_rate & steering clean)
        onset = int(rng.integers(0, steps // 2))
        yb = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.008, 0.030))
        o[onset:, 1] += yb; o[onset:, 5] += yb
        o[onset:, 0] += 3.0 * yb; o[onset:, 4] += 3.0 * yb
        gt[GT_IDX["anom_ghost_or_mixed_noise"]] = 1.0

    elif mode == 6:
        # 6: Calibrated high-frequency c0..c3 perception jitter
        dur = int(rng.integers(16, steps + 1))
        st = steps - dur
        m = steps - st
        for base in (0, 4):
            o[st:, base + 0] += rng.normal(0.0, 2.0 * c0_s, size=m).astype(np.float32)
            o[st:, base + 1] += rng.normal(0.0, 1.8 * c1_s, size=m).astype(np.float32)
            o[st:, base + 2] += rng.normal(0.0, 2.0 * c2_s, size=m).astype(np.float32)
        gt[GT_IDX["anom_ghost_or_mixed_noise"]] = 1.0

    else:
        # 7: Stale perception freeze (camera frame drop 100..250 ms)
        freeze = int(rng.integers(4, 11))
        st = steps - freeze
        o[st:, 0:23] = o[st - 1 : st, 0:23]
        o[st:, OBS_IDX["lane_age_s"]] = np.arange(1, freeze + 1, dtype=np.float32) * DT_S
        gt[GT_IDX["anom_ghost_or_mixed_noise"]] = 1.0

    return o, gt, mode


def inject_hwa_object_noise(
    objects: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Inject range-dependent Camera+Radar object noise & rear-view length occlusion on [T, 12, 10]."""
    obj = np.array(objects, dtype=np.float32, copy=True)
    # 4% full object-list temporary dropout on recent frames
    if rng.random() < 0.04:
        drop_len = int(rng.integers(2, 10))
        obj[-drop_len:, :, :] = 0.0
        return obj

    valid = obj[:, :, OBJ_IDX["valid"]] > 0.5
    if not np.any(valid):
        return obj

    ax = np.abs(obj[:, :, OBJ_IDX["x_m"]])
    obj[:, :, OBJ_IDX["x_m"]] += np.where(valid, rng.normal(0.0, 0.20 + 0.012 * ax), 0.0).astype(np.float32)
    obj[:, :, OBJ_IDX["y_m"]] += np.where(valid, rng.normal(0.0, 0.10 + 0.007 * ax), 0.0).astype(np.float32)
    obj[:, :, OBJ_IDX["vx_rel_mps"]] += np.where(valid, rng.normal(0.0, 0.25, size=ax.shape), 0.0).astype(np.float32)
    obj[:, :, OBJ_IDX["vy_rel_mps"]] += np.where(valid, rng.normal(0.0, 0.25, size=ax.shape), 0.0).astype(np.float32)

    # Rear-view length occlusion for distant ACC target (Slot 8, x > 12 m)
    acc_far = (obj[:, ACC_TARGET_SLOT, OBJ_IDX["valid"]] > 0.5) & (obj[:, ACC_TARGET_SLOT, OBJ_IDX["x_m"]] > 12.0)
    if np.any(acc_far) and rng.random() < 0.50:
        len_jitter = float(rng.normal(0.0, 0.85))
        obj[acc_far, ACC_TARGET_SLOT, OBJ_IDX["length_m"]] = np.clip(
            obj[acc_far, ACC_TARGET_SLOT, OBJ_IDX["length_m"]] + len_jitter, 1.5, 22.0
        )
    return obj
