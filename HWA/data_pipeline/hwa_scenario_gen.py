"""Procedural 40 Hz HWA (LCC) Edge-Case & Lead-Follow Lifecycle Scenario Generator.

Generates physics-consistent 40 Hz segments covering rare / critical LCC scenarios:
  1. Asymmetric 1-sided lane widening (exit ramp / merge) -> GT hugs stable boundary!
  2. Lane narrowing / work zone (3.7 m -> 2.6 m) with cones/barriers
  3. Mixed / ghost / flickering lanes + mixed motorbike traffic
  4. Truck avoidance ±10 cm (opposite lane clear -> ±0.10 m; opposite blocked -> 0.0 m)
  5. Lead-Vehicle Following full lifecycle:
     - Positive 6-entry & 30 m maintain (straight & mild curve)
     - Negative entry ablations (motorbike, oversized container >12 m, |y|>=1.0 m, |vy|>=0.6 m/s)
     - Exit A (Graceful Recovery): lane returns at 12-22 m with 0.3-0.5 m offset -> soft-blend
     - Exit B (Threshold Degrade / TOR): hits 30 m / 60 kph / 20 deg SWA -> safe ramp-out
     - Exit C (Lead Cut-out / Dev > 0.8 m): lead vehicle swerves -> immediate cut-off, hold orig lane!

Also writes a deterministic fixed benchmark (`benchmark_fixed_faults/`) for reproducible evaluation.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from data_pipeline.schema_hwa import (
    ACC_TARGET_SLOT,
    CLEAN_CENTER_X_M,
    DEFAULT_DATA_ROOT,
    DT_S,
    GT_IDX,
    HISTORY_STEPS,
    HWA_SCENARIO_BUCKETS,
    LCC_MODE_LANE_CENTER,
    LCC_MODE_LEAD_EXIT_DEGRADE_TOR,
    LCC_MODE_LEAD_EXIT_RECOVERY,
    LCC_MODE_LEAD_FOLLOW,
    LCC_MODE_TRUCK_AVOID_LEFT,
    LCC_MODE_TRUCK_AVOID_RIGHT,
    LEAD_FOLLOW_MAX_DIST_M,
    LEAD_FOLLOW_MAX_ORIGIN_DEV_M,
    LEAD_FOLLOW_MAX_SPEED_MPS,
    LEAD_FOLLOW_MAX_SWA_RAD,
    MAX_OBJECTS,
    NUM_GT_FEATURES,
    NUM_OBS_FEATURES,
    OBJ_CLASS_BARRIER_CONE,
    OBJ_CLASS_CAR,
    OBJ_CLASS_MOTO_BIKE,
    OBJ_CLASS_TRUCK_BUS,
    OBJ_FEATURES,
    OBJ_IDX,
    OBS_IDX,
    TRUCK_AVOID_OFFSET_M,
    check_lead_follow_entry_6,
    check_lead_follow_maintain_6,
    check_opposite_lane_blocked,
    pack_objects_hwa,
    write_hwa_segment_h5,
)


def _load_noise_profile(path: Path | None) -> dict[str, float]:
    defaults = {
        "c0_jitter_std_m": 0.045,
        "c1_jitter_std_rad": 0.004,
        "c2_jitter_std_inv_m": 0.0004,
        "c3_jitter_std_inv_m2": 1.0e-5,
    }
    if path is not None and path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            for k in defaults:
                if k in data:
                    defaults[k] = float(data[k])
        except Exception:
            pass
    return defaults


def _smoothstep(u: np.ndarray | float) -> np.ndarray | float:
    u_c = np.clip(u, 0.0, 1.0)
    return u_c * u_c * (3.0 - 2.0 * u_c)


def _generate_episode(
    scenario: str,
    rng: np.random.Generator,
    noise_prof: dict[str, float],
    duration_s: float = 18.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Simulate one 40 Hz episode -> (obs, objects, gt_hwa, anchors, anchor_buckets)."""
    n = int(round(duration_s / DT_S))
    t_arr = np.arange(n, dtype=np.float64) * DT_S

    # Road curvature & ego nominal speed
    if scenario.startswith("lead_follow"):
        v0 = float(rng.uniform(7.5, 14.5))  # 27 .. 52 kph (< 60 kph)
        kappa0 = float(rng.choice([-1.0, 0.0, 1.0]) * rng.uniform(0.0, 0.0022))
    elif scenario in ("clean_curve_sbend",):
        v0 = float(rng.uniform(16.0, 30.0))
        kappa0 = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.0025, 0.0055))
    else:
        v0 = float(rng.uniform(14.0, 28.0))
        kappa0 = float(rng.uniform(-0.0025, 0.0025))

    lane_w_nom = float(rng.uniform(3.35, 3.80))
    speed = np.full(n, v0, dtype=np.float64)
    kappa_road = np.full(n, kappa0, dtype=np.float64)
    if scenario == "clean_curve_sbend":
        kappa_road = kappa0 * np.sin(2.0 * math.pi * t_arr / max(duration_s, 1.0))

    # Desired ego lateral offset d_true(t) in Frenet frame of the TRUE nominal lane
    d_target = np.zeros(n, dtype=np.float64)
    lcc_mode = np.full(n, LCC_MODE_LANE_CENTER, dtype=np.int32)
    des_offset = np.zeros(n, dtype=np.float64)
    opp_blocked = np.zeros(n, dtype=np.float64)
    anom = np.zeros((n, 6), dtype=np.float32)

    # Lane perception arrays (true boundaries before optional widening/narrowing/dropout)
    left_y0 = np.full(n, +0.5 * lane_w_nom, dtype=np.float64)
    right_y0 = np.full(n, -0.5 * lane_w_nom, dtype=np.float64)
    left_conf = np.ones(n, dtype=np.float64)
    right_conf = np.ones(n, dtype=np.float64)
    left_stat = np.zeros(n, dtype=np.float64)
    right_stat = np.zeros(n, dtype=np.float64)

    # Scenario-specific geometry & actor setup
    side_sign = 1.0 if rng.random() < 0.5 else -1.0  # +1 left, -1 right
    t_start = float(rng.uniform(3.5, 6.0))
    t_mid = t_start + float(rng.uniform(4.0, 6.5))

    # Optional actors list per timestep
    objects = np.zeros((n, MAX_OBJECTS, OBJ_FEATURES), dtype=np.float32)

    if scenario == "asym_lane_widening":
        # One boundary flares outward by +1.2..+2.4 m; ego GT MUST stay at d=0 (hugging stable boundary)
        flare = float(rng.uniform(1.2, 2.4))
        u_in = _smoothstep((t_arr - t_start) / 2.5)
        u_out = 1.0 - _smoothstep((t_arr - (t_mid + 2.0)) / 2.5)
        prof = u_in * u_out
        if side_sign > 0:
            left_y0 += flare * prof
            anom[prof > 0.15, 2] = 1.0  # asym_widen_left
        else:
            right_y0 -= flare * prof
            anom[prof > 0.15, 3] = 1.0  # asym_widen_right

    elif scenario == "lane_narrowing_workzone":
        squeeze = float(rng.uniform(0.7, 1.1))
        prof = _smoothstep((t_arr - t_start) / 2.0) * (1.0 - _smoothstep((t_arr - (t_mid + 2.0)) / 2.0))
        left_y0 -= 0.5 * squeeze * prof
        right_y0 += 0.5 * squeeze * prof
        anom[prof > 0.15, 4] = 1.0  # lane_narrowing

    elif scenario == "single_side_lane_loss":
        mask = (t_arr >= t_start) & (t_arr <= t_mid + 1.5)
        if side_sign > 0:
            left_conf[mask] = 0.0; left_stat[mask] = 2.0
        else:
            right_conf[mask] = 0.0; right_stat[mask] = 2.0
        anom[mask, 0] = 1.0  # single_side_loss

    elif scenario == "mixed_ghost_flicker_lane":
        mask = (t_arr >= t_start) & (t_arr <= t_mid + 2.0)
        flicker_hz = float(rng.uniform(1.5, 4.0))
        jump = float(rng.uniform(0.35, 0.75)) * (np.sin(2.0 * math.pi * flicker_hz * t_arr) > 0.0)
        if side_sign > 0:
            left_y0[mask] += jump[mask]
            left_conf[mask] = 0.45
        else:
            right_y0[mask] -= jump[mask]
            right_conf[mask] = 0.45
        anom[mask, 5] = 1.0  # ghost_or_mixed_noise

    elif scenario in ("truck_avoid_clear_opp", "truck_avoid_blocked_opp"):
        # Truck in side_sign lane; if clear -> shift -side_sign * 0.10 m; if blocked -> stay 0.0 m
        clear_opp = (scenario == "truck_avoid_clear_opp")
        prof = _smoothstep((t_arr - t_start) / 1.2) * (1.0 - _smoothstep((t_arr - (t_mid + 1.0)) / 1.5))
        if clear_opp:
            shift = -side_sign * TRUCK_AVOID_OFFSET_M
            d_target = shift * prof
            active = prof > 0.25
            des_offset[active] = shift
            lcc_mode[active] = LCC_MODE_TRUCK_AVOID_LEFT if shift > 0 else LCC_MODE_TRUCK_AVOID_RIGHT
        else:
            active = (t_arr >= t_start) & (t_arr <= t_mid + 1.0)
            opp_blocked[active] = 1.0
            d_target[:] = 0.0

    # Lead-Follow sub-cases
    lf_sub = "active_30m"
    lf_entry_ok_arr = np.zeros(n, dtype=np.float32)
    lf_maint_ok_arr = np.zeros(n, dtype=np.float32)
    lead_x_seq = np.full(n, 18.0, dtype=np.float64)
    lead_y_seq = np.zeros(n, dtype=np.float64)
    lead_vy_seq = np.zeros(n, dtype=np.float64)
    lead_len = float(rng.uniform(4.2, 9.5))
    lead_wid = float(rng.uniform(1.75, 2.45))
    lead_cls = OBJ_CLASS_TRUCK_BUS if (lead_len >= 6.0 or lead_wid >= 2.2) else OBJ_CLASS_CAR
    lead_is_acc = True

    if scenario == "lead_follow_active":
        lf_sub = "active_30m"
    elif scenario == "lead_follow_exit_and_neg":
        lf_sub = str(rng.choice([
            "exit_recovery", "exit_degrade_30m", "exit_degrade_speed",
            "exit_cutout", "neg_moto", "neg_oversized_container", "neg_lat_vel",
        ]))
        if lf_sub == "neg_moto":
            lead_len, lead_wid, lead_cls = 2.1, 0.85, OBJ_CLASS_MOTO_BIKE
        elif lf_sub == "neg_oversized_container":
            lead_len, lead_wid, lead_cls = float(rng.uniform(14.5, 18.0)), 2.55, OBJ_CLASS_TRUCK_BUS
        elif lf_sub == "neg_lat_vel":
            lead_vy_seq[:] = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.75, 1.2))

    if scenario.startswith("lead_follow"):
        loss_start = t_start
        # Simulate lead vehicle lateral trajectory & lane loss
        lead_drift = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.15, 0.45))
        dist_followed = 0.0
        in_follow = False
        recover_time = loss_start + float(rng.uniform(1.2, 2.2))  # ~12-22 m at 10 m/s
        cutout_time = loss_start + 1.4

        for k in range(n):
            tk = t_arr[k]
            if lf_sub == "exit_degrade_speed" and tk >= loss_start + 1.0:
                speed[k] = min(20.0, v0 + 2.5 * (tk - (loss_start + 1.0)))

            # Lead lateral offset
            if lf_sub == "exit_cutout" and tk >= cutout_time:
                dt_c = tk - cutout_time
                lead_y_seq[k] = lead_drift * 0.3 + side_sign * min(2.2, 0.95 * dt_c)
                lead_vy_seq[k] = side_sign * 0.95
            elif lf_sub != "neg_lat_vel":
                lead_y_seq[k] = lead_drift * float(_smoothstep((tk - loss_start) / 3.0))
                if k > 0:
                    lead_vy_seq[k] = (lead_y_seq[k] - lead_y_seq[k - 1]) / DT_S

            both_lost = tk >= loss_start
            if lf_sub == "exit_recovery" and tk >= recover_time:
                both_lost = False
                # Re-acquired lane may have a realistic 0.35 m offset that must be soft-blended!
                left_y0[k] += 0.35 * side_sign
                right_y0[k] += 0.35 * side_sign

            if both_lost:
                left_conf[k] = 0.0; right_conf[k] = 0.0
                left_stat[k] = 2.0; right_stat[k] = 2.0
                anom[k, 1] = 1.0  # both_lane_loss

            # Build lead object vector to evaluate exact 6 entry & 6 maintain rules
            acc_vec = np.array([
                lead_x_seq[k], lead_y_seq[k], 0.0, lead_vy_seq[k],
                lead_len, lead_wid, 0.0, float(lead_cls), 1.0 if lead_is_acc else 0.0, 1.0,
            ], dtype=np.float32)
            entry_ok = check_lead_follow_entry_6(acc_vec, both_lost)
            swa_est = abs(math.atan2(2.85 * kappa_road[k], 1.0) * 15.0)
            maint_ok = check_lead_follow_maintain_6(
                acc_vec, both_lost, origin_dev_m=lead_y_seq[k],
                ego_speed_mps=speed[k], swa_rad=swa_est, follow_dist_m=dist_followed,
            )
            lf_entry_ok_arr[k] = 1.0 if entry_ok else 0.0
            lf_maint_ok_arr[k] = 1.0 if maint_ok else 0.0

            if not in_follow and entry_ok and maint_ok:
                in_follow = True

            if in_follow:
                if maint_ok:
                    dist_followed += speed[k] * DT_S
                    d_target[k] = lead_y_seq[k]
                    lcc_mode[k] = LCC_MODE_LEAD_FOLLOW
                elif not both_lost:
                    # Exit A: Graceful recovery soft-blend over 1.8 s to new lane center
                    in_follow = False
                    blend = float(_smoothstep((tk - recover_time) / 1.8))
                    new_c = 0.5 * (left_y0[k] + right_y0[k])
                    d_target[k] = (1.0 - blend) * d_target[max(k - 1, 0)] + blend * new_c
                    lcc_mode[k] = LCC_MODE_LEAD_EXIT_RECOVERY
                else:
                    # Exit B (30 m / speed / SWA) or Exit C (cutout): cut lead-follow immediately -> hold orig lane!
                    in_follow = False
                    d_target[k] = 0.0 if lf_sub == "exit_cutout" else d_target[max(k - 1, 0)] * 0.98
                    lcc_mode[k] = LCC_MODE_LEAD_EXIT_DEGRADE_TOR
            elif lf_sub == "exit_recovery" and tk >= recover_time and tk <= recover_time + 2.0:
                blend = float(_smoothstep((tk - recover_time) / 1.8))
                new_c = 0.5 * (left_y0[k] + right_y0[k])
                d_target[k] = (1.0 - blend) * lead_drift + blend * new_c
                lcc_mode[k] = LCC_MODE_LEAD_EXIT_RECOVERY
            elif lf_sub in ("exit_degrade_30m", "exit_degrade_speed", "exit_cutout") and tk > loss_start + 1.5 and both_lost:
                lcc_mode[k] = LCC_MODE_LEAD_EXIT_DEGRADE_TOR

    # Smooth ego lateral trajectory d_ego(t) tracking d_target(t) with realistic second-order response
    d_ego = np.zeros(n, dtype=np.float64)
    d_dot = np.zeros(n, dtype=np.float64)
    d_ddot = np.zeros(n, dtype=np.float64)
    wn, zeta = 1.8, 0.92
    for k in range(1, n):
        acc = wn * wn * (d_target[k] - d_ego[k - 1]) - 2.0 * zeta * wn * d_dot[k - 1]
        acc = float(np.clip(acc, -2.5, 2.5))
        d_ddot[k] = acc
        d_dot[k] = d_dot[k - 1] + acc * DT_S
        d_ego[k] = d_ego[k - 1] + d_dot[k] * DT_S

    # Integrate 2D world pose for exact future waypoints & ego-motion deltas
    wx = np.zeros(n, dtype=np.float64)
    wy = np.zeros(n, dtype=np.float64)
    wyaw = np.zeros(n, dtype=np.float64)
    yaw_rate = np.zeros(n, dtype=np.float64)
    lat_acc = np.zeros(n, dtype=np.float64)
    for k in range(n):
        yr_k = speed[k] * kappa_road[k] + d_ddot[k] / max(speed[k], 2.0)
        yaw_rate[k] = yr_k
        lat_acc[k] = speed[k] * yr_k
        if k > 0:
            wyaw[k] = wyaw[k - 1] + 0.5 * (yaw_rate[k - 1] + yaw_rate[k]) * DT_S
            vm = 0.5 * (speed[k - 1] + speed[k])
            ym = 0.5 * (wyaw[k - 1] + wyaw[k])
            wx[k] = wx[k - 1] + vm * math.cos(ym) * DT_S
            wy[k] = wy[k - 1] + vm * math.sin(ym) * DT_S

    swa = np.arctan2(2.85 * yaw_rate, np.maximum(speed, 2.0)) * 15.0
    sw_rate = np.zeros(n, dtype=np.float64)
    sw_rate[1:] = (swa[1:] - swa[:-1]) / DT_S

    # Populate objects [n, 12, 10]
    for k in range(n):
        tk = t_arr[k]
        raw_objs: list[dict[str, float]] = []
        if scenario in ("truck_avoid_clear_opp", "truck_avoid_blocked_opp"):
            tx = 22.0 - 4.0 * (tk - t_start)
            raw_objs.append({
                "x": tx, "y": side_sign * lane_w_nom - d_ego[k],
                "vx_rel": -4.0, "vy_rel": 0.0,
                "length": float(rng.uniform(10.0, 16.5)), "width": 2.55,
                "heading": 0.0, "class_id": OBJ_CLASS_TRUCK_BUS, "valid": 1.0,
            })
            if scenario == "truck_avoid_blocked_opp":
                raw_objs.append({
                    "x": 14.0 - 2.0 * (tk - t_start), "y": -side_sign * lane_w_nom - d_ego[k],
                    "vx_rel": -2.0, "vy_rel": 0.0,
                    "length": 4.6, "width": 1.85,
                    "heading": 0.0, "class_id": OBJ_CLASS_CAR, "valid": 1.0,
                })
        elif scenario == "lane_narrowing_workzone":
            for ci in range(3):
                cx = 8.0 + ci * 10.0 - ((tk * 4.0) % 10.0)
                raw_objs.append({
                    "x": cx, "y": side_sign * (0.5 * (left_y0[k] - right_y0[k]) + 0.35) - d_ego[k],
                    "vx_rel": -speed[k], "vy_rel": 0.0,
                    "length": 0.6, "width": 0.6,
                    "heading": 0.0, "class_id": OBJ_CLASS_BARRIER_CONE, "valid": 1.0,
                })
        elif scenario == "mixed_ghost_flicker_lane":
            for mi in range(2):
                mx = 10.0 + mi * 8.0 - 1.5 * (tk - t_start)
                my = side_sign * (1.2 + 0.4 * math.sin(tk + mi)) - d_ego[k]
                raw_objs.append({
                    "x": mx, "y": my, "vx_rel": -1.5, "vy_rel": 0.25 * math.cos(tk + mi),
                    "length": 2.0, "width": 0.8,
                    "heading": 0.0, "class_id": OBJ_CLASS_MOTO_BIKE, "valid": 1.0,
                })
        elif scenario.startswith("lead_follow"):
            raw_objs.append({
                "x": lead_x_seq[k], "y": lead_y_seq[k] - d_ego[k],
                "vx_rel": 0.0, "vy_rel": lead_vy_seq[k],
                "length": lead_len, "width": lead_wid,
                "heading": 0.0, "class_id": lead_cls,
                "is_acc_target": lead_is_acc, "valid": 1.0,
            })
        objects[k] = pack_objects_hwa(raw_objs, ego_lane_center_y=-d_ego[k])

    # Assemble 40 Hz obs [n, 34] with realistic 20 Hz ZOH & calibrated camera noise
    obs = np.zeros((n, NUM_OBS_FEATURES), dtype=np.float32)
    c0_std = noise_prof["c0_jitter_std_m"]
    c1_std = noise_prof["c1_jitter_std_rad"]
    c2_std = noise_prof["c2_jitter_std_inv_m"]
    phase = int(rng.integers(0, 2))
    last_lc = np.zeros(4, dtype=np.float32)
    last_rc = np.zeros(4, dtype=np.float32)
    last_w = lane_w_nom
    prev_w = lane_w_nom

    for k in range(n):
        is_update = (k % 2 == phase) or (k == 0)
        if is_update:
            psi_err = -d_dot[k] / max(speed[k], 2.0)
            lc = np.array([
                left_y0[k] - d_ego[k] + rng.normal(0.0, c0_std),
                psi_err + rng.normal(0.0, c1_std),
                0.5 * kappa_road[k] + rng.normal(0.0, c2_std),
                0.0,
            ], dtype=np.float32)
            rc = np.array([
                right_y0[k] - d_ego[k] + rng.normal(0.0, c0_std),
                psi_err + rng.normal(0.0, c1_std),
                0.5 * kappa_road[k] + rng.normal(0.0, c2_std),
                0.0,
            ], dtype=np.float32)
            prev_w = last_w
            last_w = float(np.clip(lc[0] - rc[0], 1.5, 10.0))
            last_lc, last_rc = lc, rc
        lane_age = 0.0 if is_update else DT_S

        obs[k, 0:4] = last_lc
        obs[k, 4:8] = last_rc
        obs[k, OBS_IDX["left_conf"]] = float(left_conf[k])
        obs[k, OBS_IDX["right_conf"]] = float(right_conf[k])
        obs[k, OBS_IDX["left_status"]] = float(left_stat[k])
        obs[k, OBS_IDX["right_status"]] = float(right_stat[k])
        obs[k, OBS_IDX["left_edge_c0"]] = last_lc[0] + 0.65
        obs[k, OBS_IDX["left_edge_c1"]] = last_lc[1]
        obs[k, OBS_IDX["left_edge_c2"]] = last_lc[2]
        obs[k, OBS_IDX["left_edge_conf"]] = 0.90
        obs[k, OBS_IDX["right_edge_c0"]] = last_rc[0] - 0.65
        obs[k, OBS_IDX["right_edge_c1"]] = last_rc[1]
        obs[k, OBS_IDX["right_edge_c2"]] = last_rc[2]
        obs[k, OBS_IDX["right_edge_conf"]] = 0.90
        obs[k, OBS_IDX["measured_lane_width"]] = last_w
        obs[k, OBS_IDX["lane_width_rate"]] = float(np.clip((last_w - prev_w) * 20.0, -3.0, 3.0))
        obs[k, OBS_IDX["lane_age_s"]] = lane_age
        obs[k, OBS_IDX["ego_dx"]] = float(speed[k] * DT_S)
        obs[k, OBS_IDX["ego_dy"]] = float(0.5 * speed[k] * yaw_rate[k] * DT_S * DT_S)
        obs[k, OBS_IDX["ego_dyaw"]] = float(yaw_rate[k] * DT_S)
        obs[k, OBS_IDX["speed_mps"]] = float(speed[k])
        obs[k, OBS_IDX["yaw_rate_rps"]] = float(yaw_rate[k])
        obs[k, OBS_IDX["lat_accel_mps2"]] = float(lat_acc[k])
        obs[k, OBS_IDX["steering_wheel_angle_rad"]] = float(swa[k])
        obs[k, OBS_IDX["steering_wheel_rate_rps"]] = float(sw_rate[k])
        obs[k, OBS_IDX["acc_target_valid"]] = objects[k, ACC_TARGET_SLOT, OBJ_IDX["valid"]]

    # Assemble Ground Truth [n, 24]
    gt = np.zeros((n, NUM_GT_FEATURES), dtype=np.float32)
    wp_offsets = (20, 40, 60, 80, 100)
    max_t = n - 101
    for k in range(max_t):
        ck, sk = math.cos(wyaw[k]), math.sin(wyaw[k])
        for wi, off in enumerate(wp_offsets):
            dx_f = wx[k + off] - wx[k]
            dy_f = wy[k + off] - wy[k]
            gt[k, wi] = float(-dx_f * sk + dy_f * ck)
        y_m1 = float(-(wx[k + 96] - wx[k]) * sk + (wy[k + 96] - wy[k]) * ck)
        gt[k, 5] = (float(gt[k, 4]) - y_m1) / 0.10
        gt[k, 6] = float(lat_acc[k + 100])
        # True nominal centerline (uncorrupted by widening/ghost/dropout!)
        psi_err = -d_dot[k] / max(speed[k], 2.0)
        gt[k, 7:12] = -d_ego[k] + psi_err * CLEAN_CENTER_X_M + 0.5 * kappa_road[k] * (CLEAN_CENTER_X_M ** 2)
        gt[k, 12] = lane_w_nom
        gt[k, GT_IDX["lcc_mode_id"]] = float(lcc_mode[k])
        gt[k, GT_IDX["desired_offset_m"]] = float(des_offset[k])
        gt[k, GT_IDX["opp_lane_blocked"]] = float(opp_blocked[k])
        gt[k, GT_IDX["lead_follow_entry_ok"]] = lf_entry_ok_arr[k]
        gt[k, GT_IDX["lead_follow_maintain_ok"]] = lf_maint_ok_arr[k]
        gt[k, 18:24] = anom[k]

    bucket_id = HWA_SCENARIO_BUCKETS[scenario]
    anchors = np.arange(HISTORY_STEPS, max_t, 4, dtype=np.int32)
    buckets = np.full(len(anchors), bucket_id, dtype=np.uint8)
    return obs, objects, gt, anchors, buckets


def generate_procedural_hwa(
    output_dir: Path = DEFAULT_DATA_ROOT / "procedural_hwa",
    benchmark_dir: Path = DEFAULT_DATA_ROOT / "benchmark_fixed_faults",
    episodes_per_scenario: int = 30,
    benchmark_episodes_per_scenario: int = 6,
    noise_profile_path: Path | None = DEFAULT_DATA_ROOT / "real_noise_profile.json",
    seed: int = 2026,
) -> tuple[Path, Path]:
    noise_prof = _load_noise_profile(noise_profile_path)
    rng = np.random.default_rng(seed)

    scenarios = [
        "clean_curve_sbend",
        "single_side_lane_loss",
        "asym_lane_widening",
        "lane_narrowing_workzone",
        "mixed_ghost_flicker_lane",
        "truck_avoid_clear_opp",
        "truck_avoid_blocked_opp",
        "lead_follow_active",
        "lead_follow_exit_and_neg",
    ]

    output_dir.mkdir(parents=True, exist_ok=True)
    seg_dir = output_dir / "segments"
    seg_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []

    for sc in scenarios:
        for ei in range(episodes_per_scenario):
            split_name = "val" if (ei % 6 == 5) else "train"
            obs, objs, gt, anc, bkt = _generate_episode(sc, rng, noise_prof)
            route_id = f"proc_hwa::{sc}::{ei:04d}"
            fname = f"proc_{sc}_{ei:04d}.h5"
            out_p = seg_dir / fname
            write_hwa_segment_h5(out_p, obs, objs, gt, anc, bkt, {
                "source": "procedural_hwa",
                "scenario": sc,
                "route_id": route_id,
                "split": split_name,
                "num_frames": int(len(obs)),
                "num_anchors": int(len(anc)),
            })
            rows.append({
                "hdf5": f"segments/{fname}",
                "source": "procedural_hwa",
                "route_id": route_id,
                "split": split_name,
                "num_anchors": int(len(anc)),
            })

    manifest_out = output_dir / "manifest_procedural.csv"
    with manifest_out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["hdf5", "source", "route_id", "split", "num_anchors"])
        w.writeheader()
        w.writerows(rows)

    # Fixed reproducible benchmark (disjoint seed & split='test')
    rng_bench = np.random.default_rng(seed + 99991)
    benchmark_dir.mkdir(parents=True, exist_ok=True)
    b_seg_dir = benchmark_dir / "segments"
    b_seg_dir.mkdir(parents=True, exist_ok=True)
    b_rows: list[dict[str, Any]] = []
    for sc in scenarios:
        for ei in range(benchmark_episodes_per_scenario):
            obs, objs, gt, anc, bkt = _generate_episode(sc, rng_bench, noise_prof)
            route_id = f"bench_hwa::{sc}::{ei:04d}"
            fname = f"bench_{sc}_{ei:04d}.h5"
            out_p = b_seg_dir / fname
            write_hwa_segment_h5(out_p, obs, objs, gt, anc, bkt, {
                "source": "benchmark_hwa",
                "scenario": sc,
                "route_id": route_id,
                "split": "test",
                "num_frames": int(len(obs)),
                "num_anchors": int(len(anc)),
            })
            b_rows.append({
                "hdf5": f"segments/{fname}",
                "source": "benchmark_hwa",
                "route_id": route_id,
                "split": "test",
                "num_anchors": int(len(anc)),
            })

    b_manifest = benchmark_dir / "manifest_benchmark.csv"
    with b_manifest.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["hdf5", "source", "route_id", "split", "num_anchors"])
        w.writeheader()
        w.writerows(b_rows)

    print(f"[Procedural HWA] Wrote {len(rows)} train/val + {len(b_rows)} fixed benchmark segments.")
    return manifest_out, b_manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate procedural HWA edge-case & lifecycle dataset.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_DATA_ROOT / "procedural_hwa")
    parser.add_argument("--benchmark-dir", type=Path, default=DEFAULT_DATA_ROOT / "benchmark_fixed_faults")
    parser.add_argument("--episodes-per-scenario", type=int, default=30)
    parser.add_argument("--benchmark-episodes", type=int, default=6)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    generate_procedural_hwa(
        args.output_dir, args.benchmark_dir,
        args.episodes_per_scenario, args.benchmark_episodes, seed=args.seed,
    )


if __name__ == "__main__":
    main()
