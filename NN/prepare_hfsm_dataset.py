"""Generate 20 Hz left-positive HDF5 training segments from HFSM_Frenet_quintic_LTV-MPC."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import sys

import h5py
import numpy as np

from pipeline_config import FEATURE_NAMES, TARGET_NAMES, PipelineConfig
from preprocessing import causal_rate, complete_lane_series

HFSM_ROOT = Path(r"C:\Users\PC\Path_planning\HFSM_ Frenet_quintic_ LTV-MPC")
sys.path.insert(0, str(HFSM_ROOT / "src"))

from l2_path_planner.scenario import registry
from l2_path_planner.simulation import ClosedLoopSimulation

# Hold out one representative scenario per major group for unbiased closed-loop evaluation.
DEFAULT_HELD_OUT = frozenset({
    "S1-b", "S1b-b", "S2-c", "S3-c", "S3b-c",
    "S4-b", "S4b-b", "S5-c", "S6-c", "S6b-c",
    "S7-c", "S8-c", "S8b-c", "S8c-c", "S9-c",
    "S10-b", "S11-c", "S12-b", "S13-c", "S14-c",
    "S15-c", "S16-c", "S17-c",
})


def _fit_lookahead_cubics(
    road,
    s_now: float,
    ego_x: float,
    ego_y: float,
    ego_yaw: float,
    lane_center_m: float,
    has_left: bool,
    has_right: bool,
    config: PipelineConfig,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Fit 5-60 m cubic lane polynomials in NN y-left positive ego frame."""
    s_grid = s_now + np.linspace(config.lane_min_x_m, config.lane_max_x_m, 28)
    if hasattr(road, "width_at"):
        widths = np.array([road.width_at(float(s)) for s in s_grid], dtype=np.float64)
    else:
        widths = np.full_like(s_grid, float(road.lane_width_m))
    cos_y, sin_y = math.cos(ego_yaw), math.sin(ego_yaw)

    def _fit(offset_sign: float) -> np.ndarray | None:
        d_side = lane_center_m + offset_sign * 0.5 * widths
        wx, wy, _, _ = road.frenet_to_global(s_grid, d_side, np.zeros_like(s_grid), 1.0)
        dx = wx - ego_x
        dy = wy - ego_y
        x_ego = dx * cos_y + dy * sin_y
        # HFSM world is y-right; ego left vector is (sin(yaw), -cos(yaw))
        y_left = dx * sin_y - dy * cos_y
        mask = x_ego >= 2.0
        if int(np.sum(mask)) < 4:
            return None
        c3, c2, c1, c0 = np.polyfit(x_ego[mask], y_left[mask], deg=3)
        return np.array([c0, c1, c2, c3], dtype=np.float32)

    left = _fit(-1.0) if has_left else None
    right = _fit(+1.0) if has_right else None
    return left, right


def _build_hfsm_targets(
    times: np.ndarray,
    x_world: np.ndarray,
    y_world: np.ndarray,
    yaw_world: np.ndarray,
    config: PipelineConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute [y_T, y_dot_T, y_ddot_T] in y-left ego frame matching preprocessing.build_ego_truth."""
    n = len(times)
    h = config.horizon_steps
    target = np.full((n, 3), np.nan, dtype=np.float64)
    valid = np.zeros(n, dtype=bool)
    future_y = np.full((n, h + 1), np.nan, dtype=np.float64)
    fit_count = max(3, min(config.derivative_fit_steps, h + 1))

    for cur in range(n - h):
        idx = np.arange(cur, cur + h + 1)
        dx = x_world[idx] - x_world[cur]
        dy = y_world[idx] - y_world[cur]
        yaw0 = float(yaw_world[cur])
        cos_y, sin_y = math.cos(yaw0), math.sin(yaw0)
        x_ego = dx * cos_y + dy * sin_y
        y_left = dx * sin_y - dy * cos_y
        rel_t = times[idx] - times[cur]
        if not (np.isfinite(x_ego).all() and np.isfinite(y_left).all()):
            continue
        if x_ego[-1] <= 0.0 or x_ego[-1] >= 120.0 or abs(y_left[-1]) >= 20.0:
            continue
        fit_t = rel_t[-fit_count:] - rel_t[-1]
        coeffs = np.polyfit(fit_t, y_left[-fit_count:], deg=2)
        target[cur] = (y_left[-1], coeffs[1], 2.0 * coeffs[0])
        future_y[cur] = y_left
        valid[cur] = np.isfinite(target[cur]).all()
    return target.astype(np.float32), valid, future_y.astype(np.float32)


def rollout_scenario(sid: str, scenario, config: PipelineConfig, stride: int) -> dict | None:
    sim = ClosedLoopSimulation(scenario)
    summary = sim.run(write_artifacts=False)
    if summary.get("lane_departure", False):
        # Skip failed rollouts so we only imitate safe trajectories.
        return None
    ts = sim.timeseries[::2]  # 40 Hz -> 20 Hz
    n = len(ts)
    if n < config.history_steps + config.horizon_steps + 5:
        return None

    times = np.array([r["time_s"] for r in ts], dtype=np.float64)
    x_w = np.array([r["x_m"] for r in ts], dtype=np.float64)
    y_w = np.array([r["y_m"] for r in ts], dtype=np.float64)
    yaw_w = np.array([r["yaw_rad"] for r in ts], dtype=np.float64)
    speed = np.array([r["speed_mps"] for r in ts], dtype=np.float64)
    yaw_rate = np.array([r["yaw_rate_rps"] for r in ts], dtype=np.float64)
    lat_acc = np.array([r["lateral_acceleration_mps2"] for r in ts], dtype=np.float64)
    steer_wheel_rad = np.array([r["steering_angle_rad"] for r in ts], dtype=np.float64)
    steering_ratio = float(sim.vehicle_cfg.get("steering_ratio", 15.0))

    left = np.full((n, 4), np.nan, dtype=np.float32)
    right = np.full_like(left, np.nan)
    left_conf = np.zeros(n, dtype=np.float32)
    right_conf = np.zeros(n, dtype=np.float32)

    for i, r in enumerate(ts):
        has_l = np.isfinite(r.get("lane_left_c0_m", np.nan))
        has_r = np.isfinite(r.get("lane_right_c0_m", np.nan))
        l_fit, r_fit = _fit_lookahead_cubics(
            sim.road, float(r["road_s_m"]), float(r["x_m"]), float(r["y_m"]),
            float(r["yaw_rad"]), float(r.get("lane_center_m", 0.0)),
            has_l, has_r, config,
        )
        if l_fit is not None:
            left[i], left_conf[i] = l_fit, 1.0
        if r_fit is not None:
            right[i], right_conf[i] = r_fit, 1.0

    lanes = complete_lane_series(left, right, left_conf, right_conf, config)
    # HFSM is y-right positive; NN expects y-left positive.
    swa_left = -steer_wheel_rad * steering_ratio
    features = np.column_stack((
        lanes.left,
        lanes.right,
        lanes.left_confidence,
        lanes.right_confidence,
        speed,
        -yaw_rate,
        -lat_acc,
        swa_left,
        causal_rate(swa_left, times),
        lanes.validity,
    )).astype(np.float32)

    # Build 4 context channels: [maneuver_intent, target_offset_m, left_actor_clearance_m, right_actor_clearance_m]
    context = np.zeros((n, 4), dtype=np.float32)
    for i, r in enumerate(ts):
        sig = int(r.get("turn_signal", 0))
        lcr = int(r.get("lane_change_request", 0))
        intent = 0.0
        if sig == 1 or lcr == 1:
            intent = 1.0
        elif sig == 2 or lcr == 2:
            intent = -1.0
        cl_raw = float(r.get("clearance_left_m", 5.0))
        cr_raw = float(r.get("clearance_right_m", 5.0))
        cl = float(np.clip(cl_raw if np.isfinite(cl_raw) else 5.0, 0.0, 5.0))
        cr = float(np.clip(cr_raw if np.isfinite(cr_raw) else 5.0, 0.0, 5.0))
        # Target lateral nudge (y-left positive) away from an adjacent large vehicle
        offset = 0.0
        if cl < 2.0 and cr >= 2.0:
            offset = -min(0.35, 0.5 * (2.0 - cl))
        elif cr < 2.0 and cl >= 2.0:
            offset = min(0.35, 0.5 * (2.0 - cr))
        context[i] = (intent, offset, cl, cr)

    target, target_valid, future_y = _build_hfsm_targets(times, x_w, y_w, yaw_w, config)
    frame_valid = np.isfinite(features).all(1) & (lanes.validity > 0)
    first = config.history_steps - 1
    last = n - config.horizon_steps
    valid_mask = np.zeros(n, dtype=bool)
    for anchor in range(first, last):
        valid_mask[anchor] = frame_valid[anchor - config.history_steps + 1 : anchor + 1].all() and target_valid[anchor]
    anchors = np.flatnonzero(valid_mask)[::stride]
    if len(anchors) == 0:
        return None
    return {
        "sid": sid,
        "times": times,
        "features": features,
        "context": context,
        "target": target,
        "target_valid": target_valid,
        "future_y": future_y,
        "frame_valid": frame_valid,
        "anchors": anchors,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("data/processed_hfsm"))
    parser.add_argument("--stride", type=int, default=1)
    args = parser.parse_args()

    config = PipelineConfig()
    all_scenarios = registry()
    selected = sorted(sid for sid in all_scenarios if sid not in DEFAULT_HELD_OUT)
    args.output.mkdir(parents=True, exist_ok=True)

    rows = []
    total_windows = 0
    for idx, sid in enumerate(selected, 1):
        res = rollout_scenario(sid, all_scenarios[sid], config, args.stride)
        if res is None:
            print(f"[{idx}/{len(selected)}] {sid}: skipped (departed or too short)")
            continue
        rel = f"hfsm/{sid}.h5"
        out_path = args.output / rel
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(out_path, "w") as file:
            file.create_dataset("timestamps", data=res["times"], compression="gzip", shuffle=True)
            file.create_dataset("features", data=res["features"], compression="gzip", shuffle=True)
            file.create_dataset("context", data=res["context"], compression="gzip", shuffle=True)
            file.create_dataset("target", data=res["target"], compression="gzip", shuffle=True)
            file.create_dataset("target_valid", data=res["target_valid"], compression="gzip", shuffle=True)
            file.create_dataset("future_y", data=res["future_y"], compression="gzip", shuffle=True)
            file.create_dataset("frame_valid", data=res["frame_valid"], compression="gzip", shuffle=True)
            file.create_dataset("window_anchors", data=res["anchors"], compression="gzip", shuffle=True)
            file.create_dataset("manual_window_anchors", data=res["anchors"], compression="gzip", shuffle=True)
            file.attrs["route"] = f"hfsm_{sid}"
            file.attrs["split"] = "train"
            file.attrs["feature_names"] = json.dumps(FEATURE_NAMES)
            file.attrs["target_names"] = json.dumps(TARGET_NAMES)
        n_win = int(len(res["anchors"]))
        total_windows += n_win
        rows.append({
            "hdf5": rel,
            "chunk": "HFSM",
            "route": f"hfsm_{sid}",
            "segment": sid,
            "split": "train",
            "frames": len(res["times"]),
            "valid_windows": n_win,
            "manual_windows": n_win,
        })
        print(f"[{idx}/{len(selected)}] {sid}: {n_win} windows")

    with (args.output / "manifest.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"Done: {len(rows)} scenarios, {total_windows} total train windows saved to {args.output}")


if __name__ == "__main__":
    main()
