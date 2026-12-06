"""Mine high-speed highway segments from processed comma2k19 into HWA 40 Hz HDF5 v1.

Reads C:/Users/PC/Path_planning/NN/data/processed (2,035 segments, 20 Hz), upsamples to
40 Hz (linear/cubic chassis + 20 Hz ZOH lane perception with `lane_age_s`), applies
hard-example pruning (keep ~15% straight/clean anchors, 100% curved/widening/dropout),
and writes storage-efficient compressed segments to D:/Path_planning/HWA_data/mined_comma2k19_hwa/.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import hashlib
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from data_pipeline.schema_hwa import (
    CLEAN_CENTER_X_M,
    COMMA2K19_PROCESSED_ROOT,
    DEFAULT_DATA_ROOT,
    DT_S,
    GT_IDX,
    HISTORY_STEPS,
    HWA_SCENARIO_BUCKETS,
    LCC_MODE_LANE_CENTER,
    MAX_OBJECTS,
    NUM_GT_FEATURES,
    NUM_OBS_FEATURES,
    OBJ_FEATURES,
    OBS_IDX,
    upsample_perception_20hz_to_40hz_zoh,
    write_hwa_segment_h5,
)


def _interp_1d_2x(arr: np.ndarray) -> np.ndarray:
    """Linearly upsample [N] or [N, C] 20 Hz array to [2*N] or [2*N, C] 40 Hz."""
    n = len(arr)
    if n <= 1:
        return np.repeat(arr, 2, axis=0)
    t20 = np.arange(n, dtype=np.float64)
    t40 = np.linspace(0.0, n - 1.0, 2 * n, dtype=np.float64)
    if arr.ndim == 1:
        return np.interp(t40, t20, arr).astype(np.float32)
    out = np.empty((2 * n, arr.shape[1]), dtype=np.float32)
    for c in range(arr.shape[1]):
        out[:, c] = np.interp(t40, t20, arr[:, c]).astype(np.float32)
    return out


def _eval_poly(c: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Evaluate cubic c0 + c1*x + c2*x^2 + c3*x^3 for c [N, 4] and x [M] -> [N, M]."""
    return (
        c[:, 0:1]
        + c[:, 1:2] * x[None, :]
        + c[:, 2:3] * (x[None, :] ** 2)
        + c[:, 3:4] * (x[None, :] ** 3)
    )


def _process_one_comma_segment(args: tuple[str, str, str, str, int, int, int]) -> dict[str, Any] | None:
    src_path_s, out_path_s, route_id, split_name, straight_stride, hard_stride, phase = args
    src_path = Path(src_path_s)
    out_path = Path(out_path_s)
    if not src_path.exists():
        return None

    with h5py.File(src_path, "r") as f:
        feats20 = f["features"][:].astype(np.float32)
        targs20 = f["target"][:].astype(np.float32)
        anchors20 = f["window_anchors"][:]
        if len(anchors20) == 0 or len(feats20) < 60:
            return None
        if "future_y" in f and f["future_y"].shape[1] >= 51:
            wp5_20 = f["future_y"][:, [10, 20, 30, 40, 50]].astype(np.float32)
        elif "wp4" in f and f["wp4"].shape[1] == 4:
            wp5_20 = np.concatenate([f["wp4"][:].astype(np.float32), targs20[:, 0:1]], axis=1)
        else:
            frac = np.array([0.04, 0.16, 0.36, 0.64, 1.0], dtype=np.float32)
            wp5_20 = targs20[:, 0:1] * frac[None, :]
        lane_obs20 = (
            f["lane_observed"][:].astype(bool)
            if "lane_observed" in f
            else np.stack([feats20[:, 8] >= 0.4, feats20[:, 9] >= 0.4], axis=1)
        )

    n20 = len(feats20)
    n40 = 2 * n20

    # 1. Perception 20 Hz -> 40 Hz ZOH + lane_age_s
    perc_cols = feats20[:, :10]  # left_c0..3, right_c0..3, left_conf, right_conf
    perc40, lane_age40 = upsample_perception_20hz_to_40hz_zoh(perc_cols, start_phase=phase)
    obs_mask40, _ = upsample_perception_20hz_to_40hz_zoh(lane_obs20.astype(np.float32), start_phase=phase)
    left_ok40 = obs_mask40[:, 0] > 0.5
    right_ok40 = obs_mask40[:, 1] > 0.5

    # 2. Chassis 20 Hz -> 40 Hz smooth interpolation
    speed40 = np.clip(_interp_1d_2x(feats20[:, 10]), 0.0, 45.0)
    yaw_rate40 = np.clip(_interp_1d_2x(feats20[:, 11]), -1.5, 1.5)
    lat_acc40 = np.clip(_interp_1d_2x(feats20[:, 12]), -8.0, 8.0)
    swa40 = np.clip(_interp_1d_2x(feats20[:, 13]), -10.0, 10.0)
    sw_rate40 = np.clip(_interp_1d_2x(feats20[:, 14]), -12.0, 12.0)

    # 3. Ego-motion delta per 25 ms tick
    ego_dyaw = yaw_rate40 * DT_S
    ego_dx = speed40 * DT_S
    ego_dy = 0.5 * speed40 * ego_dyaw * DT_S

    # 4. Lane width & width rate (dw/dt) from 20 Hz updates
    raw_width20 = np.clip(feats20[:, 0] - feats20[:, 4], 1.5, 10.0)
    dw_dt20 = np.zeros(n20, dtype=np.float32)
    dw_dt20[1:] = np.clip((raw_width20[1:] - raw_width20[:-1]) * 20.0, -3.0, 3.0)
    width40, _ = upsample_perception_20hz_to_40hz_zoh(raw_width20, start_phase=phase)
    dw_dt40, _ = upsample_perception_20hz_to_40hz_zoh(dw_dt20, start_phase=phase)

    # 5. Assemble obs [n40, 34]
    obs = np.zeros((n40, NUM_OBS_FEATURES), dtype=np.float32)
    obs[:, 0:10] = perc40
    obs[:, OBS_IDX["left_status"]] = np.where(left_ok40, 0.0, 2.0)
    obs[:, OBS_IDX["right_status"]] = np.where(right_ok40, 0.0, 2.0)
    obs[:, OBS_IDX["left_type"]] = 0.0   # dashed default on highway
    obs[:, OBS_IDX["right_type"]] = 0.0
    # Synthetic outer road edges offset by ~1.5 m beyond outer lane boundary with low confidence (0.3)
    obs[:, OBS_IDX["left_edge_c0"]] = obs[:, 0] + 1.5
    obs[:, OBS_IDX["left_edge_c1"]] = obs[:, 1]
    obs[:, OBS_IDX["left_edge_c2"]] = obs[:, 2]
    obs[:, OBS_IDX["left_edge_conf"]] = 0.30
    obs[:, OBS_IDX["right_edge_c0"]] = obs[:, 4] - 1.5
    obs[:, OBS_IDX["right_edge_c1"]] = obs[:, 5]
    obs[:, OBS_IDX["right_edge_c2"]] = obs[:, 6]
    obs[:, OBS_IDX["right_edge_conf"]] = 0.30

    obs[:, OBS_IDX["measured_lane_width"]] = width40
    obs[:, OBS_IDX["lane_width_rate"]] = dw_dt40
    obs[:, OBS_IDX["lane_age_s"]] = lane_age40
    obs[:, OBS_IDX["ego_dx"]] = ego_dx
    obs[:, OBS_IDX["ego_dy"]] = ego_dy
    obs[:, OBS_IDX["ego_dyaw"]] = ego_dyaw
    obs[:, OBS_IDX["speed_mps"]] = speed40
    obs[:, OBS_IDX["yaw_rate_rps"]] = yaw_rate40
    obs[:, OBS_IDX["lat_accel_mps2"]] = lat_acc40
    obs[:, OBS_IDX["steering_wheel_angle_rad"]] = swa40
    obs[:, OBS_IDX["steering_wheel_rate_rps"]] = sw_rate40
    obs[:, OBS_IDX["acc_target_valid"]] = 0.0  # comma2k19 processed has no 3D object tracks

    # 6. Objects [n40, 12, 10] (empty for comma2k19 processed)
    objects = np.zeros((n40, MAX_OBJECTS, OBJ_FEATURES), dtype=np.float32)

    # 7. Ground Truth [n40, 24]
    wp5_40 = _interp_1d_2x(wp5_20)
    ydot40 = _interp_1d_2x(targs20[:, 1])
    yddot40 = _interp_1d_2x(targs20[:, 2])

    center_poly = 0.5 * (obs[:, 0:4] + obs[:, 4:8])
    clean_center_y = _eval_poly(center_poly, CLEAN_CENTER_X_M)
    kappa = np.abs(2.0 * center_poly[:, 2])

    gt = np.zeros((n40, NUM_GT_FEATURES), dtype=np.float32)
    gt[:, 0:5] = wp5_40
    gt[:, 5] = ydot40
    gt[:, 6] = yddot40
    gt[:, 7:12] = clean_center_y
    gt[:, 12] = width40
    gt[:, GT_IDX["lcc_mode_id"]] = float(LCC_MODE_LANE_CENTER)

    # Detect real anomalies directly from comma2k19 lane observations
    single_loss = left_ok40 ^ right_ok40
    both_loss = (~left_ok40) & (~right_ok40)
    widen_event = (width40 > 4.35) | (dw_dt40 > 0.35)
    narrow_event = (width40 < 2.85) | (dw_dt40 < -0.35)

    # Estimate which side widened from recent left_c0 vs right_c0 drift
    dl = np.zeros(n40, dtype=np.float32)
    dr = np.zeros(n40, dtype=np.float32)
    dl[20:] = obs[20:, 0] - obs[:-20, 0]
    dr[20:] = obs[20:, 4] - obs[:-20, 4]
    widen_left = widen_event & (dl > np.abs(dr) + 0.15)
    widen_right = widen_event & ((-dr) > np.abs(dl) + 0.15)

    gt[:, GT_IDX["anom_single_side_loss"]] = single_loss.astype(np.float32)
    gt[:, GT_IDX["anom_both_lane_loss"]] = both_loss.astype(np.float32)
    gt[:, GT_IDX["anom_asym_widen_left"]] = widen_left.astype(np.float32)
    gt[:, GT_IDX["anom_asym_widen_right"]] = widen_right.astype(np.float32)
    gt[:, GT_IDX["anom_lane_narrowing"]] = narrow_event.astype(np.float32)

    # 8. Hard-Example Pruning for anchors (storage & training efficiency)
    valid_min_idx = HISTORY_STEPS
    valid_max_idx = n40 - 101  # keep 2.5 s future horizon
    if valid_max_idx <= valid_min_idx:
        return None

    selected_anchors: list[int] = []
    selected_buckets: list[int] = []
    for t in range(valid_min_idx, valid_max_idx, hard_stride):
        if not np.all(np.isfinite(obs[t])) or not np.all(np.isfinite(gt[t])):
            continue
        if single_loss[t]:
            bucket = HWA_SCENARIO_BUCKETS["single_side_lane_loss"]
            is_hard = True
        elif widen_left[t] or widen_right[t]:
            bucket = HWA_SCENARIO_BUCKETS["asym_lane_widening"]
            is_hard = True
        elif narrow_event[t]:
            bucket = HWA_SCENARIO_BUCKETS["lane_narrowing_workzone"]
            is_hard = True
        elif kappa[t] >= 0.0010 or abs(lat_acc40[t]) >= 0.8:
            bucket = HWA_SCENARIO_BUCKETS["clean_curve_sbend"]
            is_hard = True
        else:
            bucket = HWA_SCENARIO_BUCKETS["clean_straight_cruise"]
            is_hard = False

        if is_hard or ((t - valid_min_idx) % straight_stride == 0):
            selected_anchors.append(t)
            selected_buckets.append(bucket)

    if not selected_anchors:
        return None

    # Sanitize any non-finite tail/invalid frames (anchors already verified strictly finite above)
    obs = np.nan_to_num(obs, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    gt = np.nan_to_num(gt, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    anchors_arr = np.asarray(selected_anchors, dtype=np.int32)
    buckets_arr = np.asarray(selected_buckets, dtype=np.uint8)
    meta = {
        "source": "comma2k19",
        "route_id": route_id,
        "split": split_name,
        "num_frames": int(n40),
        "num_anchors": int(len(anchors_arr)),
    }
    write_hwa_segment_h5(out_path, obs, objects, gt, anchors_arr, buckets_arr, meta)
    return {
        "hdf5": str(out_path.relative_to(out_path.parents[1])),
        "source": "comma2k19",
        "route_id": route_id,
        "split": split_name,
        "num_anchors": int(len(anchors_arr)),
    }


def mine_comma2k19(
    processed_root: Path = COMMA2K19_PROCESSED_ROOT,
    output_dir: Path = DEFAULT_DATA_ROOT / "mined_comma2k19_hwa",
    max_segments: int | None = None,
    straight_stride: int = 20,
    hard_stride: int = 4,
    workers: int = 4,
) -> Path:
    manifest_in = processed_root / "manifest.csv"
    if not manifest_in.exists():
        raise FileNotFoundError(f"Missing comma2k19 manifest: {manifest_in}")

    with manifest_in.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    if max_segments is not None and len(rows) > max_segments:
        # Stratified sample across splits so train/val/test are all represented in smoke runs
        by_split: dict[str, list[dict[str, str]]] = {}
        for r in rows:
            sp = "val" if r["split"] == "validation" else r["split"]
            by_split.setdefault(sp, []).append(r)
        picked: list[dict[str, str]] = []
        for sp, srows in sorted(by_split.items()):
            quota = max(2, int(round(max_segments * len(srows) / len(rows))))
            step = max(1, len(srows) // quota)
            picked.extend(srows[::step][:quota])
        rows = picked

    output_dir.mkdir(parents=True, exist_ok=True)
    seg_dir = output_dir / "segments"
    seg_dir.mkdir(parents=True, exist_ok=True)

    tasks: list[tuple[str, str, str, str, int, int, int]] = []
    for idx, r in enumerate(rows):
        split_norm = "val" if r["split"] == "validation" else r["split"]
        route_id = r.get("route", Path(r["hdf5"]).parent.name)
        safe_name = f"c2k_{idx:05d}_{hashlib.md5(r['hdf5'].encode()).hexdigest()[:8]}.h5"
        tasks.append((
            str(processed_root / r["hdf5"]),
            str(seg_dir / safe_name),
            route_id,
            split_norm,
            straight_stride,
            hard_stride,
            idx % 2,
        ))

    out_rows: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=max(1, workers)) as ex:
        futs = [ex.submit(_process_one_comma_segment, t) for t in tasks]
        for fut in as_completed(futs):
            rec = fut.result()
            if rec is not None:
                out_rows.append(rec)

    out_rows.sort(key=lambda r: r["hdf5"])
    manifest_out = output_dir / "manifest_comma2k19.csv"
    with manifest_out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["hdf5", "source", "route_id", "split", "num_anchors"])
        w.writeheader()
        w.writerows(out_rows)

    total_anc = sum(r["num_anchors"] for r in out_rows)
    print(f"[Mine comma2k19] Wrote {len(out_rows)} segments ({total_anc:,} anchors) -> {manifest_out}")
    return manifest_out


def main() -> None:
    parser = argparse.ArgumentParser(description="Mine comma2k19 into HWA 40 Hz HDF5 v1.")
    parser.add_argument("--processed-root", type=Path, default=COMMA2K19_PROCESSED_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_DATA_ROOT / "mined_comma2k19_hwa")
    parser.add_argument("--max-segments", type=int, default=None)
    parser.add_argument("--straight-stride", type=int, default=20)
    parser.add_argument("--hard-stride", type=int, default=4)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    mine_comma2k19(
        args.processed_root, args.output_dir, args.max_segments,
        args.straight_stride, args.hard_stride, args.workers,
    )


if __name__ == "__main__":
    main()
