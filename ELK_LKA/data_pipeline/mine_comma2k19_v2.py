"""40 Hz (T=80) High-Speed Curve, Ramp & Real-Perception-Fault Miner for comma2k19 (100 GB).

Leverages:
  - Native 100 Hz IMU & CAN signals resampled smoothly to 40 Hz (dt=25 ms)
  - True 20 Hz camera PolarRCNN lane detections (`lane_cache_polarrcnn_ft_e15`) held at 20 Hz ZOH + `lane_age_s`
  - Smoothed lane-center + ECEF pose ego-motion to construct `gt_clean` even during real dropouts
  - Route-level deterministic train/val/test split (zero leakage!)
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import hashlib
from pathlib import Path
import time
from typing import Any

import numpy as np

from data_pipeline.calibrate_real_noise import estimate_segment_calibration, fit_ground_cubic
from data_pipeline.schema_v2 import (
    CLEAN_CENTER_X_M,
    COMMA2K19_RAW_ROOT,
    CUTOFF_ABS_D_M,
    CUTOFF_ABS_VLAT_MPS,
    DEFAULT_DATA_ROOT,
    DT_S,
    HISTORY_STEPS,
    MAX_OBJECTS,
    NUM_GT_FEATURES,
    NUM_OBS_FEATURES,
    OBJ_FEATURES,
    OBS_IDX,
    POLARRCNN_CACHE_ROOT,
    SCENARIO_BUCKETS,
    upsample_perception_20hz_to_40hz_zoh,
    write_segment_h5,
)


def _load_c2k_array(path: Path) -> np.ndarray:
    return np.load(path, allow_pickle=False)


def _interp_1d(target_t: np.ndarray, sig_t: np.ndarray, vals: np.ndarray) -> np.ndarray:
    sig_t = np.asarray(sig_t, dtype=np.float64).reshape(-1)
    vals = np.asarray(vals, dtype=np.float64)
    order = np.argsort(sig_t, kind="stable")
    sig_t, vals = sig_t[order], vals[order]
    uniq = np.r_[True, np.diff(sig_t) > 0]
    sig_t, vals = sig_t[uniq], vals[uniq]
    if vals.ndim == 1:
        return np.interp(target_t, sig_t, vals)
    out = np.empty((len(target_t), vals.shape[1]), dtype=np.float64)
    for c in range(vals.shape[1]):
        out[:, c] = np.interp(target_t, sig_t, vals[:, c])
    return out


def _quat_to_rot(q: np.ndarray) -> np.ndarray:
    q = q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12)
    w, x, y, z = np.moveaxis(q, -1, 0)
    r = np.empty(q.shape[:-1] + (3, 3), dtype=np.float64)
    r[..., 0, 0] = 1 - 2 * (y * y + z * z)
    r[..., 0, 1] = 2 * (x * y - z * w)
    r[..., 0, 2] = 2 * (x * z + y * w)
    r[..., 1, 0] = 2 * (x * y + z * w)
    r[..., 1, 1] = 1 - 2 * (x * x + z * z)
    r[..., 1, 2] = 2 * (y * z - x * w)
    r[..., 2, 0] = 2 * (x * z - y * w)
    r[..., 2, 1] = 2 * (y * z + x * w)
    r[..., 2, 2] = 1 - 2 * (x * x + y * y)
    return r


def _route_split(route_id: str) -> str:
    h = int(hashlib.md5(route_id.encode()).hexdigest()[:8], 16) % 100
    if h < 75:
        return "train"
    if h < 88:
        return "val"
    return "test"


def process_comma_segment(
    seg_dir: Path,
    npz_path: Path,
    out_dir: Path,
) -> dict[str, Any] | None:
    """Convert one comma2k19 segment + PolarRCNN cache into 40 Hz HDF5 v2."""
    try:
        ft = _load_c2k_array(seg_dir / "global_pose" / "frame_times")
        pos_ecef = _load_c2k_array(seg_dir / "global_pose" / "frame_positions")
        ori_quat = _load_c2k_array(seg_dir / "global_pose" / "frame_orientations")
        gyro_t = _load_c2k_array(seg_dir / "processed_log" / "IMU" / "gyro" / "t")
        gyro_v = _load_c2k_array(seg_dir / "processed_log" / "IMU" / "gyro" / "value")
        acc_t = _load_c2k_array(seg_dir / "processed_log" / "IMU" / "accelerometer" / "t")
        acc_v = _load_c2k_array(seg_dir / "processed_log" / "IMU" / "accelerometer" / "value")
        spd_t = _load_c2k_array(seg_dir / "processed_log" / "CAN" / "speed" / "t")
        spd_v = _load_c2k_array(seg_dir / "processed_log" / "CAN" / "speed" / "value")
        str_t = _load_c2k_array(seg_dir / "processed_log" / "CAN" / "steering_angle" / "t")
        str_v = _load_c2k_array(seg_dir / "processed_log" / "CAN" / "steering_angle" / "value")
        with np.load(npz_path, allow_pickle=False) as d:
            l_pts, l_off = d["left_points"], d["left_offsets"]
            r_pts, r_off = d["right_points"], d["right_offsets"]
            l_conf = d["left_confidence"].astype(np.float32)
            r_conf = d["right_confidence"].astype(np.float32)
            bright = d["brightness"].astype(np.float32)
    except Exception:
        return None

    n20 = min(len(ft), len(l_conf))
    if n20 < 150:
        return None
    ft = ft[:n20]
    pos_ecef = pos_ecef[:n20]
    ori_quat = ori_quat[:n20]

    cal = estimate_segment_calibration(l_pts, l_off, r_pts, r_off)
    if cal is None:
        return None
    pitch, height_m = cal

    # 1. Fit 20 Hz observed lane polynomials from PolarRCNN pixel detections
    perc_20 = np.zeros((n20, 23), dtype=np.float32)
    has_l = np.zeros(n20, dtype=bool)
    has_r = np.zeros(n20, dtype=bool)
    last_l = np.array([1.85, 0.0, 0.0, 0.0], dtype=np.float32)
    last_r = np.array([-1.85, 0.0, 0.0, 0.0], dtype=np.float32)
    nom_w = 3.7

    for i in range(n20):
        cl = fit_ground_cubic(l_pts[l_off[i] : l_off[i + 1]], pitch, height_m)
        cr = fit_ground_cubic(r_pts[r_off[i] : r_off[i + 1]], pitch, height_m)
        if cl is not None:
            has_l[i] = True
            last_l = cl
            perc_20[i, 0:4] = cl
            perc_20[i, 8] = l_conf[i]
            perc_20[i, 10] = 0.0  # MEASURED
        else:
            perc_20[i, 0:4] = last_l
            perc_20[i, 8] = 0.0
            perc_20[i, 10] = 2.0  # LOST

        if cr is not None:
            has_r[i] = True
            last_r = cr
            perc_20[i, 4:8] = cr
            perc_20[i, 9] = r_conf[i]
            perc_20[i, 11] = 0.0  # MEASURED
        else:
            perc_20[i, 4:8] = last_r
            perc_20[i, 9] = 0.0
            perc_20[i, 11] = 2.0  # LOST

        w_now = float(perc_20[i, 0] - perc_20[i, 4]) if (has_l[i] and has_r[i]) else nom_w
        if has_l[i] and has_r[i] and 2.8 <= w_now <= 4.3:
            nom_w = 0.95 * nom_w + 0.05 * w_now
        perc_20[i, 22] = np.clip(w_now, 1.8, 9.0)
        # Road edges fallback (highway shoulder offset)
        perc_20[i, 14:17] = [perc_20[i, 0] + 0.6, perc_20[i, 1], perc_20[i, 2]]
        perc_20[i, 17] = 0.6 if has_l[i] else 0.0
        perc_20[i, 18:21] = [perc_20[i, 4] - 0.6, perc_20[i, 5], perc_20[i, 6]]
        perc_20[i, 21] = 0.6 if has_r[i] else 0.0

    # 2. Construct smoothed ground-truth centerline across dropouts by interpolating valid frames
    both = has_l & has_r
    if both.sum() < 60:
        return None
    idx_all = np.arange(n20, dtype=np.float64)
    idx_both = np.flatnonzero(both).astype(np.float64)
    mid_raw = 0.5 * (perc_20[:, 0:4] + perc_20[:, 4:8])
    mid_clean_20 = np.empty((n20, 4), dtype=np.float32)
    for k in range(4):
        interp_k = np.interp(idx_all, idx_both, mid_raw[both, k])
        # Mild zero-phase moving average (5-frame = 0.25 s) to remove frame-to-frame camera jitter
        kern = np.ones(5, dtype=np.float64) / 5.0
        mid_clean_20[:, k] = np.convolve(np.pad(interp_k, 2, mode="edge"), kern, mode="valid").astype(np.float32)

    # 3. Upsample chassis (100 Hz real IMU/CAN) to 40 Hz, perception to 40 Hz ZOH
    n40 = 2 * n20
    t40 = np.linspace(ft[0], ft[-1], n40)
    gyro40 = _interp_1d(t40, gyro_t, gyro_v)
    acc40 = _interp_1d(t40, acc_t, acc_v)
    spd40 = _interp_1d(t40, spd_t, spd_v).reshape(-1)
    steer40 = np.deg2rad(_interp_1d(t40, str_t, str_v).reshape(-1))

    # Compute 40 Hz ego_dx, ego_dy, ego_dyaw from ECEF pose + IMU yaw_rate
    pos40 = _interp_1d(t40, ft, pos_ecef)
    rots20 = _quat_to_rot(ori_quat)
    ego_dx = np.zeros(n40, dtype=np.float32)
    ego_dy = np.zeros(n40, dtype=np.float32)
    yaw_rate_40 = -gyro40[:, 2]  # device z-down -> planning y-left
    lat_accel_40 = -acc40[:, 1]
    ego_dyaw = (yaw_rate_40 * DT_S).astype(np.float32)
    for i in range(1, n40):
        r_mat = rots20[min(i // 2, n20 - 1)]
        delta_dev = (pos40[i] - pos40[i - 1]) @ r_mat
        ego_dx[i] = float(delta_dev[0])
        ego_dy[i] = float(-delta_dev[1])

    perc_40, age_40 = upsample_perception_20hz_to_40hz_zoh(perc_20, start_phase=0)
    mid_clean_40 = np.repeat(mid_clean_20, 2, axis=0)
    has_l_40 = np.repeat(has_l, 2)
    has_r_40 = np.repeat(has_r, 2)
    bright_40 = np.repeat(bright[:n20], 2)

    obs = np.zeros((n40, NUM_OBS_FEATURES), dtype=np.float32)
    obs[:, 0:23] = perc_40
    obs[:, OBS_IDX["lane_age_s"]] = age_40
    obs[:, OBS_IDX["ego_dx"]] = ego_dx
    obs[:, OBS_IDX["ego_dy"]] = ego_dy
    obs[:, OBS_IDX["ego_dyaw"]] = ego_dyaw
    obs[:, OBS_IDX["speed_mps"]] = spd40.astype(np.float32)
    obs[:, OBS_IDX["yaw_rate_rps"]] = yaw_rate_40.astype(np.float32)
    obs[:, OBS_IDX["lat_accel_mps2"]] = lat_accel_40.astype(np.float32)
    obs[:, OBS_IDX["steering_wheel_angle_rad"]] = steer40.astype(np.float32)

    objs_40 = np.zeros((n40, MAX_OBJECTS, OBJ_FEATURES), dtype=np.float32)
    gt = np.zeros((n40, NUM_GT_FEATURES), dtype=np.float32)

    d_clean = -mid_clean_40[:, 0]
    v_lat_clean = np.zeros(n40, dtype=np.float32)
    v_lat_clean[2:-2] = (d_clean[4:] - d_clean[:-4]) / (4.0 * DT_S)

    anchors: list[int] = []
    last_cruise = -1000
    last_hard = -1000
    for t in range(HISTORY_STEPS, n40 - 4):
        if spd40[t] < 8.0:
            continue
        cm = mid_clean_40[t]
        d_true = float(-cm[0])
        psi_true = float(-cm[1])
        v_lat_true = float(v_lat_clean[t])
        kappa = float(2.0 * cm[2])
        w_meas = float(obs[t, OBS_IDX["measured_lane_width"]])
        is_loss = (not has_l_40[t]) or (not has_r_40[t])
        is_w_anom = (w_meas < 2.85) or (w_meas > 4.40)

        if abs(d_true) > 0.35 or abs(v_lat_true) > 0.25:
            bname = "departure_recovery"
        elif is_loss or bright_40[t] < 55.0:
            bname = "lane_loss_ghost"
        elif is_w_anom:
            bname = "width_change_ramp_toll"
        elif abs(kappa) > 0.0018:
            bname = "sharp_curve_sbend"
        else:
            bname = "clean_cruise"

        if bname == "clean_cruise":
            if t - last_cruise < 60:
                continue
            last_cruise = t
        else:
            if t - last_hard < 6:
                continue
            last_hard = t

        clean_y = (cm[0] + cm[1] * CLEAN_CENTER_X_M + cm[2] * CLEAN_CENTER_X_M**2 + cm[3] * CLEAN_CENTER_X_M**3).astype(np.float32)
        safe_half = max(0.0, 0.5 * nom_w - 0.95 - 0.15)
        gt[t, 0] = d_true
        gt[t, 1] = v_lat_true
        gt[t, 2] = psi_true
        gt[t, 3:8] = clean_y
        gt[t, 8] = nom_w
        gt[t, 9] = -safe_half
        gt[t, 10] = safe_half
        gt[t, 13] = 1.0 if is_w_anom else 0.0
        gt[t, 14] = 1.0 if is_loss else 0.0
        gt[t, 17] = 1.0 if (abs(d_true) < CUTOFF_ABS_D_M and abs(v_lat_true) < CUTOFF_ABS_VLAT_MPS) else 0.0
        gt[t, 18] = float(SCENARIO_BUCKETS[bname])
        anchors.append(t)

    if not anchors:
        return None

    route_id = seg_dir.parent.name
    seg_id = f"{route_id}_{seg_dir.name}"
    split = _route_split(route_id)
    h5_rel = Path(split) / f"{seg_id}.h5"
    write_segment_h5(
        out_dir / h5_rel,
        obs_seq=obs,
        objects=objs_40,
        gt_clean=gt,
        anchors=np.asarray(anchors, dtype=np.int32),
        meta={"source": "comma2k19", "route_id": route_id, "split": split},
    )
    return {
        "hdf5": str(h5_rel).replace("\\", "/"),
        "route_id": route_id,
        "source": "comma2k19",
        "split": split,
        "num_anchors": len(anchors),
    }


def mine_comma2k19(
    raw_root: Path = COMMA2K19_RAW_ROOT,
    cache_root: Path = POLARRCNN_CACHE_ROOT,
    out_dir: Path = DEFAULT_DATA_ROOT / "mined_comma2k19_v2",
    limit: int | None = None,
    workers: int = 8,
) -> Path:
    t0 = time.time()
    # Match each PolarRCNN .npz to its extracted comma2k19 segment directory
    pairs: list[tuple[Path, Path]] = []
    for npz in sorted(cache_root.rglob("*.npz")):
        rel = npz.relative_to(cache_root).with_suffix("")
        seg_dir = raw_root / rel
        if seg_dir.is_dir():
            pairs.append((seg_dir, npz))
    if limit is not None:
        pairs = pairs[:limit]
    print(f"[comma2k19 Miner] Mining {len(pairs)} segments with {workers} workers...")

    rows: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(process_comma_segment, sd, npz, out_dir) for sd, npz in pairs]
        for idx, fut in enumerate(as_completed(futs), start=1):
            rec = fut.result()
            if rec is not None:
                rows.append(rec)
            if idx % 100 == 0 or idx == len(pairs):
                print(f"  {idx}/{len(pairs)} -> {len(rows)} valid ({sum(r['num_anchors'] for r in rows)} anchors, {time.time()-t0:.1f}s)", flush=True)

    manifest = out_dir / "manifest_comma2k19.csv"
    out_dir.mkdir(parents=True, exist_ok=True)
    if rows:
        with manifest.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    print(f"[comma2k19 Miner] Saved manifest ({len(rows)} segs) -> {manifest}")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="40 Hz High-Speed & Real-Fault Miner for comma2k19.")
    parser.add_argument("--raw-root", type=Path, default=COMMA2K19_RAW_ROOT)
    parser.add_argument("--cache-root", type=Path, default=POLARRCNN_CACHE_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_DATA_ROOT / "mined_comma2k19_v2")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    mine_comma2k19(args.raw_root, args.cache_root, args.output, args.limit, args.workers)


if __name__ == "__main__":
    main()
