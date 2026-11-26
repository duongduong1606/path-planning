"""Convert nuPlan SQLite (.db) + GeoPackage (.gpkg) maps into the 20-feature HDF5 contract.

Zero heavy dependencies: reads nuPlan .db and .gpkg directly with sqlite3 + shapely + scipy.
Extracts:
  - 20 Hz ego kinematics (left-positive: speed, yaw_rate, lateral_accel, kinematic steer/rate)
  - True HD-Map left/right lane cubics (c0..c3) fitted over [5, 60] m in ego frame
  - Real 3D surrounding-vehicle lateral clearances (left/right_actor_clearance_m) from lidar_box
  - 2.5 s future ego terminal state [y_T, y_dot_T, y_ddot_T] matching comma2k19 preprocessing.py

Usage:
  python prepare_nuplan_dataset.py --nuplan-root D:/Path_planning/NN/data/nuplan --db-subdir data/cache/mini --output data/processed_nuplan_mini
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import json
import math
from pathlib import Path
import sqlite3
import time

import h5py
import numpy as np
from scipy.spatial import cKDTree
from shapely import wkb

from dataset import infer_comma_context
from pipeline_config import FEATURE_NAMES, PipelineConfig


# ---------------------------------------------------------------------------
# Exact WGS84 (lon, lat deg) -> UTM (easting, northing m) in vectorized NumPy
# ---------------------------------------------------------------------------
def wgs84_to_utm(lon_deg: np.ndarray, lat_deg: np.ndarray, epsg: int) -> tuple[np.ndarray, np.ndarray]:
    """Convert WGS84 lon/lat (deg) to UTM (x, y) meters for EPSG 326XX (N) or 327XX (S)."""
    if 32601 <= epsg <= 32660:
        zone = epsg - 32600
        northern = True
    elif 32701 <= epsg <= 32760:
        zone = epsg - 32700
        northern = False
    else:
        raise ValueError(f"Unsupported UTM EPSG: {epsg}")

    a = 6378137.0
    f = 1.0 / 298.257223563
    e2 = f * (2.0 - f)
    ep2 = e2 / (1.0 - e2)
    k0 = 0.9996

    lat = np.deg2rad(lat_deg)
    lon = np.deg2rad(lon_deg)
    lon0 = np.deg2rad((zone - 1) * 6.0 - 180.0 + 3.0)

    sin_lat = np.sin(lat)
    cos_lat = np.cos(lat)
    tan_lat = np.tan(lat)

    N = a / np.sqrt(1.0 - e2 * sin_lat * sin_lat)
    T = tan_lat * tan_lat
    C = ep2 * cos_lat * cos_lat
    A = cos_lat * (lon - lon0)

    e4 = e2 * e2
    e6 = e4 * e2
    M = a * (
        (1.0 - e2 / 4.0 - 3.0 * e4 / 64.0 - 5.0 * e6 / 256.0) * lat
        - (3.0 * e2 / 8.0 + 3.0 * e4 / 32.0 + 45.0 * e6 / 1024.0) * np.sin(2.0 * lat)
        + (15.0 * e4 / 256.0 + 45.0 * e6 / 1024.0) * np.sin(4.0 * lat)
        - (35.0 * e6 / 3072.0) * np.sin(6.0 * lat)
    )

    A2 = A * A
    A3 = A2 * A
    A4 = A2 * A2
    A5 = A4 * A
    A6 = A4 * A2

    easting = 500000.0 + k0 * N * (
        A
        + (1.0 - T + C) * A3 / 6.0
        + (5.0 - 18.0 * T + T * T + 72.0 * C - 58.0 * ep2) * A5 / 120.0
    )
    northing = k0 * (
        M
        + N * tan_lat * (
            A2 / 2.0
            + (5.0 - T + 9.0 * C + 4.0 * C * C) * A4 / 24.0
            + (61.0 - 58.0 * T + T * T + 600.0 * C - 330.0 * ep2) * A6 / 720.0
        )
    )
    if not northern:
        northing = northing + 10000000.0
    return easting, northing


def _parse_gpkg_geom(blob: bytes):
    flags = blob[3]
    env_ind = (flags >> 1) & 0x07
    env_bytes = {0: 0, 1: 32, 2: 48, 3: 48, 4: 64}[env_ind]
    return wkb.loads(blob[8 + env_bytes:])


class NuPlanVectorMap:
    """Lightweight in-memory UTM lane-centerline & boundary index loaded from map.gpkg."""

    def __init__(self, gpkg_path: Path, epsg: int) -> None:
        self.gpkg_path = gpkg_path
        self.epsg = epsg
        con = sqlite3.connect(gpkg_path)

        # Compute true geometric lane area (m^2) from lanes_polygons in UTM
        lane_area_m2: dict[int, float] = {}
        for lane_fid, geom_blob in con.execute("SELECT lane_fid, geom FROM lanes_polygons WHERE lane_fid IS NOT NULL AND geom IS NOT NULL"):
            poly = _parse_gpkg_geom(geom_blob)
            if poly.is_empty or poly.geom_type != "Polygon":
                continue
            ext = np.asarray(poly.exterior.coords, dtype=np.float64)
            if len(ext) < 4:
                continue
            if abs(ext[0, 0]) <= 180.0 and abs(ext[0, 1]) <= 90.0:
                px, py = wgs84_to_utm(ext[:, 0], ext[:, 1], epsg)
            else:
                px, py = ext[:, 0], ext[:, 1]
            # Shoelace polygon area in m^2
            area = 0.5 * abs(float(np.dot(px[:-1], py[1:]) - np.dot(py[:-1], px[1:])))
            if area > 1.0:
                lane_area_m2[int(lane_fid)] = area

        # Load all baseline_paths (lanes + lane connectors) as UTM polylines
        pts_list: list[np.ndarray] = []
        tangents_list: list[np.ndarray] = []
        widths_list: list[np.ndarray] = []
        seg_id_list: list[np.ndarray] = []

        seg_counter = 0
        for geom_blob, lane_fid in con.execute("SELECT geom, lane_fid FROM baseline_paths WHERE geom IS NOT NULL"):
            geom = _parse_gpkg_geom(geom_blob)
            if geom.is_empty or geom.geom_type != "LineString":
                continue
            coords = np.asarray(geom.coords, dtype=np.float64)
            if len(coords) < 2:
                continue
            # Detect whether coords are lon/lat (|x| <= 180, |y| <= 90) or already UTM
            if abs(coords[0, 0]) <= 180.0 and abs(coords[0, 1]) <= 90.0:
                ux, uy = wgs84_to_utm(coords[:, 0], coords[:, 1], epsg)
            else:
                ux, uy = coords[:, 0], coords[:, 1]
            xy = np.column_stack((ux, uy))
            # Resample polyline to ~2.0 m spacing for uniform polynomial fitting
            diffs = np.diff(xy, axis=0)
            seg_len = np.hypot(diffs[:, 0], diffs[:, 1])
            cum_s = np.concatenate(([0.0], np.cumsum(seg_len)))
            total_s = float(cum_s[-1])
            if total_s < 1.0:
                continue
            n_pts = max(2, int(round(total_s / 2.0)) + 1)
            s_q = np.linspace(0.0, total_s, n_pts)
            rx = np.interp(s_q, cum_s, xy[:, 0])
            ry = np.interp(s_q, cum_s, xy[:, 1])
            rxy = np.column_stack((rx, ry))

            # Tangent angles along resampled polyline
            gx = np.gradient(rx)
            gy = np.gradient(ry)
            tang = np.arctan2(gy, gx)

            if lane_fid is not None and int(lane_fid) in lane_area_m2:
                w_val = float(np.clip(lane_area_m2[int(lane_fid)] / total_s, 2.5, 4.6))
            else:
                w_val = 3.5
            pts_list.append(rxy)
            tangents_list.append(tang)
            widths_list.append(np.full(n_pts, w_val, dtype=np.float32))
            seg_id_list.append(np.full(n_pts, seg_counter, dtype=np.int32))
            seg_counter += 1

        con.close()
        self.pts = np.vstack(pts_list).astype(np.float64)
        self.tangents = np.concatenate(tangents_list).astype(np.float32)
        self.widths = np.concatenate(widths_list).astype(np.float32)
        self.tree = cKDTree(self.pts)

    def fit_ego_lanes(
        self,
        ex: float,
        ey: float,
        eyaw: float,
        min_x: float = 5.0,
        max_x: float = 60.0,
    ) -> tuple[np.ndarray, np.ndarray, float, bool]:
        """Query nearby aligned lane baseline points ahead of ego and fit left/right cubics.

        Returns (left_c0..c3, right_c0..c3, lane_width_m, valid).
        """
        c = math.cos(eyaw)
        s = math.sin(eyaw)
        # Query circle centered 30 m ahead of ego with radius 42 m -> covers [-12, 72] m
        qx = ex + 30.0 * c
        qy = ey + 30.0 * s
        idxs = self.tree.query_ball_point([qx, qy], r=42.0)
        if len(idxs) < 8:
            return np.zeros(4, np.float32), np.zeros(4, np.float32), 3.5, False

        idxs_arr = np.asarray(idxs, dtype=np.int64)
        dx = self.pts[idxs_arr, 0] - ex
        dy = self.pts[idxs_arr, 1] - ey
        x_ego = dx * c + dy * s
        y_ego = -dx * s + dy * c

        # Keep points in [-4, 64] m ahead and roughly aligned with ego heading
        ang_diff = np.abs(np.arctan2(np.sin(self.tangents[idxs_arr] - eyaw), np.cos(self.tangents[idxs_arr] - eyaw)))
        mask = (x_ego >= -4.0) & (x_ego <= 64.0) & (ang_diff <= 0.65)
        if int(mask.sum()) < 8:
            return np.zeros(4, np.float32), np.zeros(4, np.float32), 3.5, False

        x_f = x_ego[mask]
        y_f = y_ego[mask]
        w_f = self.widths[idxs_arr[mask]]

        # Select the ego's current lane: anchor near x in [-2, 10] with smallest |y_ego|
        near = (x_f >= -2.0) & (x_f <= 12.0)
        if not np.any(near):
            return np.zeros(4, np.float32), np.zeros(4, np.float32), 3.5, False
        near_idx = np.argmin(np.abs(y_f[near]))
        y0_seed = float(y_f[near][near_idx])
        if abs(y0_seed) > 2.2:
            return np.zeros(4, np.float32), np.zeros(4, np.float32), 3.5, False
        lane_w = float(w_f[near][near_idx])

        # Greedily trace the single continuous lane centerline forward in 4 m bins
        # (prevents mixing adjacent parallel lanes into the polynomial fit!)
        bins_x: list[float] = []
        bins_y: list[float] = []
        y_prev = y0_seed
        slope_prev = 0.0
        for bx in np.arange(0.0, 62.0, 3.0):
            in_bin = (x_f >= bx - 1.5) & (x_f < bx + 1.5)
            if not np.any(in_bin):
                continue
            y_pred = y_prev + slope_prev * 3.0
            cand_y = y_f[in_bin]
            cand_x = x_f[in_bin]
            best_i = int(np.argmin(np.abs(cand_y - y_pred)))
            err = abs(float(cand_y[best_i]) - y_pred)
            if err > 1.35:
                continue
            nx_val = float(cand_x[best_i])
            ny_val = float(cand_y[best_i])
            if bins_x:
                ds_x = max(nx_val - bins_x[-1], 1.0)
                slope_prev = 0.5 * slope_prev + 0.5 * ((ny_val - bins_y[-1]) / ds_x)
            bins_x.append(nx_val)
            bins_y.append(ny_val)
            y_prev = ny_val

        if len(bins_x) < 6 or (bins_x[-1] - bins_x[0]) < 18.0:
            return np.zeros(4, np.float32), np.zeros(4, np.float32), lane_w, False

        bx_arr = np.asarray(bins_x, dtype=np.float64)
        by_arr = np.asarray(bins_y, dtype=np.float64)

        # Fit cubic y_c(x) = c0 + c1*x + c2*x^2 + c3*x^3
        # Use quadratic if lookahead < 30 m to avoid cubic overshoot
        deg = 3 if bx_arr[-1] >= 32.0 else 2
        coeffs_hi = np.polyfit(bx_arr, by_arr, deg)
        if deg == 3:
            c3, c2, c1, c0 = coeffs_hi
        else:
            c2, c1, c0 = coeffs_hi
            c3 = 0.0

        pred_y = c0 + c1 * bx_arr + c2 * bx_arr**2 + c3 * bx_arr**3
        rmse = float(np.sqrt(np.mean((pred_y - by_arr) ** 2)))
        if rmse > 0.35 or abs(c2) > 0.025:
            return np.zeros(4, np.float32), np.zeros(4, np.float32), lane_w, False

        half_w = 0.5 * lane_w
        left = np.array([c0 + half_w, c1, c2, c3], dtype=np.float32)
        right = np.array([c0 - half_w, c1, c2, c3], dtype=np.float32)
        return left, right, lane_w, True


def _find_gpkg(maps_root: Path, map_version: str) -> Path:
    city_dir = maps_root / map_version
    gpkgs = sorted(city_dir.rglob("*.gpkg"))
    if not gpkgs:
        raise FileNotFoundError(f"No .gpkg found under {city_dir}")
    return gpkgs[0]


def _extract_ego_and_objects(db_path: Path) -> tuple[str, str, int, np.ndarray, dict[int, list[tuple[float, float, float, float]]]]:
    """Load 20 Hz lidar_pc-aligned ego states and nearby vehicle boxes from one nuPlan .db."""
    con = sqlite3.connect(db_path)
    loc, mver = con.execute("SELECT location, map_version FROM log LIMIT 1").fetchone()

    # Load 20 Hz lidar_pc joined with ego_pose
    rows = con.execute(
        """
        SELECT lp.token, ep.timestamp, ep.x, ep.y, ep.qw, ep.qx, ep.qy, ep.qz,
               ep.vx, ep.vy, ep.acceleration_y, ep.angular_rate_z, ep.epsg
        FROM lidar_pc lp
        JOIN ego_pose ep ON lp.ego_pose_token = ep.token
        ORDER BY ep.timestamp ASC
        """
    ).fetchall()
    if len(rows) < 120:
        con.close()
        return loc, mver, 32611, np.empty((0, 9), dtype=np.float64), {}

    epsg = int(rows[0][12])
    token_to_idx: dict[bytes, int] = {}
    ego = np.empty((len(rows), 9), dtype=np.float64)
    # columns: [t_s, x, y, yaw, speed, yaw_rate, lat_accel, vx, vy]
    for i, r in enumerate(rows):
        tok, ts_us, x, y, qw, qx, qy, qz, vx, vy, ay, r_z, _ = r
        token_to_idx[tok] = i
        yaw = math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
        speed = math.hypot(vx, vy)
        ego[i] = (ts_us * 1e-6, x, y, yaw, speed, r_z, ay, vx, vy)

    # Load all vehicle lidar_boxes for clearance + 3D Top-4 object set-encoder
    veh_cat = con.execute("SELECT token FROM category WHERE name = 'vehicle'").fetchone()
    boxes_by_frame: dict[int, list[tuple[float, float, float, float, float, float]]] = {}
    if veh_cat is not None:
        cat_tok = veh_cat[0]
        box_rows = con.execute(
            """
            SELECT lb.lidar_pc_token, lb.x, lb.y, lb.width, lb.length,
                   COALESCE(lb.vx, 0.0), COALESCE(lb.vy, 0.0)
            FROM lidar_box lb
            JOIN track tr ON lb.track_token = tr.token
            WHERE tr.category_token = ?
            """,
            (cat_tok,),
        ).fetchall()
        for lp_tok, bx, by, bw, bl, bvx, bvy in box_rows:
            fidx = token_to_idx.get(lp_tok)
            if fidx is not None:
                boxes_by_frame.setdefault(fidx, []).append((bx, by, bw, bl, bvx, bvy))

    con.close()
    return loc, mver, epsg, ego, boxes_by_frame


def _compute_actor_clearances_and_top4(
    ex: float,
    ey: float,
    eyaw: float,
    ego_speed: float,
    boxes: list[tuple[float, float, float, float, float, float]] | None,
    ego_half_w: float = 0.95,
) -> tuple[float, float, np.ndarray]:
    """Compute (left_clear, right_clear) and Top-4 [4, 7] object tensor matching C11 contract."""
    left_clr = 5.0
    right_clr = 5.0
    objs4 = np.zeros((4, 7), dtype=np.float32)
    if not boxes:
        return left_clr, right_clr, objs4
    c = math.cos(eyaw)
    s = math.sin(eyaw)
    candidates: list[tuple[float, list[float]]] = []
    for bx, by, bw, bl, bvx, bvy in boxes:
        dx = bx - ex
        dy = by - ey
        x_e = dx * c + dy * s
        y_e = -dx * s + dy * c
        if -25.0 <= x_e <= 60.0 and abs(y_e) <= 10.0:
            # Clearances
            if abs(y_e) <= 6.5:
                half_obj_w = 0.5 * max(bw, 1.4)
                if y_e > 0.5:
                    gap = max(0.0, y_e - half_obj_w - ego_half_w)
                    if gap < left_clr:
                        left_clr = gap
                elif y_e < -0.5:
                    gap = max(0.0, -y_e - half_obj_w - ego_half_w)
                    if gap < right_clr:
                        right_clr = gap
            # Ego-frame relative velocity (nuPlan lidar_box vx/vy are in UTM global frame)
            vx_e = bvx * c + bvy * s
            vy_e = -bvx * s + bvy * c
            vx_rel = vx_e - ego_speed
            d2 = x_e * x_e + y_e * y_e
            candidates.append((
                d2,
                [
                    float(np.clip(x_e / 30.0, -2.0, 2.5)),
                    float(np.clip(y_e / 5.0, -2.5, 2.5)),
                    float(np.clip(vx_rel / 15.0, -3.0, 3.0)),
                    float(np.clip(vy_e / 5.0, -2.5, 2.5)),
                    float(np.clip(max(bl, 1.0) / 10.0, 0.0, 2.5)),
                    float(np.clip(max(bw, 0.5) / 3.0, 0.0, 2.0)),
                    1.0,
                ],
            ))
    if candidates:
        candidates.sort(key=lambda item: item[0])
        for k, (_, feat) in enumerate(candidates[:4]):
            objs4[k] = feat
    return float(min(left_clr, 5.0)), float(min(right_clr, 5.0)), objs4


def _fit_terminal_target(ego: np.ndarray, anchor: int, cfg: PipelineConfig) -> tuple[np.ndarray, np.ndarray] | None:
    """Compute ([y_T, y_dot_T, y_ddot_T] at T = 2.5 s, [y(0.5), y(1.0), y(1.5), y(2.0)]) in ego frame."""
    horizon = cfg.horizon_steps  # 50 steps = 2.5 s
    half_fit = cfg.derivative_fit_steps // 2  # 4
    if anchor + horizon + half_fit >= len(ego):
        return None
    t0, ex, ey, eyaw = ego[anchor, 0], ego[anchor, 1], ego[anchor, 2], ego[anchor, 3]
    c = math.cos(eyaw)
    s = math.sin(eyaw)

    sl = slice(anchor + horizon - half_fit, anchor + horizon + half_fit + 1)
    dt = ego[sl, 0] - t0
    if abs(dt[half_fit] - cfg.horizon_seconds) > 0.20:
        return None
    dx = ego[sl, 1] - ex
    dy = ego[sl, 2] - ey
    y_rel = -dx * s + dy * c

    tau = dt - cfg.horizon_seconds
    # Local quadratic fit around t = T: y(T + tau) = a0 + a1*tau + 0.5*a2*tau^2
    poly = np.polyfit(tau, y_rel, 2)
    y_ddot_T = 2.0 * poly[0]
    y_dot_T = poly[1]
    y_T = poly[2]
    if not (np.isfinite(y_T) and np.isfinite(y_dot_T) and np.isfinite(y_ddot_T)):
        return None
    if abs(y_T) > 20.0 or abs(y_ddot_T) > 8.0:
        return None

    # Exact intermediate waypoints at t = 0.5, 1.0, 1.5, 2.0 s via linear interpolation on 20 Hz ego poses
    sl_full = slice(anchor, anchor + horizon + half_fit + 1)
    dt_full = ego[sl_full, 0] - t0
    dx_full = ego[sl_full, 1] - ex
    dy_full = ego[sl_full, 2] - ey
    y_full = -dx_full * s + dy_full * c
    wp4 = np.interp([0.5, 1.0, 1.5, 2.0], dt_full, y_full).astype(np.float32)
    if not np.all(np.isfinite(wp4)):
        return None
    return np.array([y_T, y_dot_T, y_ddot_T], dtype=np.float32), wp4


def process_db(
    db_path: Path,
    vmap: NuPlanVectorMap,
    out_dir: Path,
    split: str,
    cfg: PipelineConfig,
    stride: int,
    min_speed_mps: float = 3.5,
) -> list[dict]:
    """Process one nuPlan .db into one or more contiguous moving HDF5 segments."""
    loc, mver, epsg, ego, boxes_by_frame = _extract_ego_and_objects(db_path)
    n = len(ego)
    if n < cfg.history_steps + cfg.horizon_steps + 10:
        return []

    # Check time continuity & moving mask
    dt_step = np.diff(ego[:, 0], prepend=ego[0, 0] - 0.05)
    moving = (ego[:, 4] >= min_speed_mps) & (dt_step > 0.01) & (dt_step < 0.15)

    # Extract contiguous moving chunks >= 110 frames (5.5 s)
    chunks: list[tuple[int, int]] = []
    start = None
    for i in range(n):
        if moving[i]:
            if start is None:
                start = i
        else:
            if start is not None and (i - start) >= (cfg.history_steps + cfg.horizon_steps + 10):
                chunks.append((start, i))
            start = None
    if start is not None and (n - start) >= (cfg.history_steps + cfg.horizon_steps + 10):
        chunks.append((start, n))

    if not chunks:
        return []

    # Kinematic steering estimate (nuPlan Pacifica wheelbase=2.889 m, steering_ratio=15.0)
    wheelbase = 2.889
    steer_ratio = 15.0
    steer_all = steer_ratio * np.arctan(wheelbase * ego[:, 5] / np.maximum(ego[:, 4], 2.0))
    steer_rate_all = np.gradient(steer_all, 0.05)

    manifest_rows: list[dict] = []
    seg_dir = out_dir / "segments" / split
    seg_dir.mkdir(parents=True, exist_ok=True)

    for c_idx, (s0, s1) in enumerate(chunks):
        length = s1 - s0
        feats = np.zeros((length, 16), dtype=np.float32)
        targs = np.zeros((length, 3), dtype=np.float32)
        wp4_arr = np.zeros((length, 4), dtype=np.float32)
        clr_lr = np.full((length, 2), 5.0, dtype=np.float32)
        objs_arr = np.zeros((length, 4, 7), dtype=np.float32)
        valid_lane = np.zeros(length, dtype=bool)
        valid_targ = np.zeros(length, dtype=bool)

        last_left = np.array([1.75, 0.0, 0.0, 0.0], dtype=np.float32)
        last_right = np.array([-1.75, 0.0, 0.0, 0.0], dtype=np.float32)
        miss_count = 0

        for k in range(length):
            gi = s0 + k
            ex, ey, eyaw, spd, yr, ay = ego[gi, 1], ego[gi, 2], ego[gi, 3], ego[gi, 4], ego[gi, 5], ego[gi, 6]
            left, right, _, ok = vmap.fit_ego_lanes(ex, ey, eyaw)
            if ok:
                last_left, last_right = left, right
                miss_count = 0
                lconf, rconf, pval = 0.92, 0.92, 1.0
                valid_lane[k] = True
            else:
                miss_count += 1
                left, right = last_left, last_right
                lconf = 0.30 if miss_count <= cfg.lane_hold_steps else 0.0
                rconf = lconf
                pval = 1.0 if miss_count <= cfg.lane_hold_steps else 0.0

            feats[k, 0:4] = left
            feats[k, 4:8] = right
            feats[k, 8] = lconf
            feats[k, 9] = rconf
            feats[k, 10] = spd
            feats[k, 11] = yr
            feats[k, 12] = ay
            feats[k, 13] = steer_all[gi]
            feats[k, 14] = steer_rate_all[gi]
            feats[k, 15] = pval

            l_clr, r_clr, o4 = _compute_actor_clearances_and_top4(ex, ey, eyaw, spd, boxes_by_frame.get(gi))
            clr_lr[k, 0] = l_clr
            clr_lr[k, 1] = r_clr
            objs_arr[k] = o4

            res = _fit_terminal_target(ego, gi, cfg)
            if res is not None:
                tgt, wp4_val = res
                targs[k] = tgt
                wp4_arr[k] = wp4_val
                valid_targ[k] = True

        # Build valid window anchors (requiring valid target and >=75% valid lane history)
        anchors: list[int] = []
        for k in range(cfg.history_steps - 1, length - cfg.horizon_steps - 5, stride):
            if not valid_targ[k] or not valid_lane[k]:
                continue
            hist_valid = valid_lane[k - cfg.history_steps + 1 : k + 1].mean()
            if hist_valid >= 0.75:
                anchors.append(k)

        if len(anchors) < 5:
            continue

        # Context: maneuver_intent + target_offset inferred from lane/target, plus REAL 3D clearances!
        ctx = infer_comma_context(feats, targs)
        ctx[:, 2] = clr_lr[:, 0]
        ctx[:, 3] = clr_lr[:, 1]

        anchors_arr = np.asarray(anchors, dtype=np.int64)
        h5_name = f"{db_path.stem}_chunk{c_idx:03d}.h5"
        h5_path = seg_dir / h5_name
        rel_h5 = str(h5_path.relative_to(out_dir)).replace("\\", "/")

        with h5py.File(h5_path, "w") as hf:
            hf.create_dataset("features", data=feats, compression="gzip", compression_opts=1)
            hf.create_dataset("target", data=targs, compression="gzip", compression_opts=1)
            hf.create_dataset("wp4", data=wp4_arr, compression="gzip", compression_opts=1)
            hf.create_dataset("context", data=ctx, compression="gzip", compression_opts=1)
            hf.create_dataset("objects", data=objs_arr, compression="gzip", compression_opts=1)
            hf.create_dataset("window_anchors", data=anchors_arr)
            hf.create_dataset("manual_window_anchors", data=anchors_arr)
            hf.attrs["route"] = f"nuplan::{loc}::{db_path.stem}"
            hf.attrs["city"] = loc
            hf.attrs["map_version"] = mver

        manifest_rows.append({
            "split": split,
            "route": f"nuplan::{loc}::{db_path.stem}",
            "hdf5": rel_h5,
            "windows": len(anchors_arr),
            "city": loc,
        })

    return manifest_rows


def assign_mini_split(db_paths: list[Path]) -> list[tuple[Path, str]]:
    """Cross-city held-out split for nuPlan mini:
    - ALL us-ma-boston DBs -> test (100% unseen city!)
    - Remaining cities split deterministically by log filename: ~80% train, ~10% val, ~10% test.
    """
    by_city: dict[str, list[Path]] = {}
    for p in sorted(db_paths):
        con = sqlite3.connect(p)
        loc = con.execute("SELECT location FROM log LIMIT 1").fetchone()[0]
        con.close()
        by_city.setdefault(loc, []).append(p)

    assigned: list[tuple[Path, str]] = []
    for city, paths in sorted(by_city.items()):
        if "boston" in city.lower():
            for p in paths:
                assigned.append((p, "test"))
        else:
            n = len(paths)
            n_val = max(1, n // 10)
            n_test = max(1, n // 10)
            for i, p in enumerate(paths):
                if i < n_val:
                    assigned.append((p, "validation"))
                elif i < n_val + n_test:
                    assigned.append((p, "test"))
                else:
                    assigned.append((p, "train"))
    return assigned


_WORKER_MAP_CACHE: dict[tuple[str, int], NuPlanVectorMap] = {}


def _worker_process_one(task: tuple[str, str, str, str, int]) -> tuple[str, str, str, list[dict], str | None]:
    """Process one DB in a worker process with per-process map caching."""
    db_path_str, maps_root_str, out_dir_str, split, stride = task
    db_path = Path(db_path_str)
    maps_root = Path(maps_root_str)
    out_dir = Path(out_dir_str)
    try:
        con = sqlite3.connect(db_path)
        row_log = con.execute("SELECT location, map_version FROM log LIMIT 1").fetchone()
        row_epsg = con.execute("SELECT epsg FROM ego_pose LIMIT 1").fetchone()
        con.close()
        if row_log is None or row_epsg is None:
            return db_path.name, "unknown", split, [], "empty log/ego_pose"
        loc, mver = row_log
        epsg = int(row_epsg[0])

        map_key = (mver, epsg)
        if map_key not in _WORKER_MAP_CACHE:
            gpkg = _find_gpkg(maps_root, mver)
            _WORKER_MAP_CACHE[map_key] = NuPlanVectorMap(gpkg, epsg)

        cfg = PipelineConfig()
        rows = process_db(db_path, _WORKER_MAP_CACHE[map_key], out_dir, split, cfg, stride=stride)
        return db_path.name, loc, split, rows, None
    except Exception as exc:
        return db_path.name, "error", split, [], f"{type(exc).__name__}: {exc}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--nuplan-root", type=Path, default=Path(r"D:\Path_planning\NN\data\nuplan"))
    parser.add_argument("--db-subdir", type=str, default="data/cache/mini")
    parser.add_argument("--output", type=Path, default=Path("data/processed_nuplan_mini"))
    parser.add_argument("--split", choices=("auto", "train", "validation", "test"), default="auto",
                        help="'auto' splits mini cross-city (Boston held-out); or force one split for train/val packages")
    parser.add_argument("--stride", type=int, default=4, help="window stride in 20 Hz frames (4 = 0.2 s)")
    parser.add_argument("--max-dbs", type=int, default=0, help="limit number of DBs for quick testing (0 = all)")
    parser.add_argument("--workers", type=int, default=1, help="parallel worker processes (use 4-8 for large splits)")
    parser.add_argument("--resume", action="store_true",
                        help="skip DBs that already have .h5 chunks in output and rebuild manifest from all chunks")
    args = parser.parse_args()

    t_start = time.time()
    cfg = PipelineConfig()
    db_dir = args.nuplan_root / args.db_subdir
    maps_root = args.nuplan_root / "maps"
    db_paths = sorted(db_dir.glob("*.db"))
    if args.max_dbs > 0:
        db_paths = db_paths[: args.max_dbs]
    if not db_paths:
        raise FileNotFoundError(f"No .db files found in {db_dir}")

    if args.split == "auto":
        plan = assign_mini_split(db_paths)
    else:
        plan = [(p, args.split) for p in db_paths]

    args.output.mkdir(parents=True, exist_ok=True)
    for sp in ("train", "validation", "test"):
        (args.output / "segments" / sp).mkdir(parents=True, exist_ok=True)

    all_rows: list[dict] = []
    counts = {"train": 0, "validation": 0, "test": 0}
    errors = 0

    if args.resume:
        done_stems: set[str] = set()
        for sp in ("train", "validation", "test"):
            sp_dir = args.output / "segments" / sp
            for h5_path in sorted(sp_dir.glob("*.h5")):
                stem_base = h5_path.stem.rsplit("_chunk", 1)[0]
                done_stems.add(stem_base)
                try:
                    with h5py.File(h5_path, "r") as hf:
                        n_win = int(len(hf["window_anchors"]))
                        route = str(hf.attrs.get("route", h5_path.stem))
                        city = str(hf.attrs.get("city", "unknown"))
                    rel_h5 = str(h5_path.relative_to(args.output)).replace("\\", "/")
                    all_rows.append({
                        "split": sp,
                        "route": route,
                        "hdf5": rel_h5,
                        "windows": n_win,
                        "city": city,
                    })
                    counts[sp] += n_win
                except Exception:
                    # Remove partial/corrupt file from interrupted run so it gets regenerated
                    h5_path.unlink(missing_ok=True)
                    done_stems.discard(stem_base)
        orig_n = len(plan)
        plan = [(p, sp) for p, sp in plan if p.stem not in done_stems]
        print(
            f"[resume] found {len(all_rows)} existing chunks ({len(done_stems)} DBs, windows={counts}); "
            f"remaining {len(plan)}/{orig_n} DBs",
            flush=True,
        )

    if args.workers <= 1:
        map_cache: dict[tuple[str, int], NuPlanVectorMap] = {}
        for idx, (db_path, split) in enumerate(plan, 1):
            con = sqlite3.connect(db_path)
            loc, mver = con.execute("SELECT location, map_version FROM log LIMIT 1").fetchone()
            epsg = int(con.execute("SELECT epsg FROM ego_pose LIMIT 1").fetchone()[0])
            con.close()

            map_key = (mver, epsg)
            if map_key not in map_cache:
                gpkg = _find_gpkg(maps_root, mver)
                print(f"[map] loading {mver} (epsg={epsg}) from {gpkg.name} ...", flush=True)
                map_cache[map_key] = NuPlanVectorMap(gpkg, epsg)

            rows = process_db(db_path, map_cache[map_key], args.output, split, cfg, stride=args.stride)
            all_rows.extend(rows)
            n_win = sum(r["windows"] for r in rows)
            counts[split] += n_win
            print(f"[{idx:02d}/{len(plan):02d}] {db_path.name} ({loc}, {split}) -> {len(rows)} chunks, {n_win} windows", flush=True)
    else:
        tasks = [
            (str(db_path), str(maps_root), str(args.output), split, args.stride)
            for db_path, split in plan
        ]
        print(f"Processing {len(tasks)} DBs with {args.workers} workers -> {args.output}", flush=True)
        done_count = 0
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(_worker_process_one, t) for t in tasks]
            for fut in as_completed(futures):
                done_count += 1
                name, loc, split, rows, err = fut.result()
                if err is not None:
                    errors += 1
                    print(f"[{done_count}/{len(tasks)}] SKIP {name}: {err}", flush=True)
                else:
                    all_rows.extend(rows)
                    n_win = sum(r["windows"] for r in rows)
                    counts[split] += n_win
                    if done_count <= 5 or done_count % 100 == 0 or done_count == len(tasks):
                        elapsed_now = time.time() - t_start
                        rate = done_count / max(elapsed_now, 1e-3)
                        eta_s = (len(tasks) - done_count) / max(rate, 1e-3)
                        print(
                            f"[{done_count}/{len(tasks)}] {elapsed_now:.0f}s elapsed, ETA {eta_s:.0f}s | "
                            f"total_chunks={len(all_rows)} windows={counts}",
                            flush=True,
                        )
        # Sort manifest deterministically by hdf5 path
        all_rows.sort(key=lambda r: r["hdf5"])

    # Write manifest.csv
    manifest_path = args.output / "manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["split", "route", "hdf5", "windows", "city"])
        writer.writeheader()
        writer.writerows(all_rows)

    # Copy comma2k19 normalization.json if available so HDF5WindowDataset can load standalone too
    ref_norm = Path("data/processed/normalization.json")
    if ref_norm.exists():
        (args.output / "normalization.json").write_text(ref_norm.read_text(encoding="utf-8"), encoding="utf-8")

    elapsed = time.time() - t_start
    print(f"DONE in {elapsed:.1f}s | segments={len(all_rows)} | windows={counts} | errors={errors}", flush=True)


if __name__ == "__main__":
    main()
