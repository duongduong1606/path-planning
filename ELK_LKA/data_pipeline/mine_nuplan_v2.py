"""40 Hz (T=80) Hard-Case Miner for the 288 GB nuPlan dataset (5,488 .db + 4 .gpkg maps).

Upgrades over the legacy pipeline:
  1. Uses actual `lanes_polygons`, `boundaries`, `drivable_area`, and `lane_connectors`
     from `.gpkg` so variable lane width (ramps/merges/widening) & true `road_edges[2]` are preserved.
  2. Extracts ALL relevant road-user categories from `lidar_box`:
     car, truck/bus, bicycle (2-wheeler proxy), pedestrian, barrier, traffic_cone -> K=12 grouped.
  3. Synchronizes to 40 Hz (dt=25ms): smooth 40 Hz ego kinematics & `ego_dx/dy/dyaw`,
     paired with realistic 20 Hz ZOH perception + `lane_age_s`.
  4. Stratified Hard-Case Mining across all 5,488 DBs: dense sampling on natural departures,
     sharp curves/S-bends, width changes/ramps, road-edge proximity, and mixed-traffic squeezes;
     sparse sampling on boring centered straight cruising.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import hashlib
import math
from pathlib import Path
import sqlite3
import struct
import time
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from data_pipeline.schema_v2 import (
    CLEAN_CENTER_X_M,
    CUTOFF_ABS_D_M,
    CUTOFF_ABS_VLAT_MPS,
    DEFAULT_DATA_ROOT,
    DT_S,
    HISTORY_STEPS,
    MAX_OBJECTS,
    NUPLAN_RAW_ROOT,
    NUM_GT_FEATURES,
    NUM_OBS_FEATURES,
    OBJ_CLASS_BARRIER_CONE,
    OBJ_CLASS_CAR,
    OBJ_CLASS_MOTO_BIKE,
    OBJ_CLASS_PEDESTRIAN,
    OBJ_CLASS_TRUCK_BUS,
    OBJ_FEATURES,
    OBS_IDX,
    SCENARIO_BUCKETS,
    pack_objects_grouped,
    upsample_perception_20hz_to_40hz_zoh,
    write_segment_h5,
)


def wgs84_to_utm(lon_deg: np.ndarray, lat_deg: np.ndarray, epsg: int) -> tuple[np.ndarray, np.ndarray]:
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

    sin_lat, cos_lat, tan_lat = np.sin(lat), np.cos(lat), np.tan(lat)
    N = a / np.sqrt(1.0 - e2 * sin_lat * sin_lat)
    T = tan_lat * tan_lat
    C = ep2 * cos_lat * cos_lat
    A = cos_lat * (lon - lon0)

    e4, e6 = e2 * e2, e2 * e2 * e2
    M = a * (
        (1.0 - e2 / 4.0 - 3.0 * e4 / 64.0 - 5.0 * e6 / 256.0) * lat
        - (3.0 * e2 / 8.0 + 3.0 * e4 / 32.0 + 45.0 * e6 / 1024.0) * np.sin(2.0 * lat)
        + (15.0 * e4 / 256.0 + 45.0 * e6 / 1024.0) * np.sin(4.0 * lat)
        - (35.0 * e6 / 3072.0) * np.sin(6.0 * lat)
    )
    A2 = A * A
    A3, A4, A5, A6 = A2 * A, A2 * A2, A2 * A2 * A, A2 * A2 * A2
    easting = 500000.0 + k0 * N * (
        A + (1.0 - T + C) * A3 / 6.0 + (5.0 - 18.0 * T + T * T + 72.0 * C - 58.0 * ep2) * A5 / 120.0
    )
    northing = k0 * (
        M + N * tan_lat * (
            A2 / 2.0 + (5.0 - T + 9.0 * C + 4.0 * C * C) * A4 / 24.0
            + (61.0 - 58.0 * T + T * T + 600.0 * C - 330.0 * ep2) * A6 / 720.0
        )
    )
    if not northern:
        northing += 10000000.0
    return easting, northing


def _parse_wkb_rings_or_lines(wkb_bytes: bytes, offset: int = 0) -> tuple[str, list[np.ndarray], int]:
    """Zero-dependency WKB parser for LineString, Polygon, and MultiPolygon (2D/3D)."""
    bo = "<" if wkb_bytes[offset] == 1 else ">"
    gtype_raw = struct.unpack_from(bo + "I", wkb_bytes, offset + 1)[0]
    has_z = bool((gtype_raw & 0x80000000) or (1000 <= (gtype_raw & 0xFFFF) < 2000) or (3000 <= (gtype_raw & 0xFFFF) < 4000))
    has_m = bool((gtype_raw & 0x40000000) or (2000 <= (gtype_raw & 0xFFFF) < 4000))
    dims = 2 + int(has_z) + int(has_m)
    base_type = (gtype_raw & 0xFF) if (gtype_raw & 0xFFFF) < 1000 else ((gtype_raw & 0xFFFF) % 1000)
    pos = offset + 5

    if base_type == 2:  # LineString
        npts = struct.unpack_from(bo + "I", wkb_bytes, pos)[0]
        pos += 4
        arr = np.frombuffer(wkb_bytes, dtype=bo + "f8", count=npts * dims, offset=pos).reshape(npts, dims)
        return "LineString", [arr[:, :2].copy()], pos + npts * dims * 8

    if base_type == 3:  # Polygon
        nrings = struct.unpack_from(bo + "I", wkb_bytes, pos)[0]
        pos += 4
        rings: list[np.ndarray] = []
        for _ in range(nrings):
            npts = struct.unpack_from(bo + "I", wkb_bytes, pos)[0]
            pos += 4
            arr = np.frombuffer(wkb_bytes, dtype=bo + "f8", count=npts * dims, offset=pos).reshape(npts, dims)
            rings.append(arr[:, :2].copy())
            pos += npts * dims * 8
        return "Polygon", rings[:1], pos  # exterior ring only

    if base_type == 6:  # MultiPolygon
        ngeoms = struct.unpack_from(bo + "I", wkb_bytes, pos)[0]
        pos += 4
        exteriors: list[np.ndarray] = []
        for _ in range(ngeoms):
            _, sub_rings, pos = _parse_wkb_rings_or_lines(wkb_bytes, pos)
            exteriors.extend(sub_rings)
        return "MultiPolygon", exteriors, pos

    return "Other", [], pos


def _parse_gpkg_geom(blob: bytes) -> tuple[str, list[np.ndarray]]:
    flags = blob[3]
    env_ind = (flags >> 1) & 0x07
    env_bytes = {0: 0, 1: 32, 2: 48, 3: 48, 4: 64}[env_ind]
    gtype, coords_list, _ = _parse_wkb_rings_or_lines(blob, 8 + env_bytes)
    return gtype, coords_list


def _to_utm_xy(coords: np.ndarray, epsg: int) -> np.ndarray:
    if abs(coords[0, 0]) <= 180.0 and abs(coords[0, 1]) <= 90.0:
        ux, uy = wgs84_to_utm(coords[:, 0], coords[:, 1], epsg)
        return np.column_stack((ux, uy))
    return coords[:, :2].astype(np.float64, copy=False)


class NuPlanRichMap:
    """In-memory UTM index of lane centerlines, true widths, boundaries, and drivable road edges."""

    def __init__(self, gpkg_path: Path, epsg: int) -> None:
        self.gpkg_path = gpkg_path
        self.epsg = epsg
        con = sqlite3.connect(gpkg_path)

        # 1. Lane widths & connector metadata from lanes_polygons
        lane_width_map: dict[int, float] = {}
        for lane_fid, w_col, geom_blob in con.execute(
            "SELECT lane_fid, width, geom FROM lanes_polygons WHERE lane_fid IS NOT NULL AND geom IS NOT NULL"
        ):
            lfid = int(lane_fid)
            if w_col is not None and 2.2 <= float(w_col) <= 6.5:
                lane_width_map[lfid] = float(w_col)
                continue
            gtype, rings = _parse_gpkg_geom(geom_blob)
            if gtype != "Polygon" or not rings:
                continue
            ext = rings[0]
            if len(ext) >= 4:
                xy = _to_utm_xy(ext, epsg)
                area = 0.5 * abs(float(np.dot(xy[:-1, 0], xy[1:, 1]) - np.dot(xy[:-1, 1], xy[1:, 0])))
                perim = float(np.sum(np.hypot(np.diff(xy[:, 0]), np.diff(xy[:, 1]))))
                if area > 1.0 and perim > 4.0:
                    est_w = area / max(0.5 * perim - 3.5, 2.0)
                    lane_width_map[lfid] = float(np.clip(est_w, 2.5, 5.5))

        # 2. Baseline paths (lanes + connectors)
        pts_list: list[np.ndarray] = []
        tang_list: list[np.ndarray] = []
        wid_list: list[np.ndarray] = []
        is_conn_list: list[np.ndarray] = []

        for geom_blob, lane_fid, conn_fid in con.execute(
            "SELECT geom, lane_fid, lane_connector_fid FROM baseline_paths WHERE geom IS NOT NULL"
        ):
            gtype, lines = _parse_gpkg_geom(geom_blob)
            if gtype != "LineString" or not lines:
                continue
            coords = lines[0]
            if len(coords) < 2:
                continue
            xy = _to_utm_xy(coords, epsg)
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
            tang = np.arctan2(np.gradient(ry), np.gradient(rx))
            w_val = lane_width_map.get(int(lane_fid), 3.5) if lane_fid is not None else 3.5
            pts_list.append(rxy)
            tang_list.append(tang)
            wid_list.append(np.full(n_pts, w_val, dtype=np.float32))
            is_conn_list.append(np.full(n_pts, 1 if conn_fid is not None else 0, dtype=np.uint8))

        # 3. True road-edge boundary points from `road_segments` / `lane_groups_polygons` exteriors
        edge_pts_list: list[np.ndarray] = []
        for tbl in ("lane_groups_polygons", "road_segments"):
            try:
                rows = con.execute(f"SELECT geom FROM {tbl} WHERE geom IS NOT NULL").fetchall()
            except sqlite3.OperationalError:
                rows = []
            if rows:
                for (gblob,) in rows:
                    gtype, rings = _parse_gpkg_geom(gblob)
                    if gtype not in ("Polygon", "MultiPolygon") or not rings:
                        continue
                    for ext in rings:
                        if len(ext) < 3:
                            continue
                        xy = _to_utm_xy(ext, epsg)
                        # Resample exterior every ~3 m
                        diffs = np.diff(xy, axis=0)
                        sl = np.hypot(diffs[:, 0], diffs[:, 1])
                        cs = np.concatenate(([0.0], np.cumsum(sl)))
                        ts = float(cs[-1])
                        if ts < 3.0:
                            continue
                        np_e = max(2, int(round(ts / 3.0)) + 1)
                        sq = np.linspace(0.0, ts, np_e)
                        edge_pts_list.append(np.column_stack((np.interp(sq, cs, xy[:, 0]), np.interp(sq, cs, xy[:, 1]))))
                break

        con.close()
        self.pts = np.vstack(pts_list).astype(np.float64)
        self.tangents = np.concatenate(tang_list).astype(np.float32)
        self.widths = np.concatenate(wid_list).astype(np.float32)
        self.is_conn = np.concatenate(is_conn_list)
        self.tree = cKDTree(self.pts)

        if edge_pts_list:
            self.edge_pts = np.vstack(edge_pts_list).astype(np.float64)
            self.edge_tree = cKDTree(self.edge_pts)
        else:
            self.edge_pts = np.empty((0, 2), dtype=np.float64)
            self.edge_tree = None

    def query_ego_geometry(
        self, ex: float, ey: float, eyaw: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float, bool, bool]:
        """Return (left_c, right_c, left_edge_c, right_edge_c, lane_w, width_delta, is_conn, valid)."""
        z4 = np.zeros(4, dtype=np.float32)
        z3 = np.zeros(3, dtype=np.float32)
        c, s = math.cos(eyaw), math.sin(eyaw)
        qx, qy = ex + 30.0 * c, ey + 30.0 * s
        idxs = self.tree.query_ball_point([qx, qy], r=42.0)
        if len(idxs) < 8:
            return z4, z4, z3, z3, 3.5, 0.0, False, False

        idxs_arr = np.asarray(idxs, dtype=np.int64)
        dx = self.pts[idxs_arr, 0] - ex
        dy = self.pts[idxs_arr, 1] - ey
        x_e = dx * c + dy * s
        y_e = -dx * s + dy * c

        ang_diff = np.abs(np.arctan2(np.sin(self.tangents[idxs_arr] - eyaw), np.cos(self.tangents[idxs_arr] - eyaw)))
        mask = (x_e >= -4.0) & (x_e <= 64.0) & (ang_diff <= 0.65)
        if int(mask.sum()) < 8:
            return z4, z4, z3, z3, 3.5, 0.0, False, False

        xf, yf = x_e[mask], y_e[mask]
        wf = self.widths[idxs_arr[mask]]
        cf = self.is_conn[idxs_arr[mask]]

        near = (xf >= -2.0) & (xf <= 12.0)
        if not np.any(near):
            return z4, z4, z3, z3, 3.5, 0.0, False, False
        near_i = int(np.argmin(np.abs(yf[near])))
        y0_seed = float(yf[near][near_i])
        if abs(y0_seed) > 2.4:
            return z4, z4, z3, z3, 3.5, 0.0, False, False

        # Trace continuous centerline + local width along x
        bx_list: list[float] = []
        by_list: list[float] = []
        bw_list: list[float] = []
        conn_hits = 0
        y_prev, slope_prev = y0_seed, 0.0
        for bx in np.arange(0.0, 62.0, 3.0):
            in_b = (xf >= bx - 1.5) & (xf < bx + 1.5)
            if not np.any(in_b):
                continue
            y_pred = y_prev + slope_prev * 3.0
            cy, cx_b, cw, cc = yf[in_b], xf[in_b], wf[in_b], cf[in_b]
            bi = int(np.argmin(np.abs(cy - y_pred)))
            if abs(float(cy[bi]) - y_pred) > 1.35:
                continue
            nx_v, ny_v, nw_v = float(cx_b[bi]), float(cy[bi]), float(cw[bi])
            if bx_list:
                ds_x = max(nx_v - bx_list[-1], 1.0)
                slope_prev = 0.5 * slope_prev + 0.5 * ((ny_v - by_list[-1]) / ds_x)
            bx_list.append(nx_v)
            by_list.append(ny_v)
            bw_list.append(nw_v)
            conn_hits += int(cc[bi])
            y_prev = ny_v

        if len(bx_list) < 6 or (bx_list[-1] - bx_list[0]) < 18.0:
            return z4, z4, z3, z3, 3.5, 0.0, False, False

        bx_arr = np.asarray(bx_list, dtype=np.float64)
        by_arr = np.asarray(by_list, dtype=np.float64)
        bw_arr = np.asarray(bw_list, dtype=np.float64)
        half_w_arr = 0.5 * bw_arr

        deg = 3 if bx_arr[-1] >= 32.0 else 2
        # Fit left and right independently so real lane widening/narrowing is captured in c1/c2!
        cl = np.polynomial.polynomial.polyfit(bx_arr, by_arr + half_w_arr, deg)
        cr = np.polynomial.polynomial.polyfit(bx_arr, by_arr - half_w_arr, deg)
        cc_mid = 0.5 * (cl + cr)
        pred_mid = np.polynomial.polynomial.polyval(bx_arr, cc_mid)
        if float(np.sqrt(np.mean((pred_mid - by_arr) ** 2))) > 0.35 or abs(cc_mid[2]) > 0.025:
            return z4, z4, z3, z3, float(bw_arr[0]), 0.0, False, False

        left_c = np.zeros(4, dtype=np.float32)
        right_c = np.zeros(4, dtype=np.float32)
        left_c[: deg + 1] = cl
        right_c[: deg + 1] = cr
        lane_w0 = float(bw_arr[0])
        width_delta = float(bw_arr[-1] - bw_arr[0])
        is_conn = conn_hits >= 2

        # Road edges from drivable_area / lane_group_polygons outer boundary
        # Default fallback: road edge is 0.45 m outside ego lane boundary
        left_edge_c = np.array([left_c[0] + 0.45, left_c[1], left_c[2]], dtype=np.float32)
        right_edge_c = np.array([right_c[0] - 0.45, right_c[1], right_c[2]], dtype=np.float32)
        if self.edge_tree is not None:
            eidxs = self.edge_tree.query_ball_point([qx, qy], r=40.0)
            if len(eidxs) >= 8:
                ea = np.asarray(eidxs, dtype=np.int64)
                edx = self.edge_pts[ea, 0] - ex
                edy = self.edge_pts[ea, 1] - ey
                ex_e = edx * c + edy * s
                ey_e = -edx * s + edy * c
                em = (ex_e >= 0.0) & (ex_e <= 55.0) & (np.abs(ey_e) <= 9.0)
                ex_f, ey_f = ex_e[em], ey_e[em]
                if len(ex_f) >= 6:
                    mid_at_e = np.polynomial.polynomial.polyval(ex_f, cc_mid)
                    dy_e = ey_f - mid_at_e
                    # Left edge: closest exterior points to the left of left lane boundary
                    lm = (dy_e >= 0.5 * lane_w0 - 0.15) & (dy_e <= 8.5)
                    rm = (dy_e <= -0.5 * lane_w0 + 0.15) & (dy_e >= -8.5)
                    for side_mask, is_left in ((lm, True), (rm, False)):
                        if int(side_mask.sum()) >= 5:
                            sx, sy = ex_f[side_mask], ey_f[side_mask]
                            # Take inner envelope per 5 m bin
                            bxs, bys = [], []
                            for b in range(0, 55, 5):
                                bm = (sx >= b) & (sx < b + 5)
                                if np.any(bm):
                                    bxs.append(float(np.mean(sx[bm])))
                                    bys.append(float(np.min(sy[bm]) if is_left else np.max(sy[bm])))
                            if len(bxs) >= 4:
                                ec = np.polynomial.polynomial.polyfit(bxs, bys, 2)
                                if abs(ec[2]) < 0.03:
                                    if is_left:
                                        left_edge_c = ec.astype(np.float32)
                                    else:
                                        right_edge_c = ec.astype(np.float32)

        return left_c, right_c, left_edge_c, right_edge_c, lane_w0, width_delta, is_conn, True


def _map_nuplan_category(cat_name: str, length: float, width: float) -> int:
    if cat_name == "vehicle":
        if length >= 6.5 or width >= 2.35:
            return OBJ_CLASS_TRUCK_BUS
        return OBJ_CLASS_CAR
    if cat_name == "bicycle":
        return OBJ_CLASS_MOTO_BIKE
    if cat_name == "pedestrian":
        return OBJ_CLASS_PEDESTRIAN
    if cat_name in ("barrier", "traffic_cone", "czone_sign"):
        return OBJ_CLASS_BARRIER_CONE
    return OBJ_CLASS_CAR


def _find_gpkg(maps_root: Path, map_version: str) -> Path:
    city_dir = maps_root / map_version
    gpkgs = sorted(city_dir.rglob("*.gpkg"))
    if not gpkgs:
        raise FileNotFoundError(f"No .gpkg found under {city_dir}")
    return gpkgs[0]


def _extract_db_raw(db_path: Path):
    con = sqlite3.connect(db_path)
    loc, mver = con.execute("SELECT location, map_version FROM log LIMIT 1").fetchone()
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
    tok_to_i: dict[bytes, int] = {}
    ego = np.empty((len(rows), 9), dtype=np.float64)
    for i, r in enumerate(rows):
        tok, ts_us, x, y, qw, qx, qy, qz, vx, vy, ay, rz, _ = r
        tok_to_i[tok] = i
        yaw = math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
        speed = math.hypot(vx, vy)
        ego[i] = (ts_us * 1e-6, x, y, yaw, speed, rz, ay, vx, vy)

    # Extract ALL relevant road-user categories (vehicle, bicycle, pedestrian, barrier, traffic_cone)
    boxes_by_frame: dict[int, list[tuple[float, float, float, float, float, float, float, int]]] = {}
    box_rows = con.execute(
        """
        SELECT lb.lidar_pc_token, lb.x, lb.y, lb.width, lb.length, lb.yaw,
               COALESCE(lb.vx, 0.0), COALESCE(lb.vy, 0.0), c.name
        FROM lidar_box lb
        JOIN track tr ON lb.track_token = tr.token
        JOIN category c ON tr.category_token = c.token
        WHERE c.name IN ('vehicle', 'bicycle', 'pedestrian', 'barrier', 'traffic_cone', 'czone_sign')
        """
    ).fetchall()
    for lp_tok, bx, by, bw, bl, byaw, bvx, bvy, cname in box_rows:
        fi = tok_to_i.get(lp_tok)
        if fi is not None:
            cls_id = _map_nuplan_category(cname, float(bl), float(bw))
            boxes_by_frame.setdefault(fi, []).append((bx, by, bw, bl, byaw, bvx, bvy, cls_id))
    con.close()
    return loc, mver, epsg, ego, boxes_by_frame


def process_single_db(
    db_path: Path,
    maps_root: Path,
    out_dir: Path,
    split_name: str,
    wheelbase_m: float = 2.85,
    steer_ratio: float = 15.0,
) -> dict[str, Any] | None:
    """Mine one nuPlan .db into 40 Hz (T=80) HDF5 v2 with hard-case stratified anchors."""
    loc, mver, epsg, ego20, boxes_by_frame = _extract_db_raw(db_path)
    n20 = len(ego20)
    if n20 < 120:
        return None

    # Cache map per worker process via function attribute
    cache: dict[str, NuPlanRichMap] = getattr(process_single_db, "_map_cache", {})
    if mver not in cache:
        cache[mver] = NuPlanRichMap(_find_gpkg(maps_root, mver), epsg)
        setattr(process_single_db, "_map_cache", cache)
    vmap = cache[mver]

    # 1. Compute 20 Hz perception arrays (lanes, road edges, K=12 objects, validity)
    perc_20 = np.zeros((n20, 23), dtype=np.float32)  # cols 0..22 of OBS_FEATURE_NAMES
    objs_20 = np.zeros((n20, MAX_OBJECTS, OBJ_FEATURES), dtype=np.float32)
    valid_20 = np.zeros(n20, dtype=bool)
    w_delta_20 = np.zeros(n20, dtype=np.float32)
    is_conn_20 = np.zeros(n20, dtype=bool)

    for i in range(n20):
        ex, ey, eyaw, spd = ego20[i, 1], ego20[i, 2], ego20[i, 3], ego20[i, 4]
        lc, rc, lec, rec, lw, wd, is_c, ok = vmap.query_ego_geometry(ex, ey, eyaw)
        valid_20[i] = ok
        w_delta_20[i] = wd
        is_conn_20[i] = is_c
        if ok:
            perc_20[i, 0:4] = lc
            perc_20[i, 4:8] = rc
            perc_20[i, 8:10] = 1.0  # conf
            perc_20[i, 10:12] = 0.0  # MEASURED
            perc_20[i, 12:14] = 0.0  # DASHED default
            perc_20[i, 14:17] = lec
            perc_20[i, 17] = 1.0
            perc_20[i, 18:21] = rec
            perc_20[i, 21] = 1.0
            perc_20[i, 22] = lw

        # Pack K=12 objects in ego frame
        raw_boxes = boxes_by_frame.get(i)
        if raw_boxes:
            c_y, s_y = math.cos(eyaw), math.sin(eyaw)
            ego_objs = []
            for bx, by, bw, bl, byaw, bvx, bvy, cls_id in raw_boxes:
                dx_o, dy_o = bx - ex, by - ey
                xo = dx_o * c_y + dy_o * s_y
                yo = -dx_o * s_y + dy_o * c_y
                if -25.0 <= xo <= 70.0 and abs(yo) <= 10.0:
                    vxo = bvx * c_y + bvy * s_y - spd
                    vyo = -bvx * s_y + bvy * c_y
                    hdg = math.atan2(math.sin(byaw - eyaw), math.cos(byaw - eyaw))
                    ego_objs.append({
                        "x": xo, "y": yo, "vx_rel": vxo, "vy_rel": vyo,
                        "length": bl, "width": bw, "heading": hdg,
                        "class_id": cls_id, "valid": 1.0,
                    })
            c0_mid = 0.5 * (lc[0] + rc[0]) if ok else 0.0
            objs_20[i] = pack_objects_grouped(ego_objs, ego_lane_center_y=c0_mid)

    # 2. Upsample smoothly to 40 Hz for ego kinematics & ZOH 20 Hz for perception
    n40 = 2 * n20
    t20 = ego20[:, 0]
    t40 = np.linspace(t20[0], t20[-1], n40)
    yaw_unwrapped = np.unwrap(ego20[:, 3])

    x40 = np.interp(t40, t20, ego20[:, 1])
    y40 = np.interp(t40, t20, ego20[:, 2])
    yaw40 = np.interp(t40, t20, yaw_unwrapped)
    spd40 = np.interp(t40, t20, ego20[:, 4])
    r40 = np.interp(t40, t20, ego20[:, 5])
    ay40 = np.interp(t40, t20, ego20[:, 6])
    steer40 = steer_ratio * np.arctan(wheelbase_m * r40 / np.maximum(spd40, 1.5))

    # True 40 Hz ego-motion deltas in previous tick's base_link
    ego_dx = np.zeros(n40, dtype=np.float32)
    ego_dy = np.zeros(n40, dtype=np.float32)
    ego_dyaw = np.zeros(n40, dtype=np.float32)
    dx_w = np.diff(x40)
    dy_w = np.diff(y40)
    c_prev = np.cos(yaw40[:-1])
    s_prev = np.sin(yaw40[:-1])
    ego_dx[1:] = (dx_w * c_prev + dy_w * s_prev).astype(np.float32)
    ego_dy[1:] = (-dx_w * s_prev + dy_w * c_prev).astype(np.float32)
    ego_dyaw[1:] = np.diff(yaw40).astype(np.float32)

    # 20 Hz -> 40 Hz ZOH perception
    phase = int(hashlib.md5(db_path.stem.encode()).hexdigest()[:2], 16) % 2
    perc_40, age_40 = upsample_perception_20hz_to_40hz_zoh(perc_20, start_phase=phase)
    objs_40, _ = upsample_perception_20hz_to_40hz_zoh(objs_20, start_phase=phase)
    valid_40 = np.repeat(valid_20, 2)
    w_delta_40 = np.repeat(w_delta_20, 2)
    is_conn_40 = np.repeat(is_conn_20, 2)

    obs = np.zeros((n40, NUM_OBS_FEATURES), dtype=np.float32)
    obs[:, 0:23] = perc_40
    obs[:, OBS_IDX["lane_age_s"]] = age_40
    obs[:, OBS_IDX["ego_dx"]] = ego_dx
    obs[:, OBS_IDX["ego_dy"]] = ego_dy
    obs[:, OBS_IDX["ego_dyaw"]] = ego_dyaw
    obs[:, OBS_IDX["speed_mps"]] = spd40.astype(np.float32)
    obs[:, OBS_IDX["yaw_rate_rps"]] = r40.astype(np.float32)
    obs[:, OBS_IDX["lat_accel_mps2"]] = ay40.astype(np.float32)
    obs[:, OBS_IDX["steering_wheel_angle_rad"]] = steer40.astype(np.float32)

    # 3. Build gt_clean & Stratified Hard-Case Anchor Selection
    gt = np.zeros((n40, NUM_GT_FEATURES), dtype=np.float32)
    anchors: list[int] = []
    bucket_counts = {k: 0 for k in SCENARIO_BUCKETS}

    # Precompute smooth center offset d(t) = -0.5*(left_c0 + right_c0) for v_lat derivative
    c0_mid_40 = 0.5 * (obs[:, 0] + obs[:, 4])
    d_40 = -c0_mid_40
    # Smooth v_lat using central difference over 4 ticks (0.1 s)
    v_lat_40 = np.zeros(n40, dtype=np.float32)
    v_lat_40[2:-2] = (d_40[4:] - d_40[:-4]) / (4.0 * DT_S)

    last_cruise_anchor = -1000
    last_hard_anchor = -1000

    for t in range(HISTORY_STEPS, n40 - 4):
        if spd40[t] < 2.5 or not np.all(valid_40[t - HISTORY_STEPS + 1 : t + 1]):
            continue

        lc = obs[t, 0:4]
        rc = obs[t, 4:8]
        cm = 0.5 * (lc + rc)
        lw = float(obs[t, OBS_IDX["measured_lane_width"]])
        d_true = float(-cm[0])
        psi_true = float(-cm[1])
        v_lat_true = float(v_lat_40[t])
        kappa = float(2.0 * cm[2])
        clean_y = (cm[0] + cm[1] * CLEAN_CENTER_X_M + cm[2] * CLEAN_CENTER_X_M**2 + cm[3] * CLEAN_CENTER_X_M**3).astype(np.float32)

        # Compute safe_corridor [safe_d_min, safe_d_max] accounting for ego width (1.9m) & nearby objects
        half_ego = 0.95
        safe_d_max = max(0.0, 0.5 * lw - half_ego - 0.15)
        safe_d_min = -safe_d_max
        has_moto_or_barrier = False
        tight_obj = False
        for k in range(MAX_OBJECTS):
            if objs_40[t, k, 8] < 0.5:
                continue
            ox, oy, ow, ocls = objs_40[t, k, 0], objs_40[t, k, 1], objs_40[t, k, 5], int(objs_40[t, k, 7])
            if -6.0 <= ox <= 25.0 and abs(oy) <= 4.0:
                if ocls in (OBJ_CLASS_MOTO_BIKE, OBJ_CLASS_PEDESTRIAN, OBJ_CLASS_BARRIER_CONE):
                    has_moto_or_barrier = True
                dy_from_center = oy - cm[0]
                gap = abs(dy_from_center) - 0.5 * ow - half_ego
                if gap < 1.1:
                    tight_obj = True
                    if dy_from_center > 0:
                        safe_d_max = min(safe_d_max, max(-0.2, dy_from_center - 0.5 * ow - half_ego - 0.35))
                    else:
                        safe_d_min = max(safe_d_min, min(0.2, dy_from_center + 0.5 * ow + half_ego + 0.35))

        # Assign scenario bucket
        if abs(d_true) > 0.32 or abs(v_lat_true) > 0.25:
            bucket_name = "departure_recovery"
        elif abs(w_delta_40[t]) > 0.35 or is_conn_40[t] or lw < 2.85 or lw > 4.35:
            bucket_name = "width_change_ramp_toll"
        elif abs(kappa) > 0.0025:
            bucket_name = "sharp_curve_sbend"
        elif has_moto_or_barrier or tight_obj:
            bucket_name = "mixed_motorbike_squeeze"
        else:
            bucket_name = "clean_cruise"

        # Stratified stride: dense (4 ticks = 0.1 s) on hard cases, sparse (40 ticks = 1.0 s) on clean cruise
        if bucket_name == "clean_cruise":
            if t - last_cruise_anchor < 40:
                continue
            last_cruise_anchor = t
        else:
            if t - last_hard_anchor < 4:
                continue
            last_hard_anchor = t

        in_cutoff = 1.0 if (abs(d_true) < CUTOFF_ABS_D_M and abs(v_lat_true) < CUTOFF_ABS_VLAT_MPS) else 0.0
        gt[t, 0] = d_true
        gt[t, 1] = v_lat_true
        gt[t, 2] = psi_true
        gt[t, 3:8] = clean_y
        gt[t, 8] = lw
        gt[t, 9] = safe_d_min
        gt[t, 10] = safe_d_max
        gt[t, 11] = 0.0  # yaw_bias_true
        gt[t, 13] = 1.0 if (lw < 2.85 or lw > 4.35 or abs(w_delta_40[t]) > 0.35) else 0.0
        gt[t, 16] = 1.0 if is_conn_40[t] else 0.0
        gt[t, 17] = in_cutoff
        gt[t, 18] = float(SCENARIO_BUCKETS[bucket_name])

        anchors.append(t)
        bucket_counts[bucket_name] += 1

    if not anchors:
        return None

    h5_rel = Path(split_name) / f"{db_path.stem}.h5"
    write_segment_h5(
        out_dir / h5_rel,
        obs_seq=obs,
        objects=objs_40,
        gt_clean=gt,
        anchors=np.asarray(anchors, dtype=np.int32),
        meta={
            "source": "nuplan",
            "location": loc,
            "map_version": mver,
            "route_id": db_path.stem,
            "split": split_name,
        },
    )
    return {
        "hdf5": str(h5_rel).replace("\\", "/"),
        "route_id": db_path.stem,
        "source": "nuplan",
        "split": split_name,
        "location": loc,
        "num_anchors": len(anchors),
        **{f"b_{k}": v for k, v in bucket_counts.items()},
    }


def mine_nuplan(
    nuplan_root: Path = NUPLAN_RAW_ROOT,
    cache_subdir: str = "mini",
    split_name: str = "train",
    out_dir: Path = DEFAULT_DATA_ROOT / "mined_nuplan_v2",
    limit_dbs: int | None = None,
    workers: int = 8,
) -> Path:
    t0 = time.time()
    db_dir = nuplan_root / "data" / "cache" / cache_subdir
    maps_root = nuplan_root / "maps"
    dbs = sorted(db_dir.glob("*.db"))
    if limit_dbs is not None:
        dbs = dbs[:limit_dbs]
    print(f"[nuPlan Miner] Mining {len(dbs)} DBs from {cache_subdir} ({split_name}) using {workers} workers...")

    rows: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(process_single_db, db, maps_root, out_dir, split_name) for db in dbs]
        for idx, fut in enumerate(as_completed(futs), start=1):
            try:
                rec = fut.result()
                if rec is not None:
                    rows.append(rec)
            except Exception as exc:
                print(f"  [warn] DB failed: {exc}")
            if idx % 50 == 0 or idx == len(dbs):
                tot_a = sum(r["num_anchors"] for r in rows)
                print(f"  {idx}/{len(dbs)} DBs -> {len(rows)} segments, {tot_a} anchors ({time.time()-t0:.1f}s)", flush=True)

    manifest_path = out_dir / f"manifest_{cache_subdir}_{split_name}.csv"
    out_dir.mkdir(parents=True, exist_ok=True)
    if rows:
        with manifest_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
    print(f"[nuPlan Miner] Saved manifest ({len(rows)} segs) -> {manifest_path}")
    return manifest_path


def main() -> None:
    parser = argparse.ArgumentParser(description="40 Hz Hard-Case Miner for nuPlan .db + .gpkg.")
    parser.add_argument("--nuplan-root", type=Path, default=NUPLAN_RAW_ROOT)
    parser.add_argument("--cache-subdir", type=str, default="mini", choices=["mini", "train_boston", "train_singapore", "val"])
    parser.add_argument("--split", type=str, default="train", choices=["train", "val", "test"])
    parser.add_argument("--output", type=Path, default=DEFAULT_DATA_ROOT / "mined_nuplan_v2")
    parser.add_argument("--limit-dbs", type=int, default=None)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    mine_nuplan(args.nuplan_root, args.cache_subdir, args.split, args.output, args.limit_dbs, args.workers)


if __name__ == "__main__":
    main()
