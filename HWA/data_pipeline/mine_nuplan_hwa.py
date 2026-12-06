"""40 Hz (T=80) HWA/LCC Hard-Case Miner for nuPlan (4 cities, HD-Maps + 3D lidar_box).

Extracts:
  - True HD-Map left/right boundaries (capturing real lane widening/narrowing/ramps) + road edges
  - 3D lidar_box packed into K=12 role-tagged slots (Slot 8 = ACC target!)
  - Exact 5-waypoint future ego trajectory [0.5..2.5 s] + terminal derivatives from UTM poses
  - Automatic LCC semantic labels: Truck Avoidance (opp clear vs blocked), Lead-Follow eligibility,
    mixed motorbike traffic, curves, and straight-road downsampling.
  - Zero-leakage city/log split: Boston + Singapore -> train/val; Las Vegas + Pittsburgh -> test.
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
from typing import Any

import h5py
import numpy as np
from scipy.spatial import cKDTree

from data_pipeline.schema_hwa import (
    ACC_TARGET_SLOT,
    CLEAN_CENTER_X_M,
    DEFAULT_DATA_ROOT,
    DT_S,
    GT_IDX,
    HISTORY_STEPS,
    HWA_SCENARIO_BUCKETS,
    LCC_MODE_LANE_CENTER,
    LCC_MODE_TRUCK_AVOID_LEFT,
    LCC_MODE_TRUCK_AVOID_RIGHT,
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
    OBJ_IDX,
    OBS_IDX,
    TRUCK_AVOID_OFFSET_M,
    check_lead_follow_entry_6,
    check_lead_follow_maintain_6,
    check_opposite_lane_blocked,
    is_truck_for_avoidance,
    pack_objects_hwa,
    upsample_perception_20hz_to_40hz_zoh,
    write_hwa_segment_h5,
)


def wgs84_to_utm(lon_deg: np.ndarray, lat_deg: np.ndarray, epsg: int) -> tuple[np.ndarray, np.ndarray]:
    if 32601 <= epsg <= 32660:
        zone, northern = epsg - 32600, True
    elif 32701 <= epsg <= 32760:
        zone, northern = epsg - 32700, False
    else:
        raise ValueError(f"Unsupported UTM EPSG: {epsg}")

    a = 6378137.0
    f = 1.0 / 298.257223563
    e2 = f * (2.0 - f)
    ep2 = e2 / (1.0 - e2)
    k0 = 0.9996
    lat, lon = np.deg2rad(lat_deg), np.deg2rad(lon_deg)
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


def _parse_wkb(wkb_bytes: bytes, offset: int = 0) -> tuple[str, list[np.ndarray], int]:
    bo = "<" if wkb_bytes[offset] == 1 else ">"
    gtype_raw = struct.unpack_from(bo + "I", wkb_bytes, offset + 1)[0]
    has_z = bool((gtype_raw & 0x80000000) or (1000 <= (gtype_raw & 0xFFFF) < 2000) or (3000 <= (gtype_raw & 0xFFFF) < 4000))
    has_m = bool((gtype_raw & 0x40000000) or (2000 <= (gtype_raw & 0xFFFF) < 4000))
    dims = 2 + int(has_z) + int(has_m)
    base_type = (gtype_raw & 0xFF) if (gtype_raw & 0xFFFF) < 1000 else ((gtype_raw & 0xFFFF) % 1000)
    pos = offset + 5
    if base_type == 2:
        npts = struct.unpack_from(bo + "I", wkb_bytes, pos)[0]
        pos += 4
        arr = np.frombuffer(wkb_bytes, dtype=bo + "f8", count=npts * dims, offset=pos).reshape(npts, dims)
        return "LineString", [arr[:, :2].copy()], pos + npts * dims * 8
    if base_type == 3:
        nrings = struct.unpack_from(bo + "I", wkb_bytes, pos)[0]
        pos += 4
        rings = []
        for _ in range(nrings):
            npts = struct.unpack_from(bo + "I", wkb_bytes, pos)[0]
            pos += 4
            arr = np.frombuffer(wkb_bytes, dtype=bo + "f8", count=npts * dims, offset=pos).reshape(npts, dims)
            rings.append(arr[:, :2].copy())
            pos += npts * dims * 8
        return "Polygon", rings[:1], pos
    if base_type == 6:
        ngeoms = struct.unpack_from(bo + "I", wkb_bytes, pos)[0]
        pos += 4
        exteriors = []
        for _ in range(ngeoms):
            _, sub, pos = _parse_wkb(wkb_bytes, pos)
            exteriors.extend(sub)
        return "MultiPolygon", exteriors, pos
    return "Other", [], pos


def _parse_gpkg_geom(blob: bytes) -> tuple[str, list[np.ndarray]]:
    flags = blob[3]
    env_ind = (flags >> 1) & 0x07
    env_bytes = {0: 0, 1: 32, 2: 48, 3: 48, 4: 64}[env_ind]
    gtype, coords_list, _ = _parse_wkb(blob, 8 + env_bytes)
    return gtype, coords_list


def _to_utm_xy(coords: np.ndarray, epsg: int) -> np.ndarray:
    if abs(coords[0, 0]) <= 180.0 and abs(coords[0, 1]) <= 90.0:
        ux, uy = wgs84_to_utm(coords[:, 0], coords[:, 1], epsg)
        return np.column_stack((ux, uy))
    return coords[:, :2].astype(np.float64, copy=False)


class NuPlanHwaMap:
    """In-memory UTM index of lane centerlines, local widths, and road edges."""

    def __init__(self, gpkg_path: Path, epsg: int) -> None:
        con = sqlite3.connect(gpkg_path)
        lane_width_map: dict[int, float] = {}
        for lane_fid, w_col, geom_blob in con.execute(
            "SELECT lane_fid, width, geom FROM lanes_polygons WHERE lane_fid IS NOT NULL AND geom IS NOT NULL"
        ):
            lfid = int(lane_fid)
            if w_col is not None and 2.2 <= float(w_col) <= 6.5:
                lane_width_map[lfid] = float(w_col)
                continue
            gtype, rings = _parse_gpkg_geom(geom_blob)
            if gtype == "Polygon" and rings and len(rings[0]) >= 4:
                xy = _to_utm_xy(rings[0], epsg)
                area = 0.5 * abs(float(np.dot(xy[:-1, 0], xy[1:, 1]) - np.dot(xy[:-1, 1], xy[1:, 0])))
                perim = float(np.sum(np.hypot(np.diff(xy[:, 0]), np.diff(xy[:, 1]))))
                if area > 1.0 and perim > 4.0:
                    lane_width_map[lfid] = float(np.clip(area / max(0.5 * perim - 3.5, 2.0), 2.5, 5.5))

        pts_list, tang_list, wid_list = [], [], []
        for geom_blob, lane_fid in con.execute(
            "SELECT geom, lane_fid FROM baseline_paths WHERE geom IS NOT NULL"
        ):
            gtype, lines = _parse_gpkg_geom(geom_blob)
            if gtype != "LineString" or not lines or len(lines[0]) < 2:
                continue
            xy = _to_utm_xy(lines[0], epsg)
            seg_len = np.hypot(np.diff(xy[:, 0]), np.diff(xy[:, 1]))
            cum_s = np.concatenate(([0.0], np.cumsum(seg_len)))
            total_s = float(cum_s[-1])
            if total_s < 1.0:
                continue
            n_pts = max(2, int(round(total_s / 2.0)) + 1)
            s_q = np.linspace(0.0, total_s, n_pts)
            rx = np.interp(s_q, cum_s, xy[:, 0])
            ry = np.interp(s_q, cum_s, xy[:, 1])
            pts_list.append(np.column_stack((rx, ry)))
            tang_list.append(np.arctan2(np.gradient(ry), np.gradient(rx)))
            w_val = lane_width_map.get(int(lane_fid), 3.5) if lane_fid is not None else 3.5
            wid_list.append(np.full(n_pts, w_val, dtype=np.float32))

        edge_pts_list = []
        for tbl in ("lane_groups_polygons", "road_segments"):
            try:
                rows = con.execute(f"SELECT geom FROM {tbl} WHERE geom IS NOT NULL").fetchall()
            except sqlite3.OperationalError:
                rows = []
            if rows:
                for (gblob,) in rows:
                    gtype, rings = _parse_gpkg_geom(gblob)
                    if gtype not in ("Polygon", "MultiPolygon"):
                        continue
                    for ext in rings:
                        if len(ext) < 3:
                            continue
                        xy = _to_utm_xy(ext, epsg)
                        sl = np.hypot(np.diff(xy[:, 0]), np.diff(xy[:, 1]))
                        cs = np.concatenate(([0.0], np.cumsum(sl)))
                        ts = float(cs[-1])
                        if ts < 3.0:
                            continue
                        sq = np.linspace(0.0, ts, max(2, int(round(ts / 3.0)) + 1))
                        edge_pts_list.append(np.column_stack((np.interp(sq, cs, xy[:, 0]), np.interp(sq, cs, xy[:, 1]))))
                break
        con.close()

        self.pts = np.vstack(pts_list).astype(np.float64)
        self.tangents = np.concatenate(tang_list).astype(np.float32)
        self.widths = np.concatenate(wid_list).astype(np.float32)
        self.tree = cKDTree(self.pts)
        self.edge_pts = np.vstack(edge_pts_list).astype(np.float64) if edge_pts_list else np.empty((0, 2))
        self.edge_tree = cKDTree(self.edge_pts) if len(self.edge_pts) else None

    def query_ego_geometry(
        self, ex: float, ey: float, eyaw: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float, bool]:
        z4 = np.zeros(4, dtype=np.float32)
        z3 = np.zeros(3, dtype=np.float32)
        c, s = math.cos(eyaw), math.sin(eyaw)
        qx, qy = ex + 30.0 * c, ey + 30.0 * s
        idxs = self.tree.query_ball_point([qx, qy], r=42.0)
        if len(idxs) < 8:
            return z4, z4, z3, z3, 3.5, 0.0, False

        ia = np.asarray(idxs, dtype=np.int64)
        dx, dy = self.pts[ia, 0] - ex, self.pts[ia, 1] - ey
        x_e = dx * c + dy * s
        y_e = -dx * s + dy * c
        ang_diff = np.abs(np.arctan2(np.sin(self.tangents[ia] - eyaw), np.cos(self.tangents[ia] - eyaw)))
        mask = (x_e >= -4.0) & (x_e <= 64.0) & (ang_diff <= 0.65)
        if int(mask.sum()) < 8:
            return z4, z4, z3, z3, 3.5, 0.0, False

        xf, yf, wf = x_e[mask], y_e[mask], self.widths[ia[mask]]
        near = (xf >= -2.0) & (xf <= 12.0)
        if not np.any(near):
            return z4, z4, z3, z3, 3.5, 0.0, False
        y0_seed = float(yf[near][int(np.argmin(np.abs(yf[near])))])
        if abs(y0_seed) > 2.4:
            return z4, z4, z3, z3, 3.5, 0.0, False

        bx_l, by_l, bw_l = [], [], []
        y_prev, slope_prev = y0_seed, 0.0
        for bx in np.arange(0.0, 62.0, 3.0):
            in_b = (xf >= bx - 1.5) & (xf < bx + 1.5)
            if not np.any(in_b):
                continue
            y_pred = y_prev + slope_prev * 3.0
            cy, cx_b, cw = yf[in_b], xf[in_b], wf[in_b]
            bi = int(np.argmin(np.abs(cy - y_pred)))
            if abs(float(cy[bi]) - y_pred) > 1.35:
                continue
            nx_v, ny_v, nw_v = float(cx_b[bi]), float(cy[bi]), float(cw[bi])
            if bx_l:
                slope_prev = 0.5 * slope_prev + 0.5 * ((ny_v - by_l[-1]) / max(nx_v - bx_l[-1], 1.0))
            bx_l.append(nx_v); by_l.append(ny_v); bw_l.append(nw_v)
            y_prev = ny_v

        if len(bx_l) < 6 or (bx_l[-1] - bx_l[0]) < 18.0:
            return z4, z4, z3, z3, 3.5, 0.0, False

        bx_arr = np.asarray(bx_l, dtype=np.float64)
        by_arr = np.asarray(by_l, dtype=np.float64)
        bw_arr = np.asarray(bw_l, dtype=np.float64)
        deg = 3 if bx_arr[-1] >= 32.0 else 2
        cl = np.polynomial.polynomial.polyfit(bx_arr, by_arr + 0.5 * bw_arr, deg)
        cr = np.polynomial.polynomial.polyfit(bx_arr, by_arr - 0.5 * bw_arr, deg)
        cc_mid = 0.5 * (cl + cr)
        if float(np.sqrt(np.mean((np.polynomial.polynomial.polyval(bx_arr, cc_mid) - by_arr) ** 2))) > 0.35 or abs(cc_mid[2]) > 0.025:
            return z4, z4, z3, z3, float(bw_arr[0]), 0.0, False

        left_c = np.zeros(4, dtype=np.float32); right_c = np.zeros(4, dtype=np.float32)
        left_c[: deg + 1] = cl; right_c[: deg + 1] = cr
        lw0 = float(bw_arr[0])
        w_delta = float(bw_arr[-1] - bw_arr[0])

        left_edge_c = np.array([left_c[0] + 0.45, left_c[1], left_c[2]], dtype=np.float32)
        right_edge_c = np.array([right_c[0] - 0.45, right_c[1], right_c[2]], dtype=np.float32)
        if self.edge_tree is not None:
            eidxs = self.edge_tree.query_ball_point([qx, qy], r=40.0)
            if len(eidxs) >= 8:
                ea = np.asarray(eidxs, dtype=np.int64)
                edx, edy = self.edge_pts[ea, 0] - ex, self.edge_pts[ea, 1] - ey
                ex_e, ey_e = edx * c + edy * s, -edx * s + edy * c
                em = (ex_e >= 0.0) & (ex_e <= 55.0) & (np.abs(ey_e) <= 9.0)
                ex_f, ey_f = ex_e[em], ey_e[em]
                if len(ex_f) >= 6:
                    mid_e = np.polynomial.polynomial.polyval(ex_f, cc_mid)
                    dy_e = ey_f - mid_e
                    for sm, is_l in (((dy_e >= 0.5 * lw0 - 0.15) & (dy_e <= 8.5), True),
                                     ((dy_e <= -0.5 * lw0 + 0.15) & (dy_e >= -8.5), False)):
                        if int(sm.sum()) >= 5:
                            sx, sy = ex_f[sm], ey_f[sm]
                            bxs, bys = [], []
                            for b in range(0, 55, 5):
                                bm = (sx >= b) & (sx < b + 5)
                                if np.any(bm):
                                    bxs.append(float(np.mean(sx[bm])))
                                    bys.append(float(np.min(sy[bm]) if is_l else np.max(sy[bm])))
                            if len(bxs) >= 4:
                                ec = np.polynomial.polynomial.polyfit(bxs, bys, 2)
                                if abs(ec[2]) < 0.03:
                                    if is_l:
                                        left_edge_c = ec.astype(np.float32)
                                    else:
                                        right_edge_c = ec.astype(np.float32)

        return left_c, right_c, left_edge_c, right_edge_c, lw0, w_delta, True


def _map_nuplan_cat(cat_name: str, length: float, width: float) -> int:
    if cat_name == "vehicle":
        return OBJ_CLASS_TRUCK_BUS if (length >= 6.0 or width >= 2.2) else OBJ_CLASS_CAR
    if cat_name == "bicycle":
        return OBJ_CLASS_MOTO_BIKE
    if cat_name == "pedestrian":
        return OBJ_CLASS_PEDESTRIAN
    if cat_name in ("barrier", "traffic_cone", "czone_sign"):
        return OBJ_CLASS_BARRIER_CONE
    return OBJ_CLASS_CAR


def _find_gpkg(maps_root: Path, map_version: str) -> Path:
    gpkgs = sorted((maps_root / map_version).rglob("*.gpkg"))
    if not gpkgs:
        raise FileNotFoundError(f"No .gpkg found under {maps_root / map_version}")
    return gpkgs[0]


def _extract_db(db_path: Path):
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
        ego[i] = (ts_us * 1e-6, x, y, yaw, math.hypot(vx, vy), rz, ay, vx, vy)

    boxes: dict[int, list[tuple[float, float, float, float, float, float, float, int]]] = {}
    for lp_tok, bx, by, bw, bl, byaw, bvx, bvy, cname in con.execute(
        """
        SELECT lb.lidar_pc_token, lb.x, lb.y, lb.width, lb.length, lb.yaw,
               COALESCE(lb.vx, 0.0), COALESCE(lb.vy, 0.0), c.name
        FROM lidar_box lb
        JOIN track tr ON lb.track_token = tr.token
        JOIN category c ON tr.category_token = c.token
        WHERE c.name IN ('vehicle', 'bicycle', 'pedestrian', 'barrier', 'traffic_cone', 'czone_sign')
        """
    ).fetchall():
        fi = tok_to_i.get(lp_tok)
        if fi is not None:
            boxes.setdefault(fi, []).append((bx, by, bw, bl, byaw, bvx, bvy, _map_nuplan_cat(cname, float(bl), float(bw))))
    con.close()
    return loc, mver, epsg, ego, boxes


def _process_one_db(args: tuple[str, str, str, str, int, int, int]) -> dict[str, Any] | None:
    db_path_s, maps_root_s, out_path_s, split_name, straight_stride, hard_stride, phase = args
    db_path, maps_root, out_path = Path(db_path_s), Path(maps_root_s), Path(out_path_s)
    # Resume-safe: if this exact DB was already mined into a valid HDF5, reuse its metadata
    if out_path.is_file() and out_path.stat().st_size > 1024:
        try:
            with h5py.File(out_path, "r") as hf:
                if "obs" in hf and "anchors" in hf and len(hf["anchors"]) > 0:
                    return {
                        "hdf5": str(out_path.relative_to(out_path.parents[1])),
                        "source": str(hf.attrs["source"]),
                        "route_id": str(hf.attrs["route_id"]),
                        "split": split_name,
                        "num_anchors": int(len(hf["anchors"])),
                    }
        except Exception:
            pass
    loc, mver, epsg, ego20, boxes_by_frame = _extract_db(db_path)
    n20 = len(ego20)
    if n20 < 120:
        return None

    cache: dict[str, NuPlanHwaMap] = getattr(_process_one_db, "_map_cache", {})
    if mver not in cache:
        cache[mver] = NuPlanHwaMap(_find_gpkg(maps_root, mver), epsg)
        setattr(_process_one_db, "_map_cache", cache)
    vmap = cache[mver]

    perc20 = np.zeros((n20, 23), dtype=np.float32)  # cols 0..22
    objs20 = np.zeros((n20, MAX_OBJECTS, OBJ_FEATURES), dtype=np.float32)
    valid20 = np.zeros(n20, dtype=bool)
    w_delta20 = np.zeros(n20, dtype=np.float32)

    for i in range(n20):
        ex, ey, eyaw, spd = ego20[i, 1], ego20[i, 2], ego20[i, 3], ego20[i, 4]
        lc, rc, lec, rec, lw, wd, ok = vmap.query_ego_geometry(ex, ey, eyaw)
        valid20[i] = ok
        w_delta20[i] = wd
        if ok:
            perc20[i, 0:4] = lc; perc20[i, 4:8] = rc
            perc20[i, 8:10] = 1.0; perc20[i, 10:12] = 0.0; perc20[i, 12:14] = 0.0
            perc20[i, 14:17] = lec; perc20[i, 17] = 1.0
            perc20[i, 18:21] = rec; perc20[i, 21] = 1.0
            perc20[i, 22] = lw
        c0_mid = 0.5 * (lc[0] + rc[0]) if ok else 0.0

        raw_boxes = boxes_by_frame.get(i)
        if raw_boxes:
            cy, sy = math.cos(eyaw), math.sin(eyaw)
            ego_objs = []
            for bx, by, bw, bl, byaw, bvx, bvy, cls_id in raw_boxes:
                dx_o, dy_o = bx - ex, by - ey
                xo = dx_o * cy + dy_o * sy
                yo = -dx_o * sy + dy_o * cy
                if -25.0 <= xo <= 80.0 and abs(yo) <= 10.0:
                    ego_objs.append({
                        "x": xo, "y": yo,
                        "vx_rel": bvx * cy + bvy * sy - spd,
                        "vy_rel": -bvx * sy + bvy * cy,
                        "length": bl, "width": bw,
                        "heading": math.atan2(math.sin(byaw - eyaw), math.cos(byaw - eyaw)),
                        "class_id": cls_id, "valid": 1.0,
                    })
            objs20[i] = pack_objects_hwa(ego_objs, ego_lane_center_y=c0_mid)

    # Upsample to 40 Hz
    n40 = 2 * n20
    t20 = np.arange(n20, dtype=np.float64)
    t40 = np.linspace(0.0, n20 - 1.0, n40, dtype=np.float64)
    ex40 = np.interp(t40, t20, ego20[:, 1])
    ey40 = np.interp(t40, t20, ego20[:, 2])
    eyaw40 = np.interp(t40, t20, np.unwrap(ego20[:, 3]))
    spd40 = np.clip(np.interp(t40, t20, ego20[:, 4]), 0.0, 45.0).astype(np.float32)
    yr40 = np.clip(np.interp(t40, t20, ego20[:, 5]), -1.5, 1.5).astype(np.float32)
    ay40 = np.clip(np.interp(t40, t20, ego20[:, 6]), -8.0, 8.0).astype(np.float32)
    swa40 = np.clip(np.arctan2(2.85 * yr40, np.maximum(spd40, 2.0)) * 15.0, -10.0, 10.0).astype(np.float32)
    sw_rate40 = np.zeros(n40, dtype=np.float32)
    sw_rate40[1:] = np.clip((swa40[1:] - swa40[:-1]) / DT_S, -12.0, 12.0)

    perc40, lane_age40 = upsample_perception_20hz_to_40hz_zoh(perc20, start_phase=phase)
    objs40, _ = upsample_perception_20hz_to_40hz_zoh(objs20, start_phase=phase)
    valid40, _ = upsample_perception_20hz_to_40hz_zoh(valid20.astype(np.float32), start_phase=phase)
    w_delta40, _ = upsample_perception_20hz_to_40hz_zoh(w_delta20, start_phase=phase)

    dw_dt20 = np.zeros(n20, dtype=np.float32)
    dw_dt20[1:] = np.clip((perc20[1:, 22] - perc20[:-1, 22]) * 20.0, -3.0, 3.0)
    dw_dt40, _ = upsample_perception_20hz_to_40hz_zoh(dw_dt20, start_phase=phase)

    # Exact ego-motion delta per 25 ms tick
    ego_dx = np.zeros(n40, dtype=np.float32)
    ego_dy = np.zeros(n40, dtype=np.float32)
    ego_dyaw = np.zeros(n40, dtype=np.float32)
    dx_w = np.diff(ex40); dy_w = np.diff(ey40)
    c_p, s_p = np.cos(eyaw40[:-1]), np.sin(eyaw40[:-1])
    ego_dx[1:] = (dx_w * c_p + dy_w * s_p).astype(np.float32)
    ego_dy[1:] = (-dx_w * s_p + dy_w * c_p).astype(np.float32)
    ego_dyaw[1:] = np.arctan2(np.sin(np.diff(eyaw40)), np.cos(np.diff(eyaw40))).astype(np.float32)

    obs = np.zeros((n40, NUM_OBS_FEATURES), dtype=np.float32)
    obs[:, 0:23] = perc40
    obs[:, OBS_IDX["lane_width_rate"]] = dw_dt40
    obs[:, OBS_IDX["lane_age_s"]] = lane_age40
    obs[:, OBS_IDX["ego_dx"]] = ego_dx
    obs[:, OBS_IDX["ego_dy"]] = ego_dy
    obs[:, OBS_IDX["ego_dyaw"]] = ego_dyaw
    obs[:, OBS_IDX["speed_mps"]] = spd40
    obs[:, OBS_IDX["yaw_rate_rps"]] = yr40
    obs[:, OBS_IDX["lat_accel_mps2"]] = ay40
    obs[:, OBS_IDX["steering_wheel_angle_rad"]] = swa40
    obs[:, OBS_IDX["steering_wheel_rate_rps"]] = sw_rate40
    obs[:, OBS_IDX["acc_target_valid"]] = objs40[:, ACC_TARGET_SLOT, OBJ_IDX["valid"]]

    # Ground Truth [n40, 24]
    gt = np.zeros((n40, NUM_GT_FEATURES), dtype=np.float32)
    wp_offsets = (20, 40, 60, 80, 100)  # 0.5, 1.0, 1.5, 2.0, 2.5 s @ 40 Hz
    max_t = n40 - 101

    selected_anchors: list[int] = []
    selected_buckets: list[int] = []

    for t in range(HISTORY_STEPS, max_t):
        if valid40[t] < 0.5 or spd40[t] < 2.0:
            continue
        ct, st = math.cos(eyaw40[t]), math.sin(eyaw40[t])
        for wi, off in enumerate(wp_offsets):
            dx_f = ex40[t + off] - ex40[t]
            dy_f = ey40[t + off] - ey40[t]
            gt[t, wi] = float(-dx_f * st + dy_f * ct)
        # Terminal lateral velocity & acceleration at t + 2.5 s
        y_m1 = float(-(ex40[t + 96] - ex40[t]) * st + (ey40[t + 96] - ey40[t]) * ct)
        y_0 = float(gt[t, 4])
        y_p1 = float(-(ex40[t + 100] - ex40[t]) * st + (ey40[t + 100] - ey40[t]) * ct)
        gt[t, 5] = (y_0 - y_m1) / 0.10
        gt[t, 6] = float(ay40[t + 100])

        lc, rc = obs[t, 0:4], obs[t, 4:8]
        mc = 0.5 * (lc + rc)
        gt[t, 7:12] = mc[0] + mc[1] * CLEAN_CENTER_X_M + mc[2] * (CLEAN_CENTER_X_M ** 2) + mc[3] * (CLEAN_CENTER_X_M ** 3)
        gt[t, 12] = float(obs[t, OBS_IDX["measured_lane_width"]])

        # Semantic LCC labels: truck avoidance & lead-follow eligibility
        obj_t = objs40[t]
        truck_left = False
        truck_right = False
        has_moto = False
        for s_i in range(MAX_OBJECTS):
            o = obj_t[s_i]
            if o[OBJ_IDX["valid"]] < 0.5:
                continue
            cls_id = int(round(float(o[OBJ_IDX["class_id"]])))
            if cls_id == OBJ_CLASS_MOTO_BIKE and abs(float(o[OBJ_IDX["y_m"]])) < 3.5 and -10.0 <= float(o[OBJ_IDX["x_m"]]) <= 25.0:
                has_moto = True
            if is_truck_for_avoidance(float(o[OBJ_IDX["length_m"]]), float(o[OBJ_IDX["width_m"]]), cls_id):
                xo, yo = float(o[OBJ_IDX["x_m"]]), float(o[OBJ_IDX["y_m"]]) - float(mc[0])
                if -10.0 <= xo <= 25.0 and 1.4 <= abs(yo) <= 4.8:
                    if yo > 0.0:
                        truck_left = True
                    else:
                        truck_right = True

        mode_id = LCC_MODE_LANE_CENTER
        des_off = 0.0
        opp_blk = 0.0
        if truck_left and not truck_right:
            blocked = check_opposite_lane_blocked(obj_t, -1.0, float(mc[0]))
            opp_blk = 1.0 if blocked else 0.0
            if not blocked:
                mode_id = LCC_MODE_TRUCK_AVOID_RIGHT
                des_off = -TRUCK_AVOID_OFFSET_M
        elif truck_right and not truck_left:
            blocked = check_opposite_lane_blocked(obj_t, +1.0, float(mc[0]))
            opp_blk = 1.0 if blocked else 0.0
            if not blocked:
                mode_id = LCC_MODE_TRUCK_AVOID_LEFT
                des_off = +TRUCK_AVOID_OFFSET_M

        acc_o = obj_t[ACC_TARGET_SLOT]
        # Hypothetical lead-follow eligibility if both lanes were lost here
        lf_entry = check_lead_follow_entry_6(acc_o, both_lanes_lost=True)
        lf_maint = check_lead_follow_maintain_6(
            acc_o, both_lanes_lost=True, origin_dev_m=0.0,
            ego_speed_mps=float(spd40[t]), swa_rad=float(swa40[t]), follow_dist_m=5.0,
        )

        gt[t, GT_IDX["lcc_mode_id"]] = float(mode_id)
        gt[t, GT_IDX["desired_offset_m"]] = float(des_off)
        gt[t, GT_IDX["opp_lane_blocked"]] = float(opp_blk)
        gt[t, GT_IDX["lead_follow_entry_ok"]] = 1.0 if lf_entry else 0.0
        gt[t, GT_IDX["lead_follow_maintain_ok"]] = 1.0 if lf_maint else 0.0

        w_now = float(obs[t, OBS_IDX["measured_lane_width"]])
        widen = (w_now > 4.35) or (w_delta40[t] > 0.55)
        narrow = (w_now < 2.85) or (w_delta40[t] < -0.55)
        if widen:
            gt[t, GT_IDX["anom_asym_widen_right"]] = 1.0
        if narrow:
            gt[t, GT_IDX["anom_lane_narrowing"]] = 1.0

        if (t - HISTORY_STEPS) % hard_stride != 0:
            continue

        # Assign scenario bucket & apply straight-road downsampling
        if mode_id in (LCC_MODE_TRUCK_AVOID_LEFT, LCC_MODE_TRUCK_AVOID_RIGHT):
            bucket, is_hard = HWA_SCENARIO_BUCKETS["truck_avoid_clear_opp"], True
        elif (truck_left or truck_right) and opp_blk > 0.5:
            bucket, is_hard = HWA_SCENARIO_BUCKETS["truck_avoid_blocked_opp"], True
        elif widen:
            bucket, is_hard = HWA_SCENARIO_BUCKETS["asym_lane_widening"], True
        elif narrow:
            bucket, is_hard = HWA_SCENARIO_BUCKETS["lane_narrowing_workzone"], True
        elif has_moto:
            bucket, is_hard = HWA_SCENARIO_BUCKETS["mixed_ghost_flicker_lane"], True
        elif lf_entry and lf_maint:
            bucket, is_hard = HWA_SCENARIO_BUCKETS["lead_follow_active"], True
        elif abs(2.0 * float(mc[2])) >= 0.0025 or abs(float(ay40[t])) >= 1.0:
            bucket, is_hard = HWA_SCENARIO_BUCKETS["clean_curve_sbend"], True
        else:
            bucket, is_hard = HWA_SCENARIO_BUCKETS["clean_straight_cruise"], False

        if is_hard or ((t - HISTORY_STEPS) % straight_stride == 0):
            selected_anchors.append(t)
            selected_buckets.append(bucket)

    if len(selected_anchors) < 4:
        return None

    anchors_arr = np.asarray(selected_anchors, dtype=np.int32)
    buckets_arr = np.asarray(selected_buckets, dtype=np.uint8)
    route_id = f"nuplan::{loc}::{db_path.stem}"
    meta = {
        "source": f"nuplan_{loc}",
        "route_id": route_id,
        "split": split_name,
        "city": str(loc),
        "num_frames": int(n40),
        "num_anchors": int(len(anchors_arr)),
    }
    write_hwa_segment_h5(out_path, obs, objs40, gt, anchors_arr, buckets_arr, meta)
    return {
        "hdf5": str(out_path.relative_to(out_path.parents[1])),
        "source": f"nuplan_{loc}",
        "route_id": route_id,
        "split": split_name,
        "num_anchors": int(len(anchors_arr)),
    }


def mine_nuplan(
    nuplan_root: Path = NUPLAN_RAW_ROOT,
    output_dir: Path = DEFAULT_DATA_ROOT / "mined_nuplan_hwa",
    max_dbs_per_split: int | None = None,
    straight_stride: int = 20,
    hard_stride: int = 4,
    workers: int = 4,
) -> Path:
    cache_root = nuplan_root / "data" / "cache"
    maps_root = nuplan_root / "maps"
    output_dir.mkdir(parents=True, exist_ok=True)
    seg_dir = output_dir / "segments"
    seg_dir.mkdir(parents=True, exist_ok=True)

    # Zero-leakage city/log split: Boston+SG -> train (90%) / val (10%); val DBs (LV+PGH) -> test
    db_specs: list[tuple[Path, str]] = []
    for sub in ("train_boston", "train_singapore"):
        d = cache_root / sub
        if not d.exists():
            continue
        dbs = sorted(d.glob("*.db"))
        if max_dbs_per_split is not None and len(dbs) > max_dbs_per_split:
            step = max(1, len(dbs) // max_dbs_per_split)
            dbs = dbs[::step][:max_dbs_per_split]
        for idx, dbp in enumerate(dbs):
            sp = "val" if (idx % 10 == 9) else "train"
            db_specs.append((dbp, sp))

    val_dir = cache_root / "val"
    if val_dir.exists():
        vdbs = sorted(val_dir.glob("*.db"))
        if max_dbs_per_split is not None and len(vdbs) > max_dbs_per_split:
            step = max(1, len(vdbs) // max_dbs_per_split)
            vdbs = vdbs[::step][:max_dbs_per_split]
        for dbp in vdbs:
            db_specs.append((dbp, "test"))

    tasks = []
    for idx, (dbp, sp) in enumerate(db_specs):
        safe = f"nup_{hashlib.md5(dbp.stem.encode()).hexdigest()[:12]}.h5"
        tasks.append((str(dbp), str(maps_root), str(seg_dir / safe), sp, straight_stride, hard_stride, idx % 2))

    out_rows: list[dict[str, Any]] = []
    total_tasks = len(tasks)
    done_cnt = 0
    print(f"[Mine nuPlan] Starting {total_tasks:,} DBs with {max(1, workers)} workers...", flush=True)
    with ProcessPoolExecutor(max_workers=max(1, workers)) as ex:
        futs = [ex.submit(_process_one_db, t) for t in tasks]
        for fut in as_completed(futs):
            done_cnt += 1
            rec = fut.result()
            if rec is not None:
                out_rows.append(rec)
            if done_cnt % 250 == 0 or done_cnt == total_tasks:
                print(
                    f"[Mine nuPlan] Progress: {done_cnt:,}/{total_tasks:,} DBs "
                    f"({len(out_rows):,} valid segs)",
                    flush=True,
                )

    out_rows.sort(key=lambda r: r["hdf5"])
    manifest_out = output_dir / "manifest_nuplan.csv"
    with manifest_out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["hdf5", "source", "route_id", "split", "num_anchors"])
        w.writeheader()
        w.writerows(out_rows)

    total_anc = sum(r["num_anchors"] for r in out_rows)
    print(f"[Mine nuPlan] Wrote {len(out_rows)} segments ({total_anc:,} anchors) -> {manifest_out}")
    return manifest_out


def main() -> None:
    parser = argparse.ArgumentParser(description="Mine nuPlan 4 cities into HWA 40 Hz HDF5 v1.")
    parser.add_argument("--nuplan-root", type=Path, default=NUPLAN_RAW_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_DATA_ROOT / "mined_nuplan_hwa")
    parser.add_argument("--max-dbs-per-split", type=int, default=None)
    parser.add_argument("--straight-stride", type=int, default=20)
    parser.add_argument("--hard-stride", type=int, default=4)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    mine_nuplan(
        args.nuplan_root, args.output_dir, args.max_dbs_per_split,
        args.straight_stride, args.hard_stride, args.workers,
    )


if __name__ == "__main__":
    main()
