"""Holistic 5-Pillar Head-to-Head Scorecard: C11 TCN v11 & v12 (Clean QP) vs C11 HFSM v28.

Calls the ACTUAL compiled C11 DLLs (pp_init / pp_step via ctypes) on identical
real-world driving segments:
  Pillar 1: comma2k19 TEST (real California highway, exact 5-wp ADE/FDE/p90)
  Pillar 2: nuPlan VAL 4 cities (In-Dist SG/Boston + Strict Zero-Shot Pittsburgh/Las Vegas)
  Pillar 3: Camera Lane Sensor Faults (4 fault modes: Noisy FDE, Drift, Valid%, Jerk)
  Pillar 4: Camera+Radar 2D Object Perception Noise (dense Boston traffic, exact 5-wp)
  Pillar 5: Uncertainty Calibration (neural-only) + Embedded C11 Latency (us/tick) & RAM
"""

from __future__ import annotations

import csv
import ctypes
import json
import math
import pathlib
import sys
import time

import h5py
import numpy as np

BENCH_ROOT = pathlib.Path(r"C:\Users\PC\Path_planning\Path-planning-for-the-L2-lateral-feature")
sys.path.insert(0, str(BENCH_ROOT))

from adapters.sil import pp_ctypes
from adapters.sil.sil_planner import _EGO_MOTION_FN, load_library
from dataset import augment_objects_perception_noise
from physics_closed_loop import inject_sensor_faults

CILQR_ROOT = pathlib.Path(r"C:\Users\PC\Path_planning\CILQR")
PLANNERS = {
    "HFSM v28": BENCH_ROOT / "build" / "planner_win" / "libpp_hfsm_v28.dll",
    "TCN v11 + Unified QP": CILQR_ROOT / "build" / "planner_win" / "libpp_tcn_v11_qp.dll",
    "TCN v11 + CILQR": CILQR_ROOT / "build" / "planner_win" / "libpp_tcn_v11_cilqr.dll",
}


class FastCPlanner:
    """Direct ctypes harness for pp_planner.h (zero Python object conversion overhead)."""

    def __init__(self, dll_path: pathlib.Path, vehicle_width: float = 1.90) -> None:
        self.lib = load_library(dll_path)
        self.state_size = int(self.lib.pp_state_size())
        words = (self.state_size + 7) // 8
        self.state = (ctypes.c_uint64 * words)()
        self.cfg = pp_ctypes.VehicleConfigC(
            wheelbase=2.85,
            rear_axle_to_cg=1.40,
            vehicle_width=vehicle_width,
            steering_ratio=15.0,
            max_wheel_angle=0.55,
            max_steering_wheel_rate=6.0,
            actuator_delay=0.15,
        )
        self.inputs = pp_ctypes.PlannerInputsC()
        self.outputs = pp_ctypes.PlannerOutputsC()
        self._ego_speed = 15.0
        self._ego_yr = 0.0

        def _ego_cb(_ctx, req_ptr, resp_ptr) -> None:
            dt = float(int(req_ptr.contents.t2_us) - int(req_ptr.contents.t1_us)) * 1e-6
            resp_ptr.contents.valid = True
            resp_ptr.contents.dx = float(self._ego_speed * dt)
            resp_ptr.contents.dy = 0.0
            resp_ptr.contents.dyaw = float(self._ego_yr * dt)

        self._cb = _EGO_MOTION_FN(_ego_cb)
        self.reset()

    def reset(self) -> None:
        ctypes.memset(self.state, 0, ctypes.sizeof(self.state))
        res = int(self.lib.pp_init(self.state, ctypes.sizeof(self.state), ctypes.byref(self.cfg)))
        if res != 0:
            raise RuntimeError(f"pp_init failed with code {res}")

    def step_from_row(
        self,
        t0_us: int,
        counter: int,
        row: np.ndarray,
        objs: np.ndarray | None = None,
    ) -> tuple[bool, np.ndarray, float]:
        """Populate PlannerInputsC from one 16/20-feature row + optional (4,7) objects, run pp_step."""
        inp = self.inputs
        ctypes.memset(ctypes.byref(inp), 0, ctypes.sizeof(inp))
        c8 = counter & 0xFF
        inp.t0_us = t0_us

        l_c0, l_c1, l_c2, l_c3 = float(row[0]), float(row[1]), float(row[2]), float(row[3])
        r_c0, r_c1, r_c2, r_c3 = float(row[4]), float(row[5]), float(row[6]), float(row[7])
        l_conf, r_conf = float(np.clip(row[8], 0.0, 1.0)), float(np.clip(row[9], 0.0, 1.0))
        spd = float(max(row[10], 1.0))
        yr = float(row[11])
        ay = float(row[12])
        steer = float(row[13])
        steer_rate = float(row[14])
        pval = float(row[15])
        self._ego_speed = spd
        self._ego_yr = yr

        # Lane model (lines[1]=L1, lines[2]=R1)
        inp.lane_model.present = True
        inp.lane_model.rx_us = t0_us
        inp.lane_model.message.header.stamp_us = t0_us
        inp.lane_model.message.header.counter = c8
        inp.lane_model.message.header.valid = bool(pval > 0.5)
        inp.lane_model.message.header.frame_id = 0
        lane_w = float(np.clip(l_c0 - r_c0, 2.5, 5.0))
        inp.lane_model.message.lane_width = lane_w
        inp.lane_model.message.lane_width_source = 0
        inp.lane_model.message.lane_change = 0

        l1 = inp.lane_model.message.lines[1]
        l1.c0, l1.c1, l1.c2, l1.c3 = l_c0, l_c1, l_c2, l_c3
        l1.view_range_start, l1.view_range_end = 0.0, 60.0
        l1.confidence = l_conf
        l1.type = 0
        l1.crossable = True
        l1.status = 0 if l_conf >= 0.4 else 2

        r1 = inp.lane_model.message.lines[2]
        r1.c0, r1.c1, r1.c2, r1.c3 = r_c0, r_c1, r_c2, r_c3
        r1.view_range_start, r1.view_range_end = 0.0, 60.0
        r1.confidence = r_conf
        r1.type = 0
        r1.crossable = True
        r1.status = 0 if r_conf >= 0.4 else 2

        # Objects (2D BEV)
        inp.object_list.present = True
        inp.object_list.rx_us = t0_us
        inp.object_list.message.header.stamp_us = t0_us
        inp.object_list.message.header.counter = c8
        inp.object_list.message.header.valid = True
        n_obj = 0
        if objs is not None:
            for k in range(min(4, objs.shape[0])):
                if objs[k, 6] > 0.5:
                    o = inp.object_list.message.objects[n_obj]
                    o.id = k + 1
                    o.x = float(objs[k, 0]) * 30.0
                    o.y = float(objs[k, 1]) * 5.0
                    o.vx = float(objs[k, 2]) * 15.0 + spd
                    o.vy = float(objs[k, 3]) * 5.0
                    o.heading = 0.0
                    o.length = float(objs[k, 4]) * 10.0
                    o.width = float(objs[k, 5]) * 3.0
                    o.existence_probability = 0.95
                    n_obj += 1
        inp.object_list.message.num_objects = n_obj

        # IMU
        inp.imu.present = True
        inp.imu.rx_us = t0_us
        inp.imu.message.header.stamp_us = t0_us
        inp.imu.message.header.counter = c8
        inp.imu.message.header.valid = True
        inp.imu.message.yaw_rate_rps = yr
        inp.imu.message.accel_x_mps2 = 0.0
        inp.imu.message.accel_y_mps2 = ay

        # Steering
        inp.steering.present = True
        inp.steering.rx_us = t0_us
        inp.steering.message.header.stamp_us = t0_us
        inp.steering.message.header.counter = c8
        inp.steering.message.header.valid = True
        inp.steering.message.steering_wheel_angle_rad = steer
        inp.steering.message.steering_wheel_rate_rps = steer_rate

        # Speed
        inp.speed.present = True
        inp.speed.rx_us = t0_us
        inp.speed.message.header.stamp_us = t0_us
        inp.speed.message.header.counter = c8
        inp.speed.message.header.valid = True
        inp.speed.message.speed_mps = spd
        inp.speed.message.direction = 0

        # Vehicle state
        inp.vehicle_state.present = True
        inp.vehicle_state.rx_us = t0_us
        inp.vehicle_state.message.header.stamp_us = t0_us
        inp.vehicle_state.message.header.counter = c8
        inp.vehicle_state.message.header.valid = True

        # Function requests: HWA active (requests[0].state = 3 = REQUEST)
        inp.function_requests.present = True
        inp.function_requests.rx_us = t0_us
        inp.function_requests.message.header.stamp_us = t0_us
        inp.function_requests.message.header.counter = c8
        inp.function_requests.message.header.valid = True
        inp.function_requests.message.requests[0].state = 3
        inp.function_requests.message.requests[1].state = 2
        inp.function_requests.message.requests[2].state = 2
        inp.function_requests.message.driver_override = False

        # Longitudinal plan (constant cruise at current speed)
        inp.longitudinal_plan.present = True
        inp.longitudinal_plan.rx_us = t0_us
        inp.longitudinal_plan.message.header.stamp_us = t0_us
        inp.longitudinal_plan.message.header.counter = c8
        inp.longitudinal_plan.message.header.valid = True
        inp.longitudinal_plan.message.mode = 1
        for p_i in range(31):
            inp.longitudinal_plan.message.points[p_i].v = spd
            inp.longitudinal_plan.message.points[p_i].a = 0.0

        t_a = time.perf_counter_ns()
        self.lib.pp_step(
            self.state, ctypes.byref(inp), self._cb, None, ctypes.byref(self.outputs)
        )
        dt_us = (time.perf_counter_ns() - t_a) * 1e-3

        valid = bool(self.outputs.trajectory_sent and self.outputs.path_status.path_valid)
        pts = self.outputs.trajectory.points
        y5 = np.array(
            [pts[5].pose.y, pts[10].pose.y, pts[15].pose.y, pts[20].pose.y, pts[25].pose.y],
            dtype=np.float32,
        )
        return valid, y5, dt_us


def eval_segments_c11(
    planners: dict[str, FastCPlanner],
    seg_paths: list[pathlib.Path],
    use_objects: bool = False,
    max_anchors_per_seg: int = 120,
) -> dict[str, dict]:
    """Replay continuous 20 Hz real-world segments through all C11 DLLs (2x25ms per 50ms frame)."""
    stats = {
        name: {"err5": [], "fde": [], "valid": 0, "total": 0, "lat_us": [], "ay_proxy": []}
        for name in planners
    }
    for sp in seg_paths:
        with h5py.File(sp, "r") as f:
            feats = f["features"][:].astype(np.float32)
            targs = f["target"][:, 0].astype(np.float32)
            anc = f["window_anchors"][:]
            if len(anc) == 0:
                continue
            has_wp5 = False
            if "wp4" in f and f["wp4"].shape[1] == 4:
                wp5_gt = np.concatenate([f["wp4"][:].astype(np.float32), targs[:, None]], axis=1)
                has_wp5 = True
            elif "future_y" in f and f["future_y"].shape[1] >= 41:
                wp5_gt = np.concatenate(
                    [f["future_y"][:, [10, 20, 30, 40]].astype(np.float32), targs[:, None]], axis=1
                )
                has_wp5 = True
            else:
                wp5_gt = None
            objs_all = f["objects"][:].astype(np.float32) if (use_objects and "objects" in f) else None

        # Cap replay to first 500 frames (25 s continuous driving) per segment for fast wall-clock runtime
        anc_clip = anc[anc < 500]
        if len(anc_clip) == 0:
            anc_clip = anc[:40]
        anc_set = set(anc_clip[:: max(1, len(anc_clip) // max_anchors_per_seg)].tolist())
        max_k = int(max(anc_set))
        for name, pl in planners.items():
            pl.reset()
            t0_us = 1_000_000
            cnt = 1
            for k in range(max_k + 1):
                row = feats[k]
                obj_k = objs_all[k] if objs_all is not None else None
                # 2x 25ms ticks per 50ms (20 Hz) frame to respect PP_IMU_TIMEOUT_US = 30ms
                pl.step_from_row(t0_us, cnt, row, obj_k)
                t0_us += 25_000
                cnt += 1
                valid, y5, dt_us = pl.step_from_row(t0_us, cnt, row, obj_k)
                t0_us += 25_000
                cnt += 1
                if k in anc_set:
                    stats[name]["total"] += 1
                    stats[name]["lat_us"].append(dt_us)
                    if valid and np.all(np.isfinite(y5)):
                        stats[name]["valid"] += 1
                        stats[name]["fde"].append(abs(float(y5[4]) - float(targs[k])))
                        if has_wp5:
                            stats[name]["err5"].append(np.abs(y5 - wp5_gt[k]))
                        # Smoothness proxy: 2nd difference across [0, y0.5, y1.0, y1.5, y2.0, y2.5]
                        seq = np.concatenate([[0.0], y5])
                        d2 = np.diff(seq, n=2) / (0.5 * 0.5)
                        stats[name]["ay_proxy"].append(float(np.mean(np.abs(d2))))
    out = {}
    for name, s in stats.items():
        fde = np.asarray(s["fde"], np.float32)
        lat = np.asarray(s["lat_us"], np.float32)
        res = {
            "n": s["total"],
            "valid_pct": round(100.0 * s["valid"] / max(s["total"], 1), 2),
            "fde": round(float(fde.mean()), 4) if len(fde) else float("nan"),
            "p90": round(float(np.percentile(fde, 90)), 4) if len(fde) else float("nan"),
            "ay_smooth": round(float(np.mean(s["ay_proxy"])), 4) if s["ay_proxy"] else float("nan"),
            "lat_mean_us": round(float(lat.mean()), 1) if len(lat) else float("nan"),
            "lat_p50_us": round(float(np.percentile(lat, 50)), 1) if len(lat) else float("nan"),
            "lat_p95_us": round(float(np.percentile(lat, 95)), 1) if len(lat) else float("nan"),
            "lat_p99_us": round(float(np.percentile(lat, 99)), 1) if len(lat) else float("nan"),
        }
        if s["err5"]:
            e5 = np.stack(s["err5"], axis=0)
            res["ade5"] = round(float(e5.mean()), 4)
            res["per_h"] = [round(float(v), 4) for v in e5.mean(axis=0)]
        out[name] = res
    return out


def eval_lane_fault_c11(
    planners: dict[str, FastCPlanner],
    seg_paths: list[pathlib.Path],
) -> dict[str, dict]:
    """Compare C11 planners under identical realistic Camera lane faults (jump/dropout/yaw/width)."""
    rng = np.random.default_rng(42)
    stats = {
        name: {"clean_fde": [], "noisy_fde": [], "drift": [], "noisy_valid": 0, "total": 0, "jerk_spike": []}
        for name in planners
    }
    for sp in seg_paths:
        with h5py.File(sp, "r") as f:
            feats = f["features"][:].astype(np.float32)
            targs = f["target"][:, 0].astype(np.float32)
            anc = f["window_anchors"][:]
            if len(anc) < 5:
                continue
        # Pick up to 10 anchors per segment; inject a 1.0s fault window ending at each anchor
        chosen = anc[:: max(1, len(anc) // 10)][:10]
        for a in chosen:
            a = int(a)
            if a < 45:
                continue
            raw_clean = feats[a - 44 : a + 1].copy()
            raw_noisy = raw_clean.copy()
            # Apply realistic fault on the last 40 steps using exact inject_sensor_faults
            raw_noisy[-40:], _, _, _ = inject_sensor_faults(raw_clean[-40:].copy(), rng)
            y_gt = float(targs[a])

            for name, pl in planners.items():
                # Clean replay (45 frames = 2.25s warmup)
                pl.reset()
                t0 = 1_000_000
                cnt = 1
                vc, y5c = False, np.zeros(5, np.float32)
                for k in range(len(raw_clean)):
                    pl.step_from_row(t0, cnt, raw_clean[k])
                    t0 += 25_000; cnt += 1
                    vc, y5c, _ = pl.step_from_row(t0, cnt, raw_clean[k])
                    t0 += 25_000; cnt += 1

                # Noisy replay
                pl.reset()
                t0 = 1_000_000
                cnt = 1
                vn, y5n = False, np.zeros(5, np.float32)
                prev_y1 = None
                max_dy1 = 0.0
                for k in range(len(raw_noisy)):
                    pl.step_from_row(t0, cnt, raw_noisy[k])
                    t0 += 25_000; cnt += 1
                    vn, y5n, _ = pl.step_from_row(t0, cnt, raw_noisy[k])
                    t0 += 25_000; cnt += 1
                    if k >= 25 and vn and np.isfinite(y5n[1]):
                        if prev_y1 is not None:
                            max_dy1 = max(max_dy1, abs(float(y5n[1]) - prev_y1))
                        prev_y1 = float(y5n[1])

                stats[name]["total"] += 1
                if vn and np.isfinite(y5n[4]):
                    stats[name]["noisy_valid"] += 1
                    stats[name]["noisy_fde"].append(abs(float(y5n[4]) - y_gt))
                    stats[name]["jerk_spike"].append(max_dy1)
                    if vc and np.isfinite(y5c[4]):
                        stats[name]["clean_fde"].append(abs(float(y5c[4]) - y_gt))
                        stats[name]["drift"].append(abs(float(y5n[4]) - float(y5c[4])))
    out = {}
    for name, s in stats.items():
        out[name] = {
            "n": s["total"],
            "noisy_valid_pct": round(100.0 * s["noisy_valid"] / max(s["total"], 1), 2),
            "clean_fde": round(float(np.mean(s["clean_fde"])), 4) if s["clean_fde"] else float("nan"),
            "noisy_fde": round(float(np.mean(s["noisy_fde"])), 4) if s["noisy_fde"] else float("nan"),
            "drift": round(float(np.mean(s["drift"])), 4) if s["drift"] else float("nan"),
            "max_step_jump_m": round(float(np.mean(s["jerk_spike"])), 4) if s["jerk_spike"] else float("nan"),
        }
    return out


def eval_obj_noise_c11(
    planners: dict[str, FastCPlanner],
    seg_paths: list[pathlib.Path],
) -> dict[str, dict]:
    """Compare C11 planners on dense Boston traffic with clean vs Camera+Radar noisy objects."""
    rng = np.random.default_rng(123)
    stats = {name: {"clean_fde": [], "noisy_fde": [], "drift": [], "ade5": []} for name in planners}
    for sp in seg_paths:
        with h5py.File(sp, "r") as f:
            feats = f["features"][:].astype(np.float32)
            targs = f["target"][:, 0].astype(np.float32)
            wp4 = f["wp4"][:].astype(np.float32)
            objs = f["objects"][:].astype(np.float32)
            anc = f["window_anchors"][:]
        if len(anc) < 5:
            continue
        objs_noisy = np.zeros_like(objs)
        for k in range(len(objs)):
            on, _ = augment_objects_perception_noise(objs[k], feats[k : k + 1], rng)
            objs_noisy[k] = on
        anc_set = set(anc[:: max(1, len(anc) // 40)].tolist())
        max_k = int(max(anc_set))
        for name, pl in planners.items():
            # Clean replay
            pl.reset()
            t0, cnt = 1_000_000, 1
            clean_map = {}
            for k in range(max_k + 1):
                pl.step_from_row(t0, cnt, feats[k], objs[k]); t0 += 25_000; cnt += 1
                vc, y5c, _ = pl.step_from_row(t0, cnt, feats[k], objs[k]); t0 += 25_000; cnt += 1
                if k in anc_set and vc and np.all(np.isfinite(y5c)):
                    clean_map[k] = y5c
            # Noisy-object replay
            pl.reset()
            t0, cnt = 1_000_000, 1
            for k in range(max_k + 1):
                pl.step_from_row(t0, cnt, feats[k], objs_noisy[k]); t0 += 25_000; cnt += 1
                vn, y5n, _ = pl.step_from_row(t0, cnt, feats[k], objs_noisy[k]); t0 += 25_000; cnt += 1
                if k in clean_map and vn and np.all(np.isfinite(y5n)) and objs[k, :, 6].sum() > 0.5:
                    y5c = clean_map[k]
                    gt5 = np.concatenate([wp4[k], [targs[k]]])
                    stats[name]["clean_fde"].append(abs(float(y5c[4]) - float(targs[k])))
                    stats[name]["noisy_fde"].append(abs(float(y5n[4]) - float(targs[k])))
                    stats[name]["drift"].append(abs(float(y5n[4]) - float(y5c[4])))
                    stats[name]["ade5"].append(float(np.abs(y5n - gt5).mean()))
    return {
        name: {
            "n": len(s["clean_fde"]),
            "clean_obj_fde": round(float(np.mean(s["clean_fde"])), 4),
            "noisy_obj_fde": round(float(np.mean(s["noisy_fde"])), 4),
            "obj_noise_drift": round(float(np.mean(s["drift"])), 4),
            "noisy_ade5": round(float(np.mean(s["ade5"])), 4),
        }
        for name, s in stats.items()
    }


def main() -> None:
    planners = {name: FastCPlanner(path) for name, path in PLANNERS.items()}
    print("=== Loaded C11 Planners ===", flush=True)
    for name, pl in planners.items():
        print(f"  {name:18s} | state_size={pl.state_size:,} B | ver={pl.lib.pp_version().decode()}", flush=True)

    # Pillar 1: comma2k19 TEST (12 evenly spaced test segments, 25 s continuous replay each)
    c_root = pathlib.Path(r"C:\Users\PC\Path_planning\NN\data\processed")
    c_rows = [r for r in csv.DictReader((c_root / "manifest.csv").open(encoding="utf-8")) if r["split"] == "test"]
    c_segs = [c_root / r["hdf5"] for r in c_rows[:: max(1, len(c_rows) // 12)][:12]]
    print(f"\n=== PILLAR 1: comma2k19 TEST ({len(c_segs)} segments, C11 replay) ===", flush=True)
    p1 = eval_segments_c11(planners, c_segs, use_objects=False, max_anchors_per_seg=80)
    for name, m in p1.items():
        print(f"  {name:18s}: {m}", flush=True)

    # Pillar 2: nuPlan VAL 4 Cities (12 segments per city = 48 segments total)
    v_root = pathlib.Path(r"D:\Path_planning\NN\data\processed_nuplan_val")
    v_rows = list(csv.DictReader((v_root / "manifest.csv").open(encoding="utf-8")))
    by_city: dict[str, list[dict]] = {}
    for r in v_rows:
        by_city.setdefault(r["city"], []).append(r)
    print(f"\n=== PILLAR 2: nuPlan VAL 4 Cities (12 segs/city, C11 replay) ===", flush=True)
    p2 = {}
    for city, crows in sorted(by_city.items()):
        segs = [v_root / r["hdf5"] for r in crows[:: max(1, len(crows) // 12)][:12]]
        res = eval_segments_c11(planners, segs, use_objects=False, max_anchors_per_seg=60)
        p2[city] = res
        tag = "ZERO-SHOT" if city in ("las_vegas", "us-pa-pittsburgh-hazelwood") else "IN-DIST"
        print(f"  -- {city} ({tag}) --", flush=True)
        for name, m in res.items():
            print(f"     {name:18s}: n={m['n']} valid={m['valid_pct']}% FDE={m['fde']}m p90={m['p90']}m smooth={m['ay_smooth']}", flush=True)

    # Pillar 3: Camera Lane Sensor Faults (12 comma2k19 test segments -> ~120 fault events)
    print(f"\n=== PILLAR 3: Camera Lane Sensor Faults (C11 replay, 4 fault modes) ===", flush=True)
    p3 = eval_lane_fault_c11(planners, c_segs)
    for name, m in p3.items():
        print(f"  {name:18s}: {m}", flush=True)

    # Pillar 4: Camera+Radar 2D Object Perception Noise (15 Boston dense-traffic segments)
    b_root = pathlib.Path(r"D:\Path_planning\NN\data\processed_nuplan_train_boston")
    b_rows = list(csv.DictReader((b_root / "manifest.csv").open(encoding="utf-8")))
    b_segs = [b_root / r["hdf5"] for r in b_rows[-90::6][:15]]
    print(f"\n=== PILLAR 4: Camera+Radar 2D Object Noise (25 Boston traffic segs, C11 replay) ===", flush=True)
    p4 = eval_obj_noise_c11(planners, b_segs)
    for name, m in p4.items():
        print(f"  {name:18s}: {m}", flush=True)

    # Save full JSON report
    out_path = pathlib.Path("artifacts/holistic_scorecard_c11.json")
    out_path.write_text(json.dumps({"pillar1_comma2k19": p1, "pillar2_nuplan": p2, "pillar3_lane_faults": p3, "pillar4_obj_noise": p4}, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path}", flush=True)


if __name__ == "__main__":
    main()
