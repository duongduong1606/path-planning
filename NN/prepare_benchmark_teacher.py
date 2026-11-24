"""Extract 20 Hz left-positive HDF5 teacher dataset from HFSM v27 C planner on SIL benchmark."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from dataclasses import replace
import json
import math
from pathlib import Path
import sys

import h5py
import numpy as np

NN_ROOT = Path(__file__).resolve().parent
BENCH_ROOT = Path(r"C:\Users\PC\Path_planning\Path-planning-for-the-L2-lateral-feature")
SHIM_ROOT = NN_ROOT / "scratch" / "win_shim"
for p in (str(SHIM_ROOT), str(BENCH_ROOT), str(NN_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from pipeline_config import FEATURE_NAMES, TARGET_NAMES, PipelineConfig
from preprocessing import causal_rate, complete_lane_series

DEFAULT_MANIFEST = BENCH_ROOT / "build" / "concrete" / "regression-c-v9" / "manifest.json"
DEFAULT_TEACHER_LIB = BENCH_ROOT / "build" / "planner_win" / "libpp_hfsm_v27.dll"

# Priority families (hard HWA curves, narrow-lane trucks, and sensor/lane faults)
PRIORITY_LIMITS: dict[str, int] = {
    "S1": 14,
    "S1b": 16,
    "S2": 8,
    "S3": 12,
    "S3b": 16,
    "S6b": 8,
    "S12": 10,
    "S14": 18,
    "S19": 7,
    "G01": 12,
    "F01": 10,
    "F02": 10,
    "F03": 14,
    "F04": 6,
    "F05": 6,
    "F06": 14,
    "F07": 6,
    "F08": 16,
    "F10": 6,
    "F11": 6,
    "F12": 6,
    "F14": 6,
    "F15": 6,
    "F16": 6,
    "F17": 12,
    "F19": 6,
    "F20": 6,
    "F21": 8,
    "F22": 8,
    "F23": 6,
}


def _select_cases(manifest: dict, max_total: int) -> list[dict]:
    """Select diverse HWA-relevant cases stratified across families and vehicle profiles."""
    by_fam: dict[str, list[dict]] = {}
    for case in manifest["cases"]:
        fam = case["family"]
        if fam not in PRIORITY_LIMITS:
            continue
        cid = case["id"]
        # For fault families, prefer S1a/S1c/S1b HWA hosts over LKA/ELK-only hosts
        if fam.startswith("F") and ("S4" in cid or "S5" in cid or "elk" in cid.lower() or "lka" in cid.lower()):
            continue
        by_fam.setdefault(fam, []).append(case)

    selected: list[dict] = []
    for fam, limit in PRIORITY_LIMITS.items():
        pool = by_fam.get(fam, [])
        if not pool:
            continue
        if len(pool) <= limit:
            chosen = pool
        else:
            idx = np.linspace(0, len(pool) - 1, limit, dtype=int)
            chosen = [pool[int(i)] for i in dict.fromkeys(idx)]
        selected.extend(chosen)
    if max_total > 0 and len(selected) > max_total:
        selected = selected[:max_total]
    return selected


def _compute_actor_clearances(obj_list, vehicle_width: float) -> tuple[float, float, float]:
    """Match C11 compute_actor_clearances and approximate T8 truck nudge target."""
    min_l = 5.0
    min_r = 5.0
    nudge = 0.0
    if obj_list is not None and obj_list.header.valid:
        half_ego = 0.5 * vehicle_width
        n = min(int(obj_list.num_objects), len(obj_list.objects))
        for i in range(n):
            o = obj_list.objects[i]
            if o.existence_probability < 0.5:
                continue
            if not (math.isfinite(o.x) and math.isfinite(o.y) and math.isfinite(o.width)):
                continue
            if o.x < -10.0 or o.x > 60.0:
                continue
            half_o = 0.5 * max(float(o.width), 0.5)
            if o.y > 0.0:
                gap = max(0.0, float(o.y) - half_o - half_ego)
                if gap < min_l:
                    min_l = gap
            elif o.y < 0.0:
                gap = max(0.0, -float(o.y) - half_o - half_ego)
                if gap < min_r:
                    min_r = gap
        if min_l < 1.2 and min_r > min_l + 0.2:
            nudge = -min(0.30, 0.5 * (1.2 - min_l))
        elif min_r < 1.2 and min_l > min_r + 0.2:
            nudge = min(0.30, 0.5 * (1.2 - min_r))
    return min_l, min_r, nudge


def _extract_one_case(case: dict, manifest_dir: Path, lib_path: Path, stride: int) -> dict | None:
    """Run one concrete SIL case with HFSM v27 teacher and return 20 Hz segment dict."""
    from adapters.sil.sil_planner import PlannerLibrary
    from eval import loader
    from interfaces import ActiveFunction
    from sim.harness import Harness

    config = PipelineConfig()
    base_factory = PlannerLibrary(lib_path)
    records: list[dict] = []

    class _RecordingPlanner:
        def __init__(self, inner, vehicle_width: float):
            self._inner = inner
            self._vehicle_width = vehicle_width
            self._step_idx = 0

        @property
        def init_result(self):
            return self._inner.init_result

        def step(self, inputs, ego_motion):
            out = self._inner.step(inputs, ego_motion)
            # Subsample 40 Hz -> 20 Hz (take even steps)
            if (self._step_idx % 2) == 0:
                t_s = float(inputs.t0_us) * 1e-6
                lm = inputs.lane_model.message if inputs.lane_model is not None else None
                left_poly = None
                right_poly = None
                lconf = 0.0
                rconf = 0.0
                if lm is not None and lm.header.valid and len(lm.lines) >= 3:
                    l_line = lm.lines[1]
                    r_line = lm.lines[2]
                    if (
                        l_line.confidence >= 0.3
                        and all(math.isfinite(v) for v in (l_line.c0, l_line.c1, l_line.c2, l_line.c3))
                        and abs(l_line.c0) < 6.0
                    ):
                        left_poly = (float(l_line.c0), float(l_line.c1), float(l_line.c2), float(l_line.c3))
                        lconf = float(l_line.confidence)
                    if (
                        r_line.confidence >= 0.3
                        and all(math.isfinite(v) for v in (r_line.c0, r_line.c1, r_line.c2, r_line.c3))
                        and abs(r_line.c0) < 6.0
                    ):
                        right_poly = (float(r_line.c0), float(r_line.c1), float(r_line.c2), float(r_line.c3))
                        rconf = float(r_line.confidence)

                v = float(inputs.speed.message.speed_mps) if (inputs.speed is not None and inputs.speed.message.header.valid and math.isfinite(inputs.speed.message.speed_mps)) else 0.0
                yaw_r = float(inputs.imu.message.yaw_rate_rps) if (inputs.imu is not None and inputs.imu.message.header.valid and math.isfinite(inputs.imu.message.yaw_rate_rps)) else 0.0
                ay = float(inputs.imu.message.accel_y_mps2) if (inputs.imu is not None and inputs.imu.message.header.valid and math.isfinite(inputs.imu.message.accel_y_mps2)) else 0.0
                swa = float(inputs.steering.message.steering_wheel_angle_rad) if (inputs.steering is not None and inputs.steering.message.header.valid and math.isfinite(inputs.steering.message.steering_wheel_angle_rad)) else 0.0
                swr = float(inputs.steering.message.steering_wheel_rate_rps) if (inputs.steering is not None and inputs.steering.message.header.valid and math.isfinite(inputs.steering.message.steering_wheel_rate_rps)) else 0.0

                obj_msg = inputs.object_list.message if inputs.object_list is not None else None
                min_l, min_r, nudge = _compute_actor_clearances(obj_msg, self._vehicle_width)

                # Teacher target from planned trajectory at T = 2.5 s (index 25 of 0.1 s grid)
                is_hwa = (
                    out.path_status is not None
                    and out.trajectory is not None
                    and out.path_status.path_valid
                    and out.path_status.active_function == ActiveFunction.HWA
                    and out.trajectory.header.valid
                    and len(out.trajectory.points) >= 26
                )
                target_ok = False
                y_T = math.nan
                yd_T = math.nan
                ydd_T = math.nan
                fut_y = None
                if is_hwa:
                    pts = out.trajectory.points
                    p25 = pts[25]
                    y_val = float(p25.pose.y)
                    yaw_val = float(p25.pose.yaw)
                    v_val = float(p25.longitudinal_velocity_mps)
                    k_val = float(p25.curvature)
                    if all(math.isfinite(val) for val in (y_val, yaw_val, v_val, k_val)) and abs(y_val) < 25.0:
                        y_T = y_val
                        yd_T = v_val * math.sin(yaw_val)
                        ydd_T = (v_val * v_val) * k_val * math.cos(yaw_val)
                        # Interpolate 26 points (0..2.5s @ 0.1s) -> 51 points (0..2.5s @ 0.05s)
                        y_01 = np.array([float(pts[k].pose.y) for k in range(26)], dtype=np.float64)
                        if np.all(np.isfinite(y_01)):
                            t_01 = np.linspace(0.0, 2.5, 26)
                            t_005 = np.linspace(0.0, 2.5, 51)
                            fut_y = np.interp(t_005, t_01, y_01)
                            target_ok = True

                records.append({
                    "t": t_s,
                    "left": left_poly,
                    "right": right_poly,
                    "lconf": lconf,
                    "rconf": rconf,
                    "v": v,
                    "yaw_r": yaw_r,
                    "ay": ay,
                    "swa": swa,
                    "swr": swr,
                    "min_l": min_l,
                    "min_r": min_r,
                    "nudge": nudge,
                    "target_ok": target_ok,
                    "y_T": y_T,
                    "yd_T": yd_T,
                    "ydd_T": ydd_T,
                    "fut_y": fut_y,
                })
            self._step_idx += 1
            return out

    class _Factory:
        def __call__(self, vehicle_config):
            inner = base_factory(vehicle_config)
            return _RecordingPlanner(inner, float(vehicle_config.vehicle_width))

    scenario = replace(loader.load_file(manifest_dir / case["file"]), name=case["id"])
    Harness(scenario, _Factory(), seed=1).run()

    n = len(records)
    if n < config.history_steps + 5:
        return None

    times = np.array([r["t"] for r in records], dtype=np.float64)
    left_raw = np.full((n, 4), np.nan, dtype=np.float32)
    right_raw = np.full((n, 4), np.nan, dtype=np.float32)
    lconf = np.zeros(n, dtype=np.float32)
    rconf = np.zeros(n, dtype=np.float32)
    for i, r in enumerate(records):
        if r["left"] is not None:
            left_raw[i] = r["left"]
            lconf[i] = r["lconf"]
        if r["right"] is not None:
            right_raw[i] = r["right"]
            rconf[i] = r["rconf"]

    ls = complete_lane_series(left_raw, right_raw, lconf, rconf, config)
    left_comp = ls.left.astype(np.float32)
    right_comp = ls.right.astype(np.float32)
    lconf_c = ls.left_confidence.astype(np.float32)
    rconf_c = ls.right_confidence.astype(np.float32)
    validity = ls.validity.astype(np.float32)

    speed = np.array([r["v"] for r in records], dtype=np.float32)
    yaw_r = np.array([r["yaw_r"] for r in records], dtype=np.float32)
    ay = np.array([r["ay"] for r in records], dtype=np.float32)
    swa = np.array([r["swa"] for r in records], dtype=np.float32)
    swr = np.array([r["swr"] for r in records], dtype=np.float32)
    if np.all(swr == 0.0):
        swr = causal_rate(swa.astype(np.float64), times).astype(np.float32)

    features = np.zeros((n, 16), dtype=np.float32)
    features[:, 0:4] = left_comp
    features[:, 4:8] = right_comp
    features[:, 8] = lconf_c
    features[:, 9] = rconf_c
    features[:, 10] = speed
    features[:, 11] = yaw_r
    features[:, 12] = ay
    features[:, 13] = swa
    features[:, 14] = swr
    features[:, 15] = validity

    context = np.zeros((n, 4), dtype=np.float32)
    context[:, 0] = 0.0
    context[:, 1] = np.array([r["nudge"] for r in records], dtype=np.float32)
    context[:, 2] = np.array([r["min_l"] for r in records], dtype=np.float32)
    context[:, 3] = np.array([r["min_r"] for r in records], dtype=np.float32)

    target = np.full((n, 3), np.nan, dtype=np.float32)
    target_valid = np.zeros(n, dtype=bool)
    future_y = np.full((n, config.horizon_steps + 1), np.nan, dtype=np.float32)
    for i, r in enumerate(records):
        if r["target_ok"]:
            target[i] = [r["y_T"], r["yd_T"], r["ydd_T"]]
            target_valid[i] = True
            future_y[i] = r["fut_y"].astype(np.float32)

    frame_valid = np.all(np.isfinite(features), axis=1) & (validity > 0.0) & (speed >= 1.0)
    anchors = []
    for t in range(config.history_steps - 1, n, stride):
        if not target_valid[t]:
            continue
        if np.all(frame_valid[t - config.history_steps + 1 : t + 1]):
            anchors.append(t)

    if not anchors:
        return None
    return {
        "cid": case["id"],
        "family": case["family"],
        "times": times,
        "features": features,
        "context": context,
        "target": target,
        "target_valid": target_valid,
        "future_y": future_y,
        "frame_valid": frame_valid,
        "anchors": np.asarray(anchors, dtype=np.int32),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--teacher-lib", type=Path, default=DEFAULT_TEACHER_LIB)
    parser.add_argument("--output", type=Path, default=NN_ROOT / "data" / "processed_hfsm_v27")
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--max-cases", type=int, default=0)
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    selected = _select_cases(manifest, args.max_cases)
    print(f"Selected {len(selected)} HWA/fault benchmark cases for HFSM v27 teacher extraction.")
    args.output.mkdir(parents=True, exist_ok=True)

    rows = []
    total_windows = 0
    done = 0
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        futs = {
            pool.submit(_extract_one_case, c, args.manifest.parent, args.teacher_lib, args.stride): c
            for c in selected
        }
        for fut in as_completed(futs):
            done += 1
            c = futs[fut]
            try:
                res = fut.result()
            except Exception as exc:
                print(f"[{done}/{len(selected)}] {c['id']}: ERROR {exc}")
                continue
            if res is None:
                continue
            rel = f"hfsm_v27/{res['family']}/{res['cid']}.h5"
            out_path = args.output / rel
            out_path.parent.mkdir(parents=True, exist_ok=True)
            with h5py.File(out_path, "w") as f:
                f.create_dataset("timestamps", data=res["times"], compression="gzip", shuffle=True)
                f.create_dataset("features", data=res["features"], compression="gzip", shuffle=True)
                f.create_dataset("context", data=res["context"], compression="gzip", shuffle=True)
                f.create_dataset("target", data=res["target"], compression="gzip", shuffle=True)
                f.create_dataset("target_valid", data=res["target_valid"], compression="gzip", shuffle=True)
                f.create_dataset("future_y", data=res["future_y"], compression="gzip", shuffle=True)
                f.create_dataset("frame_valid", data=res["frame_valid"], compression="gzip", shuffle=True)
                f.create_dataset("window_anchors", data=res["anchors"], compression="gzip", shuffle=True)
                f.create_dataset("manual_window_anchors", data=res["anchors"], compression="gzip", shuffle=True)
                f.attrs["route"] = f"v27_{res['cid']}"
                f.attrs["split"] = "train"
                f.attrs["feature_names"] = json.dumps(FEATURE_NAMES)
                f.attrs["target_names"] = json.dumps(TARGET_NAMES)
            n_win = int(len(res["anchors"]))
            total_windows += n_win
            rows.append({
                "hdf5": rel,
                "chunk": f"V27_{res['family']}",
                "route": f"v27_{res['cid']}",
                "segment": res["cid"],
                "split": "train",
                "frames": len(res["times"]),
                "valid_windows": n_win,
                "manual_windows": n_win,
            })
            if done % 20 == 0 or done == len(selected):
                print(f"[{done}/{len(selected)}] collected {len(rows)} segments, {total_windows} windows")

    rows.sort(key=lambda r: r["segment"])
    with (args.output / "manifest.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"Done: {len(rows)} benchmark teacher segments, {total_windows} windows -> {args.output}")


if __name__ == "__main__":
    main()
