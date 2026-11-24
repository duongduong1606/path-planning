"""DAgger dataset extraction: Student TCN drives closed-loop while HFSM v27 teacher labels corrections."""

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
from prepare_benchmark_teacher import _compute_actor_clearances

DEFAULT_MANIFEST = BENCH_ROOT / "build" / "concrete" / "regression-c-v9" / "manifest.json"
DEFAULT_TEACHER_LIB = BENCH_ROOT / "build" / "planner_win" / "libpp_hfsm_v27.dll"
DEFAULT_STUDENT_LIB = BENCH_ROOT / "build" / "planner_win" / "libpp_hfsm_tcn_v3_pure_raw.dll"

# Focus DAgger on ALL hard families where standalone TCN needs to master curves, trucks, and sensor faults.
DAGGER_LIMITS: dict[str, int] = {
    "S14": 70,   # ALL S14 including all S14-e (130 km/h R171 S-bend)
    "F08": 24,   # ALL F08 (IMU yaw bias + lane faults)
    "G01": 12,   # ALL G01 (combined stress)
    "S3b": 60,   # ALL S3b (narrow lane + trucks, including S3b-a and S3b-c)
    "S1b": 24,   # Sharp curves
    "S1": 42,    # Curves S1a..S1g (all S1-g included)
    "F01": 12,   # Latency/drop faults
    "F02": 12,   # Noise/dropout faults
    "F03": 16,   # IMU yaw faults
    "F04": 24,   # Latency/drop on curves (F04-a/b/d)
    "F06": 16,   # Lane bias/shape faults
    "F17": 24,   # Combined faults (F17-b)
    "F20": 20,   # Sensor faults (F20-d)
    "F21": 24,   # Sensor faults (F21-d)
    "S12": 12,   # Recentering / override recovery
}


def _extract_top4_objects_py(obj_msg, v_ego: float) -> np.ndarray:
    objs4 = np.zeros((4, 7), dtype=np.float32)
    if obj_msg is None or not getattr(obj_msg.header, "valid", False):
        return objs4
    cands: list[tuple[float, list[float]]] = []
    for o in getattr(obj_msg, "objects", []):
        if getattr(o, "existence_probability", 0.0) < 0.5:
            continue
        ox, oy = float(o.x), float(o.y)
        ow, ol = float(o.width), float(o.length)
        if not all(math.isfinite(val) for val in (ox, oy, ow, ol)):
            continue
        if ox < -25.0 or ox > 60.0 or abs(oy) > 10.0:
            continue
        ovx = float(o.vx) if math.isfinite(float(o.vx)) else v_ego
        ovy = float(o.vy) if math.isfinite(float(o.vy)) else 0.0
        cands.append((
            ox * ox + oy * oy,
            [
                float(np.clip(ox / 30.0, -2.0, 2.5)),
                float(np.clip(oy / 5.0, -2.5, 2.5)),
                float(np.clip((ovx - v_ego) / 15.0, -3.0, 3.0)),
                float(np.clip(ovy / 5.0, -2.5, 2.5)),
                float(np.clip(max(ol, 1.0) / 10.0, 0.0, 2.5)),
                float(np.clip(max(ow, 0.5) / 3.0, 0.0, 2.0)),
                1.0,
            ],
        ))
    if cands:
        cands.sort(key=lambda item: item[0])
        for k, (_, feat) in enumerate(cands[:4]):
            objs4[k] = feat
    return objs4


def _select_dagger_cases(manifest: dict) -> list[dict]:
    by_fam: dict[str, list[dict]] = {}
    for case in manifest["cases"]:
        fam = case["family"]
        if fam not in DAGGER_LIMITS:
            continue
        cid = case["id"]
        if fam.startswith("F") and ("S4" in cid or "S5" in cid or "elk" in cid.lower() or "lka" in cid.lower()):
            continue
        if fam == "G01" and "S4" in cid:
            continue
        by_fam.setdefault(fam, []).append(case)

    selected: list[dict] = []
    for fam, limit in DAGGER_LIMITS.items():
        pool = by_fam.get(fam, [])
        if not pool:
            continue
        if len(pool) <= limit:
            selected.extend(pool)
        else:
            idx = np.linspace(0, len(pool) - 1, limit, dtype=int)
            selected.extend(pool[int(i)] for i in dict.fromkeys(idx))
    return selected


def _extract_dagger_case(
    case: dict,
    manifest_dir: Path,
    student_lib: Path,
    teacher_lib: Path,
    mode: str,
    stride: int,
) -> dict | None:
    """Run one SIL case in 'student' (DAgger) or 'teacher' mode; always label with teacher."""
    from adapters.sil.sil_planner import PlannerLibrary
    from eval import loader
    from interfaces import ActiveFunction
    from sim.harness import Harness

    config = PipelineConfig()
    student_factory = PlannerLibrary(student_lib)
    teacher_factory = PlannerLibrary(teacher_lib)
    records: list[dict] = []

    class _DAggerPlanner:
        def __init__(self, student, teacher, vehicle_width: float):
            self._student = student
            self._teacher = teacher
            self._vehicle_width = vehicle_width
            self._step_idx = 0

        @property
        def init_result(self):
            return self._student.init_result if mode == "student" else self._teacher.init_result

        def step(self, inputs, ego_motion):
            teacher_out = self._teacher.step(inputs, ego_motion)
            if mode == "student":
                drive_out = self._student.step(inputs, ego_motion)
            else:
                drive_out = teacher_out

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
                objs4 = _extract_top4_objects_py(obj_msg, v)

                is_hwa = (
                    teacher_out.path_status is not None
                    and teacher_out.trajectory is not None
                    and teacher_out.path_status.path_valid
                    and teacher_out.path_status.active_function == ActiveFunction.HWA
                    and teacher_out.trajectory.header.valid
                    and len(teacher_out.trajectory.points) >= 26
                )
                target_ok = False
                y_T = math.nan
                yd_T = math.nan
                ydd_T = math.nan
                fut_y = None
                if is_hwa:
                    pts = teacher_out.trajectory.points
                    p25 = pts[25]
                    y_val = float(p25.pose.y)
                    yaw_val = float(p25.pose.yaw)
                    v_val = float(p25.longitudinal_velocity_mps)
                    k_val = float(p25.curvature)
                    if all(math.isfinite(val) for val in (y_val, yaw_val, v_val, k_val)) and abs(y_val) < 25.0:
                        y_T = y_val
                        yd_T = v_val * math.sin(yaw_val)
                        ydd_T = (v_val * v_val) * k_val * math.cos(yaw_val)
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
                    "objs4": objs4,
                    "target_ok": target_ok,
                    "y_T": y_T,
                    "yd_T": yd_T,
                    "ydd_T": ydd_T,
                    "fut_y": fut_y,
                })
            self._step_idx += 1
            return drive_out

    class _Factory:
        def __call__(self, vehicle_config):
            return _DAggerPlanner(
                student_factory(vehicle_config),
                teacher_factory(vehicle_config),
                float(vehicle_config.vehicle_width),
            )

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
        "cid": f"{mode}_{case['id']}",
        "family": case["family"],
        "times": times,
        "features": features,
        "context": context,
        "objects": np.stack([r["objs4"] for r in records], axis=0).astype(np.float32),
        "target": target,
        "target_valid": target_valid,
        "future_y": future_y,
        "frame_valid": frame_valid,
        "anchors": np.asarray(anchors, dtype=np.int32),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--student-lib", type=Path, default=DEFAULT_STUDENT_LIB)
    parser.add_argument("--teacher-lib", type=Path, default=DEFAULT_TEACHER_LIB)
    parser.add_argument("--output", type=Path, default=NN_ROOT / "data" / "processed_dagger_v4")
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--only-families", type=str, default="",
                        help="optional comma-separated family filter (e.g. 'S3b,S14,F01,F04,F17,F21')")
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    selected = _select_dagger_cases(manifest)
    if args.only_families.strip():
        keep = {x.strip() for x in args.only_families.split(",") if x.strip()}
        selected = [c for c in selected if c["family"] in keep]
    # Run DAgger (student-driven, teacher-labeled) on all selected cases,
    # PLUS teacher-driven on S14/F08/G01 so optimal S-bend & fault lines are richly represented.
    tasks: list[tuple[dict, str]] = [(c, "student") for c in selected]
    for c in selected:
        if c["family"] in ("S14", "F08", "G01", "F04", "F17", "F20", "F21", "S1", "S3b"):
            tasks.append((c, "teacher"))

    print(f"DAgger extraction: {len(tasks)} rollouts ({len(selected)} student-driven + {len(tasks)-len(selected)} teacher-driven).")
    args.output.mkdir(parents=True, exist_ok=True)

    rows = []
    total_windows = 0
    done = 0
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        futs = {
            pool.submit(_extract_dagger_case, c, args.manifest.parent, args.student_lib, args.teacher_lib, mode, args.stride): (c, mode)
            for c, mode in tasks
        }
        for fut in as_completed(futs):
            done += 1
            c, mode = futs[fut]
            try:
                res = fut.result()
            except Exception as exc:
                print(f"[{done}/{len(tasks)}] {mode}_{c['id']}: ERROR {exc}")
                continue
            if res is None:
                continue
            rel = f"dagger/{res['family']}/{res['cid']}.h5"
            out_path = args.output / rel
            out_path.parent.mkdir(parents=True, exist_ok=True)
            with h5py.File(out_path, "w") as f:
                f.create_dataset("timestamps", data=res["times"], compression="gzip", shuffle=True)
                f.create_dataset("features", data=res["features"], compression="gzip", shuffle=True)
                f.create_dataset("context", data=res["context"], compression="gzip", shuffle=True)
                f.create_dataset("objects", data=res["objects"], compression="gzip", shuffle=True)
                f.create_dataset("target", data=res["target"], compression="gzip", shuffle=True)
                f.create_dataset("target_valid", data=res["target_valid"], compression="gzip", shuffle=True)
                f.create_dataset("future_y", data=res["future_y"], compression="gzip", shuffle=True)
                f.create_dataset("frame_valid", data=res["frame_valid"], compression="gzip", shuffle=True)
                f.create_dataset("window_anchors", data=res["anchors"], compression="gzip", shuffle=True)
                f.create_dataset("manual_window_anchors", data=res["anchors"], compression="gzip", shuffle=True)
                f.attrs["route"] = f"dagger_{res['cid']}"
                f.attrs["split"] = "train"
                f.attrs["feature_names"] = json.dumps(FEATURE_NAMES)
                f.attrs["target_names"] = json.dumps(TARGET_NAMES)
            n_win = int(len(res["anchors"]))
            total_windows += n_win
            rows.append({
                "hdf5": rel,
                "chunk": f"DAGGER_{res['family']}",
                "route": f"dagger_{res['cid']}",
                "segment": res["cid"],
                "split": "train",
                "frames": len(res["times"]),
                "valid_windows": n_win,
                "manual_windows": n_win,
            })
            if done % 30 == 0 or done == len(tasks):
                print(f"[{done}/{len(tasks)}] collected {len(rows)} segments, {total_windows} windows")

    rows.sort(key=lambda r: r["segment"])
    with (args.output / "manifest.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"Done: {len(rows)} DAgger segments, {total_windows} windows -> {args.output}")


if __name__ == "__main__":
    main()
