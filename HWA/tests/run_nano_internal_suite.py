"""Comprehensive Internal Benchmark Suite for HWA v3-Nano + CILQR.

Phases (selectable via --phases gate scorecard full-sil, default: all):
  1. gate      : RAM, latency (1000 ticks), bit-exact determinism, NaN/Inf stress,
                 mirror-symmetry error, and zero-road-edge bias probe.
  2. scorecard : 5-Pillar Real-World & Fault C11 Scorecard (Nano v3 vs TCN v11).
  3. full-sil  : Full regression-c-v9 SIL suite (all 2,085 runs) for HWA v3-Nano + CILQR.
"""

from __future__ import annotations

import argparse
import csv
import ctypes
import json
import math
import os
import pathlib
import sys
import time
import types
from concurrent.futures import ProcessPoolExecutor

import numpy as np

BENCH = pathlib.Path(r"C:\Users\PC\Path_planning\Path-planning-for-the-L2-lateral-feature")
CILQR_ROOT = pathlib.Path(r"C:\Users\PC\Path_planning\CILQR")
HWA_ROOT = pathlib.Path(r"C:\Users\PC\Path_planning\HWA")

sys.path.insert(0, str(BENCH))
sys.path.insert(0, str(HWA_ROOT))

from eval_holistic_scorecard import (  # noqa: E402
    FastCPlanner,
    eval_lane_fault_c11,
    eval_obj_noise_c11,
    eval_segments_c11,
)

MANIFEST = BENCH / "build" / "concrete" / "regression-c-v9" / "manifest.json"
NANO_DLL = HWA_ROOT / "build" / "planner_win" / "libpp_hwa_nano_v3_cilqr.dll"
NANO_CORE_DLL = HWA_ROOT / "build" / "planner_win" / "libhwa_tcn_core_nano.dll"
V11_DLL = CILQR_ROOT / "build" / "planner_win" / "libpp_tcn_v11_cilqr.dll"
OUT_JSON = HWA_ROOT / "artifacts" / "hwa_v3_nano_internal_comprehensive.json"


def _make_dummy_row(
    d_center: float = 0.0,
    lane_w: float = 3.5,
    c1: float = 0.0,
    c2: float = 0.0,
    v: float = 25.0,
    yr: float = 0.0,
    ay: float = 0.0,
    steer: float = 0.0,
) -> np.ndarray:
    row = np.zeros(16, dtype=np.float32)
    hw = 0.5 * lane_w
    row[0], row[1], row[2], row[3] = hw - d_center, c1, c2, 0.0
    row[4], row[5], row[6], row[7] = -hw - d_center, c1, c2, 0.0
    row[8], row[9] = 1.0, 1.0
    row[10], row[11], row[12], row[13], row[14], row[15] = v, yr, ay, steer, 0.0, 1.0
    return row


def run_embedded_gate() -> dict:
    print("\n=== PHASE 1: Embedded Gate (RAM, Latency, Determinism, Stress, Symmetry, Road-Edge) ===", flush=True)
    pl = FastCPlanner(NANO_DLL)
    ver = pl.lib.pp_version().decode()
    state_bytes = pl.state_size

    # 1) Latency over 1,000 ticks + Determinism check
    rng = np.random.default_rng(12345)
    seq_rows = []
    for k in range(1000):
        c2 = 0.0005 * math.sin(k * 0.02)
        d = 0.08 * math.sin(k * 0.03)
        seq_rows.append(_make_dummy_row(d_center=d, c2=c2, v=24.0 + 3.0 * math.sin(k * 0.01), yr=24.0 * 2.0 * c2, ay=24.0 * 24.0 * 2.0 * c2))

    def _run_seq() -> tuple[list[np.ndarray], list[float], int]:
        pl.reset()
        t0_us = 1_000_000
        ys = []
        lats = []
        non_finite = 0
        for idx, row in enumerate(seq_rows):
            valid, y5, dt_us = pl.step_from_row(t0_us, idx + 1, row)
            t0_us += 25_000
            if idx >= 40:
                lats.append(dt_us)
            ys.append(y5.copy())
            if not np.all(np.isfinite(y5)):
                non_finite += 1
        return ys, lats, non_finite

    ys_a, lats_a, nf_a = _run_seq()
    ys_b, _, nf_b = _run_seq()
    det_max_diff = float(max(np.max(np.abs(a - b)) for a, b in zip(ys_a, ys_b)))
    lat_arr = np.asarray(lats_a, dtype=np.float64)

    # 2) Extreme input NaN/Inf stress (200 ticks with huge/zero/degenerate values)
    pl.reset()
    t0_us = 1_000_000
    stress_non_finite = 0
    for k in range(200):
        row = np.zeros(16, dtype=np.float32)
        row[0] = float(rng.uniform(-5.0, 15.0))
        row[4] = float(rng.uniform(-15.0, 5.0))
        row[1] = row[5] = float(rng.uniform(-0.8, 0.8))
        row[2] = row[6] = float(rng.uniform(-0.05, 0.05))
        row[8] = float(rng.choice([0.0, 0.2, 0.9, 1.0]))
        row[9] = float(rng.choice([0.0, 0.2, 0.9, 1.0]))
        row[10] = float(rng.choice([0.0, 1.0, 15.0, 45.0]))
        row[11] = float(rng.uniform(-1.5, 1.5))
        row[12] = float(rng.uniform(-8.0, 8.0))
        row[13] = float(rng.uniform(-3.0, 3.0))
        row[15] = float(rng.choice([0.0, 1.0]))
        _, y5, _ = pl.step_from_row(t0_us, k + 1, row)
        t0_us += 25_000
        if not np.all(np.isfinite(y5)):
            stress_non_finite += 1

    # 3) Core neural mirror-symmetry & zero-road-edge bias probe
    core = ctypes.CDLL(str(NANO_CORE_DLL))
    core.hwa_tcn_predict_raw.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
    ]
    core.hwa_tcn_predict_raw.restype = None

    def _core_predict(obs_80x34: np.ndarray, objs_80x12x10: np.ndarray) -> np.ndarray:
        obs_c = np.ascontiguousarray(obs_80x34, dtype=np.float32)
        acc_hist = np.ascontiguousarray(objs_80x12x10[:, 8, :], dtype=np.float32)
        recent_objs = np.ascontiguousarray(objs_80x12x10[-7::2, :, :], dtype=np.float32)
        out = np.zeros(30, dtype=np.float32)
        core.hwa_tcn_predict_raw(
            obs_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            acc_hist.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            recent_objs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        return out

    from data_pipeline.schema_hwa import OBS_IDX

    def _make_obs(d: float, c2: float, with_edges: bool) -> np.ndarray:
        obs = np.zeros((80, 34), dtype=np.float32)
        v = 25.0
        kappa = 2.0 * c2
        obs[:, OBS_IDX["left_c0"]] = 1.75 - d
        obs[:, OBS_IDX["left_c2"]] = c2
        obs[:, OBS_IDX["right_c0"]] = -1.75 - d
        obs[:, OBS_IDX["right_c2"]] = c2
        obs[:, OBS_IDX["left_conf"]] = 1.0
        obs[:, OBS_IDX["right_conf"]] = 1.0
        obs[:, OBS_IDX["left_status"]] = 0.0
        obs[:, OBS_IDX["right_status"]] = 0.0
        obs[:, OBS_IDX["measured_lane_width"]] = 3.5
        if with_edges:
            obs[:, OBS_IDX["left_edge_c0"]] = 2.35 - d
            obs[:, OBS_IDX["left_edge_c2"]] = c2
            obs[:, OBS_IDX["left_edge_conf"]] = 1.0
            obs[:, OBS_IDX["right_edge_c0"]] = -2.35 - d
            obs[:, OBS_IDX["right_edge_c2"]] = c2
            obs[:, OBS_IDX["right_edge_conf"]] = 1.0
        obs[:, OBS_IDX["ego_dx"]] = v * 0.025
        obs[:, OBS_IDX["ego_dyaw"]] = v * kappa * 0.025
        obs[:, OBS_IDX["speed_mps"]] = v
        obs[:, OBS_IDX["yaw_rate_rps"]] = v * kappa
        obs[:, OBS_IDX["lat_accel_mps2"]] = v * v * kappa
        obs[:, OBS_IDX["steering_wheel_angle_rad"]] = 15.0 * 2.85 * kappa
        return obs

    zero_objs = np.zeros((80, 12, 10), dtype=np.float32)
    sym_errs = []
    for d_val, c2_val in [(0.0, 0.0), (0.15, 0.0), (0.0, 0.0008), (0.20, -0.0006), (-0.30, 0.0010)]:
        o_pos = _core_predict(_make_obs(d_val, c2_val, True), zero_objs)[:5]
        o_neg = _core_predict(_make_obs(-d_val, -c2_val, True), zero_objs)[:5]
        sym_errs.append(float(np.mean(np.abs(o_pos + o_neg))))

    wp_with_edges = _core_predict(_make_obs(0.0, 0.0, True), zero_objs)[:5]
    wp_no_edges = _core_predict(_make_obs(0.0, 0.0, False), zero_objs)[:5]

    gate = {
        "version": ver,
        "state_size_bytes": state_bytes,
        "state_size_kb": round(state_bytes / 1024.0, 2),
        "ram_under_32kb": state_bytes < 32768,
        "latency_us": {
            "mean": round(float(lat_arr.mean()), 1),
            "p95": round(float(np.percentile(lat_arr, 95)), 1),
            "p99": round(float(np.percentile(lat_arr, 99)), 1),
            "max": round(float(lat_arr.max()), 1),
            "under_1000us_p99": bool(np.percentile(lat_arr, 99) < 1000.0),
        },
        "determinism_max_abs_diff": det_max_diff,
        "bit_exact_deterministic": det_max_diff == 0.0,
        "nominal_non_finite": nf_a + nf_b,
        "extreme_stress_non_finite": stress_non_finite,
        "mirror_symmetry_wp5_mae_m": round(float(np.mean(sym_errs)), 4),
        "mirror_symmetry_wp5_max_m": round(float(np.max(sym_errs)), 4),
        "straight_center_with_edges_wp5": [round(float(x), 4) for x in wp_with_edges],
        "straight_center_no_edges_wp5": [round(float(x), 4) for x in wp_no_edges],
    }
    print(json.dumps(gate, indent=2), flush=True)
    return gate


def run_5pillar_scorecard() -> dict:
    print("\n=== PHASE 2: 5-Pillar Real-World & Fault C11 Scorecard (Nano v3 vs TCN v11) ===", flush=True)
    planners = {
        "TCN v11 + CILQR": FastCPlanner(V11_DLL),
        "HWA Nano v3 + CILQR": FastCPlanner(NANO_DLL),
    }
    meta = {
        name: {"state_size_bytes": pl.state_size, "version": pl.lib.pp_version().decode()}
        for name, pl in planners.items()
    }

    c_root = pathlib.Path(r"C:\Users\PC\Path_planning\NN\data\processed")
    c_rows = [r for r in csv.DictReader((c_root / "manifest.csv").open(encoding="utf-8")) if r["split"] == "test"]
    c_segs = [c_root / r["hdf5"] for r in c_rows[:: max(1, len(c_rows) // 12)][:12]]
    print(f"  Pillar 1: comma2k19 TEST ({len(c_segs)} segs)...", flush=True)
    p1 = eval_segments_c11(planners, c_segs, use_objects=False, max_anchors_per_seg=80)

    v_root = pathlib.Path(r"D:\Path_planning\NN\data\processed_nuplan_val")
    v_rows = list(csv.DictReader((v_root / "manifest.csv").open(encoding="utf-8")))
    by_city: dict[str, list[dict]] = {}
    for r in v_rows:
        by_city.setdefault(r["city"], []).append(r)
    print("  Pillar 2: nuPlan VAL 4 cities (12 segs/city)...", flush=True)
    p2 = {}
    for city, crows in sorted(by_city.items()):
        segs = [v_root / r["hdf5"] for r in crows[:: max(1, len(crows) // 12)][:12]]
        p2[city] = eval_segments_c11(planners, segs, use_objects=False, max_anchors_per_seg=60)

    print("  Pillar 3: Camera Lane Sensor Faults (4 modes)...", flush=True)
    p3 = eval_lane_fault_c11(planners, c_segs)

    b_root = pathlib.Path(r"D:\Path_planning\NN\data\processed_nuplan_train_boston")
    b_rows = list(csv.DictReader((b_root / "manifest.csv").open(encoding="utf-8")))
    b_segs = [b_root / r["hdf5"] for r in b_rows[-90::6][:15]]
    print("  Pillar 4: Camera+Radar 2D Object Noise (15 Boston segs)...", flush=True)
    p4 = eval_obj_noise_c11(planners, b_segs)

    return {
        "meta": meta,
        "pillar1_comma2k19": p1,
        "pillar2_nuplan": p2,
        "pillar3_lane_faults": p3,
        "pillar4_obj_noise": p4,
    }


def _run_sil_one(args):
    if not hasattr(os, "uname"):
        os.uname = lambda: types.SimpleNamespace(sysname="Windows")
    os.environ.setdefault("PP_START_METHOD", "spawn")
    case, directory_str, seed, dll_str = args
    from eval import planner_choice, suite

    pl = planner_choice.resolve(pathlib.Path(dll_str))
    return suite.execute_case(case, pathlib.Path(directory_str), seed, pl, mcap_dir=None, mcap="none")


def run_full_sil(workers: int = 10) -> dict:
    m = json.loads(MANIFEST.read_text(encoding="utf-8"))
    cases_by_id = {c["id"]: c for c in m["cases"]}
    runs = m["runs"]
    total = len(runs)
    print(f"\n=== PHASE 3: Full SIL Suite (regression-c-v9, {total} runs, workers={workers}) ===", flush=True)
    work = [(cases_by_id[r["case"]], str(MANIFEST.parent), r["seed"], str(NANO_DLL)) for r in runs]

    t0 = time.perf_counter()
    in_scope_fail = 0
    oos_fail = 0
    swr_counts: dict[str, int] = {}
    oos_swr_counts: dict[str, int] = {}
    family_stats: dict[str, dict[str, int]] = {}
    failed_cases: list[dict] = []

    done = 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for rec in ex.map(_run_sil_one, work, chunksize=8):
            done += 1
            cid = rec["case"]
            fam = cid.split("-")[0]
            st = family_stats.setdefault(fam, {"total": 0, "passed": 0, "failed": 0})
            st["total"] += 1
            f_in = rec["failed"]
            f_oos = rec["failed_out_of_scope"]
            if f_in:
                in_scope_fail += 1
                st["failed"] += 1
                failed_cases.append({"case": cid, "seed": rec["seed"], "failed": f_in, "oos": f_oos})
                for code in f_in:
                    swr_counts[code] = swr_counts.get(code, 0) + 1
            else:
                st["passed"] += 1
            if f_oos:
                oos_fail += 1
                for code in f_oos:
                    oos_swr_counts[code] = oos_swr_counts.get(code, 0) + 1
            if done % 250 == 0 or done == total:
                elapsed = time.perf_counter() - t0
                print(
                    f"  [{done:4d}/{total}] passed={done - in_scope_fail} fail={in_scope_fail} "
                    f"({100.0 * (done - in_scope_fail) / done:.2f}%) | {elapsed:.1f}s | swr={swr_counts}",
                    flush=True,
                )

    elapsed = time.perf_counter() - t0
    summary = {
        "suite": "regression-c-v9",
        "planner": "HWA Nano v3 + CILQR",
        "total_runs": total,
        "in_scope_passed": total - in_scope_fail,
        "in_scope_failed": in_scope_fail,
        "pass_rate_pct": round(100.0 * (total - in_scope_fail) / max(total, 1), 3),
        "oos_failed": oos_fail,
        "swr_counts": swr_counts,
        "oos_swr_counts": oos_swr_counts,
        "by_family": dict(sorted(family_stats.items())),
        "failed_cases": failed_cases,
        "elapsed_s": round(elapsed, 1),
    }
    print(
        f"FULL SIL DONE: {summary['in_scope_passed']}/{total} ({summary['pass_rate_pct']}%) "
        f"in {elapsed:.1f}s | swr={swr_counts}",
        flush=True,
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--phases",
        nargs="+",
        default=["gate", "scorecard", "full-sil"],
        choices=["gate", "scorecard", "full-sil"],
    )
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()

    report: dict = {}
    if OUT_JSON.exists():
        try:
            report = json.loads(OUT_JSON.read_text(encoding="utf-8"))
        except Exception:
            report = {}

    if "gate" in args.phases:
        report["embedded_gate"] = run_embedded_gate()
        OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if "scorecard" in args.phases:
        report["scorecard_5pillar"] = run_5pillar_scorecard()
        OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if "full-sil" in args.phases:
        report["full_sil"] = run_full_sil(workers=args.workers)
        OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"\nSaved internal comprehensive report -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
