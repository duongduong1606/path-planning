"""Head-to-Head Internal Benchmark: Holistic HWA TCN v2 + CILQR vs TCN v11 + CILQR vs HFSM v28.

Runs:
  1. Targeted Internal SIL Suite (regression-c-v9 from Path-planning-for-the-L2-lateral-feature)
  2. 5-Pillar Real-World & Fault C11 Scorecard (exact eval_holistic_scorecard.py protocol)
"""

from __future__ import annotations

import csv
import json
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

BENCH = pathlib.Path(r"C:\Users\PC\Path_planning\Path-planning-for-the-L2-lateral-feature")
CILQR_ROOT = pathlib.Path(r"C:\Users\PC\Path_planning\CILQR")
HWA_ROOT = pathlib.Path(r"C:\Users\PC\Path_planning\HWA")

sys.path.insert(0, str(BENCH))
sys.path.insert(0, str(HWA_ROOT))

from eval_holistic_scorecard import (
    FastCPlanner,
    eval_lane_fault_c11,
    eval_obj_noise_c11,
    eval_segments_c11,
)

MANIFEST = BENCH / "build" / "concrete" / "regression-c-v9" / "manifest.json"

TARGETS = (
    "S14-a", "S14-c", "S14-e",
    "S1b-f",
    "S3b-c", "S3b-e",
    "F08-c",
    "S1-a", "S1-b", "S1-c",
    "S2-a", "S2-b", "S2-c",
)

PLANNERS = {
    "HFSM v28": BENCH / "build" / "planner_win" / "libpp_hfsm_v28.dll",
    "TCN v11 + CILQR": CILQR_ROOT / "build" / "planner_win" / "libpp_tcn_v11_cilqr.dll",
    "HWA Holistic v2 + CILQR": HWA_ROOT / "build" / "planner_win" / "libpp_hwa_holistic_v2_cilqr.dll",
    "HWA Nano v3 (Distill) + CILQR": HWA_ROOT / "build" / "planner_win" / "libpp_hwa_nano_v3_cilqr.dll",
}


def _run_sil_one(args):
    import os
    import types
    if not hasattr(os, "uname"):
        os.uname = lambda: types.SimpleNamespace(sysname="Windows")
    os.environ.setdefault("PP_START_METHOD", "spawn")
    case, directory_str, seed, dll_str = args
    from eval import planner_choice, suite
    pl = planner_choice.resolve(pathlib.Path(dll_str))
    return suite.execute_case(case, pathlib.Path(directory_str), seed, pl, mcap_dir=None, mcap="none")


def run_targeted_sil() -> dict[str, dict]:
    m = json.loads(MANIFEST.read_text(encoding="utf-8"))
    cases_by_id = {c["id"]: c for c in m["cases"]}
    selected = []
    seen_case: dict[str, int] = {}
    for r in m["runs"]:
        cid = r["case"]
        matched = any(cid.startswith(t) for t in TARGETS) or ("F08-c" in cid)
        if matched:
            key = cid.split("_")[0]
            seen_case[key] = seen_case.get(key, 0) + 1
            if seen_case[key] <= 6:
                selected.append(r)

    sil_summary = {}
    for label, dll in PLANNERS.items():
        print(f"\n=== Targeted SIL (regression-c-v9): {label} ({len(selected)} runs) ===", flush=True)
        work = [(cases_by_id[r["case"]], str(MANIFEST.parent), r["seed"], str(dll)) for r in selected]
        in_scope_fail = 0
        oos_fail = 0
        swr_counts: dict[str, int] = {}
        failed_cases: list[dict] = []
        with ProcessPoolExecutor(max_workers=6) as ex:
            for rec in ex.map(_run_sil_one, work):
                cid = rec["case"]
                f_in = rec["failed"]
                f_oos = rec["failed_out_of_scope"]
                if f_in:
                    in_scope_fail += 1
                    failed_cases.append({"case": cid, "seed": rec["seed"], "failed": f_in, "oos": f_oos})
                if f_oos:
                    oos_fail += 1
                for code in f_in:
                    swr_counts[code] = swr_counts.get(code, 0) + 1
                if f_in:
                    print(f"  FAIL {cid:28s} seed={rec['seed']} | IN-SCOPE={f_in} | OOS={f_oos}", flush=True)
        sil_summary[label] = {
            "total": len(selected),
            "in_scope_passed": len(selected) - in_scope_fail,
            "in_scope_failed": in_scope_fail,
            "oos_failed": oos_fail,
            "swr_counts": swr_counts,
            "failed_cases": failed_cases,
        }
        print(
            f"Summary [{label}]: PASS={len(selected) - in_scope_fail}/{len(selected)} "
            f"(in_scope_fail={in_scope_fail}, oos_fail={oos_fail}, swr={swr_counts})",
            flush=True,
        )
    return sil_summary


def run_5pillar_scorecard() -> dict:
    planners = {name: FastCPlanner(path) for name, path in PLANNERS.items()}
    print("\n=== Loaded C11 Planners ===", flush=True)
    meta = {}
    for name, pl in planners.items():
        ver = pl.lib.pp_version().decode()
        meta[name] = {"state_size_bytes": pl.state_size, "version": ver}
        print(f"  {name:24s} | state_size={pl.state_size:,} B | ver={ver}", flush=True)

    # Pillar 1: comma2k19 TEST
    c_root = pathlib.Path(r"C:\Users\PC\Path_planning\NN\data\processed")
    c_rows = [r for r in csv.DictReader((c_root / "manifest.csv").open(encoding="utf-8")) if r["split"] == "test"]
    c_segs = [c_root / r["hdf5"] for r in c_rows[:: max(1, len(c_rows) // 12)][:12]]
    print(f"\n=== PILLAR 1: comma2k19 TEST ({len(c_segs)} segments, C11 replay) ===", flush=True)
    p1 = eval_segments_c11(planners, c_segs, use_objects=False, max_anchors_per_seg=80)
    for name, m in p1.items():
        print(f"  {name:24s}: {m}", flush=True)

    # Pillar 2: nuPlan VAL 4 Cities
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
            print(
                f"     {name:24s}: n={m['n']} valid={m['valid_pct']}% FDE={m['fde']}m "
                f"p90={m['p90']}m smooth={m['ay_smooth']} lat={m['lat_mean_us']}us",
                flush=True,
            )

    # Pillar 3: Camera Lane Sensor Faults
    print(f"\n=== PILLAR 3: Camera Lane Sensor Faults (C11 replay, 4 fault modes) ===", flush=True)
    p3 = eval_lane_fault_c11(planners, c_segs)
    for name, m in p3.items():
        print(f"  {name:24s}: {m}", flush=True)

    # Pillar 4: Camera+Radar 2D Object Noise
    b_root = pathlib.Path(r"D:\Path_planning\NN\data\processed_nuplan_train_boston")
    b_rows = list(csv.DictReader((b_root / "manifest.csv").open(encoding="utf-8")))
    b_segs = [b_root / r["hdf5"] for r in b_rows[-90::6][:15]]
    print(f"\n=== PILLAR 4: Camera+Radar 2D Object Noise (15 Boston traffic segs, C11 replay) ===", flush=True)
    p4 = eval_obj_noise_c11(planners, b_segs)
    for name, m in p4.items():
        print(f"  {name:24s}: {m}", flush=True)

    return {
        "meta": meta,
        "pillar1_comma2k19": p1,
        "pillar2_nuplan": p2,
        "pillar3_lane_faults": p3,
        "pillar4_obj_noise": p4,
    }


def main() -> None:
    if "--only-nano" in sys.argv:
        only_key = "HWA Nano v3 (Distill) + CILQR"
        PLANNERS.clear()
        PLANNERS[only_key] = HWA_ROOT / "build" / "planner_win" / "libpp_hwa_nano_v3_cilqr.dll"
    sil = run_targeted_sil()
    scorecard = run_5pillar_scorecard()
    out_path = HWA_ROOT / "artifacts" / ("hwa_v3_nano_internal_benchmark.json" if "--only-nano" in sys.argv else "hwa_v2_internal_benchmark.json")
    out_path.write_text(
        json.dumps({"targeted_sil": sil, "scorecard": scorecard}, indent=2),
        encoding="utf-8",
    )
    print(f"\nSaved full internal benchmark report to {out_path}", flush=True)


if __name__ == "__main__":
    main()
