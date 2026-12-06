#!/usr/bin/env python3
"""
500-Seed Monte Carlo Closed-Loop Verification (identical seeded worlds to baseline v4.0.0)
for SWC_HWA_Planner Release DLLs:
  - opt_fp32 : bin/libpp_hwa_nano_v4_cilqr.dll       (Stage 1+2 Zero-Loss Optimized)
  - opt_int8 : bin/libpp_hwa_nano_v4_cilqr_int8.dll  (Stage 2 INT8 Compressed, 162 KB weights)
"""

from __future__ import annotations

import json
import pathlib
import sys
import time
from concurrent.futures import ProcessPoolExecutor

REL_ROOT = pathlib.Path(__file__).resolve().parent.parent
HWA_ROOT = REL_ROOT.parent.parent
WS_ROOT = HWA_ROOT.parent

for p in (str(WS_ROOT), str(HWA_ROOT / "tests")):
    if p not in sys.path:
        sys.path.insert(0, p)

DLL_FP32 = REL_ROOT / "bin" / "libpp_hwa_nano_v4_cilqr.dll"
DLL_INT8 = REL_ROOT / "bin" / "libpp_hwa_nano_v4_cilqr_int8.dll"
BASE_JSON = REL_ROOT / "evidence" / "multiseed_500_v4_nano.json"
OUT_JSON = REL_ROOT / "evidence" / "multiseed_500_v4_opt.json"


def _worker_run(args):
    scenario_key, seed, engines = args
    import realtime_sim.c_bridge as cb
    import benchmark_realtime_multiseed as bm

    # Register release DLLs into c_bridge engine map inside this worker
    for attr in dir(cb):
        val = getattr(cb, attr)
        if isinstance(val, dict) and "nano_v4" in val:
            val["opt_fp32"] = ("HWA v4.1-opt FP32", DLL_FP32)
            val["opt_int8"] = ("HWA v4.1-opt INT8", DLL_INT8)

    return bm._run_one_seed((scenario_key, seed, engines))


def main() -> int:
    import benchmark_realtime_multiseed as bm
    from realtime_sim.scenarios import SCENARIOS

    engines = ["opt_fp32", "opt_int8"]
    n_seeds = 50
    tasks = [(sc, seed, engines) for sc in SCENARIOS.keys() for seed in range(n_seeds)]

    print(f"Running 500-seed Monte Carlo x {len(engines)} engines ({len(tasks)*len(engines)} runs total)...")
    t0 = time.perf_counter()
    rows = []
    with ProcessPoolExecutor(max_workers=8) as ex:
        for res in ex.map(_worker_run, tasks):
            rows.extend(res)
    elapsed = time.perf_counter() - t0

    summary = bm.summarize_results(rows, engines)
    OUT_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    base = json.loads(BASE_JSON.read_text(encoding="utf-8")) if BASE_JSON.exists() else None
    print(f"\nCompleted in {elapsed:.1f}s -> {OUT_JSON}\n")
    print(f"{'Engine':<16} | {'Passed':>10} | {'Pass%':>7} | {'Coll':>4} | {'HWA_Inv':>7} | {'d_rms':>7} | {'hwa_ms_mean':>11} | {'hwa_ms_p95':>10}")
    print("-" * 92)
    if base:
        b = base["overall"]["nano_v4"]
        print(f"{'v4.0.0_base':<16} | {b['passed']:>4}/{b['total_runs']:<5} | {b['pass_rate_pct']:>6.1f}% | {b['collisions']:>4} | {b['runs_with_hwa_invalid']:>7} | {b['d_rms_mean']:>7.4f} | {b['hwa_ms_mean']:>11.3f} | {b['hwa_ms_p95']:>10.3f}")
    for e in engines:
        o = summary["overall"][e]
        print(f"{e:<16} | {o['passed']:>4}/{o['total_runs']:<5} | {o['pass_rate_pct']:>6.1f}% | {o['collisions']:>4} | {o['runs_with_hwa_invalid']:>7} | {o['d_rms_mean']:>7.4f} | {o['hwa_ms_mean']:>11.3f} | {o['hwa_ms_p95']:>10.3f}")

    print("\nPer-Scenario Pass Rate (%):")
    print(f"{'Scenario':<26} | {'Base v4.0':>10} | {'opt_fp32':>10} | {'opt_int8':>10}")
    print("-" * 66)
    for sc in SCENARIOS.keys():
        bp = f"{base['by_scenario'][sc]['nano_v4']['passed']}/50 ({base['by_scenario'][sc]['nano_v4']['pass_rate_pct']:.0f}%)" if base else "N/A"
        fp = f"{summary['by_scenario'][sc]['opt_fp32']['passed']}/50 ({summary['by_scenario'][sc]['opt_fp32']['pass_rate_pct']:.0f}%)"
        ip = f"{summary['by_scenario'][sc]['opt_int8']['passed']}/50 ({summary['by_scenario'][sc]['opt_int8']['pass_rate_pct']:.0f}%)"
        print(f"{sc:<26} | {bp:>10} | {fp:>10} | {ip:>10}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
