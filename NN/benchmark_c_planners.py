"""Benchmark baseline C planner vs C11 TCN (raw & guarded) on Path-planning-for-the-L2-lateral-feature."""

from __future__ import annotations

from collections import namedtuple
import json
import os
from pathlib import Path
import sys

if not hasattr(os, "uname"):
    _Uname = namedtuple("uname_result", ["sysname", "nodename", "release", "version", "machine"])
    os.uname = lambda: _Uname("Windows", "localhost", "10", "10", "AMD64")

BENCH_ROOT = Path(r"C:\Users\PC\Path_planning\Path-planning-for-the-L2-lateral-feature")
sys.path.insert(0, str(BENCH_ROOT))

from adapters.sil.sil_planner import PlannerLibrary
from eval import loader, metrics
from sim.harness import Harness

CASES = [
    ("S1", "a"), ("S1", "b"), ("S1", "c"), ("S1", "d"), ("S1", "e"),
    ("S1b", "a"), ("S1b", "b"), ("S1b", "c"),
    ("S2", "a"), ("S2", "b"), ("S2", "c"),
    ("S4", "a"), ("S4", "b"), ("S4", "c"), ("S4", "d"),
    ("S10", "a"), ("S10", "b"), ("S10", "c"),
    ("S12", "a"), ("S12", "b"),
    ("S13", "a"), ("S13", "b"),
]

PLANNERS = {
    "baseline": BENCH_ROOT / "build" / "planner_win" / "libpp_planner_win.dll",
    "tcn_raw": BENCH_ROOT / "build" / "planner_win" / "libpp_tcn_raw.dll",
    "tcn_guarded": BENCH_ROOT / "build" / "planner_win" / "libpp_tcn_guarded.dll",
}


def main() -> None:
    os.chdir(BENCH_ROOT)
    results: dict[str, list[dict]] = {name: [] for name in PLANNERS}
    for sid, var in CASES:
        sc = loader.load(sid, var)
        row_summary = [f"{sid}-{var}:"]
        for name, dll in PLANNERS.items():
            log = Harness(sc, PlannerLibrary(dll), seed=1).run()
            res = metrics.evaluate(log)
            d = res.to_dict()
            failed = list(res.case_failures) + [c.id for c in res.criteria if c.applicable and not c.passed]
            passed = bool(d.get("passed", len(failed) == 0))
            info = d.get("info", {})
            results[name].append({
                "case": f"{sid}-{var}",
                "passed": passed,
                "failed": failed,
                "targets": d.get("targets", {}),
                "info": {k: v for k, v in info.items() if isinstance(v, (int, float, bool))},
            })
            row_summary.append(f"{name}={'PASS' if passed else 'FAIL(' + ','.join(failed) + ')'}")
        print(" | ".join(row_summary), flush=True)

    summary = {}
    for name, items in results.items():
        n_pass = sum(1 for it in items if it["passed"])
        summary[name] = {"passed": n_pass, "total": len(items), "pass_rate": round(n_pass / len(items), 4)}

    out_path = Path(r"C:\Users\PC\Path_planning\NN\artifacts\tcn_10chunks_hfsm10\c_benchmark_comparison.json")
    out_path.write_text(json.dumps({"summary": summary, "cases": results}, indent=2), encoding="utf-8")
    print("\nSUMMARY:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
