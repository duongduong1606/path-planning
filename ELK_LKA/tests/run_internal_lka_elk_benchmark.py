"""Run the official internal L2 lateral benchmark (regression-c-v9) on all LKA/ELK scenario families."""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
import pathlib
import sys
import time

BENCH_ROOT = pathlib.Path(r"C:\Users\PC\Path_planning\Path-planning-for-the-L2-lateral-feature")
MANIFEST = BENCH_ROOT / "build" / "concrete" / "regression-c-v9" / "manifest.json"
DEFAULT_DLL = pathlib.Path(r"c:\Users\PC\Path_planning\ELK_LKA\build\planner_win\libpp_lka_elk.dll")
OUT_JSON = pathlib.Path(r"D:\Path_planning\ELK_LKA_data\benchmark_results\lka_elk_internal_benchmark.json")

# All LKA & ELK scenario families in the internal benchmark
LKA_ELK_FAMILIES = (
    "S4", "S4b", "S5", "S6", "S6b",
    "S7", "S8", "S8b", "S8c", "S9",
    "S10", "S11", "S12", "S13", "S16", "S17",
)


_SCOPE_CACHE = None


def _case_scope(case: dict, scenario) -> set[str]:
    global _SCOPE_CACHE
    import yaml
    from eval import labels, severity

    if _SCOPE_CACHE is None:
        raw = yaml.safe_load((BENCH_ROOT / "benchmark" / "suites" / "scope.yaml").read_text(encoding="utf-8"))
        _SCOPE_CACHE = raw
    raw = _SCOPE_CACHE
    base = raw.get("base", {})
    hosts = raw.get("hosts", {})
    extra = raw.get("extra_scope", {})

    codes = [case["family"]]
    if case.get("host"):
        codes.append(str(case["host"]))
    h_map = hosts.get(case["family"], {})
    if case.get("anchor") in h_map:
        codes.append(str(h_map[case["anchor"]][0]))

    sc = set(base.get("always", []))
    for code in codes:
        sc.update(base.get(code, []))
        sc.update(extra.get(code, []))
        if hasattr(severity, "srs_scope"):
            sc.update(severity.srs_scope(code))
    sc.update(labels.scope_extra(labels.of(scenario)))
    return sc


def _run_one(args):
    case, directory_str, seed, dll_str = args
    import collections, os, platform
    if not hasattr(os, "uname"):
        _Uname = collections.namedtuple("uname_result", ["sysname", "nodename", "release", "version", "machine"])
        _u = platform.uname()
        os.uname = lambda: _Uname(_u.system, _u.node, _u.release, _u.version, _u.machine)
    if str(BENCH_ROOT) not in sys.path:
        sys.path.insert(0, str(BENCH_ROOT))
    from dataclasses import replace
    from eval import differential, loader, metrics, planner_choice
    from sim.harness import Harness

    pl = planner_choice.resolve(pathlib.Path(dll_str))
    path = pathlib.Path(directory_str) / case["file"]
    scenario = replace(loader.load_file(path), name=case["id"])
    log = Harness(scenario, pl, seed).run()
    result = metrics.evaluate(log)
    result.criteria.extend(differential.criteria(scenario, log, pl, seed))
    scope = _case_scope(case, scenario)
    failed = dict.fromkeys(c.id for c in result.criteria if c.applicable and not c.passed)
    return {
        "case": case["id"],
        "seed": seed,
        "failed": result.case_failures + [k for k in failed if k in scope],
        "failed_out_of_scope": [k for k in failed if k not in scope],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run internal benchmark on LKA/ELK or ALL families.")
    parser.add_argument("--dll", type=pathlib.Path, default=DEFAULT_DLL)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-per-family", type=int, default=0, help="0 = run ALL cases in each family")
    parser.add_argument("--all", action="store_true", help="Run ALL families in regression-c-v9 (S*, F*, G*)")
    parser.add_argument("--out", type=pathlib.Path, default=None)
    args = parser.parse_args()

    if str(BENCH_ROOT) not in sys.path:
        sys.path.insert(0, str(BENCH_ROOT))

    # 1. B0 Conformance check (ABI, zero-malloc, determinism)
    from eval import conformance, planner_choice
    pl = planner_choice.resolve(args.dll)
    print(f"=== [B0] Conformance Check: {args.dll.name} ({pl.version()}) ===", flush=True)
    b0 = conformance.run(args.dll)
    b0_ok = True
    checks = b0.get("checks", []) if isinstance(b0, dict) else b0
    for c in checks:
        cid = c.get("id", "?") if isinstance(c, dict) else getattr(c, "id", "?")
        st = c.get("status", "pass") if isinstance(c, dict) else ("pass" if getattr(c, "passed", True) else "fail")
        det = c.get("detail", "") if isinstance(c, dict) else getattr(c, "detail", "")
        if st == "fail":
            b0_ok = False
        print(f"  [{st.upper():11s}] {cid:22s}: {det}", flush=True)

    # 2. Select runs from regression-c-v9
    m = json.loads(MANIFEST.read_text(encoding="utf-8"))
    cases_by_id = {c["id"]: c for c in m["cases"]}
    fam_set = None if args.all else set(LKA_ELK_FAMILIES)
    selected = []
    fam_counts: dict[str, int] = defaultdict(int)
    for r in m["runs"]:
        c = cases_by_id[r["case"]]
        fam = c["family"]
        if fam_set is None or fam in fam_set:
            if args.max_per_family > 0 and fam_counts[fam] >= args.max_per_family:
                continue
            fam_counts[fam] += 1
            selected.append((c, str(MANIFEST.parent), r["seed"], str(args.dll)))

    scope_label = "FULL BENCHMARK (ALL FAMILIES)" if args.all else "LKA/ELK"
    print(f"\n=== [SIL] Running {len(selected)} {scope_label} runs across {len(fam_counts)} families (workers={args.workers}) ===", flush=True)
    t0 = time.perf_counter()

    by_fam = defaultdict(lambda: {"total": 0, "passed": 0, "failed_in_scope": 0, "failed_oos": 0, "fail_reasons": defaultdict(int), "failed_cases": []})
    total_passed = 0
    total_failed_in = 0
    total_failed_oos = 0

    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for i, rec in enumerate(ex.map(_run_one, selected), 1):
            cid = rec["case"]
            fam = cases_by_id[cid]["family"]
            f_in = rec.get("failed", [])
            f_oos = rec.get("failed_out_of_scope", [])
            d = by_fam[fam]
            d["total"] += 1
            if not f_in:
                d["passed"] += 1
                total_passed += 1
            else:
                d["failed_in_scope"] += 1
                total_failed_in += 1
                for r_id in f_in:
                    d["fail_reasons"][r_id] += 1
                if len(d["failed_cases"]) < 10:
                    d["failed_cases"].append({"case": cid, "seed": rec["seed"], "failed": f_in})
            if f_oos:
                d["failed_oos"] += 1
                total_failed_oos += 1
            if i % 100 == 0 or i == len(selected):
                print(f"  progress {i}/{len(selected)} | passed={total_passed} failed_in={total_failed_in} ({time.perf_counter() - t0:.1f}s)", flush=True)

    elapsed = time.perf_counter() - t0
    print(f"\n=== PER-FAMILY {scope_label} SUMMARY ===")
    print(f"{'Family':8s} | {'Pass/Total':12s} | {'Pass%':7s} | {'OOS':4s} | Top Failure IDs")
    print("-" * 78)
    summary_dict = {}
    ordered_fams = sorted(by_fam.keys()) if args.all else [f for f in LKA_ELK_FAMILIES if f in by_fam]
    for fam in ordered_fams:
        d = by_fam[fam]
        pct = 100.0 * d["passed"] / max(d["total"], 1)
        top_f = ", ".join(f"{k}:{v}" for k, v in sorted(d["fail_reasons"].items(), key=lambda x: -x[1])[:4]) or "-"
        print(f"{fam:8s} | {d['passed']:4d}/{d['total']:<7d} | {pct:6.2f}% | {d['failed_oos']:4d} | {top_f}")
        summary_dict[fam] = {
            "total": d["total"],
            "passed": d["passed"],
            "pass_pct": round(pct, 2),
            "failed_in_scope": d["failed_in_scope"],
            "failed_oos": d["failed_oos"],
            "fail_reasons": dict(d["fail_reasons"]),
            "sample_failed_cases": d["failed_cases"],
        }

    overall_pct = 100.0 * total_passed / max(len(selected), 1)
    print("-" * 78)
    print(f"OVERALL  | {total_passed:4d}/{len(selected):<7d} | {overall_pct:6.2f}% | {total_failed_oos:4d} | B0={'PASS' if b0_ok else 'FAIL'} | {elapsed:.1f}s")

    out_path = args.out or (
        OUT_JSON.parent / ("full_internal_benchmark.json" if args.all else "lka_elk_internal_benchmark.json")
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(
            {
                "dll": str(args.dll),
                "version": pl.version(),
                "b0_passed": b0_ok,
                "total_runs": len(selected),
                "total_passed": total_passed,
                "overall_pass_pct": round(overall_pct, 2),
                "total_failed_in_scope": total_failed_in,
                "total_failed_oos": total_failed_oos,
                "elapsed_s": round(elapsed, 1),
                "by_family": summary_dict,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved full JSON report -> {out_path}")


if __name__ == "__main__":
    main()
