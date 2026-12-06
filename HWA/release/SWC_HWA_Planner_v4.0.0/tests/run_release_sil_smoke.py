"""Stratified All-Family SIL Verification Runner for SWC_HWA_Planner v4.0.0."""
import argparse
import json
import os
import pathlib
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

REL_ROOT = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_DLL = REL_ROOT / "bin" / "libpp_hwa_nano_v4_cilqr.dll"
DEFAULT_OUT = REL_ROOT / "evidence" / "sil_stratified_v4_nano.json"


def _run_one(args):
    import multiprocessing
    from collections import namedtuple

    if not hasattr(os, "uname"):
        _U = namedtuple("uname_result", "sysname nodename release version machine")
        os.uname = lambda: _U("Windows", "", "", "", "AMD64")
    _orig_get_context = multiprocessing.get_context

    def _win_get_context(method=None):
        return _orig_get_context("spawn" if method == "forkserver" else method)

    multiprocessing.get_context = _win_get_context
    case, directory_str, seed, dll_str, bench_str = args
    if bench_str not in sys.path:
        sys.path.insert(0, bench_str)
    from eval import planner_choice, suite

    pl = planner_choice.resolve(pathlib.Path(dll_str))
    return suite.execute_case(case, pathlib.Path(directory_str), seed, pl, mcap_dir=None, mcap="none")


def _resolve_bench_dir(cli_bench: str | None) -> pathlib.Path:
    if cli_bench:
        return pathlib.Path(cli_bench).expanduser().resolve()
    env_bench = os.environ.get("HWA_SIL_BENCH_DIR")
    if env_bench:
        return pathlib.Path(env_bench).expanduser().resolve()
    # Try sibling repo layout relative to release package: ../../../Path-planning-for-the-L2-lateral-feature
    candidate = REL_ROOT.parent.parent.parent / "Path-planning-for-the-L2-lateral-feature"
    if candidate.is_dir():
        return candidate.resolve()
    raise SystemExit(
        "SIL benchmark repository not found. Provide --bench-dir <path> "
        "or set environment variable HWA_SIL_BENCH_DIR."
    )


def main():
    parser = argparse.ArgumentParser(
        description="Stratified all-family SIL verification runner for SWC_HWA_Planner v4.0.0."
    )
    parser.add_argument(
        "--bench-dir",
        default=None,
        help="Path to the L2 lateral SIL benchmark repository (or set HWA_SIL_BENCH_DIR).",
    )
    parser.add_argument(
        "--manifest",
        default=None,
        help="Path to regression-c-v9 manifest.json (defaults to <bench-dir>/build/concrete/regression-c-v9/manifest.json).",
    )
    parser.add_argument("--dll", default=str(DEFAULT_DLL), help="Path to planner shared library.")
    parser.add_argument("--out", default=str(DEFAULT_OUT), help="Output JSON report path.")
    parser.add_argument("--per-family", type=int, default=3, help="Max runs sampled per family.")
    parser.add_argument("--max-workers", type=int, default=10, help="Parallel worker processes.")
    args = parser.parse_args()

    bench_dir = _resolve_bench_dir(args.bench_dir)
    manifest_path = (
        pathlib.Path(args.manifest).expanduser().resolve()
        if args.manifest
        else bench_dir / "build" / "concrete" / "regression-c-v9" / "manifest.json"
    )
    dll_path = pathlib.Path(args.dll).expanduser().resolve()
    out_path = pathlib.Path(args.out).expanduser().resolve()

    if not manifest_path.is_file():
        raise SystemExit(f"SIL manifest not found: {manifest_path}")
    if not dll_path.is_file():
        raise SystemExit(f"Planner library not found: {dll_path}")

    m = json.loads(manifest_path.read_text(encoding="utf-8"))
    cases_by_id = {c["id"]: c for c in m["cases"]}

    # Stratified sample: up to --per-family runs per top-level family (e.g. S1, S2, ..., S14, F01...)
    counts = Counter()
    selected = []
    for r in m["runs"]:
        fam = r["case"].split("-")[0]
        if counts[fam] < args.per_family:
            counts[fam] += 1
            selected.append(r)

    print(f"Stratified SIL: {len(selected)} runs across {len(counts)} families", flush=True)
    t0 = time.perf_counter()
    work = [
        (cases_by_id[r["case"]], str(manifest_path.parent), r["seed"], str(dll_path), str(bench_dir))
        for r in selected
    ]
    passed = 0
    swr_counts = Counter()
    fam_pass = Counter()
    fam_total = Counter()
    failures = []
    with ProcessPoolExecutor(max_workers=args.max_workers) as ex:
        for rec in ex.map(_run_one, work, chunksize=2):
            fam = rec["case"].split("-")[0]
            fam_total[fam] += 1
            f_in = rec["failed"]
            if not f_in:
                passed += 1
                fam_pass[fam] += 1
            else:
                for fid in f_in:
                    swr_counts[fid] += 1
                failures.append({"case": rec["case"], "seed": rec["seed"], "failed": f_in})

    elapsed = time.perf_counter() - t0
    pct = round(100.0 * passed / len(selected), 2)
    res = {
        "suite": "regression-c-v9 (stratified all-family sample)",
        "planner": "SWC_HWA_Planner v4.0.0 (HWA v4-Nano + CILQR)",
        "total_families": len(counts),
        "total_runs": len(selected),
        "passed": passed,
        "failed": len(selected) - passed,
        "pass_rate_pct": pct,
        "elapsed_s": round(elapsed, 2),
        "swr_failure_counts": dict(swr_counts.most_common()),
        "family_summary": {k: f"{fam_pass[k]}/{fam_total[k]}" for k in sorted(fam_total)},
        "failures": failures,
    }
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"DONE: {passed}/{len(selected)} ({pct}%) across {len(counts)} families in {elapsed:.1f}s", flush=True)
    print(f"SWR failures: {dict(swr_counts.most_common())}", flush=True)


if __name__ == "__main__":
    main()
