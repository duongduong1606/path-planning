import json
import os
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

BENCH = pathlib.Path(r"C:\Users\PC\Path_planning\Path-planning-for-the-L2-lateral-feature")
MANIFEST = BENCH / "build" / "concrete" / "regression-c-v9" / "manifest.json"
ROOT = pathlib.Path(r"C:\Users\PC\Path_planning\CILQR")

TARGETS = (
    "S14-a", "S14-c", "S14-e",
    "S1b-f",
    "S3b-c", "S3b-e",
    "F08-c",
    "S1-a", "S1-b", "S1-c",
    "S2-a", "S2-b", "S2-c",
)


def _run_one(args):
    case, directory_str, seed, dll_str = args
    from eval import planner_choice, suite
    pl = planner_choice.resolve(pathlib.Path(dll_str))
    rec = suite.execute_case(case, pathlib.Path(directory_str), seed, pl, mcap_dir=None, mcap="none")
    return rec


def eval_planner(label: str, dll: pathlib.Path, selected_runs, cases_by_id):
    print(f"\n=== Targeted SIL: {label} ({len(selected_runs)} runs) ===", flush=True)
    work = [(cases_by_id[r["case"]], str(MANIFEST.parent), r["seed"], str(dll)) for r in selected_runs]
    in_scope_fail = 0
    oos_fail = 0
    swr002_fail = 0
    swr004_fail = 0
    with ProcessPoolExecutor(max_workers=4) as ex:
        for rec in ex.map(_run_one, work):
            cid = rec["case"]
            f_in = rec["failed"]
            f_oos = rec["failed_out_of_scope"]
            if f_in:
                in_scope_fail += 1
            if f_oos:
                oos_fail += 1
            if "PP-SWR-002" in f_in or "PP-SWR-002" in f_oos:
                swr002_fail += 1
            if "PP-SWR-004" in f_in or "PP-SWR-004" in f_oos:
                swr004_fail += 1
            if f_in or f_oos:
                print(f"  {cid:28s} seed={rec['seed']} | IN-SCOPE={f_in} | OOS={f_oos}", flush=True)
    print(
        f"Summary [{label}]: in_scope_failed={in_scope_fail}/{len(selected_runs)}, "
        f"oos_failed={oos_fail}, PP-SWR-002_fail={swr002_fail}, PP-SWR-004_fail={swr004_fail}",
        flush=True,
    )


def main():
    m = json.loads(MANIFEST.read_text(encoding="utf-8"))
    cases_by_id = {c["id"]: c for c in m["cases"]}
    selected = []
    seen_case = {}
    for r in m["runs"]:
        cid = r["case"]
        # Match exact prefix or fault host containing F08-c
        matched = any(cid.startswith(t) for t in TARGETS) or ("F08-c" in cid)
        if matched:
            # Cap at first 2 variants per prefix group to keep targeted check super fast (< 30s)
            key = cid.split("_")[0]
            seen_case[key] = seen_case.get(key, 0) + 1
            if seen_case[key] <= 6:
                selected.append(r)

    cilqr_dll = ROOT / "build" / "planner_win" / "libpp_tcn_v11_cilqr.dll"
    qp_dll = ROOT / "build" / "planner_win" / "libpp_tcn_v11_qp.dll"

    eval_planner("TCN v11 + CILQR", cilqr_dll, selected, cases_by_id)
    if "--with-qp" in sys.argv:
        eval_planner("TCN v11 + Unified QP", qp_dll, selected, cases_by_id)


if __name__ == "__main__":
    main()
