import json
import pathlib
from concurrent.futures import ProcessPoolExecutor

BENCH = pathlib.Path(r"C:\Users\PC\Path_planning\Path-planning-for-the-L2-lateral-feature")
MANIFEST = BENCH / "build" / "concrete" / "regression-c-v9" / "manifest.json"
ROOT = pathlib.Path(r"C:\Users\PC\Path_planning\CILQR")

BLOCKERS_21 = [
    "F08-b-S1c-VP-0-4ae7633cf949",
    "F08-b-S1c-VP-1-297eab73e001",
    "F08-b-S1c-VP-5-9d66d718191a",
    "F08-c-S1c-VP-0-bca0f1afb997",
    "F08-c-S1c-VP-1-3d8334644eea",
    "F08-c-S1c-VP-5-06d7bb8fda8b",
    "F17-b-S1c-VP-0-a1cbc36bb0c4",
    "F17-b-S1c-VP-1-0c87d5e3e71f",
    "F17-b-S1c-VP-5-b18d1d45e3b1",
    "S1-f-VP-5-f831dab722b5",
    "S14-a-VP-0-cabfa230312d",
    "S14-e-VP-0-dc72ffbcfa45",
    "S14-e-VP-1-9e894e6e0e47",
    "S14-e-VP-2-8ea25fd5bd76",
    "S14-e-VP-2-d2cc20ee8bbf",
    "S14-e-VP-3-24dcd5adb2de",
    "S14-e-VP-3-5cf328ad0176",
    "S14-e-VP-4-a571d2de589d",
    "S14-e-VP-4-f51e1424afde",
    "S14-e-VP-5-3f2b28b63f2e",
    "S14-e-VP-5-845fd11edffe",
]


def _run_one(args):
    case, mdir, dll_str = args
    from eval import planner_choice, suite
    pl = planner_choice.resolve(pathlib.Path(dll_str))
    rec = suite.execute_case(case, pathlib.Path(mdir), 1, pl, mcap_dir=None, mcap="none")
    swr = [c["value"] for c in rec["result"]["criteria"] if c["id"] == "PP-SWR-051"]
    val = swr[0] if swr else float("nan")
    return case["id"], bool(rec["failed"]), val, rec["failed"]


def main():
    m = json.loads(MANIFEST.read_text(encoding="utf-8"))
    cases = {c["id"]: c for c in m["cases"]}
    planners = {
        "v28": str(BENCH / "build" / "planner_win" / "libpp_hfsm_v28.dll"),
        "QP": str(ROOT / "build" / "planner_win" / "libpp_tcn_v11_qp.dll"),
        "CILQR": str(ROOT / "build" / "planner_win" / "libpp_tcn_v11_cilqr.dll"),
    }
    results = {k: {} for k in planners}
    with ProcessPoolExecutor(max_workers=6) as ex:
        for name, dll in planners.items():
            work = [(cases[cid], str(MANIFEST.parent), dll) for cid in BLOCKERS_21]
            for cid, failed, val, flist in ex.map(_run_one, work):
                results[name][cid] = (failed, val, flist)

    print(f"{'Case':28s} | {'HFSM v28':18s} | {'TCN v11 QP':18s} | {'TCN v11 CILQR':18s}")
    print("-" * 92)
    counts = {k: 0 for k in planners}
    for cid in BLOCKERS_21:
        row = []
        for name in ("v28", "QP", "CILQR"):
            failed, val, _ = results[name][cid]
            if failed:
                counts[name] += 1
            tag = "FAIL" if failed else "PASS"
            row.append(f"{tag} ({val:+7.3f})")
        print(f"{cid:28s} | {row[0]:18s} | {row[1]:18s} | {row[2]:18s}")
    print("-" * 92)
    print(f"Total BLOCKERs in these 21: v28={counts['v28']}, QP={counts['QP']}, CILQR={counts['CILQR']}")


if __name__ == "__main__":
    main()
