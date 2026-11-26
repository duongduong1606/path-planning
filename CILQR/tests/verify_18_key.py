import json
import pathlib
from concurrent.futures import ProcessPoolExecutor

BENCH = pathlib.Path(r"C:\Users\PC\Path_planning\Path-planning-for-the-L2-lateral-feature")
MANIFEST = BENCH / "build" / "concrete" / "regression-c-v9" / "manifest.json"
DLL = pathlib.Path(r"C:\Users\PC\Path_planning\CILQR\build\planner_win\libpp_tcn_v11_cilqr.dll")

CIDS = [
    "S1b-e-VP-0-effff41e1a6d", "S1b-e-VP-1-7cda555f20d9", "S1b-e-VP-2-0d9a57672dbe",
    "S1b-f-VP-0-acc5039778ff", "S1b-f-VP-1-1606e28a4b53", "S1b-f-VP-2-b2129149d8c9",
    "S1b-f-VP-3-00550a1f6b9a", "S1b-f-VP-4-1aced4a02bbe", "S1b-f-VP-5-30adf7bd7029",
    "S14-e-VP-0-dc72ffbcfa45", "S14-e-VP-1-9e894e6e0e47", "S14-e-VP-2-8ea25fd5bd76",
    "S14-e-VP-3-5cf328ad0176", "S14-e-VP-4-f51e1424afde", "S14-e-VP-5-3f2b28b63f2e",
    "S14-e-VP-5-845fd11edffe", "S1-f-VP-5-f831dab722b5", "F08-c-S1c-VP-5-06d7bb8fda8b",
]


def _run(args):
    case, mdir = args
    from eval import planner_choice, suite
    pl = planner_choice.resolve(DLL)
    rec = suite.execute_case(case, pathlib.Path(mdir), 1, pl, mcap_dir=None, mcap="none")
    return case["id"], rec["failed"]


def main():
    m = json.loads(MANIFEST.read_text(encoding="utf-8"))
    cases = {c["id"]: c for c in m["cases"]}
    fails = 0
    with ProcessPoolExecutor(max_workers=6) as ex:
        for cid, fl in ex.map(_run, [(cases[c], str(MANIFEST.parent)) for c in CIDS]):
            if fl:
                fails += 1
                print(f"  FAIL {cid:28s}: {fl}")
            else:
                print(f"  PASS {cid:28s}")
    print(f"Total fails in 18 key cases: {fails}")


if __name__ == "__main__":
    main()
