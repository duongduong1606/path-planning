import json
import pathlib
from dataclasses import replace
from eval import loader, planner_choice
from sim.harness import Harness

MANIFEST = pathlib.Path(r"C:\Users\PC\Path_planning\Path-planning-for-the-L2-lateral-feature\build\concrete\regression-c-v9\manifest.json")
m = json.loads(MANIFEST.read_text(encoding="utf-8"))
cases = {c["id"]: c for c in m["cases"]}
pl = planner_choice.resolve(pathlib.Path(r"C:\Users\PC\Path_planning\CILQR\build\planner_win\libpp_tcn_v11_cilqr.dll"))
pl_qp = planner_choice.resolve(pathlib.Path(r"C:\Users\PC\Path_planning\CILQR\build\planner_win\libpp_tcn_v11_qp.dll"))

for cid in ["S1-c-VP-0-4a5d913ccc55", "S14-e-VP-1-9e894e6e0e47"]:
    case = cases[cid]
    sc = replace(loader.load_file(MANIFEST.parent / case["file"]), name=cid)
    print(f"\n=== {cid} ===")
    for label, p in [("CILQR", pl), ("QP   ", pl_qp)]:
        lg = Harness(sc, p, 1).run()
        # Use lane_boundaries in cycles: center offset = 0.5*(left.c0 + right.c0), d = -center_c0
        worst_d = 0.0
        worst_i = 0
        ds = []
        for i, c in enumerate(lg.cycles):
            lb = c.lane_boundaries
            d = 0.0
            if lb is not None and hasattr(lb, "left_c0"):
                d = -0.5 * (lb.left_c0 + lb.right_c0)
            elif lb is not None and isinstance(lb, tuple) and len(lb) >= 2:
                d = -0.5 * (float(lb[0][0]) + float(lb[1][0]))
            ds.append(d)
            if abs(d) > abs(worst_d):
                worst_d = d
                worst_i = i
        c_w = lg.cycles[worst_i]
        traj = c_w.trajectory
        y0 = traj.points[0].pose.y if traj else 0.0
        y10 = traj.points[10].pose.y if traj else 0.0
        k0 = traj.points[0].curvature if traj else 0.0
        k10 = traj.points[10].curvature if traj else 0.0
        print(f"  [{label}] tau={lg.actuator_delay_s:.2f}s width={lg.vehicle_width:.2f}m "
              f"worst t={c_w.t0_us*1e-6:.2f}s d={worst_d:+.3f}m "
              f"plan_y0={y0:+.3f} plan_y1s={y10:+.3f} k0={k0:+.5f} k1s={k10:+.5f} "
              f"max_ay={max(abs(x) for x in lg.a_y):.2f}")
