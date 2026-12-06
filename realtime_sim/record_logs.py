"""Batch 40 Hz closed-loop runtime logger for HFSM v28, TCN v11, Nano v3, and Nano v4 across all 10 scenarios."""

from __future__ import annotations

import csv
import json
import math
import pathlib
import statistics
import time

from realtime_sim.scenarios import SCENARIOS
from realtime_sim.sim_engine import RealtimeSimEngine

ENGINES = ["hfsm_v28", "tcn_v11", "nano_v3", "nano_v4"]
DURATION_S = 15.0
TICKS = int(round(DURATION_S / RealtimeSimEngine.DT))  # 600 ticks @ 40 Hz
LOGS_DIR = pathlib.Path(__file__).resolve().parent / "logs"

CSV_FIELDS = [
    "t_s",
    "s_m",
    "v_ego",
    "a_lon",
    "acc_mode",
    "lead_gap_m",
    "d_center",
    "v_lat",
    "psi_deg",
    "steer_deg",
    "steer_cmd_deg",
    "ay_mps2",
    "slip_deg",
    "mu",
    "crosswind_mps",
    "bank_deg",
    "hwa_engine",
    "hwa_enabled",
    "active_function",
    "elk_active_mode",
    "cutoff_ready",
    "hwa_path_valid",
    "elk_path_valid",
    "hwa_compute_ms",
    "elk_compute_ms",
    "cycle_ms",
    "hwa_offset_m",
    "raw_left_c0",
    "raw_right_c0",
    "raw_c2",
    "true_c2",
    "left_line_lost",
    "right_line_lost",
    "edge_flags",
]


def run_all() -> None:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    summary_rows: list[dict] = []
    t0_all = time.perf_counter()

    for eng in ENGINES:
        eng_dir = LOGS_DIR / eng
        eng_dir.mkdir(parents=True, exist_ok=True)
        sim = RealtimeSimEngine()
        sim.set_hwa_engine(eng)
        ver = sim.bridge.hwa_version

        for sc_key, sc_def in SCENARIOS.items():
            sim.reset(sc_key, dict(sc_def.default_variants), "VP-0")
            csv_path = eng_dir / f"{sc_key}.csv"

            d_vals: list[float] = []
            ay_vals: list[float] = []
            steer_vals: list[float] = []
            hwa_ms_vals: list[float] = []
            hwa_invalid_ticks = 0
            elk_lka_ticks = 0
            cutoff_events = 0
            prev_mode = "SCANNING"

            with csv_path.open("w", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
                writer.writeheader()
                for _ in range(TICKS):
                    st = sim.step()
                    d = float(st["d_center"])
                    ay = float(st["ay_mps2"])
                    steer = float(st["steer_deg"])
                    d_vals.append(d)
                    ay_vals.append(abs(ay))
                    steer_vals.append(abs(steer))
                    hwa_ms_vals.append(float(st["hwa_compute_ms"]))
                    if st["hwa_enabled"] and not st["hwa_path_valid"]:
                        hwa_invalid_ticks += 1
                    if st["active_function"] in ("LKA", "ELK"):
                        elk_lka_ticks += 1
                    cur_mode = st["elk_active_mode"]
                    if cur_mode == "CUT_OFF" and prev_mode != "CUT_OFF":
                        cutoff_events += 1
                    prev_mode = cur_mode

                    row = {k: st.get(k, "") for k in CSV_FIELDS}
                    row["edge_flags"] = "|".join(st.get("edge_flags", []))
                    writer.writerow(row)

            d_rms = math.sqrt(sum(x * x for x in d_vals) / len(d_vals))
            hwa_ms_sorted = sorted(hwa_ms_vals)
            p95_ms = hwa_ms_sorted[int(0.95 * (len(hwa_ms_sorted) - 1))]
            srow = {
                "engine": eng,
                "version": ver,
                "scenario": sc_key,
                "duration_s": DURATION_S,
                "ticks": TICKS,
                "d_min_m": round(min(d_vals), 4),
                "d_max_m": round(max(d_vals), 4),
                "d_end_m": round(d_vals[-1], 4),
                "d_abs_max_m": round(max(abs(x) for x in d_vals), 4),
                "d_rms_m": round(d_rms, 4),
                "ay_abs_max_mps2": round(max(ay_vals), 3),
                "steer_abs_max_deg": round(max(steer_vals), 2),
                "hwa_invalid_ticks": hwa_invalid_ticks,
                "elk_lka_ticks": elk_lka_ticks,
                "cutoff_events": cutoff_events,
                "mean_hwa_ms": round(statistics.mean(hwa_ms_vals), 3),
                "p95_hwa_ms": round(p95_ms, 3),
                "log_csv": str(csv_path.relative_to(LOGS_DIR.parent)).replace("\\", "/"),
            }
            summary_rows.append(srow)
            print(
                f"{eng:10s} | {sc_key:20s} | d=[{srow['d_min_m']:+.3f}, {srow['d_max_m']:+.3f}] "
                f"rms={srow['d_rms_m']:.3f}m | ay_max={srow['ay_abs_max_mps2']:.2f} | "
                f"inv={hwa_invalid_ticks:3d} | elk={elk_lka_ticks:3d} | hwa={srow['mean_hwa_ms']:.2f}ms"
            )

    summary_csv = LOGS_DIR / "summary.csv"
    with summary_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    summary_json = LOGS_DIR / "summary.json"
    summary_json.write_text(json.dumps(summary_rows, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved {len(summary_rows)} CSV logs + summary.csv/json to {LOGS_DIR} in {time.perf_counter() - t0_all:.1f}s")


if __name__ == "__main__":
    run_all()
