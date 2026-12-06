"""Automated Quality, Storage & Visual Sanity Auditor for HWA (LCC) 40 Hz Dataset."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import h5py
import numpy as np

from data_pipeline.schema_hwa import (
    ACC_TARGET_SLOT,
    ANOMALY_FLAG_NAMES,
    DEFAULT_DATA_ROOT,
    GT_IDX,
    HWA_SCENARIO_BUCKETS,
    NUM_SCENARIO_BUCKETS,
    OBJ_IDX,
    OBS_IDX,
)


def audit_hwa_dataset(
    unified_dir: Path = DEFAULT_DATA_ROOT / "unified_hwa",
    report_dir: Path = DEFAULT_DATA_ROOT / "audit_report",
    make_plots: bool = True,
) -> dict:
    manifest_path = unified_dir / "manifest_hwa.csv"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing unified manifest: {manifest_path}")

    with manifest_path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    total_bytes = 0
    nan_segments = 0
    total_frames = 0
    total_anchors = 0
    acc_valid_anchors = 0
    bucket_counts = {sp: np.zeros(NUM_SCENARIO_BUCKETS, dtype=np.int64) for sp in ("train", "val", "test")}
    anom_counts = np.zeros(len(ANOMALY_FLAG_NAMES), dtype=np.int64)
    source_segments: dict[str, int] = {}
    sample_examples: dict[str, str] = {}

    for r in rows:
        p = Path(r["hdf5_abs"])
        sp = r["split"]
        src = r["source"]
        source_segments[src] = source_segments.get(src, 0) + 1
        if not p.exists():
            continue
        total_bytes += p.stat().st_size
        with h5py.File(p, "r") as hf:
            obs = hf["obs"][:]
            objs = hf["objects"][:]
            gt = hf["gt_hwa"][:]
            anc = hf["anchors"][:]
            bkt = hf["anchor_buckets"][:]
            sc_attr = str(hf.attrs.get("scenario", ""))
            if sc_attr and sc_attr not in sample_examples:
                sample_examples[sc_attr] = str(p)

        total_frames += len(obs)
        total_anchors += len(anc)
        if not (np.all(np.isfinite(obs)) and np.all(np.isfinite(objs)) and np.all(np.isfinite(gt))):
            nan_segments += 1
        if len(anc) > 0:
            acc_valid_anchors += int((objs[anc, ACC_TARGET_SLOT, OBJ_IDX["valid"]] > 0.5).sum())
            if sp in bucket_counts:
                bucket_counts[sp] += np.bincount(bkt, minlength=NUM_SCENARIO_BUCKETS)
            anom_counts += (gt[anc, 18:24] > 0.5).sum(axis=0).astype(np.int64)

    inv_buckets = {v: k for k, v in HWA_SCENARIO_BUCKETS.items()}
    report = {
        "unified_dir": str(unified_dir),
        "num_segments": len(rows),
        "total_size_mb": round(total_bytes / (1024.0 * 1024.0), 2),
        "bytes_per_frame": round(total_bytes / max(total_frames, 1), 1),
        "total_frames_40hz": int(total_frames),
        "total_anchors": int(total_anchors),
        "nan_or_inf_segments": int(nan_segments),
        "acc_target_valid_pct": round(100.0 * acc_valid_anchors / max(total_anchors, 1), 2),
        "segments_by_source": source_segments,
        "anchors_by_bucket": {
            sp: {inv_buckets[i]: int(bucket_counts[sp][i]) for i in range(NUM_SCENARIO_BUCKETS)}
            for sp in ("train", "val", "test")
        },
        "anomaly_flag_counts": {
            ANOMALY_FLAG_NAMES[i]: int(anom_counts[i]) for i in range(len(ANOMALY_FLAG_NAMES))
        },
    }

    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "audit_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    if make_plots and sample_examples:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            fig_dir = report_dir / "figures"
            fig_dir.mkdir(parents=True, exist_ok=True)
            for sc_name in ("asym_lane_widening", "truck_avoid_clear_opp", "lead_follow_exit_and_neg"):
                if sc_name not in sample_examples:
                    continue
                with h5py.File(sample_examples[sc_name], "r") as hf:
                    obs = hf["obs"][:]
                    gt = hf["gt_hwa"][:]
                t = np.arange(len(obs)) * 0.025
                fig, axes = plt.subplots(3, 1, figsize=(9, 7), sharex=True)
                axes[0].plot(t, obs[:, 0], label="left_c0 (measured)")
                axes[0].plot(t, obs[:, 4], label="right_c0 (measured)")
                axes[0].plot(t, gt[:, 7], "--", label="clean_center_y0 (GT)")
                axes[0].set_ylabel("Lateral y [m]"); axes[0].legend(loc="upper right"); axes[0].grid(True, alpha=0.3)
                axes[0].set_title(f"HWA Audit Sanity Check: {sc_name}")

                axes[1].plot(t, gt[:, 4], label="GT wp_y(2.5s)")
                axes[1].plot(t, gt[:, GT_IDX["desired_offset_m"]], "--", label="desired_offset_m")
                axes[1].set_ylabel("Target [m]"); axes[1].legend(loc="upper right"); axes[1].grid(True, alpha=0.3)

                axes[2].plot(t, gt[:, GT_IDX["lcc_mode_id"]], label="lcc_mode_id")
                axes[2].plot(t, obs[:, OBS_IDX["measured_lane_width"]], alpha=0.6, label="lane_width [m]")
                axes[2].set_xlabel("Time [s]"); axes[2].legend(loc="upper right"); axes[2].grid(True, alpha=0.3)

                fig.tight_layout()
                fig.savefig(fig_dir / f"sanity_{sc_name}.png", dpi=130)
                plt.close(fig)
        except Exception as exc:
            print(f"[Audit] Skipped plotting: {exc}")

    print(f"[Audit HWA] Segments={report['num_segments']} | Size={report['total_size_mb']} MB "
          f"({report['bytes_per_frame']} B/frame) | Anchors={report['total_anchors']:,} | NaN={nan_segments}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit unified HWA 40 Hz dataset.")
    parser.add_argument("--root", type=Path, default=DEFAULT_DATA_ROOT / "unified_hwa")
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_DATA_ROOT / "audit_report")
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    audit_hwa_dataset(args.root, args.report_dir, make_plots=not args.no_plots)


if __name__ == "__main__":
    main()
