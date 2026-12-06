"""Automated Data Quality, Leakage & Distribution Auditor for HDF5 v2 (40 Hz, T=80)."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from data_pipeline.schema_v2 import (
    DEFAULT_DATA_ROOT,
    FAULT_FLAG_NAMES,
    GT_IDX,
    NUM_GT_FEATURES,
    NUM_OBS_FEATURES,
    SCENARIO_BUCKETS,
)

INV_BUCKETS = {v: k for k, v in SCENARIO_BUCKETS.items()}
OBJ_CLASS_NAMES = {
    1: "car",
    2: "truck_bus",
    3: "motorbike_bicycle",
    4: "pedestrian",
    5: "barrier_cone",
}


def audit_dataset(unified_dir: Path) -> dict[str, Any]:
    manifest = unified_dir / "manifest_v2.csv"
    if not manifest.is_file():
        raise FileNotFoundError(f"Missing {manifest}")

    with manifest.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    routes_by_split: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
    anchors_by_source: dict[str, int] = {}
    anchors_by_split: dict[str, int] = {"train": 0, "val": 0, "test": 0}
    bucket_counts: dict[str, int] = {k: 0 for k in SCENARIO_BUCKETS}
    fault_counts: dict[str, int] = {k: 0 for k in FAULT_FLAG_NAMES}
    obj_class_counts: dict[str, int] = {v: 0 for v in OBJ_CLASS_NAMES.values()}

    d_abs_all: list[np.ndarray] = []
    vlat_abs_all: list[np.ndarray] = []
    cutoff_total = 0
    nan_inf_count = 0
    total_anchors = 0

    for row in rows:
        split = row["split"]
        src = row["source"]
        routes_by_split.setdefault(split, set()).add(f"{src}::{row['route_id']}")
        with h5py.File(row["hdf5_abs"], "r") as f:
            obs = f["obs"][:]
            objs = f["objects"][:]
            gt = f["gt_clean"][:]
            anchors = f["anchors"][:]

            if obs.shape[1] != NUM_OBS_FEATURES or gt.shape[1] != NUM_GT_FEATURES:
                raise ValueError(f"Schema mismatch in {row['hdf5_abs']}")
            if not (np.all(np.isfinite(obs)) and np.all(np.isfinite(objs)) and np.all(np.isfinite(gt))):
                nan_inf_count += 1

            n_a = len(anchors)
            if n_a == 0:
                continue
            total_anchors += n_a
            anchors_by_split[split] = anchors_by_split.get(split, 0) + n_a
            anchors_by_source[src] = anchors_by_source.get(src, 0) + n_a

            ga = gt[anchors]
            d_abs_all.append(np.abs(ga[:, GT_IDX["d_center_true"]]))
            vlat_abs_all.append(np.abs(ga[:, GT_IDX["v_lat_true"]]))
            cutoff_total += int(np.sum(ga[:, GT_IDX["in_cutoff_zone"]] > 0.5))

            for bi in ga[:, GT_IDX["scenario_bucket_id"]].astype(int):
                bname = INV_BUCKETS.get(int(bi), "clean_cruise")
                bucket_counts[bname] += 1

            for fi, fname in enumerate(FAULT_FLAG_NAMES):
                fault_counts[fname] += int(np.sum(ga[:, 12 + fi] > 0.5))

            oa = objs[anchors]
            valid_objs = oa[oa[:, :, 8] > 0.5]
            for cid, cname in OBJ_CLASS_NAMES.items():
                obj_class_counts[cname] += int(np.sum(np.round(valid_objs[:, 7]) == cid))

    leakage = (
        len(routes_by_split["train"] & routes_by_split["val"])
        + len(routes_by_split["train"] & routes_by_split["test"])
        + len(routes_by_split["val"] & routes_by_split["test"])
    )

    d_all = np.concatenate(d_abs_all) if d_abs_all else np.zeros(1)
    v_all = np.concatenate(vlat_abs_all) if vlat_abs_all else np.zeros(1)

    report = {
        "segments": len(rows),
        "total_anchors": total_anchors,
        "nan_inf_segments": nan_inf_count,
        "route_leakage_count": leakage,
        "anchors_by_split": anchors_by_split,
        "anchors_by_source": anchors_by_source,
        "cutoff_zone_pct": round(100.0 * cutoff_total / max(total_anchors, 1), 2),
        "d_center_abs_buckets_pct": {
            "<0.10m": round(float(100.0 * np.mean(d_all < 0.10)), 2),
            "0.10-0.35m": round(float(100.0 * np.mean((d_all >= 0.10) & (d_all < 0.35))), 2),
            "0.35-0.80m": round(float(100.0 * np.mean((d_all >= 0.35) & (d_all < 0.80))), 2),
            ">=0.80m": round(float(100.0 * np.mean(d_all >= 0.80)), 2),
        },
        "v_lat_abs_buckets_pct": {
            "<0.15m/s": round(float(100.0 * np.mean(v_all < 0.15)), 2),
            "0.15-0.50m/s": round(float(100.0 * np.mean((v_all >= 0.15) & (v_all < 0.50))), 2),
            ">=0.50m/s": round(float(100.0 * np.mean(v_all >= 0.50)), 2),
        },
        "scenario_buckets_pct": {
            k: round(100.0 * v / max(total_anchors, 1), 2) for k, v in bucket_counts.items()
        },
        "fault_flags_pct": {
            k: round(100.0 * v / max(total_anchors, 1), 2) for k, v in fault_counts.items()
        },
        "object_class_instances": obj_class_counts,
    }

    md_lines = [
        "# ELK/LKA Unified HDF5 v2 (40 Hz, T=80) Data Audit Report",
        "",
        f"- **Segments**: `{report['segments']}` | **Total Anchors**: `{report['total_anchors']}`",
        f"- **NaN/Inf Segments**: `{report['nan_inf_segments']}` | **Route Leakage**: `{report['route_leakage_count']}`",
        f"- **Cut-off Zone (`|d|<0.10m & |v_lat|<0.15m/s`)**: `{report['cutoff_zone_pct']}%`",
        "",
        "## Split & Source Breakdown",
        f"- Splits: `{report['anchors_by_split']}`",
        f"- Sources: `{report['anchors_by_source']}`",
        "",
        "## Lateral Offset & Velocity Coverage (Problem 1)",
        f"- `|d_center|` buckets: `{report['d_center_abs_buckets_pct']}`",
        f"- `|v_lat|` buckets: `{report['v_lat_abs_buckets_pct']}`",
        "",
        "## Scenario Buckets (%)",
        *[f"- `{k}`: **{v}%**" for k, v in report["scenario_buckets_pct"].items()],
        "",
        "## Active Fault Flags (%)",
        *[f"- `{k}`: **{v}%**" for k, v in report["fault_flags_pct"].items()],
        "",
        "## Object Class Instances",
        *[f"- `{k}`: `{v}`" for k, v in report["object_class_instances"].items()],
    ]
    md_path = unified_dir / "audit_report.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"[Audit] Report saved to {md_path}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit unified HDF5 v2 dataset.")
    parser.add_argument("--root", type=Path, default=DEFAULT_DATA_ROOT / "unified_v2")
    args = parser.parse_args()
    rep = audit_dataset(args.root)
    print(rep)


if __name__ == "__main__":
    main()
