"""Merge nuPlan, comma2k19, and Procedural VN HDF5 v2 manifests + compute train-only normalization."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from data_pipeline.schema_v2 import (
    DEFAULT_DATA_ROOT,
    HISTORY_STEPS,
    NUM_OBS_FEATURES,
    OBS_CLIP_HIGH,
    OBS_CLIP_LOW,
    OBS_FEATURE_NAMES,
)


def build_unified(
    source_dirs: list[Path],
    output_dir: Path = DEFAULT_DATA_ROOT / "unified_v2",
    dedup_cross_split: bool = False,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    unified_rows: list[dict[str, Any]] = []
    routes_by_split: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}

    for sdir in source_dirs:
        if not sdir.exists():
            print(f"[Merge] Skipping missing source dir: {sdir}")
            continue
        manifests = sorted(sdir.glob("manifest*.csv"))
        for mp in manifests:
            with mp.open(newline="", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    h5_abs = (sdir / row["hdf5"]).resolve()
                    if not h5_abs.is_file():
                        continue
                    split = row["split"]
                    route_key = f"{row['source']}::{row['route_id']}"
                    routes_by_split.setdefault(split, set()).add(route_key)
                    unified_rows.append({
                        "hdf5_abs": str(h5_abs),
                        "source": row["source"],
                        "route_id": row["route_id"],
                        "split": split,
                        "num_anchors": int(row["num_anchors"]),
                    })

    if not unified_rows:
        raise RuntimeError("No valid HDF5 segments found across source directories!")

    if dedup_cross_split:
        # Resolve exact duplicate routes across splits (e.g. nuPlan mini subset overlapping train/val)
        # Priority: keep in test > val > train so held-out test stays intact.
        test_keys = routes_by_split["test"]
        val_keys = routes_by_split["val"] - test_keys
        filtered_rows: list[dict[str, Any]] = []
        dropped = {"train": 0, "val": 0, "test": 0}
        for r in unified_rows:
            rk = f"{r['source']}::{r['route_id']}"
            sp = r["split"]
            if sp == "val" and rk in test_keys:
                dropped["val"] += 1
                continue
            if sp == "train" and (rk in test_keys or rk in val_keys):
                dropped["train"] += 1
                continue
            filtered_rows.append(r)
        if any(dropped.values()):
            print(f"[Merge] Deduplicated cross-split exact route overlaps (priority test>val>train): dropped {dropped}")
        unified_rows = filtered_rows
        routes_by_split = {"train": set(), "val": set(), "test": set()}
        for r in unified_rows:
            routes_by_split[r["split"]].add(f"{r['source']}::{r['route_id']}")

    # Zero route-leakage verification
    tv_overlap = routes_by_split["train"] & routes_by_split["val"]
    tt_overlap = routes_by_split["train"] & routes_by_split["test"]
    vt_overlap = routes_by_split["val"] & routes_by_split["test"]
    if tv_overlap or tt_overlap or vt_overlap:
        raise RuntimeError(
            f"DATA LEAKAGE DETECTED! train∩val={len(tv_overlap)}, train∩test={len(tt_overlap)}, val∩test={len(vt_overlap)}"
        )

    # Streaming train-only mean/std computation over clipped obs features
    count = 0
    feat_sum = np.zeros(NUM_OBS_FEATURES, dtype=np.float64)
    feat_sq = np.zeros(NUM_OBS_FEATURES, dtype=np.float64)

    for row in unified_rows:
        if row["split"] != "train":
            continue
        with h5py.File(row["hdf5_abs"], "r") as f:
            obs = f["obs"][:]
            anchors = f["anchors"][:]
            if len(anchors) == 0:
                continue
            # Sample anchor frames (and a few history steps) for fast exact stats
            sample_idx = np.unique(np.clip(np.concatenate([anchors, np.maximum(anchors - HISTORY_STEPS // 2, 0)]), 0, len(obs) - 1))
            clipped = np.clip(obs[sample_idx], OBS_CLIP_LOW, OBS_CLIP_HIGH).astype(np.float64)
            feat_sum += clipped.sum(axis=0)
            feat_sq += (clipped * clipped).sum(axis=0)
            count += len(clipped)

    if count == 0:
        raise RuntimeError("No train anchors found for normalization!")

    mean = feat_sum / count
    var = np.maximum(feat_sq / count - mean * mean, 1e-6)
    std = np.sqrt(var)
    # Prevent tiny std on near-constant discrete/status channels
    std = np.maximum(std, 0.05)

    norm_doc = {
        "schema_version": "elk_lka_v2_40hz_t80",
        "feature_names": list(OBS_FEATURE_NAMES),
        "train_frames_sampled": int(count),
        "clip_low": OBS_CLIP_LOW.tolist(),
        "clip_high": OBS_CLIP_HIGH.tolist(),
        "mean": mean.astype(np.float32).tolist(),
        "std": std.astype(np.float32).tolist(),
    }
    (output_dir / "normalization_v2.json").write_text(json.dumps(norm_doc, indent=2), encoding="utf-8")

    manifest_out = output_dir / "manifest_v2.csv"
    with manifest_out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["hdf5_abs", "source", "route_id", "split", "num_anchors"])
        w.writeheader()
        w.writerows(unified_rows)

    by_split = {s: sum(r["num_anchors"] for r in unified_rows if r["split"] == s) for s in ("train", "val", "test")}
    print(f"[Merge] Unified {len(unified_rows)} segments -> {manifest_out}")
    print(f"[Merge] Anchors by split: {by_split} | Zero route leakage verified.")
    return manifest_out


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge mined & procedural HDF5 v2 sources into unified dataset.")
    parser.add_argument(
        "--sources",
        type=Path,
        nargs="+",
        default=[
            DEFAULT_DATA_ROOT / "mined_nuplan_v2",
            DEFAULT_DATA_ROOT / "mined_comma2k19_v2",
            DEFAULT_DATA_ROOT / "procedural_vn_v2",
        ],
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_DATA_ROOT / "unified_v2")
    parser.add_argument(
        "--dedup-cross-split",
        action="store_true",
        help="Drop exact duplicate route_ids from lower-priority splits (priority: test > val > train).",
    )
    args = parser.parse_args()
    build_unified(args.sources, args.output, dedup_cross_split=args.dedup_cross_split)


if __name__ == "__main__":
    main()
