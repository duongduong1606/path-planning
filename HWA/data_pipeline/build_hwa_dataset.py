"""Build & Merge Unified HWA (LCC) 40 Hz Dataset with Zero Route Leakage.

Orchestrates:
  1. Noise calibration from comma2k19 (`calibrate_hwa_noise.py`)
  2. Real highway mining from comma2k19 (`mine_comma2k19_hwa.py`)
  3. Real HD-Map + 3D traffic mining from nuPlan 4 cities (`mine_nuplan_hwa.py`)
  4. Procedural edge-case & Lead-Follow lifecycle generation (`hwa_scenario_gen.py`)
  5. Merging into `unified_hwa/manifest_hwa.csv` + streaming train-only `normalization_hwa.json`
     with strict zero route-leakage verification.

Usage:
  python -m data_pipeline.build_hwa_dataset --smoke
  python -m data_pipeline.build_hwa_dataset --full
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from data_pipeline.calibrate_hwa_noise import calibrate_noise_profile
from data_pipeline.hwa_scenario_gen import generate_procedural_hwa
from data_pipeline.mine_comma2k19_hwa import mine_comma2k19
from data_pipeline.mine_nuplan_hwa import mine_nuplan
from data_pipeline.schema_hwa import (
    DEFAULT_DATA_ROOT,
    HISTORY_STEPS,
    NUM_OBS_FEATURES,
    OBS_CLIP_HIGH,
    OBS_CLIP_LOW,
    OBS_FEATURE_NAMES,
    SCHEMA_VERSION,
)


def merge_hwa_sources(
    source_dirs: list[Path],
    output_dir: Path = DEFAULT_DATA_ROOT / "unified_hwa",
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    unified_rows: list[dict[str, Any]] = []
    routes_by_split: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}

    for sdir in source_dirs:
        if not sdir.exists():
            print(f"[Merge] Skipping missing source dir: {sdir}")
            continue
        for mp in sorted(sdir.glob("manifest*.csv")):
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
        raise RuntimeError("No valid HWA HDF5 segments found across source directories!")

    # Strict zero route-leakage verification
    tv = routes_by_split["train"] & routes_by_split["val"]
    tt = routes_by_split["train"] & routes_by_split["test"]
    vt = routes_by_split["val"] & routes_by_split["test"]
    if tv or tt or vt:
        raise RuntimeError(
            f"DATA LEAKAGE DETECTED! train∩val={len(tv)}, train∩test={len(tt)}, val∩test={len(vt)}"
        )

    # Streaming train-only mean/std over clipped obs features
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
            sample_idx = np.unique(
                np.clip(np.concatenate([anchors, np.maximum(anchors - HISTORY_STEPS // 2, 0)]), 0, len(obs) - 1)
            )
            clipped = np.clip(obs[sample_idx], OBS_CLIP_LOW, OBS_CLIP_HIGH).astype(np.float64)
            feat_sum += clipped.sum(axis=0)
            feat_sq += (clipped * clipped).sum(axis=0)
            count += len(clipped)

    if count == 0:
        raise RuntimeError("No train anchors found for normalization!")

    mean = feat_sum / count
    var = np.maximum(feat_sq / count - mean * mean, 1e-6)
    std = np.maximum(np.sqrt(var), 0.05)

    norm_doc = {
        "schema_version": SCHEMA_VERSION,
        "feature_names": list(OBS_FEATURE_NAMES),
        "train_frames_sampled": int(count),
        "clip_low": OBS_CLIP_LOW.tolist(),
        "clip_high": OBS_CLIP_HIGH.tolist(),
        "mean": mean.astype(np.float32).tolist(),
        "std": std.astype(np.float32).tolist(),
    }
    (output_dir / "normalization_hwa.json").write_text(json.dumps(norm_doc, indent=2), encoding="utf-8")

    manifest_out = output_dir / "manifest_hwa.csv"
    with manifest_out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["hdf5_abs", "source", "route_id", "split", "num_anchors"])
        w.writeheader()
        w.writerows(unified_rows)

    by_split = {s: sum(r["num_anchors"] for r in unified_rows if r["split"] == s) for s in ("train", "val", "test")}
    print(f"[Merge HWA] Unified {len(unified_rows)} segments -> {manifest_out}")
    print(f"[Merge HWA] Anchors by split: {by_split} | Zero route leakage verified.")
    return manifest_out


def main() -> None:
    parser = argparse.ArgumentParser(description="Build HWA (LCC) 40 Hz unified dataset.")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--smoke", action="store_true", help="Fast smoke build (~50-100 MB) to verify pipeline.")
    parser.add_argument("--merge-only", action="store_true", help="Only merge already-mined sources.")
    parser.add_argument("--skip-nuplan", action="store_true", help="Skip nuPlan mining.")
    parser.add_argument("--skip-comma", action="store_true", help="Skip comma2k19 mining.")
    parser.add_argument("--skip-procedural", action="store_true", help="Skip procedural generation.")
    parser.add_argument("--nuplan-max-dbs", type=int, default=None, help="Cap nuPlan DBs per split (None = ALL).")
    parser.add_argument("--procedural-eps", type=int, default=180, help="Procedural episodes per scenario (non-smoke).")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    root = args.data_root
    noise_path = root / "real_noise_profile.json"
    c2k_dir = root / "mined_comma2k19_hwa"
    nup_dir = root / "mined_nuplan_hwa"
    proc_dir = root / "procedural_hwa"
    bench_dir = root / "benchmark_fixed_faults"
    unified_dir = root / "unified_hwa"

    if not args.merge_only:
        if not noise_path.exists():
            calibrate_noise_profile(output_path=noise_path, max_segments=60 if args.smoke else 250)
        if not args.skip_comma:
            mine_comma2k19(
                output_dir=c2k_dir,
                max_segments=24 if args.smoke else None,
                workers=args.workers,
            )
        if not args.skip_nuplan:
            mine_nuplan(
                output_dir=nup_dir,
                max_dbs_per_split=4 if args.smoke else args.nuplan_max_dbs,
                workers=args.workers,
            )
        if not args.skip_procedural:
            generate_procedural_hwa(
                output_dir=proc_dir,
                benchmark_dir=bench_dir,
                episodes_per_scenario=6 if args.smoke else args.procedural_eps,
                benchmark_episodes_per_scenario=2 if args.smoke else 8,
                noise_profile_path=noise_path,
            )

    merge_hwa_sources([c2k_dir, nup_dir, proc_dir, bench_dir], unified_dir)


if __name__ == "__main__":
    main()
