"""Calibrate realistic camera lane perception noise & dropout statistics from comma2k19.

Reads processed 20 Hz comma2k19 HDF5 segments (C:/Users/PC/Path_planning/NN/data/processed)
and measures frame-to-frame jitter (c0..c3), lane-width error, single/both-side dropout rates,
and asymmetric width-change events. Saves `real_noise_profile.json` under D:/Path_planning/HWA_data/.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import h5py
import numpy as np

from data_pipeline.schema_hwa import COMMA2K19_PROCESSED_ROOT, DEFAULT_DATA_ROOT


def calibrate_noise_profile(
    processed_root: Path = COMMA2K19_PROCESSED_ROOT,
    output_path: Path = DEFAULT_DATA_ROOT / "real_noise_profile.json",
    max_segments: int = 250,
) -> dict:
    manifest = processed_root / "manifest.csv"
    if not manifest.exists():
        raise FileNotFoundError(f"comma2k19 manifest not found: {manifest}")

    with manifest.open(newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r.get("split") == "train"]

    step = max(1, len(rows) // max_segments)
    chosen = rows[::step][:max_segments]

    dc0_list, dc1_list, dc2_list, dc3_list = [], [], [], []
    width_list, dw_dt_list = [], []
    total_frames = 0
    single_drop_frames = 0
    both_drop_frames = 0
    drop_run_lengths: list[int] = []

    for row in chosen:
        h5_path = processed_root / row["hdf5"]
        if not h5_path.exists():
            continue
        with h5py.File(h5_path, "r") as f:
            feats = f["features"][:].astype(np.float32)
            obs_mask = f["lane_observed"][:] if "lane_observed" in f else np.stack(
                [feats[:, 8] >= 0.4, feats[:, 9] >= 0.4], axis=1
            )

        n = len(feats)
        if n < 20:
            continue
        total_frames += n
        both_ok = obs_mask[:, 0] & obs_mask[:, 1]
        single_drop = obs_mask[:, 0] ^ obs_mask[:, 1]
        both_drop = (~obs_mask[:, 0]) & (~obs_mask[:, 1])

        single_drop_frames += int(single_drop.sum())
        both_drop_frames += int(both_drop.sum())

        # Measure dropout run lengths (at 20 Hz -> convert to seconds)
        run = 0
        for flag in (single_drop | both_drop):
            if flag:
                run += 1
            elif run > 0:
                drop_run_lengths.append(run)
                run = 0
        if run > 0:
            drop_run_lengths.append(run)

        # Frame-to-frame high-pass residuals (2nd difference / sqrt(6)) on valid consecutive triples
        valid3 = both_ok[:-2] & both_ok[1:-1] & both_ok[2:]
        if np.any(valid3):
            for base in (0, 4):
                dd0 = (feats[2:, base] - 2.0 * feats[1:-1, base] + feats[:-2, base])[valid3] / np.sqrt(6.0)
                dd1 = (feats[2:, base + 1] - 2.0 * feats[1:-1, base + 1] + feats[:-2, base + 1])[valid3] / np.sqrt(6.0)
                dd2 = (feats[2:, base + 2] - 2.0 * feats[1:-1, base + 2] + feats[:-2, base + 2])[valid3] / np.sqrt(6.0)
                dd3 = (feats[2:, base + 3] - 2.0 * feats[1:-1, base + 3] + feats[:-2, base + 3])[valid3] / np.sqrt(6.0)
                dc0_list.append(dd0)
                dc1_list.append(dd1)
                dc2_list.append(dd2)
                dc3_list.append(dd3)

            w = (feats[:, 0] - feats[:, 4])
            valid2 = both_ok[:-1] & both_ok[1:] & (w[:-1] > 2.0) & (w[:-1] < 6.0) & (w[1:] > 2.0) & (w[1:] < 6.0)
            if np.any(valid2):
                width_list.append(w[1:][valid2])
                dw_dt_list.append((w[1:] - w[:-1])[valid2] * 20.0)

    def _robust_std(chunks: list[np.ndarray], fallback: float) -> float:
        if not chunks:
            return fallback
        arr = np.concatenate(chunks)
        arr = arr[np.isfinite(arr)]
        if len(arr) < 10:
            return fallback
        # MAD-based robust sigma + p95 clip
        mad = float(np.median(np.abs(arr - np.median(arr))))
        return float(np.clip(1.4826 * mad, 1e-6, 10.0))

    widths = np.concatenate(width_list) if width_list else np.array([3.6], dtype=np.float32)
    dw_dt = np.concatenate(dw_dt_list) if dw_dt_list else np.array([0.0], dtype=np.float32)
    drop_s = np.asarray(drop_run_lengths, dtype=np.float32) / 20.0 if drop_run_lengths else np.array([0.5])

    profile = {
        "source": str(processed_root),
        "segments_sampled": len(chosen),
        "total_frames_20hz": int(total_frames),
        "c0_jitter_std_m": round(_robust_std(dc0_list, 0.045), 5),
        "c1_jitter_std_rad": round(_robust_std(dc1_list, 0.004), 6),
        "c2_jitter_std_inv_m": round(_robust_std(dc2_list, 0.0004), 7),
        "c3_jitter_std_inv_m2": round(_robust_std(dc3_list, 1.0e-5), 8),
        "lane_width_mean_m": round(float(np.mean(widths)), 4),
        "lane_width_std_m": round(float(np.std(widths)), 4),
        "lane_width_p05_m": round(float(np.percentile(widths, 5)), 4),
        "lane_width_p95_m": round(float(np.percentile(widths, 95)), 4),
        "lane_width_rate_p95_mps": round(float(np.percentile(np.abs(dw_dt), 95)), 4),
        "single_side_drop_rate": round(single_drop_frames / max(total_frames, 1), 5),
        "both_side_drop_rate": round(both_drop_frames / max(total_frames, 1), 5),
        "dropout_duration_p50_s": round(float(np.percentile(drop_s, 50)), 3),
        "dropout_duration_p90_s": round(float(np.percentile(drop_s, 90)), 3),
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(profile, indent=2), encoding="utf-8")
    print(f"[Calibrate] Wrote real noise profile to {output_path}:")
    print(json.dumps(profile, indent=2))
    return profile


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate HWA lane noise profile from comma2k19.")
    parser.add_argument("--processed-root", type=Path, default=COMMA2K19_PROCESSED_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_DATA_ROOT / "real_noise_profile.json")
    parser.add_argument("--max-segments", type=int, default=250)
    args = parser.parse_args()
    calibrate_noise_profile(args.processed_root, args.output, args.max_segments)


if __name__ == "__main__":
    main()
