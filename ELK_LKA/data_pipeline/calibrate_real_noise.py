r"""Calibrate real-world camera perception noise & fault statistics from comma2k19 PolarRCNN cache.

Scans `lane_cache_polarrcnn_ft_e15/*.npz` (up to all 2,035 segments), projects detected
pixel lanes into ego-frame metric cubics (c0..c3), and extracts empirical distributions of:
  - Frame-to-frame measurement jitter (c0, c1, c2) by brightness & curvature regime
  - Single-line & full double-line dropout rates and durations
  - Pre-dropout confidence decay slopes
  - Sudden c0 jump magnitudes (ghost snaps / ramp splits)
  - Abnormal lane-width statistics (narrowing, widening, ramp fan-out)

Outputs `D:\Path_planning\ELK_LKA_data\calibration\comma2k19_noise_profile.json`.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import time
from typing import Any

import numpy as np

from data_pipeline.schema_v2 import DEFAULT_DATA_ROOT, POLARRCNN_CACHE_ROOT

# comma2k19 camera intrinsics
FX, FY, CX, CY = 910.0, 910.0, 582.0, 437.0
NOMINAL_LANE_WIDTH_M = 3.7
LANE_MIN_X_M, LANE_MAX_X_M = 5.0, 60.0


def estimate_segment_calibration(
    left_pts: np.ndarray,
    left_off: np.ndarray,
    right_pts: np.ndarray,
    right_off: np.ndarray,
    step: int = 3,
) -> tuple[float, float] | None:
    """Estimate (pitch_rad, height_m) from vanishing points and 3.7 m nominal width."""
    n = len(left_off) - 1
    vanishing_v: list[float] = []
    width_px_list: list[tuple[float, float]] = []

    for i in range(0, n, step):
        lp = left_pts[left_off[i] : left_off[i + 1]]
        rp = right_pts[right_off[i] : right_off[i + 1]]
        if len(lp) < 4 or len(rp) < 4:
            continue
        a1, b1 = np.polyfit(lp[:, 1], lp[:, 0], 1)
        a2, b2 = np.polyfit(rp[:, 1], rp[:, 0], 1)
        if abs(a1 - a2) > 1e-6:
            vanishing_v.append(float((b2 - b1) / (a1 - a2)))
        for v in (600.0, 700.0, 800.0):
            width_px_list.append((v, abs((a2 * v + b2) - (a1 * v + b1))))

    if len(vanishing_v) < 8:
        return None
    horizon_v = float(np.median(vanishing_v))
    pitch = float(np.arctan((CY - horizon_v) / FY))

    heights = []
    for v, pw in width_px_list:
        image_y = (v - CY) / FY
        ray_z = -np.sin(pitch) - image_y * np.cos(pitch)
        if ray_z < -1e-5 and pw > 20.0:
            h = NOMINAL_LANE_WIDTH_M * (-ray_z) * FX / pw
            if 1.0 <= h <= 1.8:
                heights.append(h)
    if len(heights) < 8:
        return None
    return pitch, float(np.median(heights))


def fit_ground_cubic(pts: np.ndarray, pitch: float, height_m: float) -> np.ndarray | None:
    """Project pixel points (u, v) to flat-road ego frame (x, y_left) and fit cubic."""
    if len(pts) < 4:
        return None
    u = pts[:, 0].astype(np.float64)
    v = pts[:, 1].astype(np.float64)
    image_x = (u - CX) / FX
    image_y = (v - CY) / FY
    ray_x = np.cos(pitch) + image_y * np.sin(pitch)
    ray_y = -image_x
    ray_z = -np.sin(pitch) - image_y * np.cos(pitch)
    valid = ray_z < -1e-6
    if valid.sum() < 4:
        return None
    scale = -height_m / ray_z[valid]
    x = scale * ray_x[valid]
    y = scale * ray_y[valid]
    keep = np.isfinite(x) & np.isfinite(y) & (x >= LANE_MIN_X_M) & (x <= LANE_MAX_X_M)
    x, y = x[keep], y[keep]
    if len(x) < 4 or (x.max() - x.min()) < 8.0:
        return None
    deg = 3 if (x.max() - x.min()) >= 22.0 else 2
    coeffs = np.polynomial.polynomial.polyfit(x, y, deg)
    pred = np.polynomial.polynomial.polyval(x, coeffs)
    if float(np.median(np.abs(y - pred))) > 0.35:
        return None
    out = np.zeros(4, dtype=np.float32)
    out[: deg + 1] = coeffs
    return out


def _run_lengths(mask: np.ndarray) -> list[int]:
    """Return lengths of consecutive True runs in a 1D boolean array."""
    if not np.any(mask):
        return []
    padded = np.concatenate(([False], mask, [False]))
    starts = np.flatnonzero(padded[1:] & ~padded[:-1])
    ends = np.flatnonzero(~padded[1:] & padded[:-1])
    return (ends - starts).tolist()


def analyze_single_npz(npz_path: Path) -> dict[str, Any] | None:
    """Extract empirical perception noise & dropout stats from one PolarRCNN cache file."""
    try:
        with np.load(npz_path, allow_pickle=False) as d:
            l_pts = d["left_points"]
            l_off = d["left_offsets"]
            r_pts = d["right_points"]
            r_off = d["right_offsets"]
            l_conf = d["left_confidence"].astype(np.float32)
            r_conf = d["right_confidence"].astype(np.float32)
            bright = d["brightness"].astype(np.float32)
    except Exception:
        return None

    n = len(l_conf)
    if n < 100:
        return None

    cal = estimate_segment_calibration(l_pts, l_off, r_pts, r_off)
    if cal is None:
        return None
    pitch, height_m = cal

    left_c = np.full((n, 4), np.nan, dtype=np.float32)
    right_c = np.full((n, 4), np.nan, dtype=np.float32)
    for i in range(n):
        c_l = fit_ground_cubic(l_pts[l_off[i] : l_off[i + 1]], pitch, height_m)
        if c_l is not None:
            left_c[i] = c_l
        c_r = fit_ground_cubic(r_pts[r_off[i] : r_off[i + 1]], pitch, height_m)
        if c_r is not None:
            right_c[i] = c_r

    has_l = np.isfinite(left_c[:, 0])
    has_r = np.isfinite(right_c[:, 0])
    both = has_l & has_r
    single_drop = has_l ^ has_r
    full_drop = (~has_l) & (~has_r)

    # Frame-to-frame differences where consecutive frames are both observed
    consec_l = has_l[1:] & has_l[:-1]
    consec_r = has_r[1:] & has_r[:-1]
    dc0 = np.concatenate([
        np.diff(left_c[:, 0])[consec_l],
        np.diff(right_c[:, 0])[consec_r],
    ])
    dc1 = np.concatenate([
        np.diff(left_c[:, 1])[consec_l],
        np.diff(right_c[:, 1])[consec_r],
    ])
    dc2 = np.concatenate([
        np.diff(left_c[:, 2])[consec_l],
        np.diff(right_c[:, 2])[consec_r],
    ])

    # Split jitter by low-light vs normal brightness (threshold ~65/255)
    b_mid = bright[1:]
    low_light_l = consec_l & (b_mid < 65.0)
    low_light_r = consec_r & (b_mid < 65.0)
    dc0_dark = np.concatenate([
        np.diff(left_c[:, 0])[low_light_l],
        np.diff(right_c[:, 0])[low_light_r],
    ])

    # Sudden c0 jumps (> 0.25 m in 50 ms)
    abs_dc0 = np.abs(dc0)
    jumps = abs_dc0[(abs_dc0 >= 0.25) & (abs_dc0 <= 2.5)]

    # Lane widths when both boundaries observed
    widths = (left_c[both, 0] - right_c[both, 0])
    widths = widths[(widths >= 1.8) & (widths <= 7.5)]

    # Width gradient dw/dx = left_c1 - right_c1 (divergence at ramps/splits)
    dw_dx = np.abs(left_c[both, 1] - right_c[both, 1])
    dw_dx = dw_dx[dw_dx <= 0.35]

    # Pre-dropout confidence decay (mean conf 1..3 frames before loss)
    pre_drop_slopes: list[float] = []
    for has_side, conf_side in ((has_l, l_conf), (has_r, r_conf)):
        drop_starts = np.flatnonzero((~has_side[3:]) & has_side[2:-1] & has_side[1:-2] & has_side[:-3]) + 3
        for idx in drop_starts:
            slope = float(conf_side[idx - 1] - conf_side[idx - 3]) / 0.10  # per second
            pre_drop_slopes.append(slope)

    # Filter out extreme jump outliers for steady-state jitter estimate
    steady_dc0 = dc0[abs_dc0 < 0.25]
    steady_dc1 = dc1[np.abs(dc1) < 0.05]
    steady_dc2 = dc2[np.abs(dc2) < 0.005]
    steady_dark = dc0_dark[np.abs(dc0_dark) < 0.25]

    return {
        "frames": int(n),
        "both_frames": int(both.sum()),
        "single_drop_frames": int(single_drop.sum()),
        "full_drop_frames": int(full_drop.sum()),
        "single_drop_runs": _run_lengths(single_drop),
        "full_drop_runs": _run_lengths(full_drop),
        "sigma_c0": float(np.std(steady_dc0) / np.sqrt(2.0)) if len(steady_dc0) > 20 else np.nan,
        "sigma_c1": float(np.std(steady_dc1) / np.sqrt(2.0)) if len(steady_dc1) > 20 else np.nan,
        "sigma_c2": float(np.std(steady_dc2) / np.sqrt(2.0)) if len(steady_dc2) > 20 else np.nan,
        "sigma_c0_dark": float(np.std(steady_dark) / np.sqrt(2.0)) if len(steady_dark) > 20 else np.nan,
        "jump_count": int(len(jumps)),
        "jump_samples": jumps[:50].tolist(),
        "width_p05": float(np.percentile(widths, 5)) if len(widths) > 20 else np.nan,
        "width_p50": float(np.percentile(widths, 50)) if len(widths) > 20 else np.nan,
        "width_p95": float(np.percentile(widths, 95)) if len(widths) > 20 else np.nan,
        "abnormal_width_frac": float(np.mean((widths < 2.8) | (widths > 4.4))) if len(widths) > 20 else 0.0,
        "dw_dx_p95": float(np.percentile(dw_dx, 95)) if len(dw_dx) > 20 else np.nan,
        "pre_drop_slopes": pre_drop_slopes[:30],
    }


def calibrate_all(
    cache_root: Path = POLARRCNN_CACHE_ROOT,
    output_path: Path = DEFAULT_DATA_ROOT / "calibration" / "comma2k19_noise_profile.json",
    limit: int | None = None,
    workers: int = 8,
) -> dict[str, Any]:
    t0 = time.time()
    npz_files = sorted(cache_root.rglob("*.npz"))
    if limit is not None:
        npz_files = npz_files[:limit]
    print(f"[Calibrate] Scanning {len(npz_files)} PolarRCNN cache segments with {workers} workers...")

    results: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(analyze_single_npz, p) for p in npz_files]
        for idx, fut in enumerate(as_completed(futs), start=1):
            res = fut.result()
            if res is not None:
                results.append(res)
            if idx % 200 == 0 or idx == len(npz_files):
                print(f"  processed {idx}/{len(npz_files)} ({len(results)} valid)", flush=True)

    if not results:
        raise RuntimeError("No valid PolarRCNN segments calibrated!")

    tot_frames = sum(r["frames"] for r in results)
    single_runs = [x for r in results for x in r["single_drop_runs"]]
    full_runs = [x for r in results for x in r["full_drop_runs"]]
    jumps = [x for r in results for x in r["jump_samples"]]
    slopes = [x for r in results for x in r["pre_drop_slopes"]]

    def _clean_median(key: str, default: float) -> float:
        vals = [r[key] for r in results if np.isfinite(r[key])]
        return float(np.median(vals)) if vals else default

    def _clean_pct(key: str, pct: float, default: float) -> float:
        vals = [r[key] for r in results if np.isfinite(r[key])]
        return float(np.percentile(vals, pct)) if vals else default

    profile = {
        "source": str(cache_root),
        "segments_calibrated": len(results),
        "total_frames_20hz": int(tot_frames),
        "elapsed_s": round(time.time() - t0, 2),
        "steady_state_jitter": {
            "c0_std_m_median": _clean_median("sigma_c0", 0.045),
            "c0_std_m_p90": _clean_pct("sigma_c0", 90, 0.095),
            "c0_std_m_dark_median": _clean_median("sigma_c0_dark", 0.065),
            "c1_std_rad_median": _clean_median("sigma_c1", 0.0045),
            "c1_std_rad_p90": _clean_pct("sigma_c1", 90, 0.011),
            "c2_std_inv_m_median": _clean_median("sigma_c2", 0.00035),
            "c2_std_inv_m_p90": _clean_pct("sigma_c2", 90, 0.00095),
        },
        "dropout_statistics": {
            "single_line_drop_rate": float(sum(r["single_drop_frames"] for r in results) / max(tot_frames, 1)),
            "full_lane_drop_rate": float(sum(r["full_drop_frames"] for r in results) / max(tot_frames, 1)),
            "single_drop_duration_s_p50": float(np.percentile(single_runs, 50) * 0.05) if single_runs else 0.15,
            "single_drop_duration_s_p90": float(np.percentile(single_runs, 90) * 0.05) if single_runs else 0.80,
            "full_drop_duration_s_p50": float(np.percentile(full_runs, 50) * 0.05) if full_runs else 0.20,
            "full_drop_duration_s_p90": float(np.percentile(full_runs, 90) * 0.05) if full_runs else 1.10,
            "pre_dropout_conf_slope_per_s_median": float(np.median(slopes)) if slopes else -1.5,
        },
        "jump_and_width_statistics": {
            "jump_event_rate_per_frame": float(sum(r["jump_count"] for r in results) / max(tot_frames, 1)),
            "jump_magnitude_m_p50": float(np.percentile(jumps, 50)) if jumps else 0.38,
            "jump_magnitude_m_p90": float(np.percentile(jumps, 90)) if jumps else 0.95,
            "lane_width_m_p05": _clean_median("width_p05", 3.15),
            "lane_width_m_p50": _clean_median("width_p50", 3.68),
            "lane_width_m_p95": _clean_median("width_p95", 4.35),
            "abnormal_width_fraction": float(np.mean([r["abnormal_width_frac"] for r in results])),
            "dw_dx_p95_rad": _clean_median("dw_dx_p95", 0.025),
        },
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(profile, indent=2), encoding="utf-8")
    print(f"[Calibrate] Saved real perception noise profile to {output_path}")
    return profile


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate real camera lane noise from comma2k19 PolarRCNN cache.")
    parser.add_argument("--cache-root", type=Path, default=POLARRCNN_CACHE_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_DATA_ROOT / "calibration" / "comma2k19_noise_profile.json")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of .npz segments (for smoke test)")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    calibrate_all(args.cache_root, args.output, args.limit, args.workers)


if __name__ == "__main__":
    main()
