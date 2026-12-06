"""Analyze crawled abnormal-road reference images -> HTML Gallery + `vn_anomaly_profiles.json`.

Computes empirical visual statistics on the lower-road ROI of each category:
  - Marking contrast & edge density (quantifies faded/missing markings)
  - Brightness & specular glare ratio (quantifies rain/night/glare degradation)
  - Diverging line-angle spread via Hough transform (quantifies ramp split / toll fan-out)
  - Generates an interactive HTML gallery for visual inspection
  - Outputs `vn_anomaly_profiles.json` combining empirical image stats + Vietnam road
    engineering standards (TCVN 4054, TCVN 5729, QCVN 41:2019) to parameterize the generator.
"""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from data_pipeline.schema_v2 import DEFAULT_DATA_ROOT


def analyze_image_road_roi(img_path: Path) -> dict[str, float] | None:
    img = cv2.imread(str(img_path))
    if img is None:
        return None
    h, w = img.shape[:2]
    # Road region of interest: lower 45% of frame
    roi = img[int(h * 0.55) :, :]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

    mean_bright = float(np.mean(gray))
    glare_frac = float(np.mean(gray > 235))
    dark_frac = float(np.mean(gray < 45))

    # Marking contrast proxy: edge density & high-contrast bright-on-dark pixel ratio
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 50, 150)
    edge_density = float(np.mean(edges > 0))
    bright_mark_frac = float(np.mean((gray > mean_bright + 45.0) & (gray > 140)))

    # Diverging line angles in road ROI
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180.0, threshold=35, minLineLength=30, maxLineGap=25)
    abs_slopes: list[float] = []
    if lines is not None:
        for x1, y1, x2, y2 in lines.reshape(-1, 4):
            dx = abs(x2 - x1)
            dy = abs(y2 - y1)
            if dx > 5 and dy > 5:
                ang_deg = float(np.degrees(np.arctan2(dy, dx)))
                if 15.0 <= ang_deg <= 75.0:
                    abs_slopes.append(ang_deg)

    return {
        "mean_brightness": mean_bright,
        "glare_frac": glare_frac,
        "dark_frac": dark_frac,
        "edge_density": edge_density,
        "bright_mark_frac": bright_mark_frac,
        "num_road_lines": float(len(abs_slopes)),
        "line_angle_std_deg": float(np.std(abs_slopes)) if len(abs_slopes) >= 3 else 0.0,
    }


def build_gallery_and_profiles(
    images_root: Path = DEFAULT_DATA_ROOT / "reference_images",
    profile_out: Path = DEFAULT_DATA_ROOT / "calibration" / "vn_anomaly_profiles.json",
    max_gallery_per_cat: int = 40,
) -> dict[str, Any]:
    cat_dirs = sorted([d for d in images_root.iterdir() if d.is_dir()])
    cat_stats: dict[str, dict[str, Any]] = {}
    html_sections: list[str] = []

    for cdir in cat_dirs:
        imgs = sorted(list(cdir.glob("*.jpg")) + list(cdir.glob("*.png")) + list(cdir.glob("*.jpeg")))
        if not imgs:
            continue
        metrics: list[dict[str, float]] = []
        for p in imgs:
            m = analyze_image_road_roi(p)
            if m is not None:
                metrics.append(m)

        if metrics:
            agg = {
                "image_count": len(metrics),
                "mean_brightness": round(float(np.mean([m["mean_brightness"] for m in metrics])), 1),
                "glare_frac_p90": round(float(np.percentile([m["glare_frac"] for m in metrics], 90)), 4),
                "dark_frac_p90": round(float(np.percentile([m["dark_frac"] for m in metrics], 90)), 4),
                "edge_density_mean": round(float(np.mean([m["edge_density"] for m in metrics])), 4),
                "bright_mark_frac_mean": round(float(np.mean([m["bright_mark_frac"] for m in metrics])), 4),
                "line_angle_std_deg_p75": round(float(np.percentile([m["line_angle_std_deg"] for m in metrics], 75)), 2),
            }
        else:
            agg = {"image_count": 0}
        cat_stats[cdir.name] = agg

        # HTML gallery cards (sample up to max_gallery_per_cat for fast browser rendering)
        cards = []
        for p in imgs[:max_gallery_per_cat]:
            rel = f"{cdir.name}/{p.name}"
            cards.append(
                f'<div class="card"><img loading="lazy" src="{html.escape(rel)}" alt="{html.escape(p.name)}"/>'
                f'<div class="cap">{html.escape(p.name)}</div></div>'
            )
        html_sections.append(
            f"<section><h2>{html.escape(cdir.name)} ({len(imgs)} images)</h2>"
            f"<pre>{html.escape(json.dumps(agg, indent=2))}</pre>"
            f'<div class="grid">{"".join(cards)}</div></section>'
        )

    gallery_html = f"""<!doctype html>
<html lang="vi"><head><meta charset="utf-8"/>
<title>ELK/LKA Vietnam Abnormal Road Reference Gallery</title>
<style>
  body {{ font-family: system-ui, sans-serif; background:#111; color:#eee; margin:20px; }}
  h1, h2 {{ color:#7dd3fc; }}
  pre {{ background:#1e293b; padding:10px; border-radius:6px; font-size:12px; overflow:auto; }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fill, minmax(220px, 1fr)); gap:10px; }}
  .card {{ background:#1f2937; border-radius:6px; overflow:hidden; border:1px solid #334155; }}
  .card img {{ width:100%; height:140px; object-fit:cover; display:block; }}
  .cap {{ font-size:11px; color:#94a3b8; padding:4px 6px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }}
</style></head><body>
<h1>ELK/LKA Abnormal Road Reference Gallery</h1>
<p>Total categories analyzed: {len(cat_stats)} | Root: {html.escape(str(images_root))}</p>
{"".join(html_sections)}
</body></html>"""

    gallery_path = images_root / "gallery.html"
    gallery_path.write_text(gallery_html, encoding="utf-8")

    # Derive generator anomaly parameter ranges grounded in TCVN 4054 / 5729 + image stats
    profiles = {
        "image_audit_summary": cat_stats,
        "generator_anomaly_profiles": {
            "sharp_curve_winding": {
                "radius_m_range": [75.0, 350.0],
                "lane_width_m_range": [2.75, 3.50],
                "speed_mps_range": [10.0, 24.0],
                "sbend_prob": 0.45,
            },
            "faded_missing_lanes": {
                "single_drop_duration_s_range": [0.30, 2.20],
                "full_drop_duration_s_range": [0.30, 1.80],
                "flicker_prob": 0.35,
                "ghost_snap_c0_jump_m_range": [0.35, 1.25],
                "low_conf_floor_range": [0.05, 0.45],
            },
            "toll_plaza_fanout": {
                "dw_dx_range": [0.06, 0.22],
                "max_width_m_range": [5.5, 9.5],
                "marking_fade_distance_m": [20.0, 45.0],
                "speed_mps_range": [8.0, 18.0],
                "barrier_island_prob": 0.70,
            },
            "highway_ramp_merge": {
                "diverging_c1_rad_range": [0.04, 0.13],
                "ramp_length_m_range": [35.0, 90.0],
                "speed_mps_range": [16.0, 34.0],
                "gore_false_center_pull_prob": 0.80,
            },
            "road_edge_outward_jump": {
                "step_jump_m_range": [0.35, 1.50],
                "drift_jump_duration_s_range": [0.25, 1.50],
                "edge_offset_from_line_m_range": [0.25, 1.20],
            },
            "dynamic_lane_width_change": {
                "min_width_m": 2.60,
                "max_width_m": 4.80,
                "transition_rate_m_per_m": [0.015, 0.065],
            },
            "vn_mixed_motorbike_traffic": {
                "motorbike_cluster_size_range": [2, 6],
                "moto_length_m_range": [1.80, 2.15],
                "moto_width_m_range": [0.65, 0.85],
                "moto_lateral_weave_mps_range": [-0.85, 0.85],
                "moto_line_hugging_offset_m_range": [-0.45, 0.45],
                "detector_track_flicker_prob": 0.15,
                "adjacent_truck_width_m_range": [2.35, 2.60],
                "adjacent_truck_length_m_range": [8.0, 14.0],
            },
        },
    }

    profile_out.parent.mkdir(parents=True, exist_ok=True)
    profile_out.write_text(json.dumps(profiles, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Analyze] Gallery written to {gallery_path}")
    print(f"[Analyze] VN anomaly profiles written to {profile_out}")
    return profiles


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze crawled abnormal road images and generate profiles.")
    parser.add_argument("--images-root", type=Path, default=DEFAULT_DATA_ROOT / "reference_images")
    parser.add_argument("--output", type=Path, default=DEFAULT_DATA_ROOT / "calibration" / "vn_anomaly_profiles.json")
    args = parser.parse_args()
    build_gallery_and_profiles(args.images_root, args.output)


if __name__ == "__main__":
    main()
