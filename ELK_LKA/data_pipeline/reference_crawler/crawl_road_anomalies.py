"""Public-API reference image crawler for abnormal road geometries (target: 1,000 images).

Uses official, open, rate-limited APIs (no CAPTCHA bypassing, no scraping of gated sites):
  1. Wikimedia Commons API (`commons.wikimedia.org/w/api.php`)
  2. Openverse Creative Commons API (`api.openverse.org/v1/images/`)

Organizes ~1,000 deduplicated images (>= 480x300 px) into 7 abnormal road categories:
  01_sharp_curve_winding   : Mountain passes, hairpin bends, S-curves (Vietnam & Asia)
  02_faded_missing_lanes   : Faded/worn/missing road markings, patched asphalt
  03_toll_plaza_fanout     : Expressway toll plazas where lanes fan out sharply
  04_highway_ramp_merge    : Highway off-ramps, on-ramps, gore areas, lane splits
  05_mixed_motorbike_car   : Vietnam mixed motorbike + car/truck traffic near lane lines
  06_road_edge_guardrail   : Unmarked road edges, guardrails, curbs, grass shoulders
  07_rain_glare_night      : Heavy rain wet-road reflections, night glare, low visibility

Also supports ingesting user-supplied images from `local_dashcam/`.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import time
import urllib.parse
import urllib.request
from typing import Any

import cv2
import numpy as np

from data_pipeline.schema_v2 import DEFAULT_DATA_ROOT

USER_AGENT = "Antigravity-ELK-LKA-Research/1.0 (https://commons.wikimedia.org; educational ADAS research)"

CATEGORY_QUERIES: dict[str, list[str]] = {
    "01_sharp_curve_winding": [
        "winding mountain road",
        "hairpin turn road",
        "Hai Van Pass",
        "mountain pass asphalt road",
        "curvy highway",
        "S curve road",
        "serpentine road",
    ],
    "02_faded_missing_lanes": [
        "faded road markings",
        "road construction lane",
        "Vietnam national highway",
        "rural asphalt road",
        "pothole asphalt road",
        "country road no markings",
        "roadworks lane",
    ],
    "03_toll_plaza_fanout": [
        "toll plaza",
        "toll booth highway",
        "toll station",
        "tram thu phi",
        "motorway toll",
        "expressway toll",
        "tollgate",
    ],
    "04_highway_ramp_merge": [
        "highway exit ramp",
        "motorway junction",
        "highway interchange",
        "freeway off ramp",
        "expressway merge",
        "slip road motorway",
        "highway fork lane",
    ],
    "05_mixed_motorbike_car": [
        "Vietnam traffic",
        "Ho Chi Minh City traffic",
        "Hanoi street traffic",
        "motorcycles road Asia",
        "scooter traffic street",
        "Vietnam highway",
        "motorbike lane",
    ],
    "06_road_edge_guardrail": [
        "highway guardrail",
        "roadside barrier",
        "road shoulder curb",
        "concrete barrier highway",
        "narrow mountain road",
        "coastal road guardrail",
        "crash barrier road",
    ],
    "07_rain_glare_night": [
        "rainy road",
        "wet road night",
        "highway night traffic",
        "driving rain",
        "foggy road",
        "night road headlights",
        "rain street traffic",
    ],
}


def _http_get_json(url: str, timeout: float = 15.0) -> dict[str, Any] | None:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8", errors="replace"))
    except Exception:
        return None


def search_wikimedia(query: str, limit: int = 50, pages: int = 2) -> list[dict[str, str]]:
    """Search Wikimedia Commons for road/traffic photographs via official MediaWiki API."""
    out: list[dict[str, str]] = []
    for page_idx in range(pages):
        params = urllib.parse.urlencode({
            "action": "query",
            "format": "json",
            "generator": "search",
            "gsrnamespace": "6",  # File: namespace
            "gsrsearch": f"{query} filetype:bitmap",
            "gsrlimit": str(min(limit, 50)),
            "gsroffset": str(page_idx * min(limit, 50)),
            "prop": "imageinfo",
            "iiprop": "url|size|mime",
            "iiurlwidth": "1024",
        })
        data = _http_get_json(f"https://commons.wikimedia.org/w/api.php?{params}")
        if not data or "query" not in data:
            break
        for page in data["query"].get("pages", {}).values():
            infos = page.get("imageinfo") or []
            if not infos:
                continue
            info = infos[0]
            mime = info.get("mime", "")
            if not mime.startswith("image/") or "svg" in mime or "gif" in mime:
                continue
            w = int(info.get("width", 0))
            h = int(info.get("height", 0))
            if w < 480 or h < 300:
                continue
            url = info.get("thumburl") or info.get("url")
            if url:
                out.append({
                    "url": url,
                    "source": "wikimedia",
                    "title": page.get("title", ""),
                    "query": query,
                })
        time.sleep(0.15)
    return out


def search_openverse(query: str, page_size: int = 40, pages: int = 2) -> list[dict[str, str]]:
    """Search Openverse Creative Commons API for road/traffic images."""
    out: list[dict[str, str]] = []
    for page in range(1, pages + 1):
        params = urllib.parse.urlencode({
            "q": query,
            "page_size": str(min(page_size, 50)),
            "page": str(page),
            "aspect_ratio": "wide",
        })
        data = _http_get_json(f"https://api.openverse.org/v1/images/?{params}")
        if not data or "results" not in data:
            break
        for item in data["results"]:
            url = item.get("thumbnail") or item.get("url")
            if url:
                out.append({
                    "url": url,
                    "source": "openverse",
                    "title": item.get("title") or "",
                    "query": query,
                })
        time.sleep(0.25)
    return out


def download_and_validate(
    item: dict[str, str],
    out_dir: Path,
    min_w: int = 480,
    min_h: int = 300,
) -> dict[str, Any] | None:
    """Download image, verify valid decoded dimensions, resize if huge, and save JPEG."""
    url = item["url"]
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=15.0) as resp:
            raw = resp.read()
    except Exception:
        return None
    if len(raw) < 8_000:
        return None

    arr = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        return None
    h, w = img.shape[:2]
    if w < min_w or h < min_h:
        return None
    # Skip extreme portrait or banner images
    aspect = w / float(h)
    if aspect < 0.9 or aspect > 3.2:
        return None

    # Resize large images to max width 1024 px for compact storage
    if w > 1024:
        scale = 1024.0 / w
        img = cv2.resize(img, (1024, int(round(h * scale))), interpolation=cv2.INTER_AREA)
        h, w = img.shape[:2]

    digest = hashlib.sha256(raw).hexdigest()[:16]
    fname = f"{digest}.jpg"
    fpath = out_dir / fname
    if not fpath.exists():
        cv2.imwrite(str(fpath), img, [int(cv2.IMWRITE_JPEG_QUALITY), 88])

    return {
        "file": fname,
        "width": int(w),
        "height": int(h),
        "sha16": digest,
        "source": item["source"],
        "query": item["query"],
        "title": item["title"][:120],
        "url": url,
    }


def crawl_dataset(
    output_root: Path = DEFAULT_DATA_ROOT / "reference_images",
    target_total: int = 1000,
    workers: int = 8,
) -> dict[str, Any]:
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "local_dashcam").mkdir(exist_ok=True)

    categories = list(CATEGORY_QUERIES.keys())
    per_cat_target = max(1, (target_total + len(categories) - 1) // len(categories))
    print(f"[Crawler] Target: {target_total} images (~{per_cat_target}/category across {len(categories)} categories)")

    seen_urls: set[str] = set()
    seen_hashes: set[str] = set()
    manifest: dict[str, list[dict[str, Any]]] = {}
    total_saved = 0

    for cat in categories:
        cat_dir = output_root / cat
        cat_dir.mkdir(parents=True, exist_ok=True)
        existing_manifest = cat_dir / "manifest.json"
        saved: list[dict[str, Any]] = []
        if existing_manifest.exists():
            saved = json.loads(existing_manifest.read_text(encoding="utf-8"))
            for rec in saved:
                seen_hashes.add(rec["sha16"])
                seen_urls.add(rec["url"])

        if len(saved) >= per_cat_target:
            print(f"  [{cat}] already has {len(saved)}/{per_cat_target} images, skipping.")
            manifest[cat] = saved
            total_saved += len(saved)
            continue

        # Gather candidate URLs from Wikimedia + Openverse
        candidates: list[dict[str, str]] = []
        for q in CATEGORY_QUERIES[cat]:
            for item in search_wikimedia(q, limit=50):
                if item["url"] not in seen_urls:
                    seen_urls.add(item["url"])
                    candidates.append(item)
            for item in search_openverse(q, page_size=40, pages=2):
                if item["url"] not in seen_urls:
                    seen_urls.add(item["url"])
                    candidates.append(item)
            time.sleep(0.2)

        print(f"  [{cat}] collected {len(candidates)} candidate URLs, downloading up to {per_cat_target}...", flush=True)
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(download_and_validate, item, cat_dir) for item in candidates]
            for fut in as_completed(futs):
                if len(saved) >= per_cat_target:
                    break
                rec = fut.result()
                if rec is None or rec["sha16"] in seen_hashes:
                    continue
                seen_hashes.add(rec["sha16"])
                saved.append(rec)

        existing_manifest.write_text(json.dumps(saved, indent=2, ensure_ascii=False), encoding="utf-8")
        manifest[cat] = saved
        total_saved += len(saved)
        print(f"  [{cat}] saved {len(saved)} images (running total: {total_saved})", flush=True)

    summary = {
        "output_root": str(output_root),
        "target_total": target_total,
        "actual_total": total_saved,
        "counts_by_category": {k: len(v) for k, v in manifest.items()},
    }
    (output_root / "crawl_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[Crawler] Done! Total saved: {total_saved} images -> {output_root}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Crawl ~1,000 public abnormal-road reference images.")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_DATA_ROOT / "reference_images")
    parser.add_argument("--target", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    crawl_dataset(args.output_root, args.target, args.workers)


if __name__ == "__main__":
    main()
