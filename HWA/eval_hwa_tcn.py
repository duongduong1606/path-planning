"""Comprehensive evaluation of HolisticHwaTCN across all 10 LCC buckets and fixed fault benchmark."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from data_pipeline.hwa_dataset import HwaWindowDataset
from data_pipeline.schema_hwa import (
    ANOMALY_FLAG_NAMES,
    DEFAULT_DATA_ROOT,
    GT_IDX,
    HWA_SCENARIO_BUCKETS,
)
from models.holistic_hwa_tcn import HolisticHwaTCN, HolisticHwaTCNConfig, NUM_LCC_MODES

BUCKET_ID_TO_NAME = {v: k for k, v in HWA_SCENARIO_BUCKETS.items()}


def _f1_score(pred_bin: np.ndarray, gt_bin: np.ndarray) -> float:
    tp = float(np.sum((pred_bin == 1) & (gt_bin == 1)))
    fp = float(np.sum((pred_bin == 1) & (gt_bin == 0)))
    fn = float(np.sum((pred_bin == 0) & (gt_bin == 1)))
    denom = 2.0 * tp + fp + fn
    return (2.0 * tp / denom) if denom > 0 else 1.0


def _compute_slice_metrics(
    pred_wp: np.ndarray,
    gt_wp: np.ndarray,
    pred_sigma: np.ndarray,
    pred_center: np.ndarray,
    gt_center: np.ndarray,
    pred_mode: np.ndarray,
    gt_mode: np.ndarray,
    pred_offset: np.ndarray,
    gt_offset: np.ndarray,
    pred_gates: np.ndarray,
    gt_gates: np.ndarray,
    pred_anom: np.ndarray,
    gt_anom: np.ndarray,
) -> dict[str, Any]:
    wp_abs = np.abs(pred_wp - gt_wp)
    wp_mean_per_sample = wp_abs.mean(axis=1)
    wp25_abs = wp_abs[:, 4]
    ctr_abs = np.abs(pred_center - gt_center)

    anom_f1 = {}
    for i, name in enumerate(ANOMALY_FLAG_NAMES):
        if int(gt_anom[:, i].sum()) > 0:
            anom_f1[name] = round(_f1_score(pred_anom[:, i], gt_anom[:, i]), 4)

    return {
        "n_samples": int(len(gt_wp)),
        "wp_mae_m": round(float(wp_abs.mean()), 4),
        "wp_p95_m": round(float(np.percentile(wp_mean_per_sample, 95)), 4),
        "wp25_mae_m": round(float(wp25_abs.mean()), 4),
        "wp25_p95_m": round(float(np.percentile(wp25_abs, 95)), 4),
        "mean_sigma_m": round(float(pred_sigma.mean()), 4),
        "center_mae_m": round(float(ctr_abs.mean()), 4),
        "mode_acc": round(float(np.mean(pred_mode == gt_mode)), 4),
        "offset_mae_cm": round(float(np.abs(pred_offset - gt_offset).mean() * 100.0), 3),
        "opp_blk_acc": round(float(np.mean(pred_gates[:, 0] == gt_gates[:, 0])), 4),
        "lf_entry_acc": round(float(np.mean(pred_gates[:, 1] == gt_gates[:, 1])), 4),
        "lf_maint_acc": round(float(np.mean(pred_gates[:, 2] == gt_gates[:, 2])), 4),
        "anom_f1": anom_f1,
    }


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate HolisticHwaTCN on test split")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_ROOT / "unified_hwa")
    parser.add_argument("--split", type=str, default="test", choices=["val", "test"])
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    cfg = HolisticHwaTCNConfig.from_dict(ckpt["config"])
    model = HolisticHwaTCN(cfg).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    # Sequential evaluation (shuffle=False) reads each HDF5 once via tiny LRU -> <50 MB RAM!
    ds = HwaWindowDataset(
        unified_dir=args.data_dir,
        split=args.split,
        cache_in_memory=False,
    )
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    n = len(ds)
    pred_wp = np.empty((n, 5), dtype=np.float32)
    gt_wp = np.empty((n, 5), dtype=np.float32)
    pred_sigma = np.empty((n,), dtype=np.float32)
    pred_center = np.empty((n, 5), dtype=np.float32)
    gt_center = np.empty((n, 5), dtype=np.float32)
    pred_mode = np.empty((n,), dtype=np.int64)
    gt_mode = np.empty((n,), dtype=np.int64)
    pred_offset = np.empty((n,), dtype=np.float32)
    gt_offset = np.empty((n,), dtype=np.float32)
    pred_gates = np.empty((n, 3), dtype=np.int8)
    gt_gates = np.empty((n, 3), dtype=np.int8)
    pred_anom = np.empty((n, 6), dtype=np.int8)
    gt_anom = np.empty((n, 6), dtype=np.int8)
    buckets = np.empty((n,), dtype=np.int64)
    sources: list[str] = []

    offset = 0
    for obs, objs, gt, meta in loader:
        bsz = obs.shape[0]
        obs = obs.to(device)
        objs = objs.to(device)
        out = model(obs, objs)

        sl = slice(offset, offset + bsz)
        pred_wp[sl] = out["traj"][:, 0:5].cpu().numpy()
        gt_wp[sl] = gt[:, 0:5].numpy()
        pred_sigma[sl] = torch.exp(out["traj"][:, 7]).cpu().numpy()
        pred_center[sl] = out["center"][:, 0:5].cpu().numpy()
        gt_center[sl] = gt[:, 7:12].numpy()
        pred_mode[sl] = out["mode_logits"].argmax(dim=-1).cpu().numpy()
        gt_mode[sl] = gt[:, GT_IDX["lcc_mode_id"]].round().long().clamp(0, NUM_LCC_MODES - 1).numpy()
        pred_offset[sl] = out["lcc_aux"][:, 0].cpu().numpy()
        gt_offset[sl] = gt[:, GT_IDX["desired_offset_m"]].numpy()
        pred_gates[sl] = (torch.sigmoid(out["lcc_aux"][:, 1:4]) > 0.5).cpu().numpy().astype(np.int8)
        gt_gates[sl] = (gt[:, 15:18] > 0.5).numpy().astype(np.int8)
        pred_anom[sl] = (torch.sigmoid(out["anom_logits"]) > 0.5).cpu().numpy().astype(np.int8)
        gt_anom[sl] = (gt[:, 18:24] > 0.5).numpy().astype(np.int8)
        buckets[sl] = meta["bucket"].numpy()
        sources.extend(meta["source"])
        offset += bsz

    sources_arr = np.asarray(sources)
    overall = _compute_slice_metrics(
        pred_wp, gt_wp, pred_sigma, pred_center, gt_center,
        pred_mode, gt_mode, pred_offset, gt_offset,
        pred_gates, gt_gates, pred_anom, gt_anom,
    )

    by_bucket: dict[str, Any] = {}
    for bid, bname in BUCKET_ID_TO_NAME.items():
        mask = buckets == bid
        if int(mask.sum()) == 0:
            continue
        by_bucket[bname] = _compute_slice_metrics(
            pred_wp[mask], gt_wp[mask], pred_sigma[mask], pred_center[mask], gt_center[mask],
            pred_mode[mask], gt_mode[mask], pred_offset[mask], gt_offset[mask],
            pred_gates[mask], gt_gates[mask], pred_anom[mask], gt_anom[mask],
        )

    by_source: dict[str, Any] = {}
    for src in sorted(set(sources)):
        mask = sources_arr == src
        by_source[src] = _compute_slice_metrics(
            pred_wp[mask], gt_wp[mask], pred_sigma[mask], pred_center[mask], gt_center[mask],
            pred_mode[mask], gt_mode[mask], pred_offset[mask], gt_offset[mask],
            pred_gates[mask], gt_gates[mask], pred_anom[mask], gt_anom[mask],
        )

    report = {
        "checkpoint": str(args.checkpoint),
        "split": args.split,
        "epoch": ckpt.get("epoch"),
        "overall": overall,
        "by_bucket": by_bucket,
        "by_source": by_source,
    }

    out_json = args.out_json or (args.checkpoint.parent / f"eval_{args.split}_report.json")
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"\n=== HolisticHwaTCN Evaluation ({args.split}, N={n:,}) ===")
    print(
        f"OVERALL: wp_mae={overall['wp_mae_m']:.4f}m (p95={overall['wp_p95_m']:.4f}m) | "
        f"wp25_mae={overall['wp25_mae_m']:.4f}m | sigma={overall['mean_sigma_m']:.4f}m | "
        f"ctr_mae={overall['center_mae_m']:.4f}m | mode_acc={overall['mode_acc']*100:.2f}% | "
        f"off_mae={overall['offset_mae_cm']:.2f}cm"
    )
    print("\n--- Per-Bucket Breakdown ---")
    for bname, m in by_bucket.items():
        print(
            f"  {bname:26s} (N={m['n_samples']:6d}): "
            f"wp={m['wp_mae_m']:.4f}m  wp25={m['wp25_mae_m']:.4f}m  "
            f"ctr={m['center_mae_m']:.4f}m  mode={m['mode_acc']*100:5.1f}%  "
            f"off={m['offset_mae_cm']:4.2f}cm  sig={m['mean_sigma_m']:.3f}m"
        )
    if "benchmark_hwa" in by_source:
        bm = by_source["benchmark_hwa"]
        print(
            f"\n--- Fixed Fault Benchmark (benchmark_hwa, N={bm['n_samples']:,}) ---\n"
            f"  wp={bm['wp_mae_m']:.4f}m (p95={bm['wp_p95_m']:.4f}m) | "
            f"ctr={bm['center_mae_m']:.4f}m | mode={bm['mode_acc']*100:.2f}% | "
            f"off={bm['offset_mae_cm']:.2f}cm | opp_blk={bm['opp_blk_acc']*100:.1f}% | "
            f"lf_entry={bm['lf_entry_acc']*100:.1f}% | lf_maint={bm['lf_maint_acc']*100:.1f}%"
        )
    print(f"\nSaved report -> {out_json}")


if __name__ == "__main__":
    main()
