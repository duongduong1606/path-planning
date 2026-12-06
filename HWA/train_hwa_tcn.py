"""Train Holistic HWA (LCC) 40 Hz Multi-Task TCN on unified_hwa HDF5 dataset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from data_pipeline.hwa_dataset import HwaWindowDataset, build_hwa_balanced_sampler
from data_pipeline.schema_hwa import DEFAULT_DATA_ROOT, HWA_SCENARIO_BUCKETS
from models.holistic_hwa_tcn import (
    HolisticHwaTCN,
    HolisticHwaTCNConfig,
    HwaMultiTaskLoss,
)


def _export_runtime_npz(
    model: HolisticHwaTCN,
    norm_json_path: Path,
    out_npz_path: Path,
) -> None:
    """Save weights + normalization + architecture metadata into a self-contained .npz bundle."""
    norm = json.loads(norm_json_path.read_text(encoding="utf-8"))
    payload: dict[str, Any] = {
        "schema_version": np.asarray(norm["schema_version"]),
        "clip_low": np.asarray(norm["clip_low"], dtype=np.float32),
        "clip_high": np.asarray(norm["clip_high"], dtype=np.float32),
        "mean": np.asarray(norm["mean"], dtype=np.float32),
        "std": np.maximum(np.asarray(norm["std"], dtype=np.float32), 1e-5),
        "config_json": np.asarray(json.dumps(model.config.to_dict())),
    }
    for name, tensor in model.state_dict().items():
        payload[f"w__{name}"] = tensor.detach().cpu().numpy().astype(np.float32)
    np.savez_compressed(out_npz_path, **payload)


@torch.no_grad()
def evaluate_loader(
    model: HolisticHwaTCN,
    criterion: HwaMultiTaskLoss,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool,
) -> dict[str, float]:
    model.eval()
    sums: dict[str, float] = {}
    n_samples = 0
    for obs, objs, gt, _meta in loader:
        bsz = obs.shape[0]
        obs = obs.to(device, non_blocking=True)
        objs = objs.to(device, non_blocking=True)
        gt = gt.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.bfloat16):
            preds = model(obs, objs)
            _, metrics = criterion(preds, gt)
        for k, v in metrics.items():
            sums[k] = sums.get(k, 0.0) + float(v.item()) * bsz
        n_samples += bsz
    return {k: v / max(n_samples, 1) for k, v in sums.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train HolisticHwaTCN on unified_hwa")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_ROOT / "unified_hwa")
    parser.add_argument(
        "--noise-profile",
        type=Path,
        default=DEFAULT_DATA_ROOT / "real_noise_profile.json",
    )
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts/hwa_tcn_v1_r1"))
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--val-batch-size", type=int, default=1024)
    parser.add_argument("--samples-per-epoch", type=int, default=160_000)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.10)
    parser.add_argument("--max-straight-frac", type=float, default=0.15)
    parser.add_argument("--mirror-prob", type=float, default=0.50)
    parser.add_argument("--perturb-prob", type=float, default=0.35)
    parser.add_argument("--fault-prob", type=float, default=0.35)
    parser.add_argument("--obj-noise-prob", type=float, default=0.30)
    parser.add_argument(
        "--chunk-segments",
        type=int,
        default=1800,
        help="Max real segments cached in RAM per epoch (0 = cache all in RAM). "
             "Procedural segments are always kept in RAM; real segments rotate across epochs for 100%% coverage with <5GB RAM.",
    )
    parser.add_argument("--no-cache-ram", action="store_true")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.benchmark = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    args.out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[HWA-TCN] Device: {device} | AMP(bf16): {use_amp} | Out: {args.out_dir}", flush=True)
    t_load0 = time.perf_counter()
    use_chunked = (args.chunk_segments > 0) and (not args.no_cache_ram)
    full_ram_train = (args.chunk_segments == 0) and (not args.no_cache_ram)
    print(
        f"[HWA-TCN] Indexing train & val datasets "
        f"(chunk_segments={args.chunk_segments if use_chunked else 'ALL' if full_ram_train else 'DISK'})...",
        flush=True,
    )
    train_ds = HwaWindowDataset(
        unified_dir=args.data_dir,
        split="train",
        mirror_prob=args.mirror_prob,
        perturb_prob=args.perturb_prob,
        fault_prob=args.fault_prob,
        obj_noise_prob=args.obj_noise_prob,
        noise_profile_path=args.noise_profile,
        cache_in_memory=full_ram_train,
        seed=args.seed,
    )
    # Sequential val iteration (shuffle=False) opens each HDF5 exactly once -> <50 MB RAM & fast!
    val_ds = HwaWindowDataset(
        unified_dir=args.data_dir,
        split="val",
        mirror_prob=0.0,
        perturb_prob=0.0,
        fault_prob=0.0,
        obj_noise_prob=0.0,
        cache_in_memory=False,
        seed=args.seed + 1,
    )
    print(
        f"[HWA-TCN] Indexed in {time.perf_counter() - t_load0:.1f}s | "
        f"train={len(train_ds):,} anchors ({len(train_ds.segment_paths)} segs) | "
        f"val={len(val_ds):,} anchors ({len(val_ds.segment_paths)} segs)",
        flush=True,
    )

    # Split train segments into always-loaded procedural segments + rotating real segments
    proc_segs = [p for p in train_ds.segment_paths if train_ds.segment_sources.get(p) == "procedural_hwa"]
    real_segs = [p for p in train_ds.segment_paths if train_ds.segment_sources.get(p) != "procedural_hwa"]
    chunk_rng = np.random.default_rng(args.seed + 77)
    real_perm = list(real_segs)
    chunk_rng.shuffle(real_perm)
    real_cursor = 0

    if not use_chunked:
        sampler = build_hwa_balanced_sampler(
            train_ds,
            max_straight_fraction=args.max_straight_frac,
            num_samples=args.samples_per_epoch,
        )
        train_loader = DataLoader(
            train_ds,
            batch_size=args.batch_size,
            sampler=sampler,
            num_workers=0,
            pin_memory=(device.type == "cuda"),
            drop_last=True,
        )
        steps_per_epoch = len(train_loader)
    else:
        steps_per_epoch = args.samples_per_epoch // args.batch_size

    val_loader = DataLoader(
        val_ds,
        batch_size=args.val_batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
    )

    cfg = HolisticHwaTCNConfig(dropout=args.dropout)
    model = HolisticHwaTCN(cfg).to(device)
    criterion = HwaMultiTaskLoss().to(device)
    print(
        f"[HWA-TCN] Model params: {model.count_parameters():,} | "
        f"temporal_surround={cfg.use_temporal_surround} | "
        f"steps/epoch: {steps_per_epoch} | epochs: {args.epochs}",
        flush=True,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total_steps = args.epochs * steps_per_epoch
    warmup_steps = min(2 * steps_per_epoch, max(1, total_steps // 10))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + float(np.cos(np.pi * prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)

    history: list[dict[str, Any]] = []
    best_score = float("inf")
    norm_json_path = args.data_dir / "normalization_hwa.json"

    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        if use_chunked:
            n_real = min(args.chunk_segments, len(real_perm))
            if real_cursor + n_real <= len(real_perm):
                chosen_real = real_perm[real_cursor : real_cursor + n_real]
                real_cursor += n_real
            else:
                tail = real_perm[real_cursor:]
                chunk_rng.shuffle(real_perm)
                need = n_real - len(tail)
                chosen_real = tail + real_perm[:need]
                real_cursor = need
            active_idxs = train_ds.load_segment_subset(proc_segs + chosen_real)
            sampler = build_hwa_balanced_sampler(
                train_ds,
                max_straight_fraction=args.max_straight_frac,
                num_samples=args.samples_per_epoch,
                active_indices=active_idxs,
            )
            train_loader = DataLoader(
                train_ds,
                batch_size=args.batch_size,
                sampler=sampler,
                num_workers=0,
                pin_memory=(device.type == "cuda"),
                drop_last=True,
            )
        model.train()
        tr_sums: dict[str, float] = {}
        tr_n = 0

        for obs, objs, gt, _meta in train_loader:
            bsz = obs.shape[0]
            obs = obs.to(device, non_blocking=True)
            objs = objs.to(device, non_blocking=True)
            gt = gt.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.bfloat16):
                preds = model(obs, objs)
                loss, metrics = criterion(preds, gt)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
            scheduler.step()

            for k, v in metrics.items():
                tr_sums[k] = tr_sums.get(k, 0.0) + float(v.item()) * bsz
            tr_n += bsz

        tr_avg = {k: v / max(tr_n, 1) for k, v in tr_sums.items()}
        val_avg = evaluate_loader(model, criterion, val_loader, device, use_amp)
        dt_ep = time.perf_counter() - t0
        cur_lr = float(optimizer.param_groups[0]["lr"])

        # Composite selection score (lower is better)
        val_score = (
            val_avg["wp_mae_m"]
            + 0.30 * val_avg["center_mae_m"]
            + 0.15 * val_avg["loss_mode"]
            + 0.50 * val_avg["offset_mae_m"]
        )
        is_best = val_score < best_score
        if is_best:
            best_score = val_score
            ckpt = {
                "epoch": epoch,
                "config": cfg.to_dict(),
                "model_state": model.state_dict(),
                "val_metrics": val_avg,
                "val_score": val_score,
                "args": {k: str(v) for k, v in vars(args).items()},
            }
            torch.save(ckpt, args.out_dir / "best.pt")
            _export_runtime_npz(model, norm_json_path, args.out_dir / "hwa_tcn_runtime.npz")

        row = {
            "epoch": epoch,
            "lr": cur_lr,
            "time_s": round(dt_ep, 2),
            "val_score": round(val_score, 5),
            "is_best": is_best,
            "train": {k: round(v, 5) for k, v in tr_avg.items()},
            "val": {k: round(v, 5) for k, v in val_avg.items()},
        }
        history.append(row)
        (args.out_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

        star = " *BEST*" if is_best else ""
        print(
            f"Ep {epoch:02d}/{args.epochs:02d} ({dt_ep:4.1f}s) lr={cur_lr:.2e} | "
            f"tr_wp={tr_avg['wp_mae_m']:.4f}m tr_mode={tr_avg['mode_acc']*100:5.1f}% | "
            f"val_wp={val_avg['wp_mae_m']:.4f}m val_wp25={val_avg['wp25_mae_m']:.4f}m "
            f"val_ctr={val_avg['center_mae_m']:.4f}m val_mode={val_avg['mode_acc']*100:5.1f}% "
            f"val_off={val_avg['offset_mae_m']*100:4.2f}cm{star}",
            flush=True,
        )

    # Save final checkpoint
    torch.save(
        {
            "epoch": args.epochs,
            "config": cfg.to_dict(),
            "model_state": model.state_dict(),
            "history": history,
        },
        args.out_dir / "last.pt",
    )
    print(f"[HWA-TCN] Training finished! Best val_score={best_score:.5f} saved to {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
