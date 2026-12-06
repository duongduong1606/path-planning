"""Full CUDA AMP Training + EMA + Multi-Metric Evaluation for ELKLKANetV2 (40 Hz, T=80)."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from data_pipeline.schema_v2 import (
    CUTOFF_ABS_D_M,
    CUTOFF_ABS_VLAT_MPS,
    DEFAULT_DATA_ROOT,
    FAULT_FLAG_NAMES,
)
from nn_v2.dataset import BalancedSegmentIterableDataset, EvalELKLKADataset, ID_TO_SOURCE
from nn_v2.losses import ELKLKAMultiTaskLoss
from nn_v2.model import (
    ELKLKANetV2,
    ModelConfig,
    OUT_CENTER_Y_SLICE,
    OUT_CORRIDOR_SLICE,
    OUT_FAULT_LOGITS_SLICE,
    OUT_LANE_WIDTH_IDX,
    OUT_STATE_SLICE,
    OUT_YAW_BIAS_IDX,
)


@torch.no_grad()
def update_ema(ema_model: torch.nn.Module, model: torch.nn.Module, decay: float = 0.995) -> None:
    for p_ema, p in zip(ema_model.parameters(), model.parameters()):
        p_ema.data.mul_(decay).add_(p.data, alpha=1.0 - decay)
    for b_ema, b in zip(ema_model.buffers(), model.buffers()):
        b_ema.data.copy_(b.data)


@torch.no_grad()
def evaluate_model(
    model: torch.nn.Module,
    loader: DataLoader,
    criterion: ELKLKAMultiTaskLoss,
    device: torch.device,
) -> dict:
    model.eval()
    total_loss = 0.0
    n_samples = 0

    all_pred = []
    all_gt = []
    all_src = []

    for obs, obj, gt, src_id in loader:
        obs = obs.to(device, non_blocking=True)
        obj = obj.to(device, non_blocking=True)
        gt = gt.to(device, non_blocking=True)

        with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.bfloat16):
            pred = model(obs, obj)
            loss, _ = criterion(pred.float(), gt.float())

        bs = obs.shape[0]
        total_loss += float(loss.item()) * bs
        n_samples += bs
        all_pred.append(pred.float().cpu().numpy())
        all_gt.append(gt.float().cpu().numpy())
        all_src.append(src_id.numpy())

    pred_np = np.concatenate(all_pred, axis=0)
    gt_np = np.concatenate(all_gt, axis=0)
    src_np = np.concatenate(all_src, axis=0)

    # Core physical metrics
    d_err = np.abs(pred_np[:, 0] - gt_np[:, 0])
    v_err = np.abs(pred_np[:, 1] - gt_np[:, 1])
    psi_err = np.abs(pred_np[:, 2] - gt_np[:, 2])
    cy_err = np.abs(pred_np[:, OUT_CENTER_Y_SLICE] - gt_np[:, 3:8])
    w_err = np.abs(pred_np[:, OUT_LANE_WIDTH_IDX] - gt_np[:, 8])
    corr_err = np.abs(pred_np[:, OUT_CORRIDOR_SLICE] - gt_np[:, 9:11])
    yb_err = np.abs(pred_np[:, OUT_YAW_BIAS_IDX] - gt_np[:, 11])

    # Cut-off zone classification accuracy & F1 (|d|<0.10m & |v_lat|<0.15m/s)
    gt_cut = (np.abs(gt_np[:, 0]) < CUTOFF_ABS_D_M) & (np.abs(gt_np[:, 1]) < CUTOFF_ABS_VLAT_MPS)
    pr_cut = (np.abs(pred_np[:, 0]) < CUTOFF_ABS_D_M) & (np.abs(pred_np[:, 1]) < CUTOFF_ABS_VLAT_MPS)
    tp = int(np.sum(gt_cut & pr_cut))
    fp = int(np.sum((~gt_cut) & pr_cut))
    fn = int(np.sum(gt_cut & (~pr_cut)))
    cut_f1 = (2.0 * tp) / max(2.0 * tp + fp + fn, 1.0)
    cut_acc = float(np.mean(gt_cut == pr_cut))

    # Fault detection F1 per flag
    fault_probs = 1.0 / (1.0 + np.exp(-np.clip(pred_np[:, OUT_FAULT_LOGITS_SLICE], -20.0, 20.0)))
    fault_pred = fault_probs >= 0.5
    fault_gt = gt_np[:, 12:17] >= 0.5
    fault_f1 = {}
    for i, fname in enumerate(FAULT_FLAG_NAMES):
        ftp = int(np.sum(fault_gt[:, i] & fault_pred[:, i]))
        ffp = int(np.sum((~fault_gt[:, i]) & fault_pred[:, i]))
        ffn = int(np.sum(fault_gt[:, i] & (~fault_pred[:, i])))
        fault_f1[fname] = round((2.0 * ftp) / max(2.0 * ftp + ffp + ffn, 1.0), 4)

    # Per-source MAE breakdown
    per_source = {}
    for sid, sname in ID_TO_SOURCE.items():
        m = src_np == sid
        if not np.any(m):
            continue
        per_source[sname] = {
            "n": int(m.sum()),
            "d_mae_cm": round(float(np.mean(d_err[m]) * 100.0), 2),
            "vlat_mae_mps": round(float(np.mean(v_err[m])), 4),
            "cy_mae_cm": round(float(np.mean(cy_err[m]) * 100.0), 2),
            "corr_mae_cm": round(float(np.mean(corr_err[m]) * 100.0), 2),
        }

    return {
        "loss": round(total_loss / max(n_samples, 1), 5),
        "n_samples": int(n_samples),
        "d_mae_cm": round(float(np.mean(d_err) * 100.0), 2),
        "d_p95_cm": round(float(np.percentile(d_err, 95) * 100.0), 2),
        "vlat_mae_mps": round(float(np.mean(v_err)), 4),
        "vlat_p95_mps": round(float(np.percentile(v_err, 95)), 4),
        "psi_mae_deg": round(float(np.rad2deg(np.mean(psi_err))), 3),
        "cy_mae_cm": round(float(np.mean(cy_err) * 100.0), 2),
        "width_mae_cm": round(float(np.mean(w_err) * 100.0), 2),
        "corr_mae_cm": round(float(np.mean(corr_err) * 100.0), 2),
        "yaw_bias_mae_rps": round(float(np.mean(yb_err)), 5),
        "cutoff_acc": round(cut_acc, 4),
        "cutoff_f1": round(cut_f1, 4),
        "fault_f1": fault_f1,
        "per_source": per_source,
    }


def train(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = ModelConfig()
    model = ELKLKANetV2(cfg).to(device)
    ema_model = copy.deepcopy(model).to(device)
    ema_model.eval()

    n_params = model.count_parameters()
    print(f"[Train] Device={device} | Model=ELKLKANetV2 | Params={n_params:,} ({n_params * 4 / 1024:.1f} KB fp32)")

    print(f"[Train] Loading deterministic val set ({args.val_per_source}/source)...")
    t_load = time.perf_counter()
    val_ds = EvalELKLKADataset(
        unified_root=args.data_root,
        split="val",
        max_samples_per_source=args.val_per_source,
        seed=12345,
    )
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=(device.type == "cuda"))
    print(f"[Train] Val set ready: {len(val_ds):,} samples in {time.perf_counter() - t_load:.1f}s")

    train_ds = BalancedSegmentIterableDataset(
        unified_root=args.data_root,
        split="train",
        samples_per_epoch=args.samples_per_epoch,
        anchors_per_segment_visit=32,
        shuffle_buffer_size=2048,
        fault_aug_prob=args.fault_aug_prob,
        seed=args.seed,
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        num_workers=args.workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(args.workers > 0),
        prefetch_factor=(2 if args.workers > 0 else None),
    )

    criterion = ELKLKAMultiTaskLoss().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    est_batches = int(np.ceil(args.samples_per_epoch / args.batch_size)) + args.workers + 2
    total_steps = args.epochs * max(est_batches, 1)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=args.lr,
        total_steps=total_steps,
        pct_start=0.08,
        anneal_strategy="cos",
        div_factor=10.0,
        final_div_factor=100.0,
    )
    global_step = 0

    best_val_loss = float("inf")
    history = []
    t_start = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        train_ds.set_epoch(epoch)
        model.train()
        ep_loss = 0.0
        ep_state = 0.0
        ep_cons = 0.0
        ep_batches = 0
        t_ep = time.perf_counter()

        for obs_in, obs_clean, obj, gt, has_aug, _ in train_loader:
            obs_in = obs_in.to(device, non_blocking=True)
            obj = obj.to(device, non_blocking=True)
            gt = gt.to(device, non_blocking=True)
            has_aug = has_aug.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.bfloat16):
                pred = model(obs_in, obj)

                # Run clean reference pass ONLY on augmented samples for fast Clean/Fault Consistency Loss
                pred_clean_ref = None
                aug_mask = has_aug > 0.5
                if torch.any(aug_mask):
                    obs_c_sub = obs_clean[aug_mask.cpu()].to(device, non_blocking=True)
                    obj_sub = obj[aug_mask]
                    with torch.no_grad():
                        pred_c_sub = model(obs_c_sub, obj_sub)
                    pred_clean_ref = pred.detach().clone()
                    pred_clean_ref[aug_mask] = pred_c_sub

                loss, m = criterion(pred.float(), gt.float(), pred_clean_ref=pred_clean_ref, has_fault_aug=has_aug)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            global_step += 1
            if global_step < total_steps:
                scheduler.step()
            update_ema(ema_model, model, decay=0.995)

            ep_loss += m["loss_total"]
            ep_state += m["loss_state"]
            ep_cons += m["loss_cons"]
            ep_batches += 1

        dt_ep = time.perf_counter() - t_ep
        val_m = evaluate_model(ema_model, val_loader, criterion, device)
        cur_lr = optimizer.param_groups[0]["lr"]

        rec = {
            "epoch": epoch,
            "train_loss": round(ep_loss / max(ep_batches, 1), 5),
            "train_state": round(ep_state / max(ep_batches, 1), 5),
            "train_cons": round(ep_cons / max(ep_batches, 1), 5),
            "lr": round(cur_lr, 6),
            "epoch_s": round(dt_ep, 1),
            "val": val_m,
        }
        history.append(rec)

        is_best = val_m["loss"] < best_val_loss
        if is_best:
            best_val_loss = val_m["loss"]
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": ema_model.state_dict(),
                    "raw_model_state_dict": model.state_dict(),
                    "config": cfg.__dict__,
                    "val_metrics": val_m,
                },
                out_dir / "best_elk_lka_v2.pt",
            )

        star = " *BEST*" if is_best else ""
        print(
            f"[Ep {epoch:02d}/{args.epochs:02d}] {dt_ep:5.1f}s | tr_loss={rec['train_loss']:.4f} "
            f"| val_loss={val_m['loss']:.4f} | d_MAE={val_m['d_mae_cm']:.2f}cm (p95={val_m['d_p95_cm']:.1f}cm) "
            f"| vlat={val_m['vlat_mae_mps']:.3f}m/s | cy={val_m['cy_mae_cm']:.1f}cm | corr={val_m['corr_mae_cm']:.1f}cm "
            f"| cutF1={val_m['cutoff_f1']:.3f}{star}",
            flush=True,
        )

    # Save final checkpoint & training log
    torch.save(
        {
            "epoch": args.epochs,
            "model_state_dict": ema_model.state_dict(),
            "config": cfg.__dict__,
        },
        out_dir / "last_elk_lka_v2.pt",
    )
    (out_dir / "train_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

    # Final evaluation on held-out TEST split using best EMA checkpoint
    print("\n[Test] Evaluating best checkpoint on held-out TEST split...")
    ckpt = torch.load(out_dir / "best_elk_lka_v2.pt", map_location=device, weights_only=False)
    ema_model.load_state_dict(ckpt["model_state_dict"])
    test_ds = EvalELKLKADataset(
        unified_root=args.data_root,
        split="test",
        max_samples_per_source=args.test_per_source,
        seed=99999,
    )
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=(device.type == "cuda"))
    test_m = evaluate_model(ema_model, test_loader, criterion, device)
    test_m["total_train_s"] = round(time.perf_counter() - t_start, 1)
    test_m["best_epoch"] = int(ckpt["epoch"])
    test_m["params"] = int(n_params)

    (out_dir / "test_report.json").write_text(json.dumps(test_m, indent=2), encoding="utf-8")
    print(f"[Test] Best Epoch={ckpt['epoch']} | Total Train Time={test_m['total_train_s']}s")
    print(json.dumps(test_m, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train ELKLKANetV2 (40 Hz, T=80) on RTX 3060 GPU.")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT / "unified_v2")
    parser.add_argument("--output", type=Path, default=DEFAULT_DATA_ROOT / "checkpoints" / "elk_lka_v2")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--samples-per-epoch", type=int, default=320_000)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=2.5e-3)
    parser.add_argument("--fault-aug-prob", type=float, default=0.35)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--val-per-source", type=int, default=8_000)
    parser.add_argument("--test-per-source", type=int, default=15_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
