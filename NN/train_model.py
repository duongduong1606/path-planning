"""Reproducible training for TCN, flattened-MLP and GRU experiments."""

from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
import random

import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from dataset import HDF5WindowDataset, choose_training_policy, curvature_sample_weights
from models import (
    FlattenedMLP, GRUBaseline, teacher_distillation_loss,
    terminal_heteroscedastic_loss,
)
from physics_closed_loop import (
    apex_aware_physics_loss,
    auxiliary_fault_loss,
    denoising_consistency_loss,
    object_clearance_loss,
    procedural_curved_rollout_loss,
)
from pipeline_config import EXTENDED_FEATURE_NAMES, FEATURE_NAMES
from tcn_model import LateralPlanningTCN


def make_model(
    name: str,
    input_features: int = 16,
    output_features: int = 4,
    enable_aux_head: bool = False,
    channels: tuple[int, ...] = (32, 48, 64, 64),
    activation: str = "relu",
    current_state_skip: bool = False,
    gated: bool = False,
    use_object_encoder: bool = False,
) -> torch.nn.Module:
    if name == "tcn":
        return LateralPlanningTCN(
            input_features=input_features,
            output_features=output_features,
            channels=channels,
            activation=activation,
            enable_aux_head=enable_aux_head,
            current_state_skip=current_state_skip,
            gated=gated,
            use_object_encoder=use_object_encoder,
        )
    if name == "mlp":
        return FlattenedMLP(features=input_features)
    return GRUBaseline(features=input_features)


def _update_ema(ema_model: torch.nn.Module, model: torch.nn.Module, decay: float) -> None:
    with torch.no_grad():
        for p_ema, p in zip(ema_model.parameters(), model.parameters()):
            p_ema.mul_(decay).add_(p, alpha=1.0 - decay)
        for b_ema, b in zip(ema_model.buffers(), model.buffers()):
            b_ema.copy_(b)


def run_epoch(
    model,
    loader,
    optimizer,
    device: torch.device,
    args,
    ema_model: torch.nn.Module | None = None,
    ema_decay: float = 0.0,
) -> tuple[float, float]:
    training = optimizer is not None
    model.train(training)
    total = count = teacher_used = 0
    mean = torch.as_tensor(loader.dataset.mean, device=device)
    std = torch.as_tensor(loader.dataset.std, device=device)
    clip_low = torch.as_tensor(loader.dataset.low, device=device)
    clip_high = torch.as_tensor(loader.dataset.high, device=device)
    use_aux = bool(getattr(args, "enable_aux_head", False) and getattr(args, "aux_loss_weight", 0.0) > 0.0 and hasattr(model, "forward_with_aux"))
    apex_weight = float(getattr(args, "apex_loss_weight", 0.0))
    rollout_weight = float(getattr(args, "rollout_loss_weight", 0.0))
    noise_consistency_weight = float(getattr(args, "noise_consistency_weight", 0.0))
    waypoint_weight = float(getattr(args, "waypoint_loss_weight", 0.0))
    clearance_weight = float(getattr(args, "clearance_loss_weight", 0.0))
    wp_time_weights = torch.tensor([1.4, 1.3, 1.1, 1.0], dtype=torch.float32, device=device)
    use_obj = bool(getattr(model, "use_object_encoder", False))
    for features, target, metadata in loader:
        features, target = features.to(device), target.to(device)
        objs = metadata["objects"].to(device) if (use_obj and "objects" in metadata) else None
        with torch.set_grad_enabled(training):
            if use_aux:
                prediction, aux_pred = model.forward_with_aux(features, objects=objs) if use_obj else model.forward_with_aux(features)
            else:
                prediction = model(features, objects=objs) if use_obj else model(features)
                aux_pred = None
            physical_current = features[:, -1] * std + mean
            if "clean_current" in metadata:
                physical_clean = metadata["clean_current"].to(device)
            else:
                physical_clean = physical_current
            loss = terminal_heteroscedastic_loss(
                prediction[:, :4], target, physical_clean,
                lane_weight=args.lane_loss_weight,
                lane_margin_m=args.lane_margin,
                smoothness_weight=args.smoothness_weight,
                vehicle_width_m=args.vehicle_width,
                max_accel_mps2=args.max_accel,
                max_jerk_mps3=args.max_jerk,
            )
            if waypoint_weight > 0.0 and prediction.shape[1] >= 8 and "wp4" in metadata:
                wp4_gt = metadata["wp4"].to(device)
                wp4_pred = prediction[:, 4:8]
                wp_err = torch.nn.functional.smooth_l1_loss(wp4_pred, wp4_gt, beta=0.10, reduction="none")
                wp_loss = (wp_err * wp_time_weights[None, :]).mean()
                # Mild C2 smoothness across the 5 neural waypoints [0, y_0.5, y_1.0, y_1.5, y_2.0, y_2.5]
                seq_y = torch.cat([torch.zeros_like(prediction[:, :1]), wp4_pred, prediction[:, :1]], dim=1)
                d2_pred = seq_y[:, 2:] - 2.0 * seq_y[:, 1:-1] + seq_y[:, :-2]
                seq_gt = torch.cat([torch.zeros_like(target[:, :1]), wp4_gt, target[:, :1]], dim=1)
                d2_gt = seq_gt[:, 2:] - 2.0 * seq_gt[:, 1:-1] + seq_gt[:, :-2]
                curv_match = torch.nn.functional.smooth_l1_loss(d2_pred, d2_gt, beta=0.10)
                loss = loss + waypoint_weight * (wp_loss + 0.5 * curv_match)
            if training and use_aux and aux_pred is not None:
                fault_label = metadata["fault_label"].to(device)
                yaw_bias_label = metadata["yaw_bias_label"].to(device)
                loss = loss + args.aux_loss_weight * auxiliary_fault_loss(
                    aux_pred, fault_label, yaw_bias_label,
                )
            if training and apex_weight > 0.0:
                loss = loss + apex_weight * apex_aware_physics_loss(
                    prediction[:, :4], physical_clean,
                    margin_m=max(float(args.lane_margin), 0.25),
                    vehicle_width_m=max(float(args.vehicle_width), 1.90),
                )
            if training and clearance_weight > 0.0 and objs is not None:
                loss = loss + clearance_weight * object_clearance_loss(
                    prediction, physical_clean, objs,
                    vehicle_width_m=max(float(args.vehicle_width), 1.90),
                )
            if training and rollout_weight > 0.0:
                loss = loss + rollout_weight * procedural_curved_rollout_loss(
                    model, mean, std, clip_low, clip_high,
                    batch_size=int(getattr(args, "rollout_batch_size", 32)),
                    rollout_steps=int(getattr(args, "rollout_steps", 4)),
                    device=device,
                )
            if training and noise_consistency_weight > 0.0:
                loss = loss + noise_consistency_weight * denoising_consistency_loss(
                    model, features, prediction, mean, std, clip_low, clip_high,
                    noise_batch_size=int(getattr(args, "noise_batch_size", 32)),
                    objects=objs,
                )
            if training and args.teacher_loss_weight:
                teacher_target = metadata["teacher_target"].to(device)
                teacher_std = metadata["teacher_std"].to(device)
                teacher_valid = metadata["teacher_valid"].to(device)
                # Keep supervision inside the student's trustworthy lane
                # domain and reject abnormal teacher/human disagreement.
                teacher_valid &= physical_clean[:, 8:10].amin(dim=1) >= args.teacher_min_lane_confidence
                teacher_valid &= physical_clean[:, 15] > 0
                teacher_valid &= teacher_std[:, 0] <= args.teacher_max_position_std
                teacher_valid &= torch.abs(teacher_target[:, 0] - target[:, 0]) <= args.teacher_max_pose_disagreement
                loss = loss + args.teacher_loss_weight * teacher_distillation_loss(
                    prediction, teacher_target, teacher_std, teacher_valid,
                    component_weights=(1.0, args.teacher_velocity_weight,
                                       args.teacher_acceleration_weight),
                )
                teacher_used += int(teacher_valid.sum())
            if training:
                optimizer.zero_grad(set_to_none=True); loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0); optimizer.step()
                if ema_model is not None and ema_decay > 0.0:
                    _update_ema(ema_model, model, ema_decay)
        total += float(loss.detach()) * len(features); count += len(features)
    return total/max(count, 1), teacher_used/max(count, 1)


def train_stage(model, dataset, validation, epochs, args, device, checkpoint: Path) -> None:
    generator = torch.Generator().manual_seed(2026)
    has_curv = hasattr(dataset, "curvatures") and len(dataset.curvatures) == len(dataset)
    has_extra = hasattr(dataset, "is_extra") and len(dataset.is_extra) == len(dataset) and bool(dataset.is_extra.any())
    extra_weights_str = str(getattr(args, "extra_weights", "") or "").strip()
    epoch_samples = int(getattr(args, "epoch_samples", 0))
    num_samples = epoch_samples if epoch_samples > 0 else len(dataset)
    if (args.curvature_boost > 0.0 and has_curv) or (has_extra and (args.extra_fraction > 0.0 or extra_weights_str)):
        weights = curvature_sample_weights(dataset.curvatures, boost=args.curvature_boost) if has_curv else np.ones(len(dataset), dtype=np.float64)
        offset_boost = float(getattr(args, "offset_boost", 0.0))
        if offset_boost > 0.0 and hasattr(dataset, "target_offsets") and len(dataset.target_offsets) == len(dataset):
            weights = weights * (1.0 + offset_boost * (dataset.target_offsets > 0.05).astype(np.float64))
        if has_extra and extra_weights_str and hasattr(dataset, "source_ids"):
            parsed = [float(x.strip()) for x in extra_weights_str.split(",") if x.strip()]
            total_extra = sum(parsed)
            if not (0.0 < total_extra < 1.0):
                raise ValueError(f"--extra-weights sum must be in (0, 1), got {parsed} (sum={total_extra})")
            base_mask = dataset.source_ids == 0
            base_sum = float(weights[base_mask].sum())
            if base_sum > 0.0:
                weights[base_mask] *= (1.0 - total_extra) / base_sum
            for sid, frac in enumerate(parsed, start=1):
                smask = dataset.source_ids == sid
                ssum = float(weights[smask].sum())
                if ssum > 0.0 and frac > 0.0:
                    weights[smask] *= frac / ssum
                else:
                    weights[smask] = 0.0
            print(f"per_source_weights: base={1.0 - total_extra:.3f} extras={parsed} epoch_samples={num_samples}", flush=True)
        elif has_extra and args.extra_fraction > 0.0:
            extra_mask = dataset.is_extra
            base_sum = float(weights[~extra_mask].sum())
            extra_sum = float(weights[extra_mask].sum())
            if base_sum > 0.0 and extra_sum > 0.0:
                frac = min(max(float(args.extra_fraction), 1e-4), 0.99)
                weights[~extra_mask] *= (1.0 - frac) / base_sum
                weights[extra_mask] *= frac / extra_sum
        sampler = WeightedRandomSampler(weights, num_samples=num_samples, replacement=True, generator=generator)
        train_loader = DataLoader(dataset, args.batch_size, sampler=sampler, num_workers=0)
    else:
        train_loader = DataLoader(dataset, args.batch_size, shuffle=True, num_workers=0, generator=generator)
    validation_loader = DataLoader(validation, args.batch_size, shuffle=False, num_workers=0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    ema_decay = float(getattr(args, "ema_decay", 0.0))
    ema_model = copy.deepcopy(model).to(device) if ema_decay > 0.0 else None
    use_cosine = bool(getattr(args, "cosine_lr", False))
    warmup_epochs = max(int(getattr(args, "warmup_epochs", 1)), 0)
    min_lr = float(getattr(args, "min_lr", 1e-5))

    def _set_lr(ep: int) -> float:
        if not use_cosine:
            return float(args.learning_rate)
        if warmup_epochs > 0 and ep <= warmup_epochs:
            lr = float(args.learning_rate) * (ep / max(warmup_epochs, 1))
        else:
            prog = (ep - warmup_epochs) / max(epochs - warmup_epochs, 1)
            prog = min(max(prog, 0.0), 1.0)
            lr = min_lr + 0.5 * (float(args.learning_rate) - min_lr) * (1.0 + math.cos(math.pi * prog))
        for pg in optimizer.param_groups:
            pg["lr"] = lr
        return lr

    def _build_ckpt(state_dict: dict, val_loss: float) -> dict:
        model_cfg = {
            "input_features": len(dataset.mean),
            "output_features": int(getattr(model, "output_features", 4)),
            "channels": list(getattr(model, "channels", (32, 48, 64, 64))),
            "activation": str(getattr(model, "activation", "relu")),
            "current_state_skip": bool(getattr(model, "current_state_skip", False)),
            "gated": bool(getattr(model, "gated", False)),
            "use_object_encoder": bool(getattr(model, "use_object_encoder", False)),
            "enable_aux_head": bool(getattr(model, "enable_aux_head", False)),
        }
        return {
            "model": state_dict,
            "model_config": model_cfg,
            "validation_loss": val_loss,
            "model_name": args.model,
            "seed": 2026,
            "input_features": len(dataset.mean),
            "activation": model_cfg["activation"],
            "lane_loss_weight": args.lane_loss_weight,
            "lane_margin_m": args.lane_margin,
            "smoothness_weight": args.smoothness_weight,
            "vehicle_width_m": args.vehicle_width,
            "teacher_loss_weight": args.teacher_loss_weight,
            "teacher_min_lane_confidence": args.teacher_min_lane_confidence,
            "teacher_max_position_std": args.teacher_max_position_std,
            "teacher_max_pose_disagreement": args.teacher_max_pose_disagreement,
            "teacher_velocity_weight": args.teacher_velocity_weight,
            "teacher_acceleration_weight": args.teacher_acceleration_weight,
            "enable_aux_head": args.enable_aux_head,
            "fault_prob": args.fault_prob,
            "obj_noise_prob": args.obj_noise_prob,
            "fault_on_extra": args.fault_on_extra,
            "aux_loss_weight": args.aux_loss_weight,
            "apex_loss_weight": args.apex_loss_weight,
            "rollout_loss_weight": args.rollout_loss_weight,
            "noise_consistency_weight": getattr(args, "noise_consistency_weight", 0.0),
            "ema_decay": ema_decay,
        }

    best = float("inf")
    last_val = float("inf")
    for epoch in range(1, epochs + 1):
        cur_lr = _set_lr(epoch)
        train_loss, teacher_fraction = run_epoch(
            model, train_loader, optimizer, device, args,
            ema_model=ema_model, ema_decay=ema_decay,
        )
        eval_model = ema_model if ema_model is not None else model
        validation_loss, _ = run_epoch(eval_model, validation_loader, None, device, args)
        last_val = validation_loss
        print(
            f"epoch={epoch} lr={cur_lr:.6g} train={train_loss:.6f} "
            f"validation={validation_loss:.6f} teacher_eligible={teacher_fraction:.3f}",
            flush=True,
        )
        if validation_loss < best:
            best = validation_loss
            torch.save(_build_ckpt(eval_model.state_dict(), best), checkpoint)
    if ema_model is not None:
        torch.save(_build_ckpt(ema_model.state_dict(), last_val), checkpoint.with_name(f"{checkpoint.stem}_last_ema.pt"))
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True)["model"])


def save_predictions(model, dataset, output: Path, device: torch.device, batch_size: int) -> None:
    loader = DataLoader(dataset, batch_size, shuffle=False, num_workers=0)
    predictions, keys = [], []
    use_obj = bool(getattr(model, "use_object_encoder", False))
    model.eval()
    with torch.no_grad():
        for features, _, metadata in loader:
            objs = metadata["objects"].to(device) if (use_obj and "objects" in metadata) else None
            out = model(features.to(device), objects=objs) if use_obj else model(features.to(device))
            predictions.append(out.cpu().numpy())
            keys.extend(f"{path}::{int(anchor)}" for path, anchor in
                        zip(metadata["hdf5"], metadata["anchor"]))
    np.savez_compressed(output, keys=np.asarray(keys), prediction=np.concatenate(predictions))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--processed", type=Path, default=Path("data/processed"))
    parser.add_argument("--model", choices=("tcn", "mlp", "gru"), default="tcn")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--fine-tune-epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--lane-loss-weight", type=float, default=1.0)
    parser.add_argument("--lane-margin", type=float, default=0.20)
    parser.add_argument("--smoothness-weight", type=float, default=0.0,
                        help="lateral accel/jerk smoothness penalty weight on quintic")
    parser.add_argument("--vehicle-width", type=float, default=0.0,
                        help="geometric vehicle width (m) applied in lane feasibility loss")
    parser.add_argument("--max-accel", type=float, default=2.5)
    parser.add_argument("--max-jerk", type=float, default=3.5)
    parser.add_argument("--use-context", action="store_true",
                        help="enable 20-feature input (16 base + intent + actor offset/clearances)")
    parser.add_argument("--teacher-cache", type=Path, default=Path("data/teacher_openpilot"))
    parser.add_argument("--teacher-loss-weight", type=float, default=0.0,
                        help="secondary offline teacher weight; 0 disables teacher")
    parser.add_argument("--teacher-min-lane-confidence", type=float, default=0.50)
    parser.add_argument("--teacher-max-position-std", type=float, default=0.50)
    parser.add_argument("--teacher-max-pose-disagreement", type=float, default=0.75)
    parser.add_argument("--teacher-velocity-weight", type=float, default=0.0,
                        help="keep 0: Openpilot lateral velocity is not pose-label equivalent")
    parser.add_argument("--teacher-acceleration-weight", type=float, default=0.0,
                        help="keep 0 unless a separate dynamics parity audit passes")
    parser.add_argument("--initial-checkpoint", type=Path,
                        help="optional checkpoint used to initialize the model")
    parser.add_argument("--mirror-prob", type=float, default=0.5,
                        help="left-right mirror augmentation probability for training")
    parser.add_argument("--perturb-prob", type=float, default=0.3,
                        help="lateral/heading perturbation augmentation probability for training")
    parser.add_argument("--perturb-lat-std", type=float, default=0.35,
                        help="std dev (m) for lateral offset perturbation")
    parser.add_argument("--perturb-yaw-std", type=float, default=0.015,
                        help="std dev (rad) for heading perturbation")
    parser.add_argument("--curvature-boost", type=float, default=3.0,
                        help="curvature oversampling boost (0 disables weighted sampling)")
    parser.add_argument("--offset-boost", type=float, default=0.0,
                        help="oversampling boost for non-zero target_offset_m maneuvers (e.g. truck passing)")
    parser.add_argument("--extra-processed", type=Path, action="append", default=[],
                        help="optional extra processed HDF5 roots (e.g. HFSM rollouts) mixed into train")
    parser.add_argument("--extra-fraction", type=float, default=0.10,
                        help="target sampling fraction for extra-processed data per epoch")
    parser.add_argument("--extra-weights", type=str, default="",
                        help="optional comma-separated per-extra-root sampling fractions (sum < 1.0)")
    parser.add_argument("--epoch-samples", type=int, default=0,
                        help="optional fixed number of sampled windows per epoch (0 = len(dataset))")
    parser.add_argument("--enable-aux-head", action="store_true",
                        help="enable multi-task auxiliary head [yaw_bias_est, lane_fault_logit]")
    parser.add_argument("--fault-prob", type=float, default=0.0,
                        help="probability of injecting realistic sensor faults during training")
    parser.add_argument("--obj-noise-prob", type=float, default=0.0,
                        help="probability of injecting realistic Camera+Radar object perception noise")
    parser.add_argument("--fault-on-extra", action="store_true",
                        help="also apply lane sensor-fault injection to extra-processed datasets (e.g. nuPlan)")
    parser.add_argument("--aux-loss-weight", type=float, default=0.0,
                        help="loss weight for multi-task fault & yaw-bias auxiliary head")
    parser.add_argument("--apex-loss-weight", type=float, default=0.0,
                        help="loss weight for apex-aware physics trajectory loss on real batches")
    parser.add_argument("--rollout-loss-weight", type=float, default=0.0,
                        help="loss weight for differentiable closed-loop procedural curve rollout")
    parser.add_argument("--rollout-batch-size", type=int, default=32,
                        help="batch size for procedural closed-loop curve rollouts")
    parser.add_argument("--rollout-steps", type=int, default=4,
                        help="number of receding-horizon steps per procedural closed-loop rollout")
    parser.add_argument("--noise-consistency-weight", type=float, default=0.0,
                        help="clean-preserving denoising consistency loss weight for input sensor noise")
    parser.add_argument("--noise-batch-size", type=int, default=32,
                        help="number of batch samples per step for denoising consistency loss")
    parser.add_argument("--channels", type=str, default="32,48,64,64",
                        help="comma-separated TCN block channels (e.g. '48,64,96,96')")
    parser.add_argument("--activation", choices=("relu", "silu"), default="relu",
                        help="TCN activation function ('relu' or 'silu')")
    parser.add_argument("--current-state-skip", action="store_true",
                        help="concatenate normalized current timestep features into TCN head")
    parser.add_argument("--gated", action="store_true",
                        help="use WaveNet-style gated residual convolutions (act(f)*sigmoid(g))")
    parser.add_argument("--use-object-encoder", action="store_true",
                        help="enable permutation-invariant Mini-PointNet Object Set-Encoder for top-4 3D vehicles")
    parser.add_argument("--output-features", type=int, default=4,
                        help="number of TCN output features (4=terminal only, 8=terminal + [y_0.5, y_1.0, y_1.5, y_2.0])")
    parser.add_argument("--waypoint-loss-weight", type=float, default=0.0,
                        help="multi-horizon intermediate waypoint loss weight (requires --output-features 8)")
    parser.add_argument("--clearance-loss-weight", type=float, default=0.0,
                        help="differentiable 2D adjacent-vehicle clearance reward weight (Model-Based RL)")
    parser.add_argument("--cosine-lr", action="store_true",
                        help="enable linear warmup + cosine annealing LR schedule")
    parser.add_argument("--warmup-epochs", type=int, default=1,
                        help="number of linear warmup epochs for cosine LR schedule")
    parser.add_argument("--min-lr", type=float, default=1e-5,
                        help="minimum LR at the end of cosine annealing")
    parser.add_argument("--ema-decay", type=float, default=0.0,
                        help="exponential moving average decay for model weights (e.g. 0.996; 0 disables)")
    parser.add_argument("--output", type=Path, default=Path("artifacts"))
    args = parser.parse_args()
    random.seed(2026); np.random.seed(2026); torch.manual_seed(2026)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(2026)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.output.mkdir(parents=True, exist_ok=True)
    checkpoint = args.output / f"{args.model}.pt"
    policy = choose_training_policy(args.processed)
    channels = tuple(int(c.strip()) for c in args.channels.split(",") if c.strip())
    input_features = len(EXTENDED_FEATURE_NAMES) if args.use_context else len(FEATURE_NAMES)
    model = make_model(
        args.model,
        input_features=input_features,
        output_features=args.output_features,
        enable_aux_head=args.enable_aux_head,
        channels=channels,
        activation=args.activation,
        current_state_skip=args.current_state_skip,
        gated=args.gated,
        use_object_encoder=args.use_object_encoder,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(
        f"device={device} policy={policy} channels={channels} act={args.activation} "
        f"skip={args.current_state_skip} gated={args.gated} obj_enc={args.use_object_encoder} "
        f"out={args.output_features} params={n_params:,}",
        flush=True,
    )
    if args.initial_checkpoint:
        initial = torch.load(args.initial_checkpoint, map_location=device, weights_only=True)
        if initial.get("model_name") not in (None, args.model):
            raise ValueError(
                f"checkpoint model {initial.get('model_name')!r} does not match {args.model!r}"
            )
        init_state = dict(initial["model"])
        cur_state = model.state_dict()
        # Allow warm-starting an 8-output multi-horizon head from a 4-output terminal checkpoint
        for k in ("head.9.weight", "head.9.bias"):
            if k in init_state and k in cur_state and init_state[k].shape != cur_state[k].shape:
                src = init_state[k]
                dst = cur_state[k].clone()
                n_copy = min(src.shape[0], dst.shape[0])
                dst[:n_copy] = src[:n_copy]
                if dst.shape[0] >= 8 and src.shape[0] >= 4:
                    # Initialize intermediate waypoints [0.5, 1.0, 1.5, 2.0 s] smoothly from y_T (row 0)
                    for wi, frac in enumerate((0.04, 0.16, 0.36, 0.64), start=4):
                        dst[wi] = src[0] * frac
                init_state[k] = dst
                print(f"warm_started_expanded_head: {k} {tuple(src.shape)} -> {tuple(dst.shape)}", flush=True)
        missing, unexpected = model.load_state_dict(init_state, strict=not args.enable_aux_head)
        print(f"initialized_from={args.initial_checkpoint} missing={missing} unexpected={unexpected}")
    validation = HDF5WindowDataset(args.processed, "validation", use_context=args.use_context)
    norm_out = {
        "feature_names": list(EXTENDED_FEATURE_NAMES if args.use_context else FEATURE_NAMES),
        "clip_low": validation.low.tolist(),
        "clip_high": validation.high.tolist(),
        "mean": validation.mean.tolist(),
        "std": validation.std.tolist(),
    }
    (args.output / "normalization.json").write_text(json.dumps(norm_out, indent=2), encoding="utf-8")
    teacher_root = args.teacher_cache if args.teacher_loss_weight else None
    train_kwargs = {
        "teacher_root": teacher_root,
        "extra_roots": args.extra_processed,
        "use_context": args.use_context,
        "mirror_prob": args.mirror_prob,
        "perturb_prob": args.perturb_prob,
        "perturb_lat_std_m": args.perturb_lat_std,
        "perturb_yaw_std_rad": args.perturb_yaw_std,
        "fault_prob": args.fault_prob,
        "obj_noise_prob": args.obj_noise_prob,
        "fault_on_extra": args.fault_on_extra,
    }
    if policy == "manual_only":
        train_stage(model, HDF5WindowDataset(args.processed, "train", manual_only=True, **train_kwargs),
                    validation, args.epochs, args, device, checkpoint)
    else:
        train_stage(model, HDF5WindowDataset(args.processed, "train", **train_kwargs),
                    validation, args.epochs, args, device, checkpoint)
        if policy == "pretrain_all_then_finetune_manual":
            train_stage(model, HDF5WindowDataset(args.processed, "train", manual_only=True, **train_kwargs),
                        validation, args.fine_tune_epochs, args, device, checkpoint)
    save_predictions(model, HDF5WindowDataset(args.processed, "test", use_context=args.use_context),
                     args.output / f"{args.model}_test_predictions.npz", device, args.batch_size)


if __name__ == "__main__":
    main()

