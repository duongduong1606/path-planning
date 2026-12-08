"""Train Compact Holistic HWA TCN v3-Nano (~61k params) via Pure TCN-v11 Distillation + GT Holistic Multi-Task.

Teacher:
  - TCN v11 (`artifacts/tcn_v11_boston_robust/lateral_tcn_runtime.npz`):
    Transfers zero-bias center-seeking, sharp real-world FDE, high-speed curve anticipation,
    and CILQR-calibrated `log_sigma_y` on both real dataset batches and GPU-generated
    mirror-symmetric high-speed kinematic batches.
  - Ground Truth (`unified_hwa`):
    Supervises Lead-Follow trajectories and all holistic heads (clean centerline, 6 LCC modes,
    desired_offset_m, opp_lane_blocked, lead_follow_entry/maintain, 6 anomaly flags).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from data_pipeline.hwa_dataset import HwaWindowDataset, build_hwa_balanced_sampler
from data_pipeline.schema_hwa import DEFAULT_DATA_ROOT, GT_IDX
from models.holistic_hwa_tcn import (
    HolisticHwaTCN,
    HolisticHwaTCNConfig,
    HwaMultiTaskLoss,
)
from models.tcn_v11_teacher import FrozenTCNv11Teacher
from train_hwa_tcn import _export_runtime_npz, evaluate_loader


def _masked_smooth_l1(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, beta: float) -> torch.Tensor:
    elem = F.smooth_l1_loss(pred, target, beta=beta, reduction="none")
    if elem.ndim > 1:
        elem = elem.mean(dim=-1)
    denom = mask.sum().clamp_min(1.0)
    return (elem * mask).sum() / denom


@torch.no_grad()
def _apply_student_sensor_faults_gpu(
    obs_raw: torch.Tensor,
    gt: torch.Tensor,
    obs_mean: torch.Tensor,
    obs_std: torch.Tensor,
    clip_low: torch.Tensor,
    clip_high: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Privileged-Teacher Distillation: corrupt ONLY student inputs on GPU while TCN v11 sees clean obs."""
    b, t, _ = obs_raw.shape
    dev = obs_raw.device
    x = obs_raw.clone()
    gt_s = gt.clone()

    # 1. Line-type randomization (65% of batch, independent left/right in {0, 1, 2, 3})
    m_type = torch.rand(b, device=dev) < 0.65
    if m_type.any():
        idx = m_type.nonzero(as_tuple=False).squeeze(-1)
        lt = torch.randint(0, 4, (idx.numel(), 1), device=dev, dtype=x.dtype)
        rt = torch.randint(0, 4, (idx.numel(), 1), device=dev, dtype=x.dtype)
        x[idx, :, 12] = lt
        x[idx, :, 13] = rt

    # 2. Single-line LOST (20% of batch, only when both lines currently present)
    both_ok = (x[:, -1, 8] > 0.5) & (x[:, -1, 9] > 0.5)
    m_loss = (torch.rand(b, device=dev) < 0.20) & both_ok
    if m_loss.any():
        idx = m_loss.nonzero(as_tuple=False).squeeze(-1)
        drop_left = torch.rand(idx.numel(), device=dev) < 0.5
        full_win = torch.rand(idx.numel(), device=dev) < 0.5
        t_starts = torch.where(
            full_win,
            torch.zeros(idx.numel(), device=dev, dtype=torch.long),
            torch.randint(15, max(16, t - 15), (idx.numel(),), device=dev),
        )
        t_grid = torch.arange(t, device=dev).unsqueeze(0)
        win_mask = t_grid >= t_starts.unsqueeze(1)
        ml = win_mask & drop_left.unsqueeze(1)
        mr = win_mask & (~drop_left).unsqueeze(1)
        sub = x[idx]
        for ch in (0, 1, 2, 3, 8):
            sub[:, :, ch] = torch.where(ml, torch.zeros_like(sub[:, :, ch]), sub[:, :, ch])
        sub[:, :, 10] = torch.where(ml, torch.full_like(sub[:, :, 10], 2.0), sub[:, :, 10])
        for ch in (4, 5, 6, 7, 9):
            sub[:, :, ch] = torch.where(mr, torch.zeros_like(sub[:, :, ch]), sub[:, :, ch])
        sub[:, :, 11] = torch.where(mr, torch.full_like(sub[:, :, 11], 2.0), sub[:, :, 11])
        x[idx] = sub
        gt_s[idx, GT_IDX["anom_single_side_loss"]] = 1.0

    # 3. Single-line jump or asymmetric widening (20% of batch, disjoint from single-line loss)
    m_jump = (torch.rand(b, device=dev) < 0.20) & both_ok & (~m_loss)
    if m_jump.any():
        idx = m_jump.nonzero(as_tuple=False).squeeze(-1)
        left_side = torch.rand(idx.numel(), device=dev) < 0.5
        is_widen = torch.rand(idx.numel(), device=dev) < 0.60
        mag = torch.where(
            is_widen,
            0.50 + 1.50 * torch.rand(idx.numel(), device=dev),
            (0.35 + 0.50 * torch.rand(idx.numel(), device=dev))
            * torch.where(torch.rand(idx.numel(), device=dev) < 0.5, 1.0, -1.0),
        )
        delta_l = torch.where(is_widen, mag.abs(), mag)
        delta_r = torch.where(is_widen, -mag.abs(), mag)
        t_starts = torch.randint(0, max(1, t - 20), (idx.numel(),), device=dev)
        win_mask = torch.arange(t, device=dev).unsqueeze(0) >= t_starts.unsqueeze(1)
        sub = x[idx]
        ml = (win_mask & left_side.unsqueeze(1)).to(x.dtype)
        mr = (win_mask & (~left_side).unsqueeze(1)).to(x.dtype)
        sub[:, :, 0] = sub[:, :, 0] + ml * delta_l.unsqueeze(1)
        sub[:, :, 4] = sub[:, :, 4] + mr * delta_r.unsqueeze(1)
        ml_w = (win_mask & left_side.unsqueeze(1) & is_widen.unsqueeze(1)).to(x.dtype)
        mr_w = (win_mask & (~left_side).unsqueeze(1) & is_widen.unsqueeze(1)).to(x.dtype)
        sub[:, :, 14] = sub[:, :, 14] + ml_w * delta_l.unsqueeze(1)
        sub[:, :, 18] = sub[:, :, 18] + mr_w * delta_r.unsqueeze(1)
        low_conf = (0.25 + 0.30 * torch.rand(idx.numel(), 1, device=dev)).expand_as(sub[:, :, 17])
        sub[:, :, 17] = torch.where(ml_w > 0.5, low_conf, sub[:, :, 17])
        sub[:, :, 21] = torch.where(mr_w > 0.5, low_conf, sub[:, :, 21])
        sub[:, :, 22] = (sub[:, :, 0] - sub[:, :, 4]).clamp(1.5, 10.0)
        x[idx] = sub
        wl_idx = idx[left_side & is_widen]
        wr_idx = idx[(~left_side) & is_widen]
        jp_idx = idx[~is_widen]
        if wl_idx.numel() > 0:
            gt_s[wl_idx, GT_IDX["anom_asym_widen_left"]] = 1.0
        if wr_idx.numel() > 0:
            gt_s[wr_idx, GT_IDX["anom_asym_widen_right"]] = 1.0
        if jp_idx.numel() > 0:
            gt_s[jp_idx, GT_IDX["anom_ghost_or_mixed_noise"]] = 1.0

    # 4. Curvature c2 mismatch (14% of batch)
    m_c2 = (torch.rand(b, device=dev) < 0.14) & both_ok
    if m_c2.any():
        idx = m_c2.nonzero(as_tuple=False).squeeze(-1)
        flip = torch.rand(idx.numel(), device=dev) < 0.5
        scale = torch.where(
            flip,
            -(0.5 + 0.7 * torch.rand(idx.numel(), device=dev)),
            2.0 + 0.8 * torch.rand(idx.numel(), device=dev),
        ).unsqueeze(1)
        x[idx, :, 2] = x[idx, :, 2] * scale
        x[idx, :, 6] = x[idx, :, 6] * scale
        gt_s[idx, GT_IDX["anom_ghost_or_mixed_noise"]] = 1.0

    # 5. High-speed crosswind lateral acceleration bias (18% of v > 14 m/s samples)
    high_v = x[:, -1, 28] > 14.0
    m_wind = (torch.rand(b, device=dev) < 0.18) & high_v
    if m_wind.any():
        idx = m_wind.nonzero(as_tuple=False).squeeze(-1)
        ay_bias = (0.20 + 0.45 * torch.rand(idx.numel(), 1, device=dev)) * torch.where(
            torch.rand(idx.numel(), 1, device=dev) < 0.5, 1.0, -1.0
        )
        x[idx, :, 30] = x[idx, :, 30] + ay_bias

    return (x.clamp(clip_low, clip_high) - obs_mean) / obs_std, gt_s


@torch.no_grad()
def _sample_synthetic_v11_batch(
    half_b: int,
    t_steps: int,
    device: torch.device,
    obs_mean: torch.Tensor,
    obs_std: torch.Tensor,
    clip_low: torch.Tensor,
    clip_high: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate mirror-symmetric high-speed kinematic windows [2*half_b, T, 34] on GPU.

    Returns:
      obs_clean_raw : [2*half_b, T, 34] clean obs for FrozenTCNv11Teacher
      obs_stu_norm  : [2*half_b, T, 34] normalized student obs (with optional faults)
      objs_zero     : [2*half_b, T, 12, 10]
      anom_gt       : [2*half_b, 6] exact binary anomaly targets
      clean_pair_mask: [half_b] 1.0 where neither half had asymmetric fault (for exact mirror symmetry loss)
    """
    b = half_b
    # Diverse speeds: 70% highway [14..33 m/s], 30% urban/arterial [6..16 m/s]
    is_hw = torch.rand(b, device=device) < 0.70
    v = torch.where(
        is_hw,
        14.0 + 19.0 * torch.rand(b, device=device),
        6.0 + 10.0 * torch.rand(b, device=device),
    )
    # 15% exact straight-centered anchor (d0=0, psi=0, kappa=0, ay_ex=0) -> kills straight-line calm bias!
    # 15% clean straight centering-recovery anchor (d0 in [-0.65, 0.65], psi~0, kappa=0, ay_ex=0) -> sharp centering drive!
    u_mode = torch.rand(b, device=device)
    is_straight_anchor = u_mode < 0.15
    is_straight_recover = (u_mode >= 0.15) & (u_mode < 0.30)
    is_clean_straight = is_straight_anchor | is_straight_recover
    d0 = torch.where(
        is_straight_anchor,
        torch.zeros_like(v),
        torch.where(
            is_straight_recover,
            (torch.rand(b, device=device) * 2.0 - 1.0) * 0.65,
            (torch.rand(b, device=device) * 2.0 - 1.0) * 0.75,
        ),
    )
    psi = torch.where(
        is_straight_anchor,
        torch.zeros_like(v),
        torch.where(
            is_straight_recover,
            (torch.rand(b, device=device) * 2.0 - 1.0) * math.radians(0.8),
            (torch.rand(b, device=device) * 2.0 - 1.0) * math.radians(3.0),
        ),
    )
    # 35% straight (incl. anchors), 65% curves (bounded so |ay| <= 3.5 m/s^2)
    is_curve = (torch.rand(b, device=device) < 0.75) & (~is_clean_straight)
    k_max = (3.5 / (v * v).clamp_min(25.0)).clamp_max(0.0045)
    kappa = torch.where(is_curve, (torch.rand(b, device=device) * 2.0 - 1.0) * k_max, torch.zeros_like(v))
    lw = 2.80 + 1.35 * torch.rand(b, device=device)  # [2.80, 4.15] m
    edge_pad_l = 0.8 + 1.8 * torch.rand(b, device=device)
    edge_pad_r = 0.8 + 1.8 * torch.rand(b, device=device)
    lt = torch.randint(0, 4, (b,), device=device, dtype=torch.float32)
    rt = torch.randint(0, 4, (b,), device=device, dtype=torch.float32)
    conf_l = 0.75 + 0.25 * torch.rand(b, device=device)
    conf_r = 0.75 + 0.25 * torch.rand(b, device=device)
    # Slight temporal drift + dynamic closed-loop recovery maneuvers over the 2 s window
    # (critical: decouples ego steering ay/yr/swa from road curvature kappa so nano never
    # learns the positive-feedback shortcut ay -> wp5 during closed-loop lane centering!)
    d_rate = torch.where(is_clean_straight, torch.zeros_like(v), (torch.rand(b, device=device) * 2.0 - 1.0) * 0.45)
    k_rate = (torch.rand(b, device=device) * 2.0 - 1.0) * 0.0005 * is_curve.float()
    # Dynamic excess lateral accel (vehicle actively steering back to center or weaving)
    ay_excess = torch.where(is_clean_straight, torch.zeros_like(v), (torch.rand(b, device=device) * 2.0 - 1.0) * 1.40)
    ay_excess_rate = torch.where(is_clean_straight, torch.zeros_like(v), (torch.rand(b, device=device) * 2.0 - 1.0) * 0.80)

    tau = torch.linspace(-1.975, 0.0, t_steps, device=device).unsqueeze(0)  # [1, T]
    k_t = kappa.unsqueeze(1) + k_rate.unsqueeze(1) * tau
    # Curve-entry decoupling: 30% of curves simulate entering a curve before yaw_rate/ay builds up
    is_curve_entry = is_curve & (torch.rand(b, device=device) < 0.30)
    yr_curve_scale = torch.where(
        is_curve_entry,
        0.35 * torch.rand(b, device=device),
        torch.ones_like(v),
    ).unsqueeze(1)
    ay_ex_t = ay_excess.unsqueeze(1) + ay_excess_rate.unsqueeze(1) * tau
    yr_ex_t = ay_ex_t / v.unsqueeze(1).clamp_min(4.0)
    # Integrate heading & lateral offset consistently with dynamic recovery maneuver
    psi_t = psi.unsqueeze(1) + yr_ex_t * tau
    d_t = d0.unsqueeze(1) + d_rate.unsqueeze(1) * tau + 0.5 * ay_ex_t * (tau * tau) * 0.35
    d_t = d_t.clamp(-1.8, 1.8)
    c0_t = -d_t
    c1_t = -torch.tan(psi_t.clamp(-0.25, 0.25))
    c2_t = 0.5 * k_t
    half_w = 0.5 * lw.unsqueeze(1)
    v_t = v.unsqueeze(1).expand(b, t_steps)
    yr_t = v_t * k_t * yr_curve_scale + yr_ex_t
    ay_t = v_t * v_t * k_t * yr_curve_scale + ay_ex_t
    swa_t = torch.atan(2.85 * (k_t * yr_curve_scale + yr_ex_t / v_t.clamp_min(4.0))) * 15.0
    sw_rate_t = (ay_excess_rate.unsqueeze(1) / (v_t * v_t).clamp_min(16.0)) * (2.85 * 15.0)

    def _pack(c0, c1, c2, el_pad, er_pad, l_type, r_type, c_l, c_r, yr, ay, swa, swr):
        obs = torch.zeros((b, t_steps, 34), device=device, dtype=torch.float32)
        obs[:, :, 0] = c0 + half_w
        obs[:, :, 1] = c1
        obs[:, :, 2] = c2
        obs[:, :, 4] = c0 - half_w
        obs[:, :, 5] = c1
        obs[:, :, 6] = c2
        obs[:, :, 8] = c_l.unsqueeze(1)
        obs[:, :, 9] = c_r.unsqueeze(1)
        obs[:, :, 12] = l_type.unsqueeze(1)
        obs[:, :, 13] = r_type.unsqueeze(1)
        obs[:, :, 14] = c0 + half_w + el_pad.unsqueeze(1)
        obs[:, :, 15] = c1
        obs[:, :, 16] = c2
        obs[:, :, 17] = 0.85
        obs[:, :, 18] = c0 - half_w - er_pad.unsqueeze(1)
        obs[:, :, 19] = c1
        obs[:, :, 20] = c2
        obs[:, :, 21] = 0.85
        obs[:, :, 22] = lw.unsqueeze(1)
        obs[:, :, 25] = v_t * 0.025
        obs[:, :, 27] = yr * 0.025
        obs[:, :, 28] = v_t
        obs[:, :, 29] = yr
        obs[:, :, 30] = ay
        obs[:, :, 31] = swa
        obs[:, :, 32] = swr
        return obs

    obs_a = _pack(c0_t, c1_t, c2_t, edge_pad_l, edge_pad_r, lt, rt, conf_l, conf_r, yr_t, ay_t, swa_t, sw_rate_t)
    # Exact lateral mirror (-y, swap left/right)
    obs_b = _pack(-c0_t, -c1_t, -c2_t, edge_pad_r, edge_pad_l, rt, lt, conf_r, conf_l, -yr_t, -ay_t, -swa_t, -sw_rate_t)
    obs_clean_raw = torch.cat([obs_a, obs_b], dim=0)  # [2b, T, 34]

    # Student copy with selective faults (keep 55% completely clean for razor-sharp nominal tracking!)
    obs_stu = obs_clean_raw.clone()
    anom_gt = torch.zeros((2 * b, 6), device=device, dtype=torch.float32)
    # Narrow lane flag when lw < 3.05 m
    narrow_mask = (obs_clean_raw[:, -1, 22] < 3.05).float()
    anom_gt[:, 4] = narrow_mask

    u = torch.rand(2 * b, device=device)
    # 15% single-line loss
    m_loss = u < 0.15
    if m_loss.any():
        idx = m_loss.nonzero(as_tuple=False).squeeze(-1)
        drop_l = torch.rand(idx.numel(), device=device) < 0.5
        t_st = torch.randint(0, max(1, t_steps - 15), (idx.numel(),), device=device)
        wm = torch.arange(t_steps, device=device).unsqueeze(0) >= t_st.unsqueeze(1)
        ml = wm & drop_l.unsqueeze(1)
        mr = wm & (~drop_l).unsqueeze(1)
        sub = obs_stu[idx]
        for ch in (0, 1, 2, 3, 8):
            sub[:, :, ch] = torch.where(ml, torch.zeros_like(sub[:, :, ch]), sub[:, :, ch])
        sub[:, :, 10] = torch.where(ml, torch.full_like(sub[:, :, 10], 2.0), sub[:, :, 10])
        for ch in (4, 5, 6, 7, 9):
            sub[:, :, ch] = torch.where(mr, torch.zeros_like(sub[:, :, ch]), sub[:, :, ch])
        sub[:, :, 11] = torch.where(mr, torch.full_like(sub[:, :, 11], 2.0), sub[:, :, 11])
        obs_stu[idx] = sub
        anom_gt[idx, 0] = 1.0

    # 20% 1-sided widening (synchronized with road_edge + lowered edge_conf)
    m_wid = (u >= 0.15) & (u < 0.35)
    if m_wid.any():
        idx = m_wid.nonzero(as_tuple=False).squeeze(-1)
        left_s = torch.rand(idx.numel(), device=device) < 0.5
        mag = 0.60 + 1.40 * torch.rand(idx.numel(), device=device)
        t_st = torch.randint(0, max(1, t_steps - 20), (idx.numel(),), device=device)
        wm = (torch.arange(t_steps, device=device).unsqueeze(0) >= t_st.unsqueeze(1)).float()
        ml = wm * left_s.unsqueeze(1).float()
        mr = wm * (~left_s).unsqueeze(1).float()
        sub = obs_stu[idx]
        sub[:, :, 0] = sub[:, :, 0] + ml * mag.unsqueeze(1)
        sub[:, :, 4] = sub[:, :, 4] - mr * mag.unsqueeze(1)
        sub[:, :, 14] = sub[:, :, 14] + ml * mag.unsqueeze(1)
        sub[:, :, 18] = sub[:, :, 18] - mr * mag.unsqueeze(1)
        low_c = (0.25 + 0.30 * torch.rand(idx.numel(), 1, device=device)).expand_as(sub[:, :, 17])
        sub[:, :, 17] = torch.where(ml > 0.5, low_c, sub[:, :, 17])
        sub[:, :, 21] = torch.where(mr > 0.5, low_c, sub[:, :, 21])
        sub[:, :, 22] = (sub[:, :, 0] - sub[:, :, 4]).clamp(1.5, 10.0)
        obs_stu[idx] = sub
        anom_gt[idx[left_s], 2] = 1.0
        anom_gt[idx[~left_s], 3] = 1.0

    # 10% c2 error (student sees corrupted c2 while teacher sees true c2)
    m_c2 = (u >= 0.35) & (u < 0.45)
    if m_c2.any():
        idx = m_c2.nonzero(as_tuple=False).squeeze(-1)
        flip = torch.rand(idx.numel(), device=device) < 0.5
        sc = torch.where(flip, -(0.5 + 0.7 * torch.rand(idx.numel(), device=device)), 1.8 + 1.0 * torch.rand(idx.numel(), device=device)).unsqueeze(1)
        obs_stu[idx, :, 2] = obs_stu[idx, :, 2] * sc
        obs_stu[idx, :, 6] = obs_stu[idx, :, 6] * sc
        anom_gt[idx, 5] = 1.0

    # 10% crosswind ay bias (clean lane, no anom flag)
    m_wind = (u >= 0.45) & (u < 0.55)
    if m_wind.any():
        idx = m_wind.nonzero(as_tuple=False).squeeze(-1)
        ay_b = (0.20 + 0.50 * torch.rand(idx.numel(), 1, device=device)) * torch.where(
            torch.rand(idx.numel(), 1, device=device) < 0.5, 1.0, -1.0
        )
        obs_stu[idx, :, 30] = obs_stu[idx, :, 30] + ay_b

    # 15% symmetric road-edge dropout on student -> eliminates zero-road-edge bias!
    m_no_edge = torch.rand(b, device=device) < 0.15
    if m_no_edge.any():
        idx_e = m_no_edge.nonzero(as_tuple=False).squeeze(-1)
        obs_stu[idx_e, :, 14:22] = 0.0
        obs_stu[idx_e + b, :, 14:22] = 0.0

    # Pair is clean-symmetric when neither a nor b received a random fault (u >= 0.55 on both)
    clean_pair_mask = ((u[:b] >= 0.55) & (u[b:] >= 0.55)).float()
    # Exact straight-center anchor mask across [2*b] (no fault, d0=0, psi=0, kappa=0 -> target wp5 == 0.0!)
    straight_zero_mask = (torch.cat([is_straight_anchor, is_straight_anchor], dim=0) & (u >= 0.55)).float()
    obs_stu_norm = (obs_stu.clamp(clip_low, clip_high) - obs_mean) / obs_std
    objs_zero = torch.zeros((2 * b, t_steps, 12, 10), device=device, dtype=torch.float32)
    return obs_clean_raw, obs_stu_norm, objs_zero, anom_gt, clean_pair_mask, straight_zero_mask


def main() -> None:
    parser = argparse.ArgumentParser(description="Distill Compact HolisticHwaTCN v3-Nano from TCN v11 + GT")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_ROOT / "unified_hwa")
    parser.add_argument("--norm-json", type=Path, default=None, help="Optional custom normalization JSON path")
    parser.add_argument("--noise-profile", type=Path, default=DEFAULT_DATA_ROOT / "real_noise_profile.json")
    parser.add_argument("--teacher-v11", type=Path, default=Path("artifacts/tcn_v11_boston_robust/lateral_tcn_runtime.npz"))
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts/hwa_tcn_v3_nano"))
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--syn-half-batch", type=int, default=96, help="Half-batch of mirror-symmetric synthetic GPU samples (total 2x)")
    parser.add_argument("--val-batch-size", type=int, default=1024)
    parser.add_argument("--samples-per-epoch", type=int, default=140_000)
    parser.add_argument("--lr", type=float, default=8.0e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.03)
    parser.add_argument("--tcn-ch", type=int, default=32)
    parser.add_argument("--acc-ch", type=int, default=12)
    parser.add_argument("--obj-emb", type=int, default=16)
    parser.add_argument("--trunk-dim", type=int, default=64)
    parser.add_argument("--w-kd-v11", type=float, default=2.40)
    parser.add_argument("--w-syn-v11", type=float, default=2.20)
    parser.add_argument("--chunk-segments", type=int, default=1800)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--student-fault-aug", action="store_true")
    parser.add_argument("--no-poly-residual", action="store_true", help="Predict clean trajectory directly without raw-c2 poly residual")
    parser.add_argument("--seed", type=int, default=2028)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.benchmark = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    args.out_dir.mkdir(parents=True, exist_ok=True)

    norm_json_path = args.norm_json if args.norm_json is not None else (args.data_dir / "normalization_hwa.json")
    norm = json.loads(norm_json_path.read_text(encoding="utf-8"))
    obs_mean = torch.tensor(norm["mean"], dtype=torch.float32, device=device)
    obs_std = torch.tensor(norm["std"], dtype=torch.float32, device=device).clamp_min(1e-5)
    clip_low = torch.tensor(norm["clip_low"], dtype=torch.float32, device=device)
    clip_high = torch.tensor(norm["clip_high"], dtype=torch.float32, device=device)

    # Single Trajectory Teacher: TCN v11 (zero Holistic v2 dependency)
    teacher_v11 = FrozenTCNv11Teacher(args.teacher_v11).to(device)
    teacher_v11.eval()

    cfg_s = HolisticHwaTCNConfig(
        tcn_channels=(args.tcn_ch, args.tcn_ch, args.tcn_ch, args.tcn_ch),
        acc_channels=args.acc_ch,
        obj_embed_dim=args.obj_emb,
        trunk_dim=args.trunk_dim,
        dropout=args.dropout,
        use_temporal_surround=True,
        use_poly_residual=(not args.no_poly_residual),
    )
    student = HolisticHwaTCN(cfg_s).to(device)
    student.obs_mean.copy_(obs_mean)
    student.obs_std.copy_(obs_std)
    if args.resume is not None and args.resume.exists():
        res_ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        prev_poly = bool(res_ckpt.get("config", {}).get("use_poly_residual", False))
        student.load_state_dict(res_ckpt["model_state"], strict=False)
        student.obs_mean.copy_(obs_mean)
        student.obs_std.copy_(obs_std)
        if not prev_poly:
            # Transitioning from absolute wp5 to physics-anchored residual wp5:
            # damp wp5 rows of traj_head so residual starts near 0 while keeping all other heads intact.
            with torch.no_grad():
                student.traj_head.weight[:5].mul_(0.05)
                student.traj_head.bias[:5].zero_()
        print(
            f"[HWA-Distill] Resumed student weights from {args.resume} "
            f"(ep={res_ckpt.get('epoch')}, val_score={res_ckpt.get('val_score')}, prev_poly={prev_poly})",
            flush=True,
        )
    n_params_s = student.count_parameters()
    print(
        f"[HWA-Distill] Student v3-Nano: {n_params_s:,} params ({n_params_s * 4 / 1024:.1f} KB FP32) "
        f"| Teacher: TCN v11 only (254,442 params, {254442 / n_params_s:.2f}x smaller)",
        flush=True,
    )

    t_load0 = time.perf_counter()
    train_ds = HwaWindowDataset(
        unified_dir=args.data_dir,
        split="train",
        mirror_prob=0.50,
        perturb_prob=0.30,
        fault_prob=0.30,
        obj_noise_prob=0.30,
        noise_profile_path=args.noise_profile,
        norm_json_path=norm_json_path,
        cache_in_memory=False,
        seed=args.seed,
    )
    val_ds = HwaWindowDataset(
        unified_dir=args.data_dir,
        split="val",
        mirror_prob=0.0,
        perturb_prob=0.0,
        fault_prob=0.0,
        obj_noise_prob=0.0,
        norm_json_path=norm_json_path,
        cache_in_memory=False,
        seed=args.seed + 1,
    )
    print(
        f"[HWA-Distill] Indexed in {time.perf_counter() - t_load0:.1f}s | "
        f"train={len(train_ds):,} anchors | val={len(val_ds):,} anchors",
        flush=True,
    )

    proc_segs = [p for p in train_ds.segment_paths if train_ds.segment_sources.get(p) == "procedural_hwa"]
    real_segs = [p for p in train_ds.segment_paths if train_ds.segment_sources.get(p) != "procedural_hwa"]
    chunk_rng = np.random.default_rng(args.seed + 77)
    real_perm = list(real_segs)
    chunk_rng.shuffle(real_perm)
    real_cursor = 0

    val_loader = DataLoader(
        val_ds,
        batch_size=args.val_batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )

    # Reduced raw-human trajectory weight on m_v11 so TCN v11 drives center-seeking & calibration;
    # keep full holistic head supervision + full GT trajectory on lead-follow samples.
    criterion_train = HwaMultiTaskLoss(
        w_wp_huber=0.40,
        w_wp_nll=0.05,
        w_deriv=0.10,
        w_smooth=0.05,
        w_center=0.45,
        w_mode=0.55,
        w_offset=1.30,
        w_gates=0.50,
        w_anom=0.55,
    ).to(device)
    criterion_val = HwaMultiTaskLoss().to(device)

    optimizer = torch.optim.AdamW(student.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 0.025)

    best_score = float("inf")
    history: list[dict] = []

    for epoch in range(1, args.epochs + 1):
        t_ep0 = time.perf_counter()
        chosen_real: list[str] = []
        while len(chosen_real) < min(args.chunk_segments, len(real_segs)):
            need = min(args.chunk_segments, len(real_segs)) - len(chosen_real)
            take = real_perm[real_cursor : real_cursor + need]
            chosen_real.extend(take)
            real_cursor += len(take)
            if real_cursor >= len(real_perm):
                chunk_rng.shuffle(real_perm)
                real_cursor = 0
        active_idxs = train_ds.load_segment_subset(proc_segs + chosen_real)
        sampler = build_hwa_balanced_sampler(
            train_ds,
            max_straight_fraction=0.15,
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

        student.train()
        tr_sums: dict[str, float] = {}
        tr_n = 0
        for obs, objs, gt, _meta in train_loader:
            bsz = obs.shape[0]
            obs = obs.to(device, non_blocking=True)
            objs = objs.to(device, non_blocking=True)
            gt = gt.to(device, non_blocking=True)

            obs_raw = obs * obs_std + obs_mean
            desired_off = gt[:, GT_IDX["desired_offset_m"]]
            both_lost = gt[:, GT_IDX["anom_both_lane_loss"]] > 0.5
            mode_gt = gt[:, GT_IDX["lcc_mode_id"]]
            m_v11 = ((~both_lost) & (mode_gt < 2.5)).to(torch.float32)
            m_lf = 1.0 - m_v11

            with torch.no_grad(), torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.bfloat16):
                t1 = teacher_v11.forward_from_hwa_batch(obs_raw, objs, desired_offset_m=desired_off)

            if args.student_fault_aug:
                obs_student, gt_student = _apply_student_sensor_faults_gpu(
                    obs_raw, gt, obs_mean, obs_std, clip_low, clip_high
                )
            else:
                obs_student = obs
                gt_student = gt

            # Mirror-symmetric synthetic high-speed batch distilled directly from TCN v11
            syn_clean_raw, syn_stu_norm, syn_objs, syn_anom_gt, clean_pair_mask, straight_zero_mask = _sample_synthetic_v11_batch(
                args.syn_half_batch, obs.shape[1], device, obs_mean, obs_std, clip_low, clip_high
            )
            with torch.no_grad(), torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.bfloat16):
                t1_syn = teacher_v11.forward_from_hwa_batch(syn_clean_raw, syn_objs, desired_offset_m=None)
                # Conservative straight-road ground truth: exact 0.0 m on clean centered straight anchors!
                syn_wp_target = torch.where(
                    straight_zero_mask.unsqueeze(-1) > 0.5,
                    torch.zeros_like(t1_syn["wp5"]),
                    t1_syn["wp5"],
                )

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.bfloat16):
                s_out = student(obs_student, objs)
                loss_gt, m_gt = criterion_train(s_out, gt_student)

                # Keep full GT trajectory supervision on Lead-Follow samples (where v11 does not apply)
                loss_lf_wp = _masked_smooth_l1(s_out["traj"][:, :5], gt_student[:, :5], m_lf, beta=0.12)

                # Real-batch TCN v11 KD
                kd_v11_wp = _masked_smooth_l1(s_out["traj"][:, :5], t1["wp5"], m_v11, beta=0.08)
                kd_v11_dv = _masked_smooth_l1(s_out["traj"][:, 5:7], t1["deriv"], m_v11, beta=0.20)
                kd_v11_sg = _masked_smooth_l1(
                    s_out["traj"][:, 7], t1["log_sigma_y"].clamp(-3.5, 2.0), m_v11, beta=0.20
                )
                s_d2 = s_out["traj"][:, 2:5] - 2.0 * s_out["traj"][:, 1:4] + s_out["traj"][:, 0:3]
                t_d2 = t1["wp5"][:, 2:5] - 2.0 * t1["wp5"][:, 1:4] + t1["wp5"][:, 0:3]
                kd_v11_sm = _masked_smooth_l1(s_d2, t_d2, m_v11, beta=0.04)
                loss_kd_v11 = 2.20 * kd_v11_wp + 0.45 * kd_v11_dv + 0.45 * kd_v11_sg + 0.25 * kd_v11_sm

                # Synthetic high-speed mirror-symmetric batch KD from TCN v11 + anomaly GT
                s_syn = student(syn_stu_norm, syn_objs)
                syn_wp = F.smooth_l1_loss(s_syn["traj"][:, :5], syn_wp_target, beta=0.05)
                syn_dv = F.smooth_l1_loss(s_syn["traj"][:, 5:7], t1_syn["deriv"], beta=0.15)
                syn_sg = F.smooth_l1_loss(s_syn["traj"][:, 7], t1_syn["log_sigma_y"].clamp(-3.5, 2.0), beta=0.15)
                syn_anom = F.binary_cross_entropy_with_logits(s_syn["anom_logits"], syn_anom_gt)
                # Exact mirror-symmetry penalty on clean pairs: wp(x) + wp(mirror(x)) == 0
                hb = args.syn_half_batch
                sym_err = (s_syn["traj"][:hb, :5] + s_syn["traj"][hb:, :5]).abs().mean(dim=-1)
                syn_sym = (sym_err * clean_pair_mask).sum() / clean_pair_mask.sum().clamp_min(1.0)
                loss_syn = 3.00 * syn_wp + 0.40 * syn_dv + 0.50 * syn_sg + 0.60 * syn_anom + 1.80 * syn_sym

                loss = loss_gt + 1.60 * loss_lf_wp + args.w_kd_v11 * loss_kd_v11 + args.w_syn_v11 * loss_syn

            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), max_norm=2.0)
            optimizer.step()

            tr_sums["loss"] = tr_sums.get("loss", 0.0) + float(loss.item()) * bsz
            tr_sums["kd_v11"] = tr_sums.get("kd_v11", 0.0) + float(loss_kd_v11.item()) * bsz
            tr_sums["syn"] = tr_sums.get("syn", 0.0) + float(syn_wp.item()) * bsz
            tr_sums["sym"] = tr_sums.get("sym", 0.0) + float(syn_sym.item()) * bsz
            tr_sums["wp_mae_m"] = tr_sums.get("wp_mae_m", 0.0) + float(m_gt["wp_mae_m"].item()) * bsz
            tr_n += bsz

        scheduler.step()
        tr_m = {k: v / max(tr_n, 1) for k, v in tr_sums.items()}
        val_m = evaluate_loader(student, criterion_val, val_loader, device, use_amp)
        val_score = (
            val_m["wp_mae_m"]
            + 0.25 * val_m["center_mae_m"]
            + 0.15 * val_m["loss_mode"]
            + 0.50 * val_m["offset_mae_m"]
            + 0.50 * tr_m["syn"]
        )
        dt_ep = time.perf_counter() - t_ep0
        lr_now = optimizer.param_groups[0]["lr"]

        rec = {"epoch": epoch, "lr": lr_now, "sec": round(dt_ep, 1), "train": tr_m, "val": val_m, "val_score": val_score}
        history.append(rec)
        (args.out_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

        is_best = val_score < best_score
        if is_best:
            best_score = val_score
            torch.save(
                {
                    "epoch": epoch,
                    "model_state": student.state_dict(),
                    "config": student.config.to_dict(),
                    "val_metrics": val_m,
                    "val_score": val_score,
                },
                args.out_dir / "best.pt",
            )
            _export_runtime_npz(student, norm_json_path, args.out_dir / "hwa_tcn_runtime.npz")

        tag = " *BEST*" if is_best else ""
        print(
            f"Ep {epoch:02d}/{args.epochs} ({dt_ep:4.1f}s lr={lr_now:.2e}) | "
            f"tr loss={tr_m['loss']:.3f} kd11={tr_m['kd_v11']:.3f} syn={tr_m['syn']:.4f} sym={tr_m['sym']:.4f} | "
            f"val wp={val_m['wp_mae_m']:.4f} wp25={val_m['wp25_mae_m']:.4f} ctr={val_m['center_mae_m']:.4f} "
            f"mode={val_m['mode_acc']*100:.1f}% off={val_m['offset_mae_m']*100:.2f}cm "
            f"score={val_score:.4f}{tag}",
            flush=True,
        )

    torch.save(
        {"epoch": args.epochs, "model_state": student.state_dict(), "config": student.config.to_dict()},
        args.out_dir / "last.pt",
    )
    (args.out_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"[HWA-Distill] Done! Best val_score={best_score:.5f} | Saved to {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
