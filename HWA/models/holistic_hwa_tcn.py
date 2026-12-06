"""Holistic HWA (LCC) 40 Hz Multi-Task TCN with Role-Tagged Object & ACC Breadcrumb Encoders.

Designed for:
  1. Full-scene holistic understanding @ 40 Hz (T=80 = 2.0 s):
     - Causal stride-2 stem (80 -> 40) + 4 Gated Causal Dilated TCN blocks (dilations 1,2,4,8; RF > 2.0 s)
     - Current-state 40 Hz skip connection (obs[-1, 34])
     - Dedicated ACC Target 2.0 s Breadcrumb Causal Conv Encoder (Slot 8 history: [B, 80, 10])
     - Role-Tagged Surround Object Encoder (Left [0:4], Right [4:8], Front [8:12] pooled separately)
  2. Multi-Task Supervision aligned with `data_pipeline/schema_hwa.py`:
     - Trajectory Head (8): wp5 [0.5..2.5s], y_dot_T, y_ddot_T, log_sigma_y (calibrated uncertainty)
     - Clean Centerline Head (6): clean_center_y[0,10,20,35,50 m], clean_lane_width
     - LCC Mode Head (6): 6-class semantic mode logits
     - LCC Aux Head (4): desired_offset_m, opp_lane_blocked, lead_follow_entry_ok, lead_follow_maintain_ok
     - Anomaly Head (6): 6 multi-label scene anomaly logits
  3. Embedded C11 Exportability:
     - Pure Conv1d / Linear / LayerNorm / SiLU / Sigmoid / MaxPool (zero attention/RNN/dynamic ops)
     - ~195k params, ~6.1M MACs (< 0.5 ms on CPU with -O3), C11 state < 32 KB.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from data_pipeline.schema_hwa import (
    ACC_TARGET_SLOT,
    GT_IDX,
    HISTORY_STEPS,
    MAX_OBJECTS,
    NUM_ANOMALY_FLAGS,
    NUM_OBS_FEATURES,
    OBJ_FEATURES,
)

# Fixed physical scaling factors for the 10 object channels:
# [x_m, y_m, vx_rel_mps, vy_rel_mps, length_m, width_m, heading_rad, class_id, is_acc_target, valid]
OBJ_SCALE_LIST: tuple[float, ...] = (
    50.0, 4.0, 20.0, 5.0, 10.0, 3.0, 1.0, 5.0, 1.0, 1.0
)

NUM_LCC_MODES: int = 6


@dataclass
class HolisticHwaTCNConfig:
    num_obs_features: int = NUM_OBS_FEATURES
    history_steps: int = HISTORY_STEPS
    max_objects: int = MAX_OBJECTS
    obj_features: int = OBJ_FEATURES
    tcn_channels: tuple[int, ...] = (64, 64, 64, 64)
    acc_channels: int = 24
    obj_embed_dim: int = 24
    trunk_dim: int = 128
    dropout: float = 0.10
    use_temporal_surround: bool = True
    use_poly_residual: bool = False

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["tcn_channels"] = list(self.tcn_channels)
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "HolisticHwaTCNConfig":
        cfg = dict(d)
        if "tcn_channels" in cfg:
            cfg["tcn_channels"] = tuple(int(c) for c in cfg["tcn_channels"])
        return cls(**cfg)


class ChannelLayerNorm(nn.Module):
    """LayerNorm over the channel dimension for [B, C, T] tensors (matches C11 inference)."""

    def __init__(self, num_channels: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(num_channels, eps=eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(x.transpose(1, 2)).transpose(1, 2)


class CausalConv1d(nn.Module):
    """Strictly causal 1D convolution.

    For stride=1: left-pads by (k - 1) * dilation so out[t] depends only on x[<= t].
    For stride=2, k=3, dilation=1 on even length L: left-pads by 1 so out[i] covers
    x[2i-1, 2i, 2i+1] and out[L/2 - 1] aligns exactly with the latest frame x[L - 1].
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        dilation: int = 1,
    ) -> None:
        super().__init__()
        self.kernel_size = int(kernel_size)
        self.stride = int(stride)
        self.dilation = int(dilation)
        if self.stride == 1:
            self.left_pad = (self.kernel_size - 1) * self.dilation
        elif self.stride == 2 and self.kernel_size == 3 and self.dilation == 1:
            self.left_pad = 1
        else:
            raise ValueError(
                f"Unsupported CausalConv1d config: k={kernel_size}, stride={stride}, dilation={dilation}"
            )
        self.conv = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size=self.kernel_size,
            stride=self.stride,
            dilation=self.dilation,
            padding=0,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.left_pad > 0:
            x = F.pad(x, (self.left_pad, 0))
        return self.conv(x)


class GatedCausalTCNBlock(nn.Module):
    """Residual dilated causal block with GLU-style SiLU*Sigmoid gating."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        dilation: int,
        dropout: float = 0.10,
    ) -> None:
        super().__init__()
        self.conv1 = CausalConv1d(in_channels, out_channels, kernel_size=3, stride=1, dilation=dilation)
        self.norm1 = ChannelLayerNorm(out_channels)
        self.drop1 = nn.Dropout(dropout)

        self.conv2 = CausalConv1d(out_channels, 2 * out_channels, kernel_size=3, stride=1, dilation=dilation)
        self.norm2 = ChannelLayerNorm(2 * out_channels)
        self.drop2 = nn.Dropout(dropout)

        self.residual = (
            nn.Conv1d(in_channels, out_channels, kernel_size=1)
            if in_channels != out_channels
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        res = self.residual(x)
        y = self.drop1(F.silu(self.norm1(self.conv1(x))))
        y = self.norm2(self.conv2(y))
        a, b = y.chunk(2, dim=1)
        y = self.drop2(F.silu(a) * torch.sigmoid(b))
        return F.silu(y + res)


class HolisticHwaTCN(nn.Module):
    """Holistic 40 Hz HWA (LCC) Scene-Understanding & Planning Network."""

    def __init__(self, config: HolisticHwaTCNConfig | None = None) -> None:
        super().__init__()
        self.config = config or HolisticHwaTCNConfig()
        c = self.config

        self.register_buffer(
            "obj_scale",
            torch.tensor(OBJ_SCALE_LIST, dtype=torch.float32),
            persistent=True,
        )

        # 1. Main 40 Hz -> 20 Hz causal stride-2 stem + 4 Gated Causal TCN blocks (RF > 2.0 s)
        ch0 = c.tcn_channels[0]
        self.obs_stem_conv = CausalConv1d(c.num_obs_features, ch0, kernel_size=3, stride=2, dilation=1)
        self.obs_stem_norm = ChannelLayerNorm(ch0)

        blocks = []
        in_ch = ch0
        for i, out_ch in enumerate(c.tcn_channels):
            blocks.append(GatedCausalTCNBlock(in_ch, out_ch, dilation=2**i, dropout=c.dropout))
            in_ch = out_ch
        self.tcn = nn.ModuleList(blocks)

        # 2. ACC Target 2.0 s Breadcrumb Causal Encoder (Slot 8: [B, 80, 10])
        ac = c.acc_channels
        self.acc_stem = CausalConv1d(c.obj_features, ac, kernel_size=3, stride=2, dilation=1)
        self.acc_norm0 = ChannelLayerNorm(ac)
        self.acc_conv1 = CausalConv1d(ac, ac, kernel_size=3, stride=1, dilation=2)
        self.acc_norm1 = ChannelLayerNorm(ac)
        self.acc_conv2 = CausalConv1d(ac, ac, kernel_size=3, stride=1, dilation=4)
        self.acc_norm2 = ChannelLayerNorm(ac)
        self.acc_conv3 = CausalConv1d(ac, ac, kernel_size=3, stride=1, dilation=8)
        self.acc_norm3 = ChannelLayerNorm(ac)

        # 3. Role-Tagged Surround Object Encoder (Left 0..3, Right 4..7, Front 8..11)
        oe = c.obj_embed_dim
        self.obj_fc1 = nn.Linear(c.obj_features, oe)
        self.obj_fc2 = nn.Linear(oe, oe)

        # 4. Shared Fusion Trunk
        # v1: 3*oe (curr max per zone); v2: 6*oe (curr max + 4-frame 20Hz temporal mean per zone)
        zone_dim = (6 * oe) if c.use_temporal_surround else (3 * oe)
        fusion_in = c.tcn_channels[-1] + c.num_obs_features + ac + zone_dim
        self.trunk_fc1 = nn.Linear(fusion_in, c.trunk_dim)
        self.trunk_norm1 = nn.LayerNorm(c.trunk_dim)
        self.trunk_drop1 = nn.Dropout(c.dropout)
        self.trunk_fc2 = nn.Linear(c.trunk_dim, c.trunk_dim)
        self.trunk_norm2 = nn.LayerNorm(c.trunk_dim)
        self.trunk_drop2 = nn.Dropout(c.dropout)

        # 5. Multi-Task Output Heads
        self.traj_head = nn.Linear(c.trunk_dim, 8)       # wp5(5), y_dot_T, y_ddot_T, log_sigma_y
        self.center_head = nn.Linear(c.trunk_dim, 6)     # clean_center_y(5), clean_lane_width(1)
        self.mode_head = nn.Linear(c.trunk_dim, NUM_LCC_MODES)
        self.lcc_aux_head = nn.Linear(c.trunk_dim, 4)    # offset, opp_blk, lf_entry, lf_maint
        self.anom_head = nn.Linear(c.trunk_dim, NUM_ANOMALY_FLAGS)
        self.register_buffer("obs_mean", torch.zeros(c.num_obs_features, dtype=torch.float32))
        self.register_buffer("obs_std", torch.ones(c.num_obs_features, dtype=torch.float32))
        self.register_buffer(
            "wp_times",
            torch.tensor([0.5, 1.0, 1.5, 2.0, 2.5], dtype=torch.float32),
            persistent=False,
        )

    def _encode_zone(self, zone_objs: torch.Tensor) -> torch.Tensor:
        """Encode [B, K_zone, 10] with shared MLP + masked max-pool -> [B, obj_embed_dim]."""
        valid = (zone_objs[..., 9] > 0.5)  # [B, K]
        x = (zone_objs / self.obj_scale) * valid.unsqueeze(-1).to(zone_objs.dtype)
        h = F.silu(self.obj_fc1(x))
        h = F.silu(self.obj_fc2(h))
        # Masked max-pooling (return 0.0 when no valid objects in zone)
        has_any = valid.any(dim=1, keepdim=True)  # [B, 1]
        neg_inf = torch.full_like(h, -1e9)
        h_masked = torch.where(valid.unsqueeze(-1), h, neg_inf)
        pooled = h_masked.max(dim=1).values
        return torch.where(has_any, pooled, torch.zeros_like(pooled))

    def _encode_zone_temporal(self, zone_seq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode [B, T_s, K_zone, 10] -> (curr_max [B, D], temporal_mean [B, D]).

        Uses 4 recent 20 Hz frames (0.2 s) so adjacent trucks and opposite-lane cars
        remain stable even under 1-frame perception dropouts or occlusion jitter.
        """
        bsz, t_s, k_z, f_dim = zone_seq.shape
        flat = zone_seq.reshape(bsz, t_s * k_z, f_dim)
        valid = (flat[..., 9] > 0.5)  # [B, T_s*K]
        x = (flat / self.obj_scale) * valid.unsqueeze(-1).to(flat.dtype)
        h = F.silu(self.obj_fc1(x))
        h = F.silu(self.obj_fc2(h))  # [B, T_s*K, D]

        # Current-frame peak threat (masked max over latest frame's K_zone slots)
        h_curr = h[:, -k_z:, :]
        v_curr = valid[:, -k_z:]
        has_curr = v_curr.any(dim=1, keepdim=True)
        neg_inf = torch.full_like(h_curr, -1e9)
        curr_max = torch.where(has_curr, torch.where(v_curr.unsqueeze(-1), h_curr, neg_inf).max(dim=1).values, torch.zeros_like(h_curr[:, 0, :]))

        # Temporal persistence (masked mean across all T_s*K valid detections)
        v_f = valid.unsqueeze(-1).to(h.dtype)
        denom = v_f.sum(dim=1).clamp(min=1.0)
        temp_mean = (h * v_f).sum(dim=1) / denom
        return curr_max, temp_mean

    def forward(self, obs_norm: torch.Tensor, objects: torch.Tensor) -> dict[str, torch.Tensor]:
        """Forward pass.

        Args:
            obs_norm: [B, 80, 34] normalized 40 Hz observation window.
            objects:  [B, 80, 12, 10] raw physical objects over the 2.0 s window.

        Returns:
            dict with keys: traj [B,8], center [B,6], mode_logits [B,6],
            lcc_aux [B,4], anom_logits [B,6].
        """
        # 1. Main Temporal TCN
        curr_obs = obs_norm[:, -1, :]  # [B, 34]
        x = obs_norm.transpose(1, 2)   # [B, 34, 80]
        x = F.silu(self.obs_stem_norm(self.obs_stem_conv(x)))  # [B, C0, 40]
        for blk in self.tcn:
            x = blk(x)
        tcn_last = x[:, :, -1]  # [B, C_last]

        # 2. ACC Target 2.0 s Breadcrumb Encoder (Slot 8)
        acc_seq = objects[:, :, ACC_TARGET_SLOT, :]  # [B, 80, 10]
        acc_valid = (acc_seq[..., 9] > 0.5)          # [B, 80]
        acc_has_any = acc_valid.any(dim=1, keepdim=True)  # [B, 1]
        acc_in = (acc_seq / self.obj_scale) * acc_valid.unsqueeze(-1).to(acc_seq.dtype)
        a = acc_in.transpose(1, 2)                   # [B, 10, 80]
        a = F.silu(self.acc_norm0(self.acc_stem(a))) # [B, ac, 40]
        a = F.silu(self.acc_norm1(self.acc_conv1(a)))
        a = F.silu(self.acc_norm2(self.acc_conv2(a)))
        a = F.silu(self.acc_norm3(self.acc_conv3(a)))
        acc_emb = torch.where(acc_has_any, a[:, :, -1], torch.zeros_like(a[:, :, -1]))

        # 3. Role-Tagged Surround Zones (Left 0..3, Right 4..7, Front 8..11)
        if self.config.use_temporal_surround:
            # 4 recent 20 Hz ticks: t-6, t-4, t-2, t (0.15 s span)
            recent_objs = objects[:, -7::2, :, :]  # [B, 4, 12, 10]
            l_max, l_mean = self._encode_zone_temporal(recent_objs[:, :, 0:4, :])
            r_max, r_mean = self._encode_zone_temporal(recent_objs[:, :, 4:8, :])
            f_max, f_mean = self._encode_zone_temporal(recent_objs[:, :, 8:12, :])
            zone_feats = [l_max, l_mean, r_max, r_mean, f_max, f_mean]
        else:
            curr_objs = objects[:, -1, :, :]  # [B, 12, 10]
            zone_feats = [
                self._encode_zone(curr_objs[:, 0:4, :]),
                self._encode_zone(curr_objs[:, 4:8, :]),
                self._encode_zone(curr_objs[:, 8:12, :]),
            ]

        # 4. Fusion Trunk
        h = torch.cat([tcn_last, curr_obs, acc_emb, *zone_feats], dim=-1)
        h = self.trunk_drop1(F.silu(self.trunk_norm1(self.trunk_fc1(h))))
        h = self.trunk_drop2(F.silu(self.trunk_norm2(self.trunk_fc2(h))))

        # 5. Multi-Task Heads
        traj = self.traj_head(h)
        if self.config.use_poly_residual:
            raw = obs_norm[:, -1, :] * self.obs_std + self.obs_mean
            l_ok = (raw[:, 8] >= 0.20) & (raw[:, 10] < 1.5)
            r_ok = (raw[:, 9] >= 0.20) & (raw[:, 11] < 1.5)
            both_ok = l_ok & r_ok
            lw = raw[:, 22].clamp(2.2, 5.5)
            zeros = torch.zeros_like(lw)
            c0 = torch.where(
                both_ok,
                0.5 * (raw[:, 0] + raw[:, 4]),
                torch.where(l_ok, raw[:, 0] - 0.5 * lw, torch.where(r_ok, raw[:, 4] + 0.5 * lw, zeros)),
            )
            c1 = torch.where(
                both_ok,
                0.5 * (raw[:, 1] + raw[:, 5]),
                torch.where(l_ok, raw[:, 1], torch.where(r_ok, raw[:, 5], zeros)),
            )
            c2 = torch.where(
                both_ok,
                0.5 * (raw[:, 2] + raw[:, 6]),
                torch.where(l_ok, raw[:, 2], torch.where(r_ok, raw[:, 6], zeros)),
            )
            v = raw[:, 28].clamp(0.0, 45.0)
            xs = v.unsqueeze(1) * self.wp_times.unsqueeze(0)
            y_base = (c0.unsqueeze(1) + c1.unsqueeze(1) * xs + c2.unsqueeze(1) * (xs * xs)).clamp(-12.0, 12.0)
            traj = torch.cat([traj[:, :5] + y_base, traj[:, 5:7], traj[:, 7:8].clamp(-4.5, 2.0)], dim=-1)
        else:
            # Clamp log_sigma_y into numerically safe range [-4.5, 2.0] (sigma in [0.011m, 7.4m])
            traj = torch.cat([traj[:, :7], traj[:, 7:8].clamp(-4.5, 2.0)], dim=-1)

        return {
            "traj": traj,
            "center": self.center_head(h),
            "mode_logits": self.mode_head(h),
            "lcc_aux": self.lcc_aux_head(h),
            "anom_logits": self.anom_head(h),
        }

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class HwaMultiTaskLoss(nn.Module):
    """Multi-task loss balancing trajectory accuracy, calibrated uncertainty, denoising, and LCC semantics."""

    def __init__(
        self,
        w_wp_huber: float = 2.0,
        w_wp_nll: float = 0.25,
        w_deriv: float = 0.35,
        w_smooth: float = 0.15,
        w_center: float = 0.50,
        w_mode: float = 0.55,
        w_offset: float = 1.30,
        w_gates: float = 0.45,
        w_anom: float = 0.30,
    ) -> None:
        super().__init__()
        self.w_wp_huber = float(w_wp_huber)
        self.w_wp_nll = float(w_wp_nll)
        self.w_deriv = float(w_deriv)
        self.w_smooth = float(w_smooth)
        self.w_center = float(w_center)
        self.w_mode = float(w_mode)
        self.w_offset = float(w_offset)
        self.w_gates = float(w_gates)
        self.w_anom = float(w_anom)

        # Slightly higher weight on near/mid waypoints for tight lateral tracking
        self.register_buffer(
            "wp_weights",
            torch.tensor([1.2, 1.15, 1.05, 0.90, 0.80], dtype=torch.float32),
            persistent=False,
        )

    def forward(
        self,
        preds: dict[str, torch.Tensor],
        gt: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        # Unpack predictions
        pred_wp = preds["traj"][:, 0:5]
        pred_ydot = preds["traj"][:, 5]
        pred_yddot = preds["traj"][:, 6]
        pred_log_sigma = preds["traj"][:, 7]

        pred_center = preds["center"][:, 0:5]
        pred_width = preds["center"][:, 5]

        pred_mode_logits = preds["mode_logits"]
        pred_offset = preds["lcc_aux"][:, 0]
        pred_gate_logits = preds["lcc_aux"][:, 1:4]  # opp_blk, lf_entry, lf_maint
        pred_anom_logits = preds["anom_logits"]

        # Unpack ground truth [B, 24]
        gt_wp = gt[:, 0:5]
        gt_ydot = gt[:, GT_IDX["y_dot_T"]]
        gt_yddot = gt[:, GT_IDX["y_ddot_T"]]
        gt_center = gt[:, 7:12]
        gt_width = gt[:, GT_IDX["clean_lane_width"]]
        gt_mode = gt[:, GT_IDX["lcc_mode_id"]].round().long().clamp(0, NUM_LCC_MODES - 1)
        gt_offset = gt[:, GT_IDX["desired_offset_m"]]
        gt_gates = gt[:, 15:18].clamp(0.0, 1.0)
        gt_anom = gt[:, 18:24].clamp(0.0, 1.0)

        # 1. Waypoint Huber loss (weighted across 0.5..2.5 s)
        wp_err = F.smooth_l1_loss(pred_wp, gt_wp, beta=0.15, reduction="none")
        loss_wp_huber = (wp_err * self.wp_weights).mean()

        # 2. Heteroscedastic NLL on mean waypoint error -> calibrates log_sigma_y
        # Use abs error at 1.5s..2.5s horizon (Laplace NLL: |e|/sigma + log_sigma)
        sigma = torch.exp(pred_log_sigma)
        mean_abs_err = (pred_wp - gt_wp).abs().mean(dim=-1)
        loss_wp_nll = (mean_abs_err / sigma + pred_log_sigma).mean()

        # 3. Terminal derivative loss
        loss_deriv = (
            F.smooth_l1_loss(pred_ydot, gt_ydot, beta=0.25)
            + 0.5 * F.smooth_l1_loss(pred_yddot, gt_yddot, beta=0.50)
        )

        # 4. Second-difference smoothness consistency against GT curvature
        pred_d2 = pred_wp[:, 2:] - 2.0 * pred_wp[:, 1:-1] + pred_wp[:, :-2]
        gt_d2 = gt_wp[:, 2:] - 2.0 * gt_wp[:, 1:-1] + gt_wp[:, :-2]
        loss_smooth = F.smooth_l1_loss(pred_d2, gt_d2, beta=0.05)

        # 5. Clean centerline denoising + width
        loss_center = (
            F.smooth_l1_loss(pred_center, gt_center, beta=0.15)
            + 0.25 * F.smooth_l1_loss(pred_width, gt_width, beta=0.20)
        )

        # 6. LCC Semantic Mode (6-class CE with label smoothing)
        loss_mode = F.cross_entropy(pred_mode_logits, gt_mode, label_smoothing=0.02)

        # 7. LCC Desired Offset & Binary Gate Heads
        loss_offset = F.smooth_l1_loss(pred_offset, gt_offset, beta=0.05)
        loss_gates = F.binary_cross_entropy_with_logits(pred_gate_logits, gt_gates)

        # 8. 6-Flag Anomaly Detection Head
        loss_anom = F.binary_cross_entropy_with_logits(pred_anom_logits, gt_anom)

        total = (
            self.w_wp_huber * loss_wp_huber
            + self.w_wp_nll * loss_wp_nll
            + self.w_deriv * loss_deriv
            + self.w_smooth * loss_smooth
            + self.w_center * loss_center
            + self.w_mode * loss_mode
            + self.w_offset * loss_offset
            + self.w_gates * loss_gates
            + self.w_anom * loss_anom
        )

        metrics = {
            "loss_total": total.detach(),
            "loss_wp": loss_wp_huber.detach(),
            "loss_nll": loss_wp_nll.detach(),
            "loss_center": loss_center.detach(),
            "loss_mode": loss_mode.detach(),
            "loss_offset": loss_offset.detach(),
            "loss_gates": loss_gates.detach(),
            "loss_anom": loss_anom.detach(),
            "wp_mae_m": (pred_wp - gt_wp).abs().mean().detach(),
            "wp25_mae_m": (pred_wp[:, 4] - gt_wp[:, 4]).abs().mean().detach(),
            "center_mae_m": (pred_center - gt_center).abs().mean().detach(),
            "mode_acc": (pred_mode_logits.argmax(dim=-1) == gt_mode).float().mean().detach(),
            "offset_mae_m": (pred_offset - gt_offset).abs().mean().detach(),
        }
        return total, metrics
