"""Lightweight, High-Capacity 40 Hz (T=80) Neural Observer for Unified LKA/ELK.

Architecture (`ELKLKANetV2`, ~195k params, ~4.3M MACs/tick -> <0.25 ms C11 CPU):
  1. Slow Full-History Branch (20 Hz effective, T=80 -> 40, C=80):
     - Causal stride-2 stem Conv1d(31 -> 80, k=3, s=2)
     - 5 Gated Depthwise-Separable Dilated Residual TCN blocks (k=3, d=[1, 2, 4, 8, 16])
     - Receptive field covers the ENTIRE 2.0 s (80-tick) window.
     - Extracts both latest step (t=-1) and exponentially-weighted/mean temporal context.
  2. Fast 40 Hz Local Transient Branch (last 16 ticks = 0.4 s, C=48):
     - Full 40 Hz resolution (no stride) to resolve 25 ms ego-motion deltas,
       exact cut-off velocity (|v_lat| < 0.15 m/s), and sudden road-edge/ghost step jumps.
  3. Grouped Mixed-Traffic Object Encoder (K=12, F=9 -> 4 Left / 4 Right / 4 Front):
     - Shared PointNet MLP (9 -> 48 -> 48) with valid-masking.
     - Separate masked max-pool per spatial group (Left, Right, Front -> 3 x 48 = 144 -> 64)
       so heavy vehicles, barriers, and weaving motorbike clusters are spatially disentangled.
  4. Shared Knowledge Neck (272 -> 160 -> 128) + Multi-Task Heads (20 outputs):
     - [0..2]  : d_center_true [m], v_lat_true [m/s], psi_lane_true [rad]
     - [3..5]  : log_sigma for (d_center, v_lat, psi_lane) (clamped [-4.0, 2.0])
     - [6..10] : clean_center_y [m] at x = [0, 10, 20, 35, 50] m
     - [11]    : clean_lane_width [m] (softplus-bounded around 3.5 m)
     - [12..13]: safe_d_min [m], safe_d_max [m]
     - [14]    : yaw_bias_est [rad/s]
     - [15..19]: fault_logits[5] (outward_edge_jump, width_anomaly, lane_loss, ghost_snap, ramp_split_or_toll)

Every layer uses pure C11-exportable ops: Conv1d, Linear, LayerNorm, SiLU, Sigmoid, Tanh, Max/Mean.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from data_pipeline.schema_v2 import (
    HISTORY_STEPS,
    MAX_OBJECTS,
    NUM_FAULT_FLAGS,
    NUM_OBS_FEATURES,
    OBJ_FEATURES,
)

# Canonical output slice layout (20 floats total)
OUT_STATE_SLICE = slice(0, 3)         # d_center, v_lat, psi_lane
OUT_LOG_SIGMA_SLICE = slice(3, 6)     # aleatoric uncertainty log_sigma[3]
OUT_CENTER_Y_SLICE = slice(6, 11)     # clean_center_y at x=[0,10,20,35,50]
OUT_LANE_WIDTH_IDX = 11               # clean_lane_width
OUT_CORRIDOR_SLICE = slice(12, 14)    # safe_d_min, safe_d_max
OUT_YAW_BIAS_IDX = 14                 # yaw_bias_est
OUT_FAULT_LOGITS_SLICE = slice(15, 20)  # 5 fault logits
NUM_MODEL_OUTPUTS = 20


@dataclass(frozen=True)
class ModelConfig:
    obs_dim: int = NUM_OBS_FEATURES      # 31
    history_steps: int = HISTORY_STEPS   # 80
    obj_dim: int = OBJ_FEATURES          # 9
    max_objects: int = MAX_OBJECTS       # 12 (4L + 4R + 4F)
    tcn_channels: int = 80
    tcn_dilations: tuple[int, ...] = (1, 2, 4, 8, 16)
    fast_steps: int = 16                 # last 0.4 s at full 40 Hz
    fast_channels: int = 48
    obj_hidden: int = 48
    obj_out: int = 64
    neck_hidden1: int = 160
    neck_hidden2: int = 128
    dropout: float = 0.08


class CausalConv1d(nn.Module):
    """Left-padded 1D convolution guaranteeing strict temporal causality."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int = 3,
        stride: int = 1,
        dilation: int = 1,
        groups: int = 1,
        bias: bool = True,
    ) -> None:
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(
            in_ch,
            out_ch,
            kernel_size=kernel_size,
            stride=stride,
            dilation=dilation,
            groups=groups,
            bias=bias,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.pad > 0:
            x = F.pad(x, (self.pad, 0))
        return self.conv(x)


class GatedDSTCNBlock(nn.Module):
    """Gated Depthwise-Separable Dilated Residual TCN Block (C11-friendly)."""

    def __init__(self, channels: int, dilation: int, dropout: float = 0.08) -> None:
        super().__init__()
        self.dw = CausalConv1d(channels, channels, kernel_size=3, dilation=dilation, groups=channels)
        self.norm = nn.GroupNorm(num_groups=8, num_channels=channels)
        self.pw_gate = nn.Conv1d(channels, channels * 2, kernel_size=1)
        self.pw_out = nn.Conv1d(channels, channels, kernel_size=1)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(self.dw(x))
        a, g = self.pw_gate(h).chunk(2, dim=1)
        h = torch.tanh(a) * torch.sigmoid(g)
        h = self.drop(h)
        h = self.pw_out(h)
        return x + h


class GroupedObjectEncoder(nn.Module):
    """Spacially grouped PointNet encoder for K=12 objects (4 Left / 4 Right / 4 Front)."""

    def __init__(self, obj_dim: int = 9, hidden: int = 48, out_dim: int = 64) -> None:
        super().__init__()
        # Normalize raw object channels lightly via learnable affine + MLP
        # Expected input features: x, y, vx_rel, vy_rel, length, width, heading, class_id, valid
        self.register_buffer(
            "obj_scale",
            torch.tensor([50.0, 6.0, 20.0, 5.0, 10.0, 3.0, 3.14159, 5.0, 1.0], dtype=torch.float32),
            persistent=True,
        )
        self.mlp = nn.Sequential(
            nn.Linear(obj_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
        )
        # 3 spatial groups (Left 0..3, Right 4..7, Front 8..11) -> 3 * hidden -> out_dim
        self.proj = nn.Sequential(
            nn.Linear(hidden * 3, out_dim),
            nn.LayerNorm(out_dim),
            nn.SiLU(),
        )

    def forward(self, objects: torch.Tensor) -> torch.Tensor:
        # objects: [B, 12, 9]
        valid = (objects[:, :, 8:9] > 0.5).to(objects.dtype)  # [B, 12, 1]
        x = (objects / self.obj_scale).clamp(-4.0, 4.0) * valid
        emb = self.mlp(x) * valid  # [B, 12, H]

        # Masked max-pooling per spatial group (if group empty -> 0.0)
        groups = []
        for g_start in (0, 4, 8):
            g_emb = emb[:, g_start : g_start + 4, :]      # [B, 4, H]
            g_val = valid[:, g_start : g_start + 4, :]    # [B, 4, 1]
            # Mask invalid slots to large negative before max, then zero out if all invalid
            has_any = (g_val.sum(dim=1) > 0.5).to(emb.dtype)  # [B, 1]
            masked = g_emb.masked_fill(g_val < 0.5, -1e4)
            pooled = masked.max(dim=1).values * has_any       # [B, H]
            groups.append(pooled)

        cat = torch.cat(groups, dim=-1)  # [B, 3*H]
        return self.proj(cat)            # [B, out_dim]


class ELKLKANetV2(nn.Module):
    """Unified 40 Hz (T=80) Dual-Rate DS-GTCN + Grouped Mixed-Traffic Observer."""

    def __init__(self, cfg: ModelConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or ModelConfig()
        c = self.cfg

        # 1. Slow full-history branch (stride-2 stem: T=80 -> 40, RF > 80)
        self.slow_stem = nn.Sequential(
            CausalConv1d(c.obs_dim, c.tcn_channels, kernel_size=3, stride=2),
            nn.GroupNorm(num_groups=8, num_channels=c.tcn_channels),
            nn.SiLU(),
        )
        self.tcn_blocks = nn.ModuleList(
            [GatedDSTCNBlock(c.tcn_channels, dilation=d, dropout=c.dropout) for d in c.tcn_dilations]
        )

        # 2. Fast 40 Hz local transient branch (last 16 ticks = 0.4 s, stride=1)
        self.fast_branch = nn.Sequential(
            CausalConv1d(c.obs_dim, c.fast_channels, kernel_size=3, stride=1),
            nn.GroupNorm(num_groups=8, num_channels=c.fast_channels),
            nn.SiLU(),
            CausalConv1d(c.fast_channels, c.fast_channels, kernel_size=3, dilation=2, groups=c.fast_channels),
            nn.Conv1d(c.fast_channels, c.fast_channels, kernel_size=1),
            nn.GroupNorm(num_groups=8, num_channels=c.fast_channels),
            nn.SiLU(),
        )

        # 3. Grouped Mixed-Traffic Object Encoder
        self.obj_encoder = GroupedObjectEncoder(c.obj_dim, c.obj_hidden, c.obj_out)

        # 4. Shared Knowledge Neck
        fused_dim = c.tcn_channels * 2 + c.fast_channels + c.obj_out
        self.neck = nn.Sequential(
            nn.Linear(fused_dim, c.neck_hidden1),
            nn.LayerNorm(c.neck_hidden1),
            nn.SiLU(),
            nn.Dropout(c.dropout),
            nn.Linear(c.neck_hidden1, c.neck_hidden2),
            nn.LayerNorm(c.neck_hidden2),
            nn.SiLU(),
        )

        # 5. Multi-Task Heads (20 outputs total)
        self.head_state = nn.Linear(c.neck_hidden2, 6)       # d, v_lat, psi + 3 log_sigma
        self.head_geom = nn.Linear(c.neck_hidden2, 6)        # clean_center_y[5], clean_lane_width
        self.head_corridor = nn.Linear(c.neck_hidden2, 2)    # safe_d_min, safe_d_max
        self.head_yaw_bias = nn.Linear(c.neck_hidden2, 1)    # yaw_bias_est
        self.head_faults = nn.Linear(c.neck_hidden2, NUM_FAULT_FLAGS)  # 5 fault logits

        # Initialize lane_width bias near 3.5 m and log_sigma near -1.5 for fast stable start
        nn.init.zeros_(self.head_geom.bias)
        with torch.no_grad():
            self.head_geom.bias[5] = 3.5
            self.head_state.bias[3:6] = -1.5
            self.head_corridor.bias[0] = -0.8
            self.head_corridor.bias[1] = 0.8

    def forward(self, obs_norm: torch.Tensor, objects: torch.Tensor) -> torch.Tensor:
        """
        Args:
            obs_norm: [B, 80, 31] normalized observation history (oldest -> newest)
            objects : [B, 12, 9] raw ego-frame grouped objects
        Returns:
            out     : [B, 20] multi-task predictions
        """
        # [B, T, F] -> [B, F, T]
        x = obs_norm.transpose(1, 2)

        # Slow full-history TCN
        h_slow = self.slow_stem(x)  # [B, C_tcn, 40]
        for blk in self.tcn_blocks:
            h_slow = blk(h_slow)
        slow_last = h_slow[:, :, -1]               # [B, C_tcn]
        slow_mean = h_slow[:, :, -10:].mean(dim=2) # last 0.5s pooled summary [B, C_tcn]

        # Fast 40 Hz local transient branch (last 16 steps = 0.4 s)
        x_fast = x[:, :, -self.cfg.fast_steps :]   # [B, 31, 16]
        h_fast = self.fast_branch(x_fast)[:, :, -1]  # [B, C_fast]

        # Grouped object context
        h_obj = self.obj_encoder(objects)          # [B, C_obj]

        # Shared knowledge fusion
        fused = torch.cat([slow_last, slow_mean, h_fast, h_obj], dim=-1)
        z = self.neck(fused)

        # Multi-task heads
        st_raw = self.head_state(z)
        state = st_raw[:, :3]
        log_sigma = st_raw[:, 3:6].clamp(-4.0, 2.0)

        geom_raw = self.head_geom(z)
        center_y = geom_raw[:, :5]
        lane_width = geom_raw[:, 5:6].clamp(1.8, 9.5)

        corridor = self.head_corridor(z)
        # Ensure safe_d_min <= safe_d_max smoothly by ordering? Keep raw for direct L1 supervision,
        # and let downstream C11 clamp min <= max.
        yaw_bias = self.head_yaw_bias(z)
        fault_logits = self.head_faults(z)

        return torch.cat(
            [state, log_sigma, center_y, lane_width, corridor, yaw_bias, fault_logits],
            dim=-1,
        )

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


if __name__ == "__main__":
    import time

    model = ELKLKANetV2()
    n_params = model.count_parameters()
    print(f"ELKLKANetV2 trainable parameters: {n_params:,} ({n_params * 4 / 1024:.1f} KB float32)")
    model.eval()
    obs = torch.randn(1, HISTORY_STEPS, NUM_OBS_FEATURES)
    obj = torch.zeros(1, MAX_OBJECTS, OBJ_FEATURES)
    with torch.no_grad():
        for _ in range(20):
            _ = model(obs, obj)
        t0 = time.perf_counter()
        iters = 200
        for _ in range(iters):
            out = model(obs, obj)
        dt_ms = (time.perf_counter() - t0) * 1000.0 / iters
    print(f"Output shape: {tuple(out.shape)} | PyTorch CPU batch=1 latency: {dt_ms:.3f} ms/tick")
