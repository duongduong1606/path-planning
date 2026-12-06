"""Frozen PyTorch GPU wrapper for TCN v11 (Teacher 1) + HWA-to-v11 feature adapter.

Loads `artifacts/tcn_v11_boston_robust/lateral_tcn_runtime.npz` directly into a
frozen GPU `nn.Module` so knowledge distillation runs at ~0.4 ms/batch on CUDA.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from data_pipeline.schema_hwa import OBS_IDX


class FrozenTCNv11Teacher(nn.Module):
    """Exact PyTorch GPU replica of `NumpyLateralTCN` (TCN v11, 20 Hz, 20 feats, 4 objs -> 8 outputs)."""

    def __init__(self, bundle_path: str | Path = "artifacts/tcn_v11_boston_robust/lateral_tcn_runtime.npz") -> None:
        super().__init__()
        self.bundle_path = Path(bundle_path)
        with np.load(self.bundle_path, allow_pickle=False) as d:
            self.register_buffer("clip_low", torch.from_numpy(d["clip_low"].astype(np.float32)))
            self.register_buffer("clip_high", torch.from_numpy(d["clip_high"].astype(np.float32)))
            self.register_buffer("mean", torch.from_numpy(d["mean"].astype(np.float32)))
            self.register_buffer("std", torch.from_numpy(np.maximum(d["std"].astype(np.float32), 1e-6)))
            self.gated = bool(int(d["gated"].item()))
            self.current_state_skip = bool(int(d["current_state_skip"].item()))
            self.use_object_encoder = bool(int(d["use_object_encoder"].item()))

            # Store all weights as buffers (completely frozen, zero grad overhead)
            self._block_indices = sorted(
                {int(k.split("__")[1].split(".")[1]) for k in d.files if k.startswith("w__tcn.")}
            )
            for k in d.files:
                if k.startswith("w__"):
                    buf_name = "w_" + k[3:].replace(".", "_")
                    self.register_buffer(buf_name, torch.from_numpy(d[k].astype(np.float32)))

        self.eval()
        for p in self.parameters():
            p.requires_grad_(False)

    def _b(self, name: str) -> torch.Tensor:
        return getattr(self, "w_" + name.replace(".", "_"))

    @staticmethod
    def _channel_ln(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        # x: [B, C, T]
        mean = x.mean(dim=1, keepdim=True)
        var = x.var(dim=1, keepdim=True, unbiased=False)
        return (x - mean) * torch.rsqrt(var + 1e-5) * w[None, :, None] + b[None, :, None]

    @staticmethod
    def _causal_conv1d(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor, dilation: int) -> torch.Tensor:
        k = w.shape[2]
        pad = (k - 1) * dilation
        if pad > 0:
            x = F.pad(x, (pad, 0))
        return F.conv1d(x, w, b, stride=1, dilation=dilation)

    @torch.no_grad()
    def forward_v11(self, raw_window_20hz: torch.Tensor, objs4: torch.Tensor | None = None) -> torch.Tensor:
        """Run TCN v11 on raw [B, 40, 20] features + optional [B, 4, 7] objects -> [B, 8].

        Output order of TCN v11:
          [0]=y_T(2.5s), [1]=y_dot_T, [2]=y_ddot_T, [3]=log_sigma_y,
          [4]=wp(0.5s), [5]=wp(1.0s), [6]=wp(1.5s), [7]=wp(2.0s)
        """
        x_norm = (raw_window_20hz.clamp(self.clip_low, self.clip_high) - self.mean) / self.std
        curr_norm = x_norm[:, -1, :]  # [B, 20]
        x = x_norm.transpose(1, 2)    # [B, 20, 40]

        for idx in self._block_indices:
            p = f"tcn.{idx}"
            dil = 2**idx
            res_w_name = "w_" + f"{p}.residual.weight".replace(".", "_")
            if hasattr(self, res_w_name):
                res = F.conv1d(x, self._b(f"{p}.residual.weight"), self._b(f"{p}.residual.bias"))
            else:
                res = x
            y = self._causal_conv1d(x, self._b(f"{p}.conv1.weight"), self._b(f"{p}.conv1.bias"), dil)
            y = self._channel_ln(y, self._b(f"{p}.norm1.norm.weight"), self._b(f"{p}.norm1.norm.bias"))
            y = F.silu(y)
            y = self._causal_conv1d(y, self._b(f"{p}.conv2.weight"), self._b(f"{p}.conv2.bias"), dil)
            y = self._channel_ln(y, self._b(f"{p}.norm2.norm.weight"), self._b(f"{p}.norm2.norm.bias"))
            if self.gated:
                a, b_gate = y.chunk(2, dim=1)
                y = F.silu(a) * torch.sigmoid(b_gate)
            else:
                y = F.silu(y)
            x = F.silu(y + res)

        parts = [x[:, :, -1]]
        if self.current_state_skip:
            parts.append(curr_norm)
        if self.use_object_encoder:
            w0, b0 = self._b("obj_encoder.0.weight"), self._b("obj_encoder.0.bias")
            w2, b2 = self._b("obj_encoder.2.weight"), self._b("obj_encoder.2.bias")
            emb_dim = int(w2.shape[0])
            if objs4 is None:
                obj_emb = torch.zeros((x.shape[0], emb_dim), dtype=x.dtype, device=x.device)
            else:
                valid = objs4[..., 6] > 0.5  # [B, 4]
                h = F.silu(F.linear(objs4, w0, b0))
                h = F.silu(F.linear(h, w2, b2))
                has_any = valid.any(dim=1, keepdim=True)
                neg_inf = torch.full_like(h, -1e9)
                pooled = torch.where(valid.unsqueeze(-1), h, neg_inf).max(dim=1).values
                obj_emb = torch.where(has_any, pooled, torch.zeros_like(pooled))
            parts.append(obj_emb)

        h = torch.cat(parts, dim=-1)
        for li in (0, 3, 6):
            h = F.silu(F.linear(h, self._b(f"head.{li}.weight"), self._b(f"head.{li}.bias")))
        out = F.linear(h, self._b("head.9.weight"), self._b("head.9.bias"))
        return out

    @torch.no_grad()
    def forward_from_hwa_batch(
        self,
        obs_raw_40hz: torch.Tensor,
        objs12_40hz: torch.Tensor,
        desired_offset_m: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Adapt 40 Hz HWA batch (`obs_raw [B, 80, 34]`, `objs [B, 80, 12, 10]`) -> TCN v11 predictions.

        Returns dict with:
          - wp5: [B, 5] in HWA order [0.5, 1.0, 1.5, 2.0, 2.5 s]
          - deriv: [B, 2] [y_dot_T, y_ddot_T]
          - log_sigma_y: [B]
        """
        # Subsample 40 Hz -> 20 Hz ending strictly at t=79: indices 1, 3, ..., 79 (40 steps)
        o20 = obs_raw_40hz[:, 1::2, :]  # [B, 40, 34]
        B, T, _ = o20.shape
        device, dtype = o20.device, o20.dtype

        l_conf = o20[:, :, OBS_IDX["left_conf"]].clamp(0.0, 1.0)
        r_conf = o20[:, :, OBS_IDX["right_conf"]].clamp(0.0, 1.0)
        l_stat = o20[:, :, OBS_IDX["left_status"]]
        r_stat = o20[:, :, OBS_IDX["right_status"]]
        l_ok = (l_stat < 1.5) & (l_conf > 0.2)
        r_ok = (r_stat < 1.5) & (r_conf > 0.2)
        lane_w = o20[:, :, OBS_IDX["measured_lane_width"]].clamp(2.5, 5.0)

        # Reconstruct single-side lost line for TCN v11 (matches v11's preprocessing contract)
        lc0 = torch.where(l_ok, o20[:, :, 0], o20[:, :, 4] + lane_w)
        lc1 = torch.where(l_ok, o20[:, :, 1], o20[:, :, 5])
        lc2 = torch.where(l_ok, o20[:, :, 2], o20[:, :, 6])
        lc3 = torch.where(l_ok, o20[:, :, 3], o20[:, :, 7])
        rc0 = torch.where(r_ok, o20[:, :, 4], o20[:, :, 0] - lane_w)
        rc1 = torch.where(r_ok, o20[:, :, 5], o20[:, :, 1])
        rc2 = torch.where(r_ok, o20[:, :, 6], o20[:, :, 2])
        rc3 = torch.where(r_ok, o20[:, :, 7], o20[:, :, 3])

        validity = torch.where(l_ok & r_ok, torch.ones_like(l_conf),
                               torch.where(l_ok | r_ok, torch.full_like(l_conf, 0.7), torch.zeros_like(l_conf)))

        # Compute left/right actor clearances & top-4 objects from current frame objs12[:, -1]
        cur_objs = objs12_40hz[:, -1, :, :]  # [B, 12, 10]
        v_mask = cur_objs[:, :, 9] > 0.5     # [B, 12]
        ox = cur_objs[:, :, 0]
        oy = cur_objs[:, :, 1]
        ovx = cur_objs[:, :, 2]
        ovy = cur_objs[:, :, 3]
        olen = cur_objs[:, :, 4].clamp(min=1.0)
        owid = cur_objs[:, :, 5].clamp(min=0.5)

        in_range = v_mask & (ox >= -25.0) & (ox <= 60.0)
        gap_l = (oy - 0.5 * owid - 0.95).clamp(min=0.0)
        gap_r = (-oy - 0.5 * owid - 0.95).clamp(min=0.0)
        five = torch.full_like(gap_l, 5.0)
        min_l = torch.where(in_range & (oy > 0.0), gap_l, five).amin(dim=1)  # [B]
        min_r = torch.where(in_range & (oy < 0.0), gap_r, five).amin(dim=1)  # [B]

        # Top-4 closest objects in v11's [B, 4, 7] format
        d2 = torch.where(in_range & (oy.abs() <= 10.0), ox * ox + oy * oy, torch.full_like(ox, 1e9))
        top_vals, top_idx = torch.topk(d2, k=4, dim=1, largest=False)
        g_valid = (top_vals < 1e8).to(dtype)
        objs4 = torch.stack(
            [
                (torch.gather(ox, 1, top_idx) / 30.0).clamp(-2.0, 2.5) * g_valid,
                (torch.gather(oy, 1, top_idx) / 5.0).clamp(-2.5, 2.5) * g_valid,
                (torch.gather(ovx, 1, top_idx) / 15.0).clamp(-3.0, 3.0) * g_valid,
                (torch.gather(ovy, 1, top_idx) / 5.0).clamp(-2.5, 2.5) * g_valid,
                (torch.gather(olen, 1, top_idx) / 10.0).clamp(0.0, 2.5) * g_valid,
                (torch.gather(owid, 1, top_idx) / 3.0).clamp(0.0, 2.0) * g_valid,
                g_valid,
            ],
            dim=-1,
        )  # [B, 4, 7]

        zeros_bt = torch.zeros((B, T), dtype=dtype, device=device)
        toff_bt = (
            desired_offset_m[:, None].expand(B, T)
            if desired_offset_m is not None
            else zeros_bt
        )
        l_clr_bt = min_l[:, None].expand(B, T)
        r_clr_bt = min_r[:, None].expand(B, T)

        win20 = torch.stack(
            [
                lc0, lc1, lc2, lc3,
                rc0, rc1, rc2, rc3,
                l_conf, r_conf,
                o20[:, :, OBS_IDX["speed_mps"]],
                o20[:, :, OBS_IDX["yaw_rate_rps"]],
                o20[:, :, OBS_IDX["lat_accel_mps2"]],
                o20[:, :, OBS_IDX["steering_wheel_angle_rad"]],
                o20[:, :, OBS_IDX["steering_wheel_rate_rps"]],
                validity,
                zeros_bt,
                toff_bt,
                l_clr_bt,
                r_clr_bt,
            ],
            dim=-1,
        )  # [B, 40, 20]

        out8 = self.forward_v11(win20, objs4=objs4)
        wp5 = torch.cat([out8[:, 4:8], out8[:, 0:1]], dim=-1)  # [0.5, 1.0, 1.5, 2.0, 2.5]
        return {
            "wp5": wp5,
            "deriv": out8[:, 1:3],
            "log_sigma_y": out8[:, 3],
        }
