"""Multi-Task Loss with Heteroscedastic Uncertainty, Cut-off Boundary Focus & Clean/Fault Consistency."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from data_pipeline.schema_v2 import CUTOFF_ABS_D_M, CUTOFF_ABS_VLAT_MPS
from nn_v2.model import (
    OUT_CENTER_Y_SLICE,
    OUT_CORRIDOR_SLICE,
    OUT_FAULT_LOGITS_SLICE,
    OUT_LANE_WIDTH_IDX,
    OUT_LOG_SIGMA_SLICE,
    OUT_STATE_SLICE,
    OUT_YAW_BIAS_IDX,
)


class ELKLKAMultiTaskLoss(nn.Module):
    """Physically grounded multi-task loss for Unified LKA/ELK 40 Hz observer."""

    def __init__(self, fault_pos_weights: tuple[float, ...] = (12.0, 2.5, 8.0, 12.0, 1.5)) -> None:
        super().__init__()
        self.register_buffer(
            "center_y_weights",
            torch.tensor([1.5, 1.2, 1.0, 0.8, 0.6], dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "fault_pos_weight",
            torch.tensor(fault_pos_weights, dtype=torch.float32),
            persistent=False,
        )

    def forward(
        self,
        pred: torch.Tensor,
        gt: torch.Tensor,
        pred_clean_ref: torch.Tensor | None = None,
        has_fault_aug: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """
        Args:
            pred          : [B, 20] model outputs
            gt            : [B, 19] ground-truth packed vector from schema_v2
            pred_clean_ref: optional [B, 20] detached prediction on clean view for consistency loss
            has_fault_aug : optional [B] float mask (1.0 where online fault was injected)
        """
        # Unpack predictions
        pred_state = pred[:, OUT_STATE_SLICE]          # [B, 3]: d, v_lat, psi
        log_sigma = pred[:, OUT_LOG_SIGMA_SLICE]       # [B, 3]
        pred_cy = pred[:, OUT_CENTER_Y_SLICE]          # [B, 5]
        pred_w = pred[:, OUT_LANE_WIDTH_IDX]           # [B]
        pred_corr = pred[:, OUT_CORRIDOR_SLICE]        # [B, 2]: safe_d_min, safe_d_max
        pred_yb = pred[:, OUT_YAW_BIAS_IDX]            # [B]
        pred_faults = pred[:, OUT_FAULT_LOGITS_SLICE]  # [B, 5]

        # Unpack GT (schema_v2.GT_FEATURE_NAMES)
        gt_state = gt[:, 0:3]
        gt_cy = gt[:, 3:8]
        gt_w = gt[:, 8]
        gt_corr = gt[:, 9:11]
        gt_yb = gt[:, 11]
        gt_faults = gt[:, 12:17]

        # Extra precision weighting around the arbitration cut-off zone (|d|<0.20m & |v_lat|<0.25m/s)
        near_cutoff = (
            (gt_state[:, 0].abs() < CUTOFF_ABS_D_M * 2.0)
            & (gt_state[:, 1].abs() < CUTOFF_ABS_VLAT_MPS * 1.7)
        ).to(pred.dtype)
        state_sample_w = 1.0 + 1.5 * near_cutoff  # [B]

        # 1. State loss: SmoothL1 (primary accuracy) + Heteroscedastic Laplace NLL (calibrated sigma)
        # Scale state residuals to comparable physical magnitudes: d [m], v_lat [m/s], psi [rad * 5]
        state_scale = torch.tensor([1.0, 1.0, 5.0], device=pred.device, dtype=pred.dtype)
        err_state = (pred_state - gt_state) * state_scale
        l1_state = F.smooth_l1_loss(err_state, torch.zeros_like(err_state), beta=0.05, reduction="none")
        inv_sigma = torch.exp(-log_sigma)
        nll_state = (inv_sigma * err_state.abs() + log_sigma).mean(dim=-1)
        loss_state = (state_sample_w * (2.0 * l1_state.mean(dim=-1) + 0.25 * nll_state)).mean()

        # 2. Clean centerline geometry + lane width
        cy_err = F.smooth_l1_loss(pred_cy, gt_cy, beta=0.08, reduction="none")
        loss_cy = (cy_err * self.center_y_weights).mean()
        loss_w = F.smooth_l1_loss(pred_w, gt_w, beta=0.10)

        # 3. Safe corridor (asymmetric penalty: penalize over-optimistic bounds 1.8x harder!)
        # safe_d_min: predicting MORE negative (wider right) than GT is unsafe (pred < gt)
        # safe_d_max: predicting MORE positive (wider left) than GT is unsafe (pred > gt)
        diff_min = pred_corr[:, 0] - gt_corr[:, 0]
        diff_max = pred_corr[:, 1] - gt_corr[:, 1]
        w_min = torch.where(diff_min < 0.0, 1.8, 1.0)
        w_max = torch.where(diff_max > 0.0, 1.8, 1.0)
        loss_corr = (
            w_min * F.smooth_l1_loss(pred_corr[:, 0], gt_corr[:, 0], beta=0.08, reduction="none")
            + w_max * F.smooth_l1_loss(pred_corr[:, 1], gt_corr[:, 1], beta=0.08, reduction="none")
        ).mean()

        # 4. Yaw bias estimation (scaled x20 because yaw_bias is ~0.005..0.03 rad/s)
        loss_yb = F.smooth_l1_loss(pred_yb * 20.0, gt_yb * 20.0, beta=0.05)

        # 5. Fault classification (5 binary logits with positive class weighting)
        loss_fault = F.binary_cross_entropy_with_logits(
            pred_faults, gt_faults, pos_weight=self.fault_pos_weight
        )

        # 6. Clean/Fault Consistency Loss (when online fault view is paired with clean view)
        loss_cons = torch.zeros((), device=pred.device, dtype=pred.dtype)
        if pred_clean_ref is not None and has_fault_aug is not None and has_fault_aug.sum() > 0.5:
            m = has_fault_aug
            c_state = F.smooth_l1_loss(pred_state, pred_clean_ref[:, OUT_STATE_SLICE], beta=0.05, reduction="none").mean(dim=-1)
            c_cy = F.smooth_l1_loss(pred_cy, pred_clean_ref[:, OUT_CENTER_Y_SLICE], beta=0.08, reduction="none").mean(dim=-1)
            c_corr = F.smooth_l1_loss(pred_corr, pred_clean_ref[:, OUT_CORRIDOR_SLICE], beta=0.08, reduction="none").mean(dim=-1)
            loss_cons = ((c_state + 0.5 * c_cy + 0.3 * c_corr) * m).sum() / (m.sum() + 1e-6)

        total = (
            2.5 * loss_state
            + 1.5 * loss_cy
            + 0.6 * loss_w
            + 1.2 * loss_corr
            + 0.4 * loss_yb
            + 0.7 * loss_fault
            + 1.0 * loss_cons
        )

        metrics = {
            "loss_total": float(total.detach().item()),
            "loss_state": float(loss_state.detach().item()),
            "loss_cy": float(loss_cy.detach().item()),
            "loss_w": float(loss_w.detach().item()),
            "loss_corr": float(loss_corr.detach().item()),
            "loss_fault": float(loss_fault.detach().item()),
            "loss_cons": float(loss_cons.detach().item()),
        }
        return total, metrics
