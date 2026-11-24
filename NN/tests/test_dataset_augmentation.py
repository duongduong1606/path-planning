"""Unit tests for dataset mirror, perturbation, and curvature-weighted sampling."""

from __future__ import annotations

import numpy as np
import torch

from dataset import curvature_sample_weights, mirror_window, perturb_window
from models import lane_feasibility_loss, smoothness_loss


def test_mirror_window_is_involution_and_swaps_sides() -> None:
    rng = np.random.default_rng(7)
    raw = rng.normal(size=(40, 16)).astype(np.float32)
    raw[:, 8] = 0.9   # left_confidence
    raw[:, 9] = 0.4   # right_confidence
    raw[:, 10] = 22.0 # speed_mps
    raw[:, 15] = 1.0  # perception_validity
    target = np.array([0.45, 0.12, -0.30], dtype=np.float32)
    teacher = np.array([0.40, 0.10, -0.25], dtype=np.float32)

    m_raw, m_target, m_teacher = mirror_window(raw, target, teacher)
    assert np.allclose(m_raw[:, 0:4], -raw[:, 4:8])
    assert np.allclose(m_raw[:, 4:8], -raw[:, 0:4])
    assert np.allclose(m_raw[:, 8], 0.4)
    assert np.allclose(m_raw[:, 9], 0.9)
    assert np.allclose(m_raw[:, 10], 22.0)  # speed invariant
    assert np.allclose(m_raw[:, 15], 1.0)   # validity invariant
    assert np.allclose(m_raw[:, 11:15], -raw[:, 11:15])
    assert np.allclose(m_target, -target)
    assert m_teacher is not None and np.allclose(m_teacher, -teacher)

    # Applying mirror twice recovers original
    r_raw, r_target, r_teacher = mirror_window(m_raw, m_target, m_teacher)
    assert np.allclose(r_raw, raw)
    assert np.allclose(r_target, target)
    assert r_teacher is not None and np.allclose(r_teacher, teacher)


def test_perturb_window_shifts_lanes_and_recovery_targets() -> None:
    raw = np.zeros((40, 16), dtype=np.float32)
    raw[:, 0] = 1.85
    raw[:, 4] = -1.85
    raw[:, 10] = 20.0
    target = np.array([0.0, 0.0, 0.0], dtype=np.float32)
    teacher = np.array([0.1, 0.02, 0.0], dtype=np.float32)

    p_raw, p_target, p_teacher = perturb_window(
        raw, target, delta_y=0.5, delta_yaw=0.02, horizon_s=2.5,
        teacher_target=teacher, teacher_valid=True,
    )
    # x_T = 20 * 2.5 = 50 m
    assert np.allclose(p_raw[:, 0], 1.35)
    assert np.allclose(p_raw[:, 4], -2.35)
    assert np.allclose(p_raw[:, 1], -0.02)
    assert np.allclose(p_raw[:, 5], -0.02)
    assert np.allclose(p_target, [-(0.5 + 0.02 * 50.0), -20.0 * 0.02, 0.0])
    assert p_teacher is not None
    assert np.allclose(p_teacher, [0.1 - (0.5 + 0.02 * 50.0), 0.02 - 20.0 * 0.02, 0.0])


def test_curvature_sample_weights_boosts_curves_and_caps() -> None:
    curvs = np.array([0.0, 0.0005, -0.002], dtype=np.float32)
    w = curvature_sample_weights(curvs, boost=3.0, threshold=0.0005, max_weight=5.0)
    assert np.allclose(w, [1.0, 4.0, 5.0])
    w_off = curvature_sample_weights(curvs, boost=0.0)
    assert np.allclose(w_off, [1.0, 1.0, 1.0])


def test_mirror_20_features_and_footprint_intent_loss() -> None:
    raw20 = np.zeros((40, 20), dtype=np.float32)
    raw20[:, 0] = 1.85
    raw20[:, 4] = -1.85
    raw20[:, 8] = 0.9
    raw20[:, 9] = 0.8
    raw20[:, 10] = 20.0
    raw20[:, 15] = 1.0
    raw20[:, 16] = 1.0   # left intent
    raw20[:, 17] = -0.3  # nudge right
    raw20[:, 18] = 1.2   # left clearance
    raw20[:, 19] = 5.0   # right clearance
    m_raw, _, _ = mirror_window(raw20, np.array([0.5, 0.1, 0.0], np.float32))
    assert np.allclose(m_raw[:, 16], -1.0)
    assert np.allclose(m_raw[:, 17], 0.3)
    assert np.allclose(m_raw[:, 18], 5.0)
    assert np.allclose(m_raw[:, 19], 1.2)

    # Footprint width 1.9 m on 3.7 m lane: half-width 0.95 + margin 0.20 = 1.15 -> safe corridor [-0.7, +0.7]
    feat_keep = torch.from_numpy(raw20[-1:]).clone()
    feat_keep[0, 16] = 0.0  # keep lane
    pred_edge = torch.tensor([[1.10, 0.0, 0.0, 0.0]])  # inside 1.85-0.20, but outside 1.85-1.15!
    loss_point = lane_feasibility_loss(pred_edge, feat_keep, margin_m=0.20, vehicle_width_m=0.0)
    loss_fp = lane_feasibility_loss(pred_edge, feat_keep, margin_m=0.20, vehicle_width_m=1.90)
    assert float(loss_point) == 0.0
    assert float(loss_fp) > 0.0

    # Lane-change intent disables stay-lane penalty
    feat_lc = feat_keep.clone()
    feat_lc[0, 16] = 1.0
    loss_lc = lane_feasibility_loss(pred_edge, feat_lc, margin_m=0.20, vehicle_width_m=1.90)
    assert float(loss_lc) == 0.0

    # Smoothness loss penalizes high jerk/accel predictions
    pred_smooth = torch.tensor([[0.2, 0.0, 0.0, 0.0]])
    pred_jerky = torch.tensor([[3.0, 5.0, 6.0, 0.0]])
    assert float(smoothness_loss(pred_jerky)) > float(smoothness_loss(pred_smooth))

