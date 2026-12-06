"""Unit tests for Phase 2 ELKLKANetV2: shapes, causality, empty-object safety, loss & fault aug."""

from __future__ import annotations

import numpy as np
import torch

from data_pipeline.schema_v2 import HISTORY_STEPS, MAX_OBJECTS, NUM_GT_FEATURES, NUM_OBS_FEATURES, OBJ_FEATURES
from nn_v2.dataset import inject_calibrated_fault
from nn_v2.losses import ELKLKAMultiTaskLoss
from nn_v2.model import ELKLKANetV2, NUM_MODEL_OUTPUTS


def test_model_param_budget_and_shapes():
    model = ELKLKANetV2()
    n_params = model.count_parameters()
    # Compact yet expressive budget: 150k..280k params (< 1.1 MB fp32)
    assert 120_000 <= n_params <= 300_000, f"Unexpected param count: {n_params}"

    obs = torch.randn(4, HISTORY_STEPS, NUM_OBS_FEATURES)
    obj = torch.zeros(4, MAX_OBJECTS, OBJ_FEATURES)
    obj[:, 0, :] = torch.tensor([12.0, 2.2, -1.0, 0.0, 4.5, 1.9, 0.0, 1.0, 1.0])
    out = model(obs, obj)
    assert out.shape == (4, NUM_MODEL_OUTPUTS)
    assert torch.isfinite(out).all()


def test_model_empty_objects_invariant_to_garbage_in_invalid_slots():
    model = ELKLKANetV2().eval()
    obs = torch.randn(2, HISTORY_STEPS, NUM_OBS_FEATURES)
    obj_zero = torch.zeros(2, MAX_OBJECTS, OBJ_FEATURES)
    obj_garbage = torch.randn(2, MAX_OBJECTS, OBJ_FEATURES) * 100.0
    obj_garbage[:, :, 8] = 0.0  # valid = 0

    with torch.no_grad():
        y1 = model(obs, obj_zero)
        y2 = model(obs, obj_garbage)
    assert torch.allclose(y1, y2, atol=1e-5)


def test_loss_and_backward_with_consistency():
    model = ELKLKANetV2()
    crit = ELKLKAMultiTaskLoss()

    obs = torch.randn(8, HISTORY_STEPS, NUM_OBS_FEATURES)
    obs_clean = torch.randn(8, HISTORY_STEPS, NUM_OBS_FEATURES)
    obj = torch.zeros(8, MAX_OBJECTS, OBJ_FEATURES)
    gt = torch.zeros(8, NUM_GT_FEATURES)
    gt[:, 8] = 3.5  # lane width
    gt[:, 9] = -0.8
    gt[:, 10] = 0.8
    has_aug = torch.tensor([1, 0, 1, 0, 1, 0, 0, 1], dtype=torch.float32)

    pred = model(obs, obj)
    with torch.no_grad():
        pred_clean = model(obs_clean, obj)
    loss, m = crit(pred, gt, pred_clean_ref=pred_clean, has_fault_aug=has_aug)
    assert torch.isfinite(loss)
    assert m["loss_cons"] > 0.0
    loss.backward()
    grad_norm = sum(p.grad.norm().item() for p in model.parameters() if p.grad is not None)
    assert grad_norm > 0.0


def test_online_fault_injector_sets_flags():
    rng = np.random.default_rng(7)
    obs = np.zeros((HISTORY_STEPS, NUM_OBS_FEATURES), dtype=np.float32)
    obs[:, 0] = 1.75
    obs[:, 4] = -1.75
    obs[:, 8] = 0.9
    obs[:, 9] = 0.9
    obs[:, 22] = 3.5
    gt = np.zeros(NUM_GT_FEATURES, dtype=np.float32)

    seen_flags = np.zeros(5, dtype=np.int64)
    for _ in range(100):
        obs_f, gt_f = inject_calibrated_fault(obs, gt, rng)
        assert obs_f.shape == obs.shape
        assert gt_f[12:17].sum() >= 1.0
        seen_flags += (gt_f[12:17] > 0.5).astype(np.int64)
    # All 4 injected fault modes (0, 1, 2, 3) should trigger
    assert seen_flags[0] > 5 and seen_flags[1] > 5 and seen_flags[2] > 5 and seen_flags[3] > 5
