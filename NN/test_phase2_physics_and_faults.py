"""Unit tests for Phase 2: Differentiable Closed-Loop Physics Loss & Fault Injection."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from physics_closed_loop import (
    apex_aware_physics_loss,
    auxiliary_fault_loss,
    inject_sensor_faults,
    procedural_curved_rollout_loss,
)
from tcn_model import LateralPlanningTCN
from tcn_runtime import NumpyLateralTCN, export_runtime_bundle


def test_inject_sensor_faults_all_modes_finite_and_preserves_ego_sensors() -> None:
    rng = np.random.default_rng(123)
    base = np.zeros((40, 20), dtype=np.float32)
    base[:, 0] = 1.85   # left_c0
    base[:, 4] = -1.85  # right_c0
    base[:, 8] = 1.0    # left_conf
    base[:, 9] = 1.0    # right_conf
    base[:, 10] = 25.0  # speed
    base[:, 11] = 0.05  # yaw_rate
    base[:, 13] = 0.12  # steer
    base[:, 15] = 1.0   # validity

    saw_yaw_bias = False
    for _ in range(40):
        corrupted, fault_label, yaw_bias, lane_corrupted = inject_sensor_faults(base, rng)
        assert corrupted.shape == base.shape
        assert np.isfinite(corrupted).all()
        assert fault_label == 1.0
        assert lane_corrupted is True
        # Ego kinematics (speed, yaw_rate, steering) remain uncorrupted for cross-checking
        np.testing.assert_allclose(corrupted[:, 10], base[:, 10])
        np.testing.assert_allclose(corrupted[:, 11], base[:, 11])
        np.testing.assert_allclose(corrupted[:, 13], base[:, 13])
        if abs(yaw_bias) > 1e-4:
            saw_yaw_bias = True
    assert saw_yaw_bias


def test_apex_aware_physics_loss_prefers_inside_apex_on_sharp_curve() -> None:
    # Sharp left curve: kappa = 0.0045 (R = 222 m), v = 22 m/s, lane width = 3.7 m
    # Ego starts slightly on the outside (d = -0.35 m -> c0 = +0.35 m) entering the curve.
    kappa = 0.0045
    v = 22.0
    T = 2.5
    phys = torch.zeros(1, 20, dtype=torch.float32)
    phys[0, 0] = 1.85 + 0.35   # left_c0
    phys[0, 4] = -1.85 + 0.35  # right_c0
    phys[0, 2] = 0.5 * kappa
    phys[0, 6] = 0.5 * kappa
    phys[0, 8] = 1.0
    phys[0, 9] = 1.0
    phys[0, 10] = v
    phys[0, 15] = 1.0

    # Rigid centerline terminal state at x_T = v*T = 55.0 m
    y_center = 0.35 + 0.5 * kappa * (v * T) ** 2
    yd_center = kappa * (v ** 2) * T
    ydd_center = kappa * (v ** 2)

    # Inscribed apex-cutting arc (smaller effective curvature, stays strictly inside corridor)
    k_apex = 0.96 * kappa
    y_apex = 0.5 * k_apex * (v * T) ** 2
    yd_apex = k_apex * (v ** 2) * T
    ydd_apex = k_apex * (v ** 2)

    pred_center = torch.tensor([[y_center, yd_center, ydd_center, -1.0]], dtype=torch.float32)
    pred_apex = torch.tensor([[y_apex, yd_apex, ydd_apex, -1.0]], dtype=torch.float32)
    # Violates outer right edge by drifting -1.8 m outside
    pred_outside = torch.tensor([[y_center - 1.80, yd_center * 0.70, ydd_center * 0.70, -1.0]], dtype=torch.float32)

    loss_center = apex_aware_physics_loss(pred_center, phys, vehicle_width_m=1.90)
    loss_apex = apex_aware_physics_loss(pred_apex, phys, vehicle_width_m=1.90)
    loss_outside = apex_aware_physics_loss(pred_outside, phys, vehicle_width_m=1.90)

    assert torch.isfinite(loss_center) and torch.isfinite(loss_apex) and torch.isfinite(loss_outside)
    assert float(loss_apex) < float(loss_center)
    assert float(loss_outside) > float(loss_center)


def test_procedural_curved_rollout_loss_is_differentiable() -> None:
    torch.manual_seed(7)
    model = LateralPlanningTCN(input_features=20, enable_aux_head=True)
    mean = torch.zeros(20, dtype=torch.float32)
    std = torch.ones(20, dtype=torch.float32)
    clip_low = torch.full((20,), -100.0, dtype=torch.float32)
    clip_high = torch.full((20,), 100.0, dtype=torch.float32)

    loss = procedural_curved_rollout_loss(
        model, mean, std, clip_low, clip_high,
        batch_size=8, rollout_steps=3,
    )
    assert torch.isfinite(loss)
    loss.backward()
    grad_norm = sum(
        float(p.grad.norm()) for p in model.tcn.parameters() if p.grad is not None
    )
    assert grad_norm > 0.0


def test_aux_head_forward_loss_and_runtime_export() -> None:
    import tempfile
    torch.manual_seed(42)
    model = LateralPlanningTCN(input_features=20, enable_aux_head=True)
    x = torch.randn(4, 40, 20)

    pred_only = model(x)
    pred, aux = model.forward_with_aux(x)
    assert pred_only.shape == (4, 4)
    assert pred.shape == (4, 4)
    assert aux is not None and aux.shape == (4, 2)

    loss = auxiliary_fault_loss(
        aux,
        fault_label=torch.tensor([0.0, 1.0, 1.0, 0.0]),
        yaw_bias_label=torch.tensor([0.0, 0.02, -0.015, 0.0]),
    )
    assert torch.isfinite(loss)
    loss.backward()
    assert model.aux_head is not None
    assert any(p.grad is not None and float(p.grad.norm()) > 0 for p in model.aux_head.parameters())

    # Verify export_runtime_bundle + NumpyLateralTCN compatibility
    with tempfile.TemporaryDirectory(dir=Path.cwd()) as tmp_dir:
        tmp_path = Path(tmp_dir)
        ckpt = tmp_path / "tcn_aux.pt"
        norm = tmp_path / "normalization.json"
        bundle = tmp_path / "runtime.npz"
        torch.save({"model": model.state_dict(), "input_features": 20, "enable_aux_head": True}, ckpt)
        norm.write_text(json.dumps({
            "clip_low": [-100.0] * 20,
            "clip_high": [100.0] * 20,
            "mean": [0.0] * 20,
            "std": [1.0] * 20,
        }), encoding="utf-8")

        export_runtime_bundle(ckpt, norm, bundle)
        rt = NumpyLateralTCN(bundle)
        model.eval()
        with torch.no_grad():
            ref = model(x[:1]).numpy()[0]
        got = rt.forward_normalized(x[0].numpy())
        np.testing.assert_allclose(got, ref, atol=1e-4)
