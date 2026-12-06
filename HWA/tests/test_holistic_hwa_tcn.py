"""Unit tests for HolisticHwaTCN architecture, causality, role-tagged object symmetry, and loss."""

from __future__ import annotations

import torch

from models.holistic_hwa_tcn import HolisticHwaTCN, HolisticHwaTCNConfig, HwaMultiTaskLoss


def test_forward_shapes_and_causality() -> None:
    torch.manual_seed(0)
    for use_ts in (True, False):
        model = HolisticHwaTCN(HolisticHwaTCNConfig(dropout=0.0, use_temporal_surround=use_ts)).eval()
        obs = torch.randn(2, 80, 34)
        objs = torch.zeros(2, 80, 12, 10)
        objs[:, :, 8, 0] = 20.0
        objs[:, :, 8, 9] = 1.0

        out = model(obs, objs)
        assert out["traj"].shape == (2, 8)
        assert out["center"].shape == (2, 6)
        assert out["mode_logits"].shape == (2, 6)
        assert out["lcc_aux"].shape == (2, 4)
        assert out["anom_logits"].shape == (2, 6)
        assert model.count_parameters() < 300_000

        # Verify latest-frame sensitivity (stride-2 stem must NOT drop t=79!)
        obs2 = obs.clone()
        obs2[:, 79, 0] += 5.0
        out2 = model(obs2, objs)
        assert not torch.allclose(out["traj"], out2["traj"], atol=1e-6)


def test_role_tagged_left_right_distinctness_and_loss() -> None:
    torch.manual_seed(1)
    model = HolisticHwaTCN(HolisticHwaTCNConfig(dropout=0.0)).eval()
    obs = torch.zeros(1, 80, 34)

    objs_left = torch.zeros(1, 80, 12, 10)
    objs_left[0, -1, 0, :] = torch.tensor([10.0, 3.5, 0.0, 0.0, 8.0, 2.5, 0.0, 2.0, 0.0, 1.0])

    objs_right = torch.zeros(1, 80, 12, 10)
    objs_right[0, -1, 4, :] = torch.tensor([10.0, -3.5, 0.0, 0.0, 8.0, 2.5, 0.0, 2.0, 0.0, 1.0])

    out_l = model(obs, objs_left)
    out_r = model(obs, objs_right)
    assert not torch.allclose(out_l["traj"], out_r["traj"], atol=1e-6)

    # Loss backward check
    model.train()
    crit = HwaMultiTaskLoss()
    gt = torch.zeros(1, 24)
    gt[0, 12] = 3.6  # clean_lane_width
    gt[0, 13] = 1.0  # lcc_mode_id
    out_train = model(obs, objs_left)
    loss, metrics = crit(out_train, gt)
    assert torch.isfinite(loss)
    loss.backward()
    assert all(p.grad is not None for p in model.parameters() if p.requires_grad)
    assert "wp_mae_m" in metrics
