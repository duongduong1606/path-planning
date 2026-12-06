"""Bit-accurate C11 vs PyTorch parity & latency test for HolisticHwaTCN v3-Nano."""

from __future__ import annotations

import ctypes
import pathlib
import time

import numpy as np
import torch

from models.holistic_hwa_tcn import HolisticHwaTCN, HolisticHwaTCNConfig

ROOT = pathlib.Path(__file__).resolve().parent.parent
DLL_PATH = ROOT / "build" / "planner_win" / "libhwa_tcn_core_nano.dll"
CKPT_PATH = ROOT / "artifacts" / "hwa_tcn_v3_nano" / "best.pt"
BUNDLE_PATH = ROOT / "artifacts" / "hwa_tcn_v3_nano" / "hwa_tcn_runtime.npz"


def test_c11_vs_pytorch_parity_and_latency() -> None:
    assert DLL_PATH.exists(), f"Missing compiled C11 core DLL: {DLL_PATH}"
    lib = ctypes.CDLL(str(DLL_PATH))
    lib.hwa_tcn_predict_raw.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.hwa_tcn_predict_raw.restype = None

    ckpt = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
    cfg = HolisticHwaTCNConfig.from_dict(ckpt["config"])
    model = HolisticHwaTCN(cfg)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    with np.load(BUNDLE_PATH, allow_pickle=False) as b:
        mean = b["mean"].astype(np.float32)
        std = np.maximum(b["std"].astype(np.float32), 1e-6)
        clip_low = b["clip_low"].astype(np.float32)
        clip_high = b["clip_high"].astype(np.float32)

    rng = np.random.default_rng(2026)
    max_diffs = []
    lat_us = []

    for trial in range(12):
        # Generate realistic unnormalized [80, 34] obs + [80, 12, 10] objects
        obs_raw = np.clip(
            mean[None, :] + rng.normal(0.0, 0.8, size=(80, 34)).astype(np.float32) * std[None, :],
            clip_low[None, :],
            clip_high[None, :],
        ).astype(np.float32)
        objs = np.zeros((80, 12, 10), dtype=np.float32)
        # Populate some objects in all 3 zones; make trial 0 have no ACC target to test zero-mask path
        for slot in range(12):
            if trial == 0 and slot == 8:
                continue
            if rng.random() < 0.65:
                objs[:, slot, 0] = rng.uniform(-10.0, 45.0)
                objs[:, slot, 1] = rng.uniform(-4.0, 4.0)
                objs[:, slot, 2] = rng.uniform(-5.0, 5.0)
                objs[:, slot, 3] = rng.uniform(-0.5, 0.5)
                objs[:, slot, 4] = rng.uniform(4.0, 11.0)
                objs[:, slot, 5] = rng.uniform(1.8, 2.5)
                objs[:, slot, 6] = rng.uniform(-0.1, 0.1)
                objs[:, slot, 7] = float(rng.integers(1, 3))
                objs[:, slot, 8] = 1.0 if slot == 8 else 0.0
                objs[:, slot, 9] = 1.0

        obs_norm = ((np.clip(obs_raw, clip_low, clip_high) - mean) / std).astype(np.float32)
        with torch.no_grad():
            pt_out = model(torch.from_numpy(obs_norm[None]), torch.from_numpy(objs[None]))
        pt_flat = np.concatenate(
            [
                pt_out["traj"][0].numpy(),
                pt_out["center"][0].numpy(),
                pt_out["mode_logits"][0].numpy(),
                pt_out["lcc_aux"][0].numpy(),
                pt_out["anom_logits"][0].numpy(),
            ]
        ).astype(np.float32)

        acc_hist = np.ascontiguousarray(objs[:, 8, :], dtype=np.float32)
        recent_objs = np.ascontiguousarray(objs[-7::2, :, :], dtype=np.float32)
        obs_c = np.ascontiguousarray(obs_raw, dtype=np.float32)
        c_out = np.zeros(30, dtype=np.float32)

        t0 = time.perf_counter_ns()
        lib.hwa_tcn_predict_raw(
            obs_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            acc_hist.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            recent_objs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            c_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        lat_us.append((time.perf_counter_ns() - t0) * 1e-3)

        diff = float(np.max(np.abs(pt_flat - c_out)))
        max_diffs.append(diff)

    worst_diff = max(max_diffs)
    mean_lat = float(np.mean(lat_us[2:]))
    p95_lat = float(np.percentile(lat_us[2:], 95))
    print(
        f"[C11 Parity] worst max_abs_diff across 12 trials x 30 outputs = {worst_diff:.2e} | "
        f"mean_lat = {mean_lat:.1f} us, p95_lat = {p95_lat:.1f} us"
    )
    assert worst_diff < 1e-4, f"C11 vs PyTorch mismatch: {worst_diff}"
    assert mean_lat < 1500.0, f"C11 inference too slow: {mean_lat:.1f} us"


if __name__ == "__main__":
    test_c11_vs_pytorch_parity_and_latency()
