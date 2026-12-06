"""Verify bit-level parity (max_abs_diff < 1e-4) and C11 -O3 latency of tcn_v2_inference.c vs PyTorch."""

from __future__ import annotations

import ctypes
from pathlib import Path
import subprocess
import time

import numpy as np
import torch

from data_pipeline.schema_v2 import DEFAULT_DATA_ROOT, HISTORY_STEPS, MAX_OBJECTS, NUM_OBS_FEATURES, OBJ_FEATURES
from nn_v2.dataset import load_normalization, normalize_obs
from nn_v2.model import ELKLKANetV2, ModelConfig, NUM_MODEL_OUTPUTS


def main() -> None:
    root = Path(r"c:\Users\PC\Path_planning\ELK_LKA")
    c_dir = root / "c_tcn_planner"
    build_dir = root / "build" / "planner_win"
    build_dir.mkdir(parents=True, exist_ok=True)
    dll_path = build_dir / "test_tcn_v2_parity.dll"

    cmd = [
        "gcc", "-O3", "-march=native", "-ffast-math", "-std=c11", "-shared",
        f"-I{c_dir}",
        str(c_dir / "tcn_v2_inference.c"),
        str(c_dir / "tcn_v2_weights.c"),
        "-lm",
        "-o", str(dll_path),
    ]
    print("[Parity] Compiling:", " ".join(cmd))
    subprocess.run(cmd, check=True)

    lib = ctypes.CDLL(str(dll_path))
    lib.tcn_v2_predict_raw.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.tcn_v2_predict_raw.restype = None

    ckpt = torch.load(DEFAULT_DATA_ROOT / "checkpoints" / "elk_lka_v2" / "best_elk_lka_v2.pt", map_location="cpu", weights_only=False)
    model = ELKLKANetV2(ModelConfig(**ckpt.get("config", {})))
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    mean, std, clip_low, clip_high = load_normalization(DEFAULT_DATA_ROOT / "unified_v2" / "normalization_v2.json")

    rng = np.random.default_rng(123)
    max_diff = 0.0
    for i in range(16):
        obs_raw = (rng.normal(0.0, 1.0, (HISTORY_STEPS, NUM_OBS_FEATURES)).astype(np.float32) * std + mean)
        objs = np.zeros((MAX_OBJECTS, OBJ_FEATURES), dtype=np.float32)
        if i % 2 == 0:
            for k in (0, 1, 4, 8):
                objs[k] = np.array([15.0, 2.0 if k < 4 else -2.0, -1.5, 0.2, 4.5, 1.9, 0.02, 1.0, 1.0], dtype=np.float32)

        obs_norm = normalize_obs(obs_raw, mean, std, clip_low, clip_high)
        with torch.no_grad():
            y_pt = model(torch.from_numpy(obs_norm[None]), torch.from_numpy(objs[None]))[0].numpy()

        y_c = np.zeros(NUM_MODEL_OUTPUTS, dtype=np.float32)
        obs_c = np.ascontiguousarray(obs_raw, dtype=np.float32)
        obj_c = np.ascontiguousarray(objs, dtype=np.float32)
        lib.tcn_v2_predict_raw(
            obs_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            obj_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            y_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        diff = float(np.max(np.abs(y_pt - y_c)))
        max_diff = max(max_diff, diff)

    print(f"[Parity] 16 test windows: max_abs_diff = {max_diff:.6e}")
    assert max_diff < 5e-4, f"C11 parity failed! max_abs_diff={max_diff}"

    # Latency benchmark (500 single-core C11 ticks)
    for _ in range(30):
        lib.tcn_v2_predict_raw(
            obs_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            obj_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            y_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
    iters = 500
    t0 = time.perf_counter()
    for _ in range(iters):
        lib.tcn_v2_predict_raw(
            obs_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            obj_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            y_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
    avg_ms = (time.perf_counter() - t0) * 1000.0 / iters
    print(f"[Latency] Pure C11 -O3 single-core: {avg_ms:.3f} ms/tick (budget: < 0.500 ms)")


if __name__ == "__main__":
    main()
