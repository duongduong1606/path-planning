"""PyTorch Dataset & Scenario-Balanced Sampler for HWA (LCC) 40 Hz HDF5 v1."""

from __future__ import annotations

from collections import OrderedDict
import csv
import json
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset, WeightedRandomSampler

from data_pipeline.hwa_augment import (
    inject_hwa_lane_faults,
    inject_hwa_object_noise,
    mirror_hwa_window,
    perturb_hwa_window,
)
from data_pipeline.schema_hwa import (
    HISTORY_STEPS,
    NUM_SCENARIO_BUCKETS,
    OBS_CLIP_HIGH,
    OBS_CLIP_LOW,
)


class HwaWindowDataset(Dataset):
    """Loads continuous 40 Hz HDF5 segments and slices [T=80, 34] + [T=80, 12, 10] + [24] on-the-fly."""

    def __init__(
        self,
        unified_dir: Path,
        split: str = "train",
        mirror_prob: float = 0.0,
        perturb_prob: float = 0.0,
        fault_prob: float = 0.0,
        obj_noise_prob: float = 0.0,
        noise_profile_path: Path | None = None,
        norm_json_path: Path | None = None,
        cache_in_memory: bool = False,
        seed: int = 2026,
    ) -> None:
        self.unified_dir = Path(unified_dir)
        self.split = split
        self.mirror_prob = float(mirror_prob)
        self.perturb_prob = float(perturb_prob)
        self.fault_prob = float(fault_prob)
        self.obj_noise_prob = float(obj_noise_prob)
        self.cache_in_memory = bool(cache_in_memory)
        self._rng = np.random.default_rng(seed)

        norm_path = Path(norm_json_path) if norm_json_path is not None else (self.unified_dir / "normalization_hwa.json")
        norm = json.loads(norm_path.read_text(encoding="utf-8"))
        self.clip_low = np.asarray(norm["clip_low"], dtype=np.float32)
        self.clip_high = np.asarray(norm["clip_high"], dtype=np.float32)
        self.mean = np.asarray(norm["mean"], dtype=np.float32)
        self.std = np.maximum(np.asarray(norm["std"], dtype=np.float32), 1e-5)

        self.noise_profile: dict[str, float] | None = None
        if noise_profile_path is not None and Path(noise_profile_path).exists():
            self.noise_profile = json.loads(Path(noise_profile_path).read_text(encoding="utf-8"))

        self.index: list[tuple[str, int, int, str]] = []  # (h5_path, anchor, bucket, source)
        self._cache: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        self._lru: OrderedDict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = OrderedDict()
        self._lru_max_items: int = 16
        self.segment_paths: list[str] = []
        self.segment_sources: dict[str, str] = {}
        self.seg_to_indices: dict[str, list[int]] = {}

        manifest_path = self.unified_dir / "manifest_hwa.csv"
        with manifest_path.open(newline="", encoding="utf-8") as f:
            rows = [r for r in csv.DictReader(f) if r["split"] == split]

        if not rows:
            raise ValueError(f"No segments found for split={split!r} in {manifest_path}")

        for r in rows:
            p = r["hdf5_abs"]
            src = r["source"]
            self.segment_paths.append(p)
            self.segment_sources[p] = src
            seg_idxs: list[int] = []
            with h5py.File(p, "r") as hf:
                anchors = hf["anchors"][:]
                buckets = hf["anchor_buckets"][:]
                if self.cache_in_memory:
                    # Keep objects in float16 (~50% RAM savings); cast slice to float32 in __getitem__
                    self._cache[p] = (
                        hf["obs"][:].astype(np.float32, copy=False),
                        hf["objects"][:].astype(np.float16, copy=False),
                        hf["gt_hwa"][:].astype(np.float32, copy=False),
                    )
            for a, b in zip(anchors.tolist(), buckets.tolist()):
                if a >= HISTORY_STEPS - 1:
                    seg_idxs.append(len(self.index))
                    self.index.append((p, int(a), int(b), src))
            self.seg_to_indices[p] = seg_idxs

        self.buckets = np.asarray([row[2] for row in self.index], dtype=np.int64)

    def load_segment_subset(self, paths: list[str]) -> list[int]:
        """Preload only `paths` into RAM cache (releasing previous cache) and return their anchor indices."""
        self._cache.clear()
        self._lru.clear()
        active_indices: list[int] = []
        for p in paths:
            with h5py.File(p, "r") as hf:
                self._cache[p] = (
                    hf["obs"][:].astype(np.float32, copy=False),
                    hf["objects"][:].astype(np.float16, copy=False),
                    hf["gt_hwa"][:].astype(np.float32, copy=False),
                )
            active_indices.extend(self.seg_to_indices.get(p, []))
        return active_indices

    def _get_segment(self, h5_path: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if h5_path in self._cache:
            return self._cache[h5_path]
        if h5_path in self._lru:
            self._lru.move_to_end(h5_path)
            return self._lru[h5_path]
        with h5py.File(h5_path, "r") as hf:
            seg = (
                hf["obs"][:].astype(np.float32, copy=False),
                hf["objects"][:].astype(np.float16, copy=False),
                hf["gt_hwa"][:].astype(np.float32, copy=False),
            )
        self._lru[h5_path] = seg
        if len(self._lru) > self._lru_max_items:
            self._lru.popitem(last=False)
        return seg

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
        h5_path, anchor, bucket, source = self.index[idx]
        t0 = anchor - HISTORY_STEPS + 1
        t1 = anchor + 1

        obs_all, obj_all, gt_all = self._get_segment(h5_path)
        obs = obs_all[t0:t1].copy()
        objs = obj_all[t0:t1].astype(np.float32, copy=True)
        gt = gt_all[anchor].copy()

        if self.mirror_prob > 0.0 and self._rng.random() < self.mirror_prob:
            obs, objs, gt = mirror_hwa_window(obs, objs, gt)

        if self.perturb_prob > 0.0 and self._rng.random() < self.perturb_prob:
            dy = float(np.clip(self._rng.normal(0.0, 0.25), -0.65, 0.65))
            dyaw = float(np.clip(self._rng.normal(0.0, 0.012), -0.028, 0.028))
            obs, objs, gt = perturb_hwa_window(obs, objs, gt, dy, dyaw)

        fault_mode = -1
        if self.fault_prob > 0.0 and self._rng.random() < self.fault_prob:
            obs, gt, fault_mode = inject_hwa_lane_faults(obs, gt, self._rng, self.noise_profile)

        if self.obj_noise_prob > 0.0 and self._rng.random() < self.obj_noise_prob:
            objs = inject_hwa_object_noise(objs, self._rng)

        obs_clean_last = obs[-1].copy()
        obs_norm = (np.clip(obs, self.clip_low, self.clip_high) - self.mean) / self.std

        meta = {
            "bucket": bucket,
            "source": source,
            "anchor": anchor,
            "fault_mode": fault_mode,
            "obs_last_raw": torch.from_numpy(obs_clean_last),
        }
        return (
            torch.from_numpy(obs_norm.astype(np.float32)),
            torch.from_numpy(objs.astype(np.float32)),
            torch.from_numpy(gt.astype(np.float32)),
            meta,
        )


def build_hwa_balanced_sampler(
    dataset: HwaWindowDataset,
    max_straight_fraction: float = 0.15,
    num_samples: int | None = None,
    active_indices: list[int] | None = None,
) -> WeightedRandomSampler:
    """Create a scenario-balanced sampler so hard LCC buckets are well-represented in every epoch.

    If `active_indices` is provided, assigns positive weights ONLY to those indices
    (used by zero-swap rotating segment-chunked training on large datasets).
    """
    if active_indices is not None:
        act = np.asarray(active_indices, dtype=np.int64)
        buckets = dataset.buckets[act]
    else:
        act = None
        buckets = dataset.buckets

    counts = np.bincount(buckets, minlength=NUM_SCENARIO_BUCKETS).astype(np.float64)
    present = counts > 0
    n_present = int(present.sum())
    if n_present == 0:
        raise ValueError("Dataset has no samples!")

    target_probs = np.zeros(NUM_SCENARIO_BUCKETS, dtype=np.float64)
    # Cap bucket 0 (clean_straight_cruise) at max_straight_fraction
    if present[0] and n_present > 1:
        target_probs[0] = max_straight_fraction
        rem = 1.0 - max_straight_fraction
        other_present = present.copy()
        other_present[0] = False
        target_probs[other_present] = rem / float(other_present.sum())
    else:
        target_probs[present] = 1.0 / float(n_present)

    per_bucket_weight = np.zeros(NUM_SCENARIO_BUCKETS, dtype=np.float64)
    per_bucket_weight[present] = target_probs[present] / counts[present]

    if act is not None:
        sample_weights = np.zeros(len(dataset), dtype=np.float64)
        sample_weights[act] = per_bucket_weight[buckets]
        n_draw = len(act) if num_samples is None else int(num_samples)
    else:
        sample_weights = per_bucket_weight[buckets]
        n_draw = len(dataset) if num_samples is None else int(num_samples)

    return WeightedRandomSampler(
        weights=torch.from_numpy(sample_weights),
        num_samples=n_draw,
        replacement=True,
    )
