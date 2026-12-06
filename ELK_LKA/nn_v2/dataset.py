"""Fast Segment-Chunked Balanced HDF5 Dataset + Calibrated Online Fault Injection."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Iterator

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset, IterableDataset, get_worker_info

from data_pipeline.schema_v2 import (
    DEFAULT_DATA_ROOT,
    DT_S,
    HISTORY_STEPS,
    MAX_OBJECTS,
    NUM_GT_FEATURES,
    NUM_OBS_FEATURES,
    OBJ_FEATURES,
    OBS_CLIP_HIGH,
    OBS_CLIP_LOW,
    OBS_IDX,
)

SOURCE_TO_ID = {"nuplan": 0, "comma2k19": 1, "procedural_vn_40hz": 2}
ID_TO_SOURCE = {v: k for k, v in SOURCE_TO_ID.items()}


def load_normalization(norm_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    doc = json.loads(norm_path.read_text(encoding="utf-8"))
    mean = np.asarray(doc["mean"], dtype=np.float32)
    std = np.asarray(doc["std"], dtype=np.float32)
    clip_low = np.asarray(doc.get("clip_low", OBS_CLIP_LOW), dtype=np.float32)
    clip_high = np.asarray(doc.get("clip_high", OBS_CLIP_HIGH), dtype=np.float32)
    return mean, std, clip_low, clip_high


def normalize_obs(
    obs_raw: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    clip_low: np.ndarray,
    clip_high: np.ndarray,
) -> np.ndarray:
    clipped = np.clip(obs_raw, clip_low, clip_high)
    return ((clipped - mean) / std).astype(np.float32, copy=False)


def inject_calibrated_fault(
    obs_win: np.ndarray,
    gt: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Inject realistic VN perception fault into a raw [80, 31] window without changing clean GT geometry.

    Returns:
        obs_faulty: [80, 31] modified copy
        gt_faulty : [19] copy with injected fault_flags[12..16] updated
    """
    obs_f = obs_win.copy()
    gt_f = gt.copy()
    T = obs_f.shape[0]

    # Pick one of 4 fault modes weighted toward rare safety-critical faults
    r = float(rng.random())
    if r < 0.28:
        # Mode 0: Road-edge outward step jump (+0.35..+1.50 m)
        dur = int(rng.integers(6, 48))
        start = T - dur
        jump_m = float(rng.uniform(0.35, 1.50))
        if rng.random() < 0.5:
            obs_f[start:, OBS_IDX["left_edge_c0"]] += jump_m
        else:
            obs_f[start:, OBS_IDX["right_edge_c0"]] -= jump_m
        gt_f[12] = 1.0  # fault_outward_edge_jump
    elif r < 0.58:
        # Mode 2: Partial or full lane marking dropout with brief pre-drop conf fade
        dur = int(rng.integers(8, 60))
        start = T - dur
        fade_len = min(int(rng.integers(4, 14)), start)
        mode = float(rng.random())
        drop_left = mode < 0.65
        drop_right = mode >= 0.35
        if fade_len > 0:
            ramp = np.linspace(1.0, 0.15, fade_len, dtype=np.float32)
            if drop_left:
                obs_f[start - fade_len : start, OBS_IDX["left_conf"]] *= ramp
            if drop_right:
                obs_f[start - fade_len : start, OBS_IDX["right_conf"]] *= ramp
        if drop_left:
            obs_f[start:, OBS_IDX["left_c0"] : OBS_IDX["left_c3"] + 1] = 0.0
            obs_f[start:, OBS_IDX["left_conf"]] = 0.0
            obs_f[start:, OBS_IDX["left_status"]] = 2.0
        if drop_right:
            obs_f[start:, OBS_IDX["right_c0"] : OBS_IDX["right_c3"] + 1] = 0.0
            obs_f[start:, OBS_IDX["right_conf"]] = 0.0
            obs_f[start:, OBS_IDX["right_status"]] = 2.0
        if drop_left and drop_right:
            obs_f[start:, OBS_IDX["measured_lane_width"]] = 0.0
        gt_f[14] = 1.0  # fault_lane_loss
    elif r < 0.82:
        # Mode 3: Ghost snap (line jumps to shadow / tar-seam / adjacent line)
        dur = int(rng.integers(6, 40))
        start = T - dur
        sign = 1.0 if rng.random() < 0.5 else -1.0
        c0_jump = sign * float(rng.uniform(0.35, 1.25))
        c1_jump = sign * float(rng.uniform(0.015, 0.055))
        if rng.random() < 0.5:
            obs_f[start:, OBS_IDX["left_c0"]] += c0_jump
            obs_f[start:, OBS_IDX["left_c1"]] += c1_jump
            obs_f[start:, OBS_IDX["left_conf"]] = np.minimum(obs_f[start:, OBS_IDX["left_conf"]], 0.45)
        else:
            obs_f[start:, OBS_IDX["right_c0"]] += c0_jump
            obs_f[start:, OBS_IDX["right_c1"]] += c1_jump
            obs_f[start:, OBS_IDX["right_conf"]] = np.minimum(obs_f[start:, OBS_IDX["right_conf"]], 0.45)
        obs_f[start:, OBS_IDX["measured_lane_width"]] = np.clip(
            obs_f[start:, OBS_IDX["left_c0"]] - obs_f[start:, OBS_IDX["right_c0"]], 1.5, 9.5
        )
        gt_f[15] = 1.0  # fault_ghost_snap
    else:
        # Mode 1: Width anomaly / perception freeze (stale lane_age_s)
        dur = int(rng.integers(8, 36))
        start = T - dur
        if rng.random() < 0.5:
            # Freeze perception at start-1 and ramp lane_age_s
            ref_idx = max(start - 1, 0)
            obs_f[start:, :23] = obs_f[ref_idx, :23]
            obs_f[start:, OBS_IDX["lane_age_s"]] = np.arange(1, dur + 1, dtype=np.float32) * DT_S
        else:
            # False widening / narrowing drift
            drift = np.linspace(0.0, float(rng.uniform(0.6, 2.2)), dur, dtype=np.float32)
            if rng.random() < 0.5:
                obs_f[start:, OBS_IDX["left_c0"]] += drift
            else:
                obs_f[start:, OBS_IDX["right_c0"]] -= drift
            obs_f[start:, OBS_IDX["measured_lane_width"]] = np.clip(
                obs_f[start:, OBS_IDX["left_c0"]] - obs_f[start:, OBS_IDX["right_c0"]], 1.5, 9.5
            )
        gt_f[13] = 1.0  # fault_width_anomaly

    return obs_f, gt_f


def load_manifest_rows(manifest_path: Path, split: str) -> list[dict]:
    rows = []
    with manifest_path.open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["split"] == split and int(r["num_anchors"]) > 0:
                rows.append({
                    "hdf5_abs": r["hdf5_abs"],
                    "source": r["source"],
                    "source_id": SOURCE_TO_ID.get(r["source"], 0),
                    "num_anchors": int(r["num_anchors"]),
                })
    return rows


class BalancedSegmentIterableDataset(IterableDataset):
    """High-throughput balanced HDF5 streamer with segment-level caching & online fault injection."""

    def __init__(
        self,
        unified_root: Path = DEFAULT_DATA_ROOT / "unified_v2",
        split: str = "train",
        samples_per_epoch: int = 320_000,
        anchors_per_segment_visit: int = 32,
        shuffle_buffer_size: int = 2048,
        source_weights: dict[str, float] | None = None,
        fault_aug_prob: float = 0.35,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.unified_root = Path(unified_root)
        self.split = split
        self.samples_per_epoch = int(samples_per_epoch)
        self.anchors_per_visit = int(anchors_per_segment_visit)
        self.shuffle_buffer_size = int(shuffle_buffer_size)
        self.fault_aug_prob = float(fault_aug_prob)
        self.seed = int(seed)
        self.epoch = 0

        self.mean, self.std, self.clip_low, self.clip_high = load_normalization(
            self.unified_root / "normalization_v2.json"
        )
        rows = load_manifest_rows(self.unified_root / "manifest_v2.csv", split)
        self.by_source: dict[str, list[dict]] = {}
        for r in rows:
            self.by_source.setdefault(r["source"], []).append(r)

        default_w = {"nuplan": 0.42, "comma2k19": 0.28, "procedural_vn_40hz": 0.30}
        w_cfg = source_weights or default_w
        self.sources = [s for s in ("nuplan", "comma2k19", "procedural_vn_40hz") if s in self.by_source]
        raw_p = np.array([w_cfg.get(s, 0.33) for s in self.sources], dtype=np.float64)
        self.source_probs = raw_p / raw_p.sum()

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return self.samples_per_epoch

    def _sample_one_segment(self, rng: np.random.Generator) -> list[tuple]:
        src = str(rng.choice(self.sources, p=self.source_probs))
        seg_list = self.by_source[src]
        seg = seg_list[int(rng.integers(0, len(seg_list)))]
        src_id = seg["source_id"]

        try:
            with h5py.File(seg["hdf5_abs"], "r") as f:
                obs_all = f["obs"][:]         # [N, 31]
                obj_all = f["objects"][:]     # [N, 12, 9]
                gt_all = f["gt_clean"][:]     # [N, 19]
                anchors = f["anchors"][:]     # [M]
        except Exception:
            return []

        valid_anchors = anchors[anchors >= HISTORY_STEPS - 1]
        if len(valid_anchors) == 0:
            return []

        # Filter out rare lane-ID switch velocity/geometry spikes (>4m offset or >5m/s lat vel)
        gt_va = gt_all[valid_anchors]
        phys_ok = (
            (np.abs(gt_va[:, 0]) <= 3.5)
            & (np.abs(gt_va[:, 1]) <= 5.0)
            & (np.abs(gt_va[:, 3:8]).max(axis=1) <= 18.0)
        )
        valid_anchors = valid_anchors[phys_ok]
        if len(valid_anchors) == 0:
            return []

        # Stratified selection within segment: give 2x weight to hard buckets / non-zero faults
        gt_a = gt_all[valid_anchors]
        bucket_ids = gt_a[:, 18]
        has_fault = (gt_a[:, 12:17].sum(axis=1) > 0.5).astype(np.float64)
        weights = 1.0 + 1.5 * (bucket_ids != 0).astype(np.float64) + 2.0 * has_fault
        probs = weights / weights.sum()

        k = min(self.anchors_per_visit, len(valid_anchors))
        chosen = rng.choice(valid_anchors, size=k, replace=False, p=probs)

        out_items = []
        for idx in chosen:
            t0 = int(idx) - (HISTORY_STEPS - 1)
            t1 = int(idx) + 1
            obs_win = obs_all[t0:t1]
            obj_t = obj_all[int(idx)]
            gt_t = gt_all[int(idx)]

            obs_clean_norm = normalize_obs(obs_win, self.mean, self.std, self.clip_low, self.clip_high)

            # Online calibrated fault injection for Clean/Fault Consistency Loss
            do_aug = (rng.random() < self.fault_aug_prob) and (gt_t[12:17].sum() < 0.5)
            if do_aug:
                obs_f_raw, gt_f = inject_calibrated_fault(obs_win, gt_t, rng)
                obs_in_norm = normalize_obs(obs_f_raw, self.mean, self.std, self.clip_low, self.clip_high)
                has_aug = np.float32(1.0)
            else:
                obs_in_norm = obs_clean_norm
                gt_f = gt_t.astype(np.float32, copy=False)
                has_aug = np.float32(0.0)

            out_items.append((
                obs_in_norm,
                obs_clean_norm,
                obj_t.astype(np.float32, copy=False),
                gt_f.astype(np.float32, copy=False),
                has_aug,
                np.int64(src_id),
            ))
        return out_items

    def __iter__(self) -> Iterator[tuple]:
        wi = get_worker_info()
        if wi is None:
            worker_id, num_workers = 0, 1
        else:
            worker_id, num_workers = wi.id, wi.num_workers

        rng = np.random.default_rng(self.seed + self.epoch * 1009 + worker_id * 97)
        target = self.samples_per_epoch // num_workers + (1 if worker_id < (self.samples_per_epoch % num_workers) else 0)

        buf: list[tuple] = []
        yielded = 0
        while yielded < target:
            while len(buf) < self.shuffle_buffer_size and (yielded + len(buf)) < target:
                buf.extend(self._sample_one_segment(rng))
            if not buf:
                break
            pop_i = int(rng.integers(0, len(buf)))
            buf[pop_i], buf[-1] = buf[-1], buf[pop_i]
            yield buf.pop()
            yielded += 1


class EvalELKLKADataset(Dataset):
    """Deterministic balanced validation / test dataset pre-sampled in RAM for instant evaluation."""

    def __init__(
        self,
        unified_root: Path = DEFAULT_DATA_ROOT / "unified_v2",
        split: str = "val",
        max_samples_per_source: int = 8_000,
        seed: int = 12345,
    ) -> None:
        super().__init__()
        self.unified_root = Path(unified_root)
        self.split = split
        mean, std, clip_low, clip_high = load_normalization(self.unified_root / "normalization_v2.json")
        rows = load_manifest_rows(self.unified_root / "manifest_v2.csv", split)

        by_source: dict[str, list[dict]] = {}
        for r in rows:
            by_source.setdefault(r["source"], []).append(r)

        rng = np.random.default_rng(seed)
        obs_list, obj_list, gt_list, src_list = [], [], [], []

        for src in ("nuplan", "comma2k19", "procedural_vn_40hz"):
            segs = by_source.get(src, [])
            if not segs:
                continue
            src_id = SOURCE_TO_ID[src]
            # Shuffle segment order deterministically and take evenly spread anchors
            order = rng.permutation(len(segs))
            per_seg = max(4, int(np.ceil(max_samples_per_source / max(len(segs), 1))))
            collected = 0
            for idx_s in order:
                if collected >= max_samples_per_source:
                    break
                seg = segs[int(idx_s)]
                with h5py.File(seg["hdf5_abs"], "r") as f:
                    obs_all = f["obs"][:]
                    obj_all = f["objects"][:]
                    gt_all = f["gt_clean"][:]
                    anchors = f["anchors"][:]
                valid_a = anchors[anchors >= HISTORY_STEPS - 1]
                if len(valid_a) == 0:
                    continue
                gt_va = gt_all[valid_a]
                phys_ok = (
                    (np.abs(gt_va[:, 0]) <= 3.5)
                    & (np.abs(gt_va[:, 1]) <= 5.0)
                    & (np.abs(gt_va[:, 3:8]).max(axis=1) <= 18.0)
                )
                valid_a = valid_a[phys_ok]
                if len(valid_a) == 0:
                    continue
                k = min(per_seg, len(valid_a), max_samples_per_source - collected)
                pick = valid_a[np.linspace(0, len(valid_a) - 1, k, dtype=np.int64)]
                for a in pick:
                    a_i = int(a)
                    win = obs_all[a_i - (HISTORY_STEPS - 1) : a_i + 1]
                    obs_list.append(normalize_obs(win, mean, std, clip_low, clip_high))
                    obj_list.append(obj_all[a_i].astype(np.float32))
                    gt_list.append(gt_all[a_i].astype(np.float32))
                    src_list.append(src_id)
                collected += k

        self.obs = np.stack(obs_list, axis=0)          # [N, 80, 31]
        self.objects = np.stack(obj_list, axis=0)      # [N, 12, 9]
        self.gt = np.stack(gt_list, axis=0)            # [N, 19]
        self.source_id = np.asarray(src_list, dtype=np.int64)

    def __len__(self) -> int:
        return len(self.gt)

    def __getitem__(self, idx: int):
        return (
            torch.from_numpy(self.obs[idx]),
            torch.from_numpy(self.objects[idx]),
            torch.from_numpy(self.gt[idx]),
            torch.tensor(self.source_id[idx], dtype=torch.long),
        )
