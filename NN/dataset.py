"""Windowed HDF5 dataset with train-only normalization."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


CONTEXT_CLIP_LOW = np.array([-1.0, -1.5, 0.0, 0.0], dtype=np.float32)
CONTEXT_CLIP_HIGH = np.array([1.0, 1.5, 5.0, 5.0], dtype=np.float32)
CONTEXT_MEAN = np.array([0.0, 0.0, 5.0, 5.0], dtype=np.float32)
CONTEXT_STD = np.array([1.0, 0.5, 2.0, 2.0], dtype=np.float32)
WP4_TIMES = np.array([0.5, 1.0, 1.5, 2.0], dtype=np.float32)
WP4_QUAD_FRAC = (WP4_TIMES / 2.5) ** 2


def reconstruct_wp4_from_kinematics(features: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """Reconstruct intermediate ego-frame waypoints [y(0.5), y(1.0), y(1.5), y(2.0)] for segments without future_y.

    Integrates driven (v, yaw_rate) at 20 Hz over 50 steps and applies smooth quadratic
    endpoint matching so y(2.5) matches targets[:, 0] exactly while preserving curve shape.
    """
    n = len(features)
    wp4 = np.zeros((n, 4), dtype=np.float32)
    if n < 51:
        return wp4
    v = np.clip(features[:, 10].astype(np.float64), 0.0, 60.0)
    r = np.clip(features[:, 11].astype(np.float64), -1.5, 1.5)
    dt = 0.05
    m = n - 50
    psi = np.zeros(m, dtype=np.float64)
    y = np.zeros(m, dtype=np.float64)
    for step in range(50):
        rk = r[step : step + m]
        vk = v[step : step + m]
        psi_mid = psi + 0.5 * rk * dt
        y = y + vk * np.sin(psi_mid) * dt
        psi = psi + rk * dt
        if step == 9:
            wp4[:m, 0] = y.astype(np.float32)
        elif step == 19:
            wp4[:m, 1] = y.astype(np.float32)
        elif step == 29:
            wp4[:m, 2] = y.astype(np.float32)
        elif step == 39:
            wp4[:m, 3] = y.astype(np.float32)
    # Smooth quadratic endpoint correction so reconstructed trajectory matches target y_T at t=2.5 s
    y_err = (targets[:m, 0].astype(np.float64) - y).astype(np.float32)
    wp4[:m] += y_err[:, None] * WP4_QUAD_FRAC[None, :]
    # Fallback for final 50 frames (rarely anchored)
    if m < n:
        wp4[m:] = targets[m:, 0:1] * WP4_QUAD_FRAC[None, :]
    return wp4


def infer_comma_context(features: np.ndarray, targets: np.ndarray, horizon_s: float = 2.5) -> np.ndarray:
    """Derive 4 context channels [intent, offset, left_clear, right_clear] for comma2k19 segments."""
    n = len(features)
    ctx = np.zeros((n, 4), dtype=np.float32)
    ctx[:, 2] = 5.0
    ctx[:, 3] = 5.0
    speed = np.clip(features[:, 10], 0.0, 60.0)
    x = np.clip(speed * horizon_s, 5.0, 60.0)
    left_y = features[:, 0] + x * (features[:, 1] + x * (features[:, 2] + x * features[:, 3]))
    right_y = features[:, 4] + x * (features[:, 5] + x * (features[:, 6] + x * features[:, 7]))
    y_T = targets[:, 0]
    valid = np.isfinite(y_T) & np.isfinite(left_y) & np.isfinite(right_y) & (left_y > right_y + 1.5)
    left_cross = valid & (features[:, 8] >= 0.3) & (y_T > left_y - 0.10)
    right_cross = valid & (features[:, 9] >= 0.3) & (y_T < right_y + 0.10)
    ctx[left_cross, 0] = 1.0
    ctx[right_cross, 0] = -1.0
    return ctx


def mirror_window(
    values: np.ndarray,
    target: np.ndarray,
    teacher_target: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Left-right mirror a raw [T, 16|20] window and y-left terminal targets."""
    v = np.array(values, dtype=np.float32, copy=True)
    # Swap left/right cubic coefficients (cols 0..3 <-> 4..7) and negate y-axis
    left_poly = v[:, 0:4].copy()
    v[:, 0:4] = -v[:, 4:8]
    v[:, 4:8] = -left_poly
    # Swap left/right confidences (cols 8 <-> 9)
    v[:, [8, 9]] = v[:, [9, 8]]
    # Negate yaw_rate (11), lateral_accel (12), steering_angle (13), steering_rate (14)
    v[:, 11:15] = -v[:, 11:15]
    if v.shape[1] >= 20:
        # Negate maneuver_intent (16) and target_offset_m (17); swap clearances (18 <-> 19)
        v[:, 16:18] = -v[:, 16:18]
        v[:, [18, 19]] = v[:, [19, 18]]

    t = -np.asarray(target, dtype=np.float32)
    tt = -np.asarray(teacher_target, dtype=np.float32) if teacher_target is not None else None
    return v, t, tt


def perturb_window(
    values: np.ndarray,
    target: np.ndarray,
    delta_y: float,
    delta_yaw: float,
    horizon_s: float = 2.5,
    teacher_target: np.ndarray | None = None,
    teacher_valid: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Apply ego lateral/heading perturbation and adjust recovery terminal targets."""
    v = np.array(values, dtype=np.float32, copy=True)
    v[:, 0] -= np.float32(delta_y)
    v[:, 4] -= np.float32(delta_y)
    v[:, 1] -= np.float32(delta_yaw)
    v[:, 5] -= np.float32(delta_yaw)

    speed = float(max(abs(v[-1, 10]), 1.0))
    x_T = speed * float(horizon_s)

    t = np.array(target, dtype=np.float32, copy=True)
    t[0] -= np.float32(delta_y + delta_yaw * x_T)
    t[1] -= np.float32(speed * delta_yaw)

    tt = None
    if teacher_target is not None:
        tt = np.array(teacher_target, dtype=np.float32, copy=True)
        if teacher_valid:
            tt[0] -= np.float32(delta_y + delta_yaw * x_T)
            tt[1] -= np.float32(speed * delta_yaw)
    return v, t, tt


def curvature_sample_weights(
    curvatures: np.ndarray,
    boost: float = 3.0,
    threshold: float = 0.0005,
    max_weight: float = 5.0,
) -> np.ndarray:
    """Compute per-window sampling weights emphasizing curved segments."""
    if boost <= 0.0 or len(curvatures) == 0:
        return np.ones(len(curvatures), dtype=np.float64)
    ratio = np.abs(np.asarray(curvatures, dtype=np.float64)) / max(threshold, 1e-6)
    weights = 1.0 + boost * ratio
    return np.clip(weights, 1.0, max_weight)


def augment_objects_perception_noise(
    objs: np.ndarray,
    values: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate realistic production L2 Camera + Radar object-list perception noise.

    objs layout (4, 7):
      [x/30, y/5, vx_rel/15, vy_rel/5, length/10, width/3, valid]
    """
    o = np.array(objs, dtype=np.float32, copy=True)
    v = values
    # 5% complete object-list dropout (CAN timeout / perception fallback)
    if rng.random() < 0.05:
        o[:] = 0.0
        if v.shape[1] >= 20:
            v = np.array(v, dtype=np.float32, copy=True)
            v[:, 18:20] = 5.0
        return o, v

    any_valid = False
    for k in range(o.shape[0]):
        if o[k, 6] <= 0.5:
            continue
        # 12% per-track temporary dropout / occlusion
        if rng.random() < 0.12:
            o[k, :] = 0.0
            continue
        any_valid = True
        x_m = float(o[k, 0]) * 30.0
        y_m = float(o[k, 1]) * 5.0
        vx_m = float(o[k, 2]) * 15.0
        vy_m = float(o[k, 3]) * 5.0
        len_m = float(o[k, 4]) * 10.0
        wid_m = float(o[k, 5]) * 3.0

        # Range-dependent Camera+Radar position & velocity noise
        ax = abs(x_m)
        x_m += float(rng.normal(0.0, 0.25 + 0.015 * ax))
        y_m += float(rng.normal(0.0, 0.12 + 0.008 * ax))
        vx_m += float(rng.normal(0.0, 0.30))
        vy_m += float(rng.normal(0.0, 0.35))
        wid_m = max(0.5, wid_m + float(rng.normal(0.0, 0.18)))

        # Rear-view occlusion: front camera cannot measure exact length of distant leading vehicles
        if x_m > 12.0 and rng.random() < 0.60:
            len_m = float(rng.normal(4.6, 0.4)) if len_m < 7.0 else float(rng.normal(10.5, 1.5))
        else:
            len_m += float(rng.normal(0.0, 0.50))
        len_m = max(1.0, len_m)

        o[k, 0] = np.float32(np.clip(x_m / 30.0, -2.0, 2.5))
        o[k, 1] = np.float32(np.clip(y_m / 5.0, -2.5, 2.5))
        o[k, 2] = np.float32(np.clip(vx_m / 15.0, -3.0, 3.0))
        o[k, 3] = np.float32(np.clip(vy_m / 5.0, -2.5, 2.5))
        o[k, 4] = np.float32(np.clip(len_m / 10.0, 0.0, 2.5))
        o[k, 5] = np.float32(np.clip(wid_m / 3.0, 0.0, 2.0))

    if any_valid and v.shape[1] >= 20:
        v = np.array(v, dtype=np.float32, copy=True)
        for col in (18, 19):
            active = v[:, col] < 4.95
            if np.any(active):
                noise = float(rng.normal(0.0, 0.15))
                v[active, col] = np.clip(v[active, col] + noise, 0.0, 5.0)
    return o, v


class HDF5WindowDataset(Dataset):
    def __init__(
        self, root: Path, split: str, manual_only: bool | None = None,
        teacher_root: Path | None = None,
        extra_roots: list[Path] | None = None,
        use_context: bool = False,
        mirror_prob: float = 0.0,
        perturb_prob: float = 0.0,
        perturb_lat_std_m: float = 0.35,
        perturb_yaw_std_rad: float = 0.015,
        fault_prob: float = 0.0,
        obj_noise_prob: float = 0.0,
        fault_on_extra: bool = False,
        cache_in_memory: bool = True,
        seed: int = 2026,
    ) -> None:
        try:
            import h5py  # noqa: F401
        except ImportError as error:
            raise RuntimeError("h5py is required") from error
        self.root = Path(root)
        self.use_context = bool(use_context)
        self.mirror_prob = float(mirror_prob)
        self.perturb_prob = float(perturb_prob)
        self.perturb_lat_std_m = float(perturb_lat_std_m)
        self.perturb_yaw_std_rad = float(perturb_yaw_std_rad)
        self.fault_prob = float(fault_prob)
        self.obj_noise_prob = float(obj_noise_prob)
        self.fault_on_extra = bool(fault_on_extra)
        self.cache_in_memory = bool(cache_in_memory)
        self._rng = np.random.default_rng(seed)

        normalization = json.loads((self.root / "normalization.json").read_text())
        self.low = np.asarray(normalization["clip_low"], np.float32)
        self.high = np.asarray(normalization["clip_high"], np.float32)
        self.mean = np.asarray(normalization["mean"], np.float32)
        self.std = np.asarray(normalization["std"], np.float32)
        if self.use_context:
            self.low = np.concatenate([self.low, CONTEXT_CLIP_LOW])
            self.high = np.concatenate([self.high, CONTEXT_CLIP_HIGH])
            self.mean = np.concatenate([self.mean, CONTEXT_MEAN])
            self.std = np.concatenate([self.std, CONTEXT_STD])
        self.history_steps = 40
        self.index: list[tuple[Path, int, str]] = []
        self._segments: dict[str, tuple[np.ndarray, np.ndarray, str, np.ndarray | None]] = {}
        self.teacher: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        curv_list: list[np.ndarray] = []
        offset_list: list[np.ndarray] = []
        extra_flags: list[np.ndarray] = []
        source_id_list: list[np.ndarray] = []
        import h5py

        def _load_root(base_root: Path, is_extra: bool, source_id: int) -> None:
            with (base_root / "manifest.csv").open(newline="", encoding="utf-8") as stream:
                root_rows = [row for row in csv.DictReader(stream) if row["split"] == split]
            if not root_rows and not is_extra:
                raise ValueError(f"no segments for split {split!r}")
            for row in root_rows:
                path = base_root / row["hdf5"]
                key = f"{f'extra{source_id}::' if is_extra else ''}{row['hdf5']}"
                with h5py.File(path, "r") as file:
                    if manual_only is True:
                        anchors = file["manual_window_anchors"][:]
                    else:
                        anchors = file["window_anchors"][:]
                    feats = file["features"][:].astype(np.float32, copy=False)
                    targs = file["target"][:].astype(np.float32, copy=False)
                    if self.use_context:
                        if "context" in file:
                            ctx = file["context"][:].astype(np.float32, copy=False)
                        else:
                            ctx = infer_comma_context(feats, targs)
                        feats = np.concatenate([feats, ctx], axis=1)
                    if len(anchors):
                        curv_list.append(0.5 * (feats[anchors, 2] + feats[anchors, 6]))
                        if feats.shape[1] >= 18:
                            offset_list.append(np.abs(feats[anchors, 17]))
                        else:
                            offset_list.append(np.zeros(len(anchors), dtype=np.float32))
                        extra_flags.append(np.full(len(anchors), is_extra, dtype=bool))
                        source_id_list.append(np.full(len(anchors), source_id, dtype=np.int32))
                    objs = file["objects"][:].astype(np.float32, copy=False) if "objects" in file else None
                    if "wp4" in file and file["wp4"].shape[1] == 4:
                        wp4_seg = file["wp4"][:].astype(np.float32, copy=False)
                    elif "future_y" in file and file["future_y"].shape[1] >= 41:
                        wp4_seg = file["future_y"][:, [10, 20, 30, 40]].astype(np.float32, copy=False)
                    else:
                        wp4_seg = reconstruct_wp4_from_kinematics(feats, targs)
                    if self.cache_in_memory:
                        self._segments[key] = (
                            feats,
                            targs,
                            str(file.attrs["route"]),
                            objs,
                            wp4_seg,
                        )
                self.index.extend((path, int(anchor), key) for anchor in anchors)
                if not is_extra and teacher_root is not None:
                    cache = (Path(teacher_root) / Path(row["hdf5"])).with_suffix(".npz")
                    if cache.exists():
                        with np.load(cache, allow_pickle=False) as values:
                            # Retain only the compact terminal teacher contract in
                            # worker memory. It may come from Openpilot or an
                            # offline constrained Frenet expert.
                            self.teacher[key] = (
                                values["target"].astype(np.float32),
                                values["target_std"].astype(np.float32),
                                values["valid"].astype(bool),
                            )

        _load_root(self.root, is_extra=False, source_id=0)
        for idx_extra, extra_root in enumerate(extra_roots or [], start=1):
            _load_root(Path(extra_root), is_extra=True, source_id=idx_extra)
        self.curvatures = np.concatenate(curv_list).astype(np.float32) if curv_list else np.empty(0, np.float32)
        self.target_offsets = np.concatenate(offset_list).astype(np.float32) if offset_list else np.empty(0, np.float32)
        self.is_extra = np.concatenate(extra_flags) if extra_flags else np.empty(0, dtype=bool)
        self.source_ids = np.concatenate(source_id_list) if source_id_list else np.empty(0, dtype=np.int32)

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, item: int) -> tuple[torch.Tensor, torch.Tensor, dict]:
        path, anchor, key = self.index[item]
        if key in self._segments:
            feats, targets, route, seg_objs, seg_wp4 = self._segments[key]
            values = feats[anchor - self.history_steps + 1 : anchor + 1]
            target = targets[anchor]
            objs = np.array(seg_objs[anchor], dtype=np.float32, copy=True) if seg_objs is not None else np.zeros((4, 7), dtype=np.float32)
            wp4 = np.array(seg_wp4[anchor], dtype=np.float32, copy=True)
        else:
            import h5py
            with h5py.File(path, "r") as file:
                values = file["features"][anchor - self.history_steps + 1 : anchor + 1]
                target = file["target"][anchor]
                route = str(file.attrs["route"])
                objs = np.array(file["objects"][anchor], dtype=np.float32, copy=True) if "objects" in file else np.zeros((4, 7), dtype=np.float32)
                if "wp4" in file and file["wp4"].shape[1] == 4:
                    wp4 = np.array(file["wp4"][anchor], dtype=np.float32, copy=True)
                elif "future_y" in file and file["future_y"].shape[1] >= 41:
                    wp4 = np.array(file["future_y"][anchor, [10, 20, 30, 40]], dtype=np.float32, copy=True)
                else:
                    wp4 = np.asarray(target[0], dtype=np.float32) * WP4_QUAD_FRAC
        metadata: dict = {"hdf5": key, "anchor": anchor, "route": route}
        if key in self.teacher and anchor < len(self.teacher[key][0]):
            teacher_target, teacher_std, teacher_valid = self.teacher[key]
            t_target = teacher_target[anchor]
            t_std = teacher_std[anchor]
            t_valid = bool(teacher_valid[anchor])
        else:
            t_target = np.zeros(3, np.float32)
            t_std = np.ones(3, np.float32)
            t_valid = False

        if self.mirror_prob > 0.0 and self._rng.random() < self.mirror_prob:
            values, target, t_target_m = mirror_window(values, target, t_target)
            t_target = t_target_m if t_target_m is not None else t_target
            objs[:, 1] = -objs[:, 1]
            objs[:, 3] = -objs[:, 3]
            wp4 = -wp4

        if self.perturb_prob > 0.0 and self._rng.random() < self.perturb_prob:
            dy = float(np.clip(self._rng.normal(0.0, self.perturb_lat_std_m), -0.8, 0.8))
            dyaw = float(np.clip(self._rng.normal(0.0, self.perturb_yaw_std_rad), -0.03, 0.03))
            spd = float(max(abs(values[-1, 10]), 1.0))
            values, target, t_target_p = perturb_window(
                values, target, dy, dyaw, horizon_s=2.5,
                teacher_target=t_target, teacher_valid=t_valid,
            )
            t_target = t_target_p if t_target_p is not None else t_target
            wp4 = wp4 - (np.float32(dy) + np.float32(dyaw * spd) * WP4_TIMES)

        # Snapshot clean final-step physical features before sensor-fault injection
        clean_current = np.array(values[-1], dtype=np.float32, copy=True)
        fault_label = 0.0
        yaw_bias_label = 0.0
        is_extra_sample = key.startswith("extra")
        if (self.fault_on_extra or not is_extra_sample) and self.fault_prob > 0.0 and self._rng.random() < self.fault_prob:
            from physics_closed_loop import inject_sensor_faults
            values, fault_label, yaw_bias_label, _ = inject_sensor_faults(values, self._rng)

        if self.obj_noise_prob > 0.0 and self._rng.random() < self.obj_noise_prob:
            objs, values = augment_objects_perception_noise(objs, values, self._rng)

        metadata["teacher_target"] = np.asarray(t_target, np.float32)
        metadata["teacher_std"] = np.asarray(t_std, np.float32)
        metadata["teacher_valid"] = t_valid
        metadata["clean_current"] = clean_current
        metadata["objects"] = objs
        metadata["wp4"] = np.asarray(wp4, np.float32)
        metadata["fault_label"] = np.float32(fault_label)
        metadata["yaw_bias_label"] = np.float32(yaw_bias_label)
        values = (np.clip(values, self.low, self.high) - self.mean) / self.std
        return torch.from_numpy(np.asarray(values, np.float32)), torch.from_numpy(np.asarray(target, np.float32)), metadata


def choose_training_policy(root: Path, threshold: float = 0.80) -> str:
    """Choose manual-only or all-then-manual without mislabeling unknown control."""
    import h5py
    all_count = manual_count = 0
    with (Path(root) / "manifest.csv").open(newline="", encoding="utf-8") as stream:
        rows = [row for row in csv.DictReader(stream) if row["split"] == "train"]
    for row in rows:
        with h5py.File(Path(root) / row["hdf5"], "r") as file:
            all_count += len(file["window_anchors"])
            manual_count += len(file["manual_window_anchors"])
    fraction = manual_count / max(all_count, 1)
    if fraction >= threshold:
        return "manual_only"
    if manual_count:
        return "pretrain_all_then_finetune_manual"
    return "pretrain_all_manual_unavailable"

