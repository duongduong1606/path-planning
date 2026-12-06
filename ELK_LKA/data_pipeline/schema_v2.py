"""Canonical 40 Hz (T=80) HDF5 v2 data contract for Unified LKA/ELK.

Aligned 1-to-1 with `interfaces/pp_types.h`:
  - Planner & Chassis / Ego-motion rate : 40 Hz (dt = 0.025 s), history T = 80 (2.0 s)
  - Camera / Perception rate            : 20 Hz Zero-Order Hold (ZOH) + `lane_age_s`
  - Object Set Encoder                  : K = 12 priority-grouped objects (left / right / front)
  - Paired Clean GT & Fault Masks       : supports Clean/Fault Consistency Loss & Arbitration
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any

import h5py
import numpy as np

# ---------------------------------------------------------------------------
# Paths & Core Constants
# ---------------------------------------------------------------------------
DEFAULT_DATA_ROOT = Path(r"D:\Path_planning\ELK_LKA_data")
NUPLAN_RAW_ROOT = Path(r"D:\Path_planning\NN\data\nuplan")
COMMA2K19_RAW_ROOT = Path(r"D:\Path_planning\NN\data\comma2k19\extracted")
POLARRCNN_CACHE_ROOT = Path(r"C:\Users\PC\Path_planning\NN\data\lane_cache_polarrcnn_ft_e15")

SAMPLE_RATE_HZ: float = 40.0
DT_S: float = 1.0 / SAMPLE_RATE_HZ  # 0.025 s
PERCEPTION_RATE_HZ: float = 20.0
HISTORY_STEPS: int = 80  # 2.0 s @ 40 Hz
NUM_OBS_FEATURES: int = 31
MAX_OBJECTS: int = 12
OBJ_FEATURES: int = 9
CLEAN_CENTER_X_M = np.array([0.0, 10.0, 20.0, 35.0, 50.0], dtype=np.float32)

# Arbitration cut-off thresholds (agreed with user)
CUTOFF_ABS_D_M: float = 0.10
CUTOFF_ABS_VLAT_MPS: float = 0.15

# ---------------------------------------------------------------------------
# Observation Feature Layout (31 channels @ 40 Hz)
# ---------------------------------------------------------------------------
OBS_FEATURE_NAMES: tuple[str, ...] = (
    # 0..7: Left & Right ego-lane boundary cubics y(x) = c0 + c1*x + c2*x^2 + c3*x^3
    "left_c0", "left_c1", "left_c2", "left_c3",
    "right_c0", "right_c1", "right_c2", "right_c3",
    # 8..13: Lane confidence, status (0=MEASURED,1=PREDICTED,2=LOST), type (0=DASH,1=SOLID,2=DBL,3=UNK)
    "left_conf", "right_conf",
    "left_status", "right_status",
    "left_type", "right_type",
    # 14..21: Left & Right Road Edges (pp_road_edge_t: c0, c1, c2, conf)
    "left_edge_c0", "left_edge_c1", "left_edge_c2", "left_edge_conf",
    "right_edge_c0", "right_edge_c1", "right_edge_c2", "right_edge_conf",
    # 22..23: Measured lane width & perception age (seconds since last 20Hz update)
    "measured_lane_width", "lane_age_s",
    # 24..26: Ego-motion delta over previous 25 ms tick (pp_ego_motion_response_t)
    "ego_dx", "ego_dy", "ego_dyaw",
    # 27..30: Chassis signals (40 Hz)
    "speed_mps", "yaw_rate_rps", "lat_accel_mps2", "steering_wheel_angle_rad",
)
assert len(OBS_FEATURE_NAMES) == NUM_OBS_FEATURES

OBS_IDX = {name: i for i, name in enumerate(OBS_FEATURE_NAMES)}

# Physical clip bounds for normalization stability
OBS_CLIP_LOW = np.array([
    -6.0, -0.5, -0.04, -0.002,   # left_c0..c3
    -6.0, -0.5, -0.04, -0.002,   # right_c0..c3
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    -10.0, -0.5, -0.04, 0.0,     # left_edge
    -10.0, -0.5, -0.04, 0.0,     # right_edge
    1.5, 0.0,                    # measured_lane_width, lane_age_s
    -0.2, -0.5, -0.15,           # ego_dx, ego_dy, ego_dyaw (per 25ms)
    0.0, -1.5, -8.0, -10.0,      # speed, yaw_rate, lat_accel, steer_wheel
], dtype=np.float32)

OBS_CLIP_HIGH = np.array([
    6.0, 0.5, 0.04, 0.002,
    6.0, 0.5, 0.04, 0.002,
    1.0, 1.0, 2.0, 2.0, 3.0, 3.0,
    10.0, 0.5, 0.04, 1.0,
    10.0, 0.5, 0.04, 1.0,
    10.0, 0.5,
    1.5, 0.5, 0.15,
    45.0, 1.5, 8.0, 10.0,
], dtype=np.float32)

# ---------------------------------------------------------------------------
# Object Layout (K=12, F=9): 4 Left + 4 Right + 4 Front/Oncoming
# ---------------------------------------------------------------------------
OBJ_FEATURE_NAMES: tuple[str, ...] = (
    "x_m", "y_m", "vx_rel_mps", "vy_rel_mps",
    "length_m", "width_m", "heading_rad", "class_id", "valid",
)
assert len(OBJ_FEATURE_NAMES) == OBJ_FEATURES

OBJ_CLASS_NONE = 0
OBJ_CLASS_CAR = 1
OBJ_CLASS_TRUCK_BUS = 2
OBJ_CLASS_MOTO_BIKE = 3
OBJ_CLASS_PEDESTRIAN = 4
OBJ_CLASS_BARRIER_CONE = 5

# ---------------------------------------------------------------------------
# Ground-Truth Clean Labels & Fault Flags
# ---------------------------------------------------------------------------
FAULT_FLAG_NAMES: tuple[str, ...] = (
    "outward_edge_jump",      # 0: Road edge suddenly jumps outward (+0.3..+1.5m)
    "width_anomaly",          # 1: Abnormal / rapidly changing lane width
    "lane_loss",              # 2: Partial or full lane marking dropout
    "ghost_snap",             # 3: Line snaps to shadow/tar-seam/adjacent line
    "ramp_split_or_toll",     # 4: Highway exit/merge gore split or toll fan-out
)
NUM_FAULT_FLAGS = len(FAULT_FLAG_NAMES)

SCENARIO_BUCKETS: dict[str, int] = {
    "clean_cruise": 0,
    "departure_recovery": 1,
    "sharp_curve_sbend": 2,
    "width_change_ramp_toll": 3,
    "lane_loss_ghost": 4,
    "road_edge_jump": 5,
    "mixed_motorbike_squeeze": 6,
}

# Ground-truth packed vector (19 floats per sample) for fast HDF5 I/O:
#  0: d_center_true        [m] (ego lateral offset from true centerline, left-positive)
#  1: v_lat_true           [m/s] (ego lateral velocity w.r.t. true lane, left-positive)
#  2: psi_lane_true        [rad] (ego heading error w.r.t. true lane tangent)
#  3..7: clean_center_y    [m] at x = [0, 10, 20, 35, 50] m in ego frame
#  8: clean_lane_width     [m]
#  9: safe_d_min           [m] (rightmost safe ego center offset)
# 10: safe_d_max           [m] (leftmost safe ego center offset)
# 11: yaw_bias_true        [rad/s]
# 12..16: fault_flags[5]   (0.0 or 1.0)
# 17: in_cutoff_zone       (1.0 if |d| < 0.10 and |v_lat| < 0.15 else 0.0)
# 18: scenario_bucket_id   (float-encoded int from SCENARIO_BUCKETS)
GT_FEATURE_NAMES: tuple[str, ...] = (
    "d_center_true", "v_lat_true", "psi_lane_true",
    "clean_center_y0", "clean_center_y10", "clean_center_y20", "clean_center_y35", "clean_center_y50",
    "clean_lane_width", "safe_d_min", "safe_d_max", "yaw_bias_true",
    "fault_outward_edge_jump", "fault_width_anomaly", "fault_lane_loss",
    "fault_ghost_snap", "fault_ramp_split_or_toll",
    "in_cutoff_zone", "scenario_bucket_id",
)
NUM_GT_FEATURES = len(GT_FEATURE_NAMES)
GT_IDX = {name: i for i, name in enumerate(GT_FEATURE_NAMES)}


# ---------------------------------------------------------------------------
# Priority-Grouped Object Packing (K=12: 4 Left + 4 Right + 4 Front)
# ---------------------------------------------------------------------------
def pack_objects_grouped(
    raw_objects: list[dict[str, float]] | np.ndarray,
    ego_lane_center_y: float = 0.0,
) -> np.ndarray:
    """Pack arbitrary list of ego-frame objects into [12, 9] grouped tensor.

    Slots 0..3 : 4 closest/most-threatening LEFT-side objects (y > center + 0.6 m)
    Slots 4..7 : 4 closest/most-threatening RIGHT-side objects (y < center - 0.6 m)
    Slots 8..11: 4 closest IN-LANE / FRONT / ONCOMING objects (|y - center| <= 0.6 m or head-on)

    Within each group, heavy vehicles (car/truck) and motorbikes share slots fairly:
    threat score prioritizes small longitudinal+lateral distance while guaranteeing
    that at least 1 heavy vehicle (if present) is never starved out by a motorbike cluster.
    """
    out = np.zeros((MAX_OBJECTS, OBJ_FEATURES), dtype=np.float32)
    if raw_objects is None or len(raw_objects) == 0:
        return out

    left_cand: list[tuple[float, int, np.ndarray]] = []
    right_cand: list[tuple[float, int, np.ndarray]] = []
    front_cand: list[tuple[float, int, np.ndarray]] = []

    for obj in raw_objects:
        if isinstance(obj, dict):
            x = float(obj["x"])
            y = float(obj["y"])
            vx = float(obj.get("vx_rel", 0.0))
            vy = float(obj.get("vy_rel", 0.0))
            length = float(obj.get("length", 4.5))
            width = float(obj.get("width", 1.85))
            heading = float(obj.get("heading", 0.0))
            cls_id = int(obj.get("class_id", OBJ_CLASS_CAR))
            valid = float(obj.get("valid", 1.0))
        else:
            if len(obj) < 9 or float(obj[8]) < 0.5:
                continue
            x, y, vx, vy, length, width, heading = (float(obj[i]) for i in range(7))
            cls_id = int(round(float(obj[7])))
            valid = float(obj[8])

        if valid < 0.5 or x < -25.0 or x > 70.0 or abs(y) > 10.0:
            continue

        dy = y - ego_lane_center_y
        # Threat distance: lateral closeness weighted 3x more than longitudinal
        score = abs(x) * 0.35 + abs(dy) * 3.0
        # Approaching / oncoming objects get urgency boost
        if x > 0.0 and vx < -2.0:
            score *= 0.75
        elif x < 0.0 and vx > 2.0:
            score *= 0.80

        vec = np.array([
            np.clip(x, -30.0, 80.0),
            np.clip(y, -12.0, 12.0),
            np.clip(vx, -50.0, 50.0),
            np.clip(vy, -15.0, 15.0),
            np.clip(length, 0.3, 25.0),
            np.clip(width, 0.3, 4.0),
            np.clip(heading, -np.pi, np.pi),
            float(cls_id),
            1.0,
        ], dtype=np.float32)

        if abs(dy) <= 0.85 and x > -5.0:
            front_cand.append((score, cls_id, vec))
        elif dy > 0.0:
            left_cand.append((score, cls_id, vec))
        else:
            right_cand.append((score, cls_id, vec))

    def _select_4(cands: list[tuple[float, int, np.ndarray]]) -> list[np.ndarray]:
        if not cands:
            return []
        cands.sort(key=lambda t: t[0])
        if len(cands) <= 4:
            return [c[2] for c in cands]
        # Guarantee at least 1 car/truck/barrier if present, even if 4 motorbikes are closer
        chosen = cands[:4]
        heavy_types = {OBJ_CLASS_CAR, OBJ_CLASS_TRUCK_BUS, OBJ_CLASS_BARRIER_CONE}
        if not any(c[1] in heavy_types for c in chosen):
            for c in cands[4:]:
                if c[1] in heavy_types:
                    chosen[3] = c
                    break
        return [c[2] for c in chosen]

    for idx, vec in enumerate(_select_4(left_cand)):
        out[idx] = vec
    for idx, vec in enumerate(_select_4(right_cand)):
        out[4 + idx] = vec
    for idx, vec in enumerate(_select_4(front_cand)):
        out[8 + idx] = vec
    return out


# ---------------------------------------------------------------------------
# 20 Hz Perception -> 40 Hz ZOH Helper
# ---------------------------------------------------------------------------
def upsample_perception_20hz_to_40hz_zoh(
    perc_20hz: np.ndarray,
    start_phase: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert a [N, ...] 20 Hz perception sequence to [2*N, ...] 40 Hz using realistic ZOH.

    Returns:
      perc_40hz : [2*N, ...] where each 20 Hz frame is held for 2 ticks (0 ms, 25 ms)
      lane_age_s: [2*N] float32 array alternating [0.000, 0.025, 0.000, 0.025, ...]
                  (shifted by `start_phase` in {0, 1} for phase randomization).
    """
    n = len(perc_20hz)
    perc_40 = np.repeat(perc_20hz, 2, axis=0)
    age = np.tile(np.array([0.0, DT_S], dtype=np.float32), n)
    if start_phase == 1 and len(perc_40) > 1:
        perc_40 = np.concatenate([perc_40[:1], perc_40[:-1]], axis=0)
        age = np.tile(np.array([DT_S, 0.0], dtype=np.float32), n)
    return perc_40, age


# ---------------------------------------------------------------------------
# HDF5 v2 Segment Writer / Reader
# ---------------------------------------------------------------------------
def write_segment_h5(
    path: Path,
    obs_seq: np.ndarray,
    objects: np.ndarray,
    gt_clean: np.ndarray,
    anchors: np.ndarray,
    meta: dict[str, Any],
) -> None:
    """Write one 40 Hz segment to compressed HDF5 v2."""
    path.parent.mkdir(parents=True, exist_ok=True)
    assert obs_seq.ndim == 2 and obs_seq.shape[1] == NUM_OBS_FEATURES, f"Bad obs shape {obs_seq.shape}"
    assert objects.ndim == 3 and objects.shape[1:] == (MAX_OBJECTS, OBJ_FEATURES), f"Bad obj shape {objects.shape}"
    assert gt_clean.ndim == 2 and gt_clean.shape[1] == NUM_GT_FEATURES, f"Bad gt shape {gt_clean.shape}"
    assert len(obs_seq) == len(objects) == len(gt_clean)

    with h5py.File(path, "w") as f:
        f.create_dataset("obs", data=obs_seq.astype(np.float32), compression="gzip", compression_opts=4)
        f.create_dataset("objects", data=objects.astype(np.float32), compression="gzip", compression_opts=4)
        f.create_dataset("gt_clean", data=gt_clean.astype(np.float32), compression="gzip", compression_opts=4)
        f.create_dataset("anchors", data=anchors.astype(np.int32))
        f.attrs["schema_version"] = "elk_lka_v2_40hz_t80"
        f.attrs["sample_rate_hz"] = SAMPLE_RATE_HZ
        f.attrs["history_steps"] = HISTORY_STEPS
        for k, v in meta.items():
            f.attrs[k] = v


@dataclass(frozen=True)
class DataPipelineConfig:
    data_root: str = str(DEFAULT_DATA_ROOT)
    sample_rate_hz: float = SAMPLE_RATE_HZ
    history_steps: int = HISTORY_STEPS
    num_obs_features: int = NUM_OBS_FEATURES
    max_objects: int = MAX_OBJECTS
    obj_features: int = OBJ_FEATURES
    cutoff_abs_d_m: float = CUTOFF_ABS_D_M
    cutoff_abs_vlat_mps: float = CUTOFF_ABS_VLAT_MPS
    crawler_target_images: int = 1000
    seed: int = 2026

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")
