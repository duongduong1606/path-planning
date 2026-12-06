"""Canonical 40 Hz (T=80) HDF5 data contract for HWA (LCC) Holistic Neural + CILQR Planner.

Aligned 1-to-1 with `interfaces/pp_types.h`:
  - Planner & Chassis / Ego-motion rate : 40 Hz (dt = 0.025 s), history T = 80 (2.0 s)
  - Camera / Perception rate            : 20 Hz Zero-Order Hold (ZOH) + `lane_age_s`
  - Role-Tagged Priority Objects        : K = 12 (4 Left, 4 Right, Slot 8 = ACC Target, 3 Front)
    -> Slicing `objects[t-79:t+1, 8, :]` gives a zero-extra-byte 2.0 s ACC breadcrumb history!
  - Multi-Task Ground Truth             : 5 waypoints + terminal derivatives, clean centerline,
    LCC mode & offset targets, 6-entry / 6-maintain Lead-Follow labels, and 6 anomaly flags.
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
DEFAULT_DATA_ROOT = Path(r"D:\Path_planning\HWA_data")
NUPLAN_RAW_ROOT = Path(r"D:\Path_planning\NN\data\nuplan")
COMMA2K19_PROCESSED_ROOT = Path(r"C:\Users\PC\Path_planning\NN\data\processed")
POLARRCNN_CACHE_ROOT = Path(r"C:\Users\PC\Path_planning\NN\data\lane_cache_polarrcnn_ft_e15")

SCHEMA_VERSION: str = "hwa_lcc_v1_40hz_t80"
SAMPLE_RATE_HZ: float = 40.0
DT_S: float = 1.0 / SAMPLE_RATE_HZ  # 0.025 s
PERCEPTION_RATE_HZ: float = 20.0
HISTORY_STEPS: int = 80  # 2.0 s @ 40 Hz
HORIZON_S: float = 2.5
WP5_TIMES = np.array([0.5, 1.0, 1.5, 2.0, 2.5], dtype=np.float32)
CLEAN_CENTER_X_M = np.array([0.0, 10.0, 20.0, 35.0, 50.0], dtype=np.float32)

NUM_OBS_FEATURES: int = 34
MAX_OBJECTS: int = 12
OBJ_FEATURES: int = 10
ACC_TARGET_SLOT: int = 8

# ---------------------------------------------------------------------------
# LCC Tunable Policy Constants (agreed with user)
# ---------------------------------------------------------------------------
# 1. Lead-Vehicle Following valid vehicle size band (excludes motorbikes/3-wheelers & oversized containers)
LEAD_FOLLOW_MIN_WIDTH_M: float = 1.40
LEAD_FOLLOW_MAX_WIDTH_M: float = 2.60
LEAD_FOLLOW_MIN_LENGTH_M: float = 2.80
LEAD_FOLLOW_MAX_LENGTH_M: float = 12.00

# 2. Lead-Vehicle Following 6 Planner Entry Conditions
LEAD_FOLLOW_MIN_X_M: float = 2.00
LEAD_FOLLOW_MAX_X_M: float = 50.00
LEAD_FOLLOW_MAX_LAT_DIST_M: float = 1.00
LEAD_FOLLOW_MAX_LAT_VEL_MPS: float = 0.60

# 3. Lead-Vehicle Following 6 Feature Maintain Conditions
LEAD_FOLLOW_MAX_ORIGIN_DEV_M: float = 0.80
LEAD_FOLLOW_MAX_SPEED_MPS: float = 60.0 / 3.6  # 16.6667 m/s
LEAD_FOLLOW_MAX_SWA_RAD: float = float(np.deg2rad(20.0))  # 0.349066 rad
LEAD_FOLLOW_MAX_DIST_M: float = 30.00

# 4. Truck Avoidance (no upper cap on length/width — includes oversized containers!)
TRUCK_AVOID_MIN_WIDTH_M: float = 2.20
TRUCK_AVOID_MIN_LENGTH_M: float = 6.00
TRUCK_AVOID_OFFSET_M: float = 0.10
TRUCK_AVOID_GAP_MIN_M: float = 1.20
OPP_LANE_X_REAR_M: float = -15.0
OPP_LANE_X_FRONT_M: float = 35.0
OPP_LANE_TTC_MIN_S: float = 4.0

# ---------------------------------------------------------------------------
# Observation Feature Layout (34 channels @ 40 Hz)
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
    # 22..24: Measured lane width, width change rate dw/dt [m/s], perception age [s]
    "measured_lane_width", "lane_width_rate", "lane_age_s",
    # 25..27: Ego-motion delta over previous 25 ms tick (pp_ego_motion_response_t)
    "ego_dx", "ego_dy", "ego_dyaw",
    # 28..32: Chassis signals (40 Hz)
    "speed_mps", "yaw_rate_rps", "lat_accel_mps2",
    "steering_wheel_angle_rad", "steering_wheel_rate_rps",
    # 33: ACC target valid flag (1.0 if Slot 8 holds an active ACC target)
    "acc_target_valid",
)
assert len(OBS_FEATURE_NAMES) == NUM_OBS_FEATURES
OBS_IDX = {name: i for i, name in enumerate(OBS_FEATURE_NAMES)}

OBS_CLIP_LOW = np.array([
    -6.0, -0.5, -0.04, -0.002,   # left_c0..c3
    -6.0, -0.5, -0.04, -0.002,   # right_c0..c3
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    -10.0, -0.5, -0.04, 0.0,     # left_edge
    -10.0, -0.5, -0.04, 0.0,     # right_edge
    1.5, -3.0, 0.0,              # measured_lane_width, lane_width_rate, lane_age_s
    -0.2, -0.5, -0.15,           # ego_dx, ego_dy, ego_dyaw (per 25ms)
    0.0, -1.5, -8.0, -10.0, -12.0,  # speed, yaw_rate, lat_accel, swa, sw_rate
    0.0,                         # acc_target_valid
], dtype=np.float32)

OBS_CLIP_HIGH = np.array([
    6.0, 0.5, 0.04, 0.002,
    6.0, 0.5, 0.04, 0.002,
    1.0, 1.0, 2.0, 2.0, 3.0, 3.0,
    10.0, 0.5, 0.04, 1.0,
    10.0, 0.5, 0.04, 1.0,
    10.0, 3.0, 0.5,
    1.5, 0.5, 0.15,
    45.0, 1.5, 8.0, 10.0, 12.0,
    1.0,
], dtype=np.float32)

# ---------------------------------------------------------------------------
# Object Layout (K=12, F=10): 4 Left + 4 Right + Slot 8 (ACC) + 3 Front
# ---------------------------------------------------------------------------
OBJ_FEATURE_NAMES: tuple[str, ...] = (
    "x_m", "y_m", "vx_rel_mps", "vy_rel_mps",
    "length_m", "width_m", "heading_rad", "class_id", "is_acc_target", "valid",
)
assert len(OBJ_FEATURE_NAMES) == OBJ_FEATURES
OBJ_IDX = {name: i for i, name in enumerate(OBJ_FEATURE_NAMES)}

OBJ_CLASS_NONE = 0
OBJ_CLASS_CAR = 1
OBJ_CLASS_TRUCK_BUS = 2
OBJ_CLASS_MOTO_BIKE = 3
OBJ_CLASS_PEDESTRIAN = 4
OBJ_CLASS_BARRIER_CONE = 5

# ---------------------------------------------------------------------------
# LCC Mode IDs, Anomaly Flags & Scenario Buckets
# ---------------------------------------------------------------------------
LCC_MODE_LANE_CENTER = 0
LCC_MODE_TRUCK_AVOID_LEFT = 1   # Truck on RIGHT -> shift LEFT (+0.10 m)
LCC_MODE_TRUCK_AVOID_RIGHT = 2  # Truck on LEFT  -> shift RIGHT (-0.10 m)
LCC_MODE_LEAD_FOLLOW = 3
LCC_MODE_LEAD_EXIT_RECOVERY = 4
LCC_MODE_LEAD_EXIT_DEGRADE_TOR = 5

ANOMALY_FLAG_NAMES: tuple[str, ...] = (
    "anom_single_side_loss",
    "anom_both_lane_loss",
    "anom_asym_widen_left",
    "anom_asym_widen_right",
    "anom_lane_narrowing",
    "anom_ghost_or_mixed_noise",
)
NUM_ANOMALY_FLAGS = len(ANOMALY_FLAG_NAMES)

HWA_SCENARIO_BUCKETS: dict[str, int] = {
    "clean_straight_cruise": 0,
    "clean_curve_sbend": 1,
    "single_side_lane_loss": 2,
    "asym_lane_widening": 3,
    "lane_narrowing_workzone": 4,
    "mixed_ghost_flicker_lane": 5,
    "truck_avoid_clear_opp": 6,
    "truck_avoid_blocked_opp": 7,
    "lead_follow_active": 8,
    "lead_follow_exit_and_neg": 9,
}
NUM_SCENARIO_BUCKETS = len(HWA_SCENARIO_BUCKETS)

# Ground-truth packed vector (24 floats per timestep)
GT_FEATURE_NAMES: tuple[str, ...] = (
    # 0..6: 5-waypoint future ego trajectory y(t) + terminal derivatives
    "wp_y05", "wp_y10", "wp_y15", "wp_y20", "wp_y25",
    "y_dot_T", "y_ddot_T",
    # 7..12: Clean true centerline at x=[0,10,20,35,50] m + clean lane width
    "clean_center_y0", "clean_center_y10", "clean_center_y20",
    "clean_center_y35", "clean_center_y50", "clean_lane_width",
    # 13..17: LCC semantic targets
    "lcc_mode_id", "desired_offset_m", "opp_lane_blocked",
    "lead_follow_entry_ok", "lead_follow_maintain_ok",
    # 18..23: 6 multi-label anomaly flags (for auxiliary scene-understanding head)
    "anom_single_side_loss", "anom_both_lane_loss",
    "anom_asym_widen_left", "anom_asym_widen_right",
    "anom_lane_narrowing", "anom_ghost_or_mixed_noise",
)
NUM_GT_FEATURES = len(GT_FEATURE_NAMES)
assert NUM_GT_FEATURES == 24
GT_IDX = {name: i for i, name in enumerate(GT_FEATURE_NAMES)}


# ---------------------------------------------------------------------------
# Vehicle Classification & LCC Condition Helpers
# ---------------------------------------------------------------------------
def is_valid_lead_follow_vehicle(length_m: float, width_m: float, class_id: int = OBJ_CLASS_CAR) -> bool:
    """True if vehicle is a small car or standard truck (excludes motorbikes/3-wheelers & oversized containers)."""
    if class_id in (OBJ_CLASS_MOTO_BIKE, OBJ_CLASS_PEDESTRIAN, OBJ_CLASS_BARRIER_CONE, OBJ_CLASS_NONE):
        return False
    return (
        LEAD_FOLLOW_MIN_WIDTH_M <= width_m <= LEAD_FOLLOW_MAX_WIDTH_M
        and LEAD_FOLLOW_MIN_LENGTH_M <= length_m <= LEAD_FOLLOW_MAX_LENGTH_M
    )


def is_truck_for_avoidance(length_m: float, width_m: float, class_id: int = OBJ_CLASS_CAR) -> bool:
    """True if vehicle qualifies as a truck/bus/container for 10 cm lateral avoidance (no upper cap)."""
    if class_id in (OBJ_CLASS_MOTO_BIKE, OBJ_CLASS_PEDESTRIAN, OBJ_CLASS_BARRIER_CONE, OBJ_CLASS_NONE):
        return False
    return (
        class_id == OBJ_CLASS_TRUCK_BUS
        or width_m >= TRUCK_AVOID_MIN_WIDTH_M
        or length_m >= TRUCK_AVOID_MIN_LENGTH_M
    )


def check_lead_follow_entry_6(
    lead_obj: np.ndarray,
    both_lanes_lost: bool,
) -> bool:
    """Evaluate all 6 planner-level entry conditions for LCC -> Lead-Vehicle Following."""
    if lead_obj is None or float(lead_obj[OBJ_IDX["valid"]]) < 0.5:
        return False
    if not both_lanes_lost:
        return False
    if float(lead_obj[OBJ_IDX["is_acc_target"]]) < 0.5:
        return False
    x_m = float(lead_obj[OBJ_IDX["x_m"]])
    y_m = float(lead_obj[OBJ_IDX["y_m"]])
    vy_rel = float(lead_obj[OBJ_IDX["vy_rel_mps"]])
    length_m = float(lead_obj[OBJ_IDX["length_m"]])
    width_m = float(lead_obj[OBJ_IDX["width_m"]])
    cls_id = int(round(float(lead_obj[OBJ_IDX["class_id"]])))

    cond1 = is_valid_lead_follow_vehicle(length_m, width_m, cls_id)
    cond2 = LEAD_FOLLOW_MIN_X_M <= x_m <= LEAD_FOLLOW_MAX_X_M
    cond3 = abs(y_m) < LEAD_FOLLOW_MAX_LAT_DIST_M
    cond4 = abs(vy_rel) < LEAD_FOLLOW_MAX_LAT_VEL_MPS
    cond5 = True  # ACC target already checked above
    cond6 = both_lanes_lost
    return cond1 and cond2 and cond3 and cond4 and cond5 and cond6


def check_lead_follow_maintain_6(
    lead_obj: np.ndarray,
    both_lanes_lost: bool,
    origin_dev_m: float,
    ego_speed_mps: float,
    swa_rad: float,
    follow_dist_m: float,
    path_valid: bool = True,
) -> bool:
    """Evaluate all 6 feature-level maintain conditions for Lead-Vehicle Following."""
    if lead_obj is None or float(lead_obj[OBJ_IDX["valid"]]) < 0.5:
        return False
    length_m = float(lead_obj[OBJ_IDX["length_m"]])
    width_m = float(lead_obj[OBJ_IDX["width_m"]])
    cls_id = int(round(float(lead_obj[OBJ_IDX["class_id"]])))

    cond1 = abs(origin_dev_m) < LEAD_FOLLOW_MAX_ORIGIN_DEV_M
    cond2 = both_lanes_lost and path_valid
    cond3 = ego_speed_mps < LEAD_FOLLOW_MAX_SPEED_MPS
    cond4 = abs(swa_rad) < LEAD_FOLLOW_MAX_SWA_RAD
    cond5 = follow_dist_m < LEAD_FOLLOW_MAX_DIST_M
    cond6 = is_valid_lead_follow_vehicle(length_m, width_m, cls_id)
    return cond1 and cond2 and cond3 and cond4 and cond5 and cond6


def check_opposite_lane_blocked(
    objects_k12: np.ndarray,
    opp_sign: float,
    ego_lane_center_y: float = 0.0,
) -> bool:
    """True if opposite adjacent lane (`opp_sign` in {+1.0 left, -1.0 right}) has nearby/approaching traffic."""
    for slot in range(MAX_OBJECTS):
        o = objects_k12[slot]
        if float(o[OBJ_IDX["valid"]]) < 0.5:
            continue
        x = float(o[OBJ_IDX["x_m"]])
        dy = float(o[OBJ_IDX["y_m"]]) - ego_lane_center_y
        vx_rel = float(o[OBJ_IDX["vx_rel_mps"]])
        if opp_sign * dy <= 1.0 or abs(dy) >= 5.5:
            continue
        # Parallel or close longitudinal overlap
        if OPP_LANE_X_REAR_M <= x <= OPP_LANE_X_FRONT_M:
            return True
        # Approaching from ahead (oncoming or much slower)
        if x > OPP_LANE_X_FRONT_M and vx_rel < -1.0:
            ttc = x / (-vx_rel)
            if ttc <= OPP_LANE_TTC_MIN_S:
                return True
        # Overtaking from behind
        if x < OPP_LANE_X_REAR_M and vx_rel > 1.0:
            ttc = (-x) / vx_rel
            if ttc <= OPP_LANE_TTC_MIN_S:
                return True
    return False


# ---------------------------------------------------------------------------
# Priority-Grouped Object Packing (K=12: 4 Left + 4 Right + Slot 8 ACC + 3 Front)
# ---------------------------------------------------------------------------
def pack_objects_hwa(
    raw_objects: list[dict[str, float]] | np.ndarray,
    ego_lane_center_y: float = 0.0,
    acc_target_idx: int | None = None,
) -> np.ndarray:
    """Pack ego-frame objects into [12, 10] role-tagged tensor.

    Slots 0..3 : 4 closest/most-threatening LEFT-side objects (y > center + 0.85 m)
    Slots 4..7 : 4 closest/most-threatening RIGHT-side objects (y < center - 0.85 m)
    Slot  8    : Dedicated ACC target slot (`is_acc_target = 1.0`)
    Slots 9..11: 3 other closest IN-LANE / FRONT / ONCOMING objects

    If `acc_target_idx` is None, automatically selects the closest valid front in-lane
    object in x in [2, 60] m and |dy| < 1.2 m as the ACC target (unless explicitly flagged).
    """
    out = np.zeros((MAX_OBJECTS, OBJ_FEATURES), dtype=np.float32)
    if raw_objects is None or len(raw_objects) == 0:
        return out

    parsed: list[tuple[int, float, int, bool, np.ndarray]] = []
    explicit_acc_pos: int | None = None

    for idx, obj in enumerate(raw_objects):
        if isinstance(obj, dict):
            x = float(obj["x"])
            y = float(obj["y"])
            vx = float(obj.get("vx_rel", 0.0))
            vy = float(obj.get("vy_rel", 0.0))
            length = float(obj.get("length", 4.5))
            width = float(obj.get("width", 1.85))
            heading = float(obj.get("heading", 0.0))
            cls_id = int(obj.get("class_id", OBJ_CLASS_CAR))
            is_acc = bool(obj.get("is_acc_target", False)) or (acc_target_idx is not None and idx == acc_target_idx)
            valid = float(obj.get("valid", 1.0))
        else:
            if len(obj) < 10 or float(obj[9]) < 0.5:
                continue
            x, y, vx, vy, length, width, heading = (float(obj[i]) for i in range(7))
            cls_id = int(round(float(obj[7])))
            is_acc = (float(obj[8]) > 0.5) or (acc_target_idx is not None and idx == acc_target_idx)
            valid = float(obj[9])

        if valid < 0.5 or x < -25.0 or x > 80.0 or abs(y) > 10.0:
            continue

        dy = y - ego_lane_center_y
        score = abs(x) * 0.35 + abs(dy) * 3.0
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
            1.0 if is_acc else 0.0,
            1.0,
        ], dtype=np.float32)

        if is_acc and explicit_acc_pos is None:
            explicit_acc_pos = len(parsed)
        parsed.append((idx, score, cls_id, is_acc, vec))

    if not parsed:
        return out

    # Auto-select ACC target if none explicitly provided: closest in-lane vehicle ahead
    acc_pos = explicit_acc_pos
    if acc_pos is None and acc_target_idx is None:
        best_x = 1e9
        for p_i, (_, _, cls_id, _, vec) in enumerate(parsed):
            x = float(vec[0])
            dy = float(vec[1]) - ego_lane_center_y
            if cls_id != OBJ_CLASS_BARRIER_CONE and 1.5 <= x <= 60.0 and abs(dy) <= 1.25:
                if x < best_x:
                    best_x = x
                    acc_pos = p_i

    left_cand: list[tuple[float, int, np.ndarray]] = []
    right_cand: list[tuple[float, int, np.ndarray]] = []
    front_cand: list[tuple[float, int, np.ndarray]] = []

    for p_i, (_, score, cls_id, _, vec) in enumerate(parsed):
        if p_i == acc_pos:
            vec[OBJ_IDX["is_acc_target"]] = 1.0
            out[ACC_TARGET_SLOT] = vec
            continue
        vec[OBJ_IDX["is_acc_target"]] = 0.0
        x = float(vec[0])
        dy = float(vec[1]) - ego_lane_center_y
        if abs(dy) <= 0.85 and x > -5.0:
            front_cand.append((score, cls_id, vec))
        elif dy > 0.0:
            left_cand.append((score, cls_id, vec))
        else:
            right_cand.append((score, cls_id, vec))

    def _select_k(cands: list[tuple[float, int, np.ndarray]], k: int) -> list[np.ndarray]:
        if not cands or k <= 0:
            return []
        cands.sort(key=lambda t: t[0])
        if len(cands) <= k:
            return [c[2] for c in cands]
        chosen = cands[:k]
        heavy_types = {OBJ_CLASS_CAR, OBJ_CLASS_TRUCK_BUS, OBJ_CLASS_BARRIER_CONE}
        if not any(c[1] in heavy_types for c in chosen):
            for c in cands[k:]:
                if c[1] in heavy_types:
                    chosen[k - 1] = c
                    break
        return [c[2] for c in chosen]

    for i, vec in enumerate(_select_k(left_cand, 4)):
        out[i] = vec
    for i, vec in enumerate(_select_k(right_cand, 4)):
        out[4 + i] = vec
    for i, vec in enumerate(_select_k(front_cand, 3)):
        out[9 + i] = vec
    return out


# ---------------------------------------------------------------------------
# 20 Hz Perception -> 40 Hz ZOH Helper
# ---------------------------------------------------------------------------
def upsample_perception_20hz_to_40hz_zoh(
    perc_20hz: np.ndarray,
    start_phase: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert [N, ...] 20 Hz perception sequence to [2*N, ...] 40 Hz with realistic ZOH + lane_age_s."""
    n = len(perc_20hz)
    perc_40 = np.repeat(perc_20hz, 2, axis=0)
    age = np.tile(np.array([0.0, DT_S], dtype=np.float32), n)
    if start_phase == 1 and len(perc_40) > 1:
        perc_40 = np.concatenate([perc_40[:1], perc_40[:-1]], axis=0)
        age = np.tile(np.array([DT_S, 0.0], dtype=np.float32), n)
    return perc_40, age


# ---------------------------------------------------------------------------
# Storage-Efficient Compressed HDF5 Writer (float32 obs/gt, float16 objects, gzip-4)
# ---------------------------------------------------------------------------
def write_hwa_segment_h5(
    path: Path,
    obs_seq: np.ndarray,
    objects: np.ndarray,
    gt_hwa: np.ndarray,
    anchors: np.ndarray,
    anchor_buckets: np.ndarray,
    meta: dict[str, Any],
) -> None:
    """Write one continuous 40 Hz segment to storage-efficient compressed HDF5."""
    path.parent.mkdir(parents=True, exist_ok=True)
    assert obs_seq.ndim == 2 and obs_seq.shape[1] == NUM_OBS_FEATURES, f"Bad obs shape {obs_seq.shape}"
    assert objects.ndim == 3 and objects.shape[1:] == (MAX_OBJECTS, OBJ_FEATURES), f"Bad obj shape {objects.shape}"
    assert gt_hwa.ndim == 2 and gt_hwa.shape[1] == NUM_GT_FEATURES, f"Bad gt shape {gt_hwa.shape}"
    assert len(obs_seq) == len(objects) == len(gt_hwa)
    assert len(anchors) == len(anchor_buckets)

    n = len(obs_seq)
    chunk_t = max(1, min(200, n))
    with h5py.File(path, "w") as f:
        f.create_dataset(
            "obs", data=obs_seq.astype(np.float32),
            chunks=(chunk_t, NUM_OBS_FEATURES), compression="gzip", compression_opts=4,
        )
        # float16 halves object storage with ~1mm precision at highway ranges
        f.create_dataset(
            "objects", data=objects.astype(np.float16),
            chunks=(chunk_t, MAX_OBJECTS, OBJ_FEATURES), compression="gzip", compression_opts=4,
        )
        f.create_dataset(
            "gt_hwa", data=gt_hwa.astype(np.float32),
            chunks=(chunk_t, NUM_GT_FEATURES), compression="gzip", compression_opts=4,
        )
        f.create_dataset("anchors", data=anchors.astype(np.int32))
        f.create_dataset("anchor_buckets", data=anchor_buckets.astype(np.uint8))
        f.attrs["schema_version"] = SCHEMA_VERSION
        f.attrs["sample_rate_hz"] = SAMPLE_RATE_HZ
        f.attrs["history_steps"] = HISTORY_STEPS
        for k, v in meta.items():
            f.attrs[k] = v


@dataclass(frozen=True)
class HwaDataConfig:
    data_root: str = str(DEFAULT_DATA_ROOT)
    sample_rate_hz: float = SAMPLE_RATE_HZ
    history_steps: int = HISTORY_STEPS
    num_obs_features: int = NUM_OBS_FEATURES
    max_objects: int = MAX_OBJECTS
    obj_features: int = OBJ_FEATURES
    num_gt_features: int = NUM_GT_FEATURES
    straight_stride: int = 20
    hard_stride: int = 4
    seed: int = 2026

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")
