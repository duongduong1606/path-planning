"""Unit & integration tests for the 40 Hz (T=80) ELK/LKA Data Pipeline."""

from __future__ import annotations

from pathlib import Path
import sys

import h5py
import numpy as np

# Ensure ELK_LKA root is importable
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data_pipeline.audit_dataset_v2 import audit_dataset
from data_pipeline.build_unified_dataset import build_unified
from data_pipeline.schema_v2 import (
    DT_S,
    HISTORY_STEPS,
    MAX_OBJECTS,
    NUM_GT_FEATURES,
    NUM_OBS_FEATURES,
    OBJ_CLASS_MOTO_BIKE,
    OBJ_CLASS_TRUCK_BUS,
    OBJ_FEATURES,
    OBS_IDX,
    SCENARIO_BUCKETS,
    pack_objects_grouped,
    upsample_perception_20hz_to_40hz_zoh,
)
from data_pipeline.vehicle_kinematics_sim import DynamicBicycle40Hz, VehicleParams, VehicleState
from data_pipeline.vn_road_and_traffic_gen import generate_dataset


def test_schema_object_grouping_no_truck_starvation() -> None:
    """4 close motorbikes on the left must NOT starve a nearby left-lane truck out of slots 0..3."""
    raw = [
        {"x": 2.0 + i, "y": 1.7, "vx_rel": -1.0, "vy_rel": 0.0, "length": 1.9, "width": 0.7, "class_id": OBJ_CLASS_MOTO_BIKE}
        for i in range(4)
    ]
    raw.append(
        {"x": 14.0, "y": 3.4, "vx_rel": -2.0, "vy_rel": 0.0, "length": 11.0, "width": 2.5, "class_id": OBJ_CLASS_TRUCK_BUS}
    )
    packed = pack_objects_grouped(raw, ego_lane_center_y=0.0)
    assert packed.shape == (MAX_OBJECTS, OBJ_FEATURES)
    left_classes = set(packed[0:4, 7].astype(int).tolist())
    assert OBJ_CLASS_MOTO_BIKE in left_classes
    assert OBJ_CLASS_TRUCK_BUS in left_classes, "Truck was starved out by 4 motorbikes!"


def test_zoh_20hz_to_40hz_alternates_lane_age() -> None:
    arr = np.arange(10, dtype=np.float32).reshape(10, 1)
    up, age = upsample_perception_20hz_to_40hz_zoh(arr, start_phase=0)
    assert up.shape == (20, 1)
    assert np.allclose(up[0], up[1])
    assert np.isclose(age[0], 0.0)
    assert np.isclose(age[1], DT_S)


def test_dynamic_bicycle_40hz_left_turn_sign() -> None:
    sim = DynamicBicycle40Hz(VehicleParams())
    st = VehicleState(vx=20.0)
    for _ in range(40):
        st, dx, dy, dyaw = sim.step(st, delta_wheel_cmd=0.05, kappa_road=0.0, dt=DT_S)
    assert st.d > 0.5, "Positive (left) steering must move ego to positive (left) d"
    assert st.yaw_rate > 0.0
    assert dx > 0.4


def test_procedural_generator_merge_and_audit(tmp_path: Path) -> None:
    proc_dir = tmp_path / "proc"
    unified_dir = tmp_path / "unified"
    generate_dataset(out_dir=proc_dir, num_episodes=24, seed=42, data_root=tmp_path)

    h5_files = list(proc_dir.rglob("*.h5"))
    assert len(h5_files) == 24
    with h5py.File(h5_files[0], "r") as f:
        assert f["obs"].shape[1] == NUM_OBS_FEATURES
        assert f["objects"].shape[1:] == (MAX_OBJECTS, OBJ_FEATURES)
        assert f["gt_clean"].shape[1] == NUM_GT_FEATURES
        assert f.attrs["history_steps"] == HISTORY_STEPS
        ages = f["obs"][:, OBS_IDX["lane_age_s"]]
        assert np.all((np.isclose(ages, 0.0)) | (np.isclose(ages, DT_S)))

    build_unified([proc_dir], output_dir=unified_dir)
    assert (unified_dir / "normalization_v2.json").is_file()

    rep = audit_dataset(unified_dir)
    assert rep["nan_inf_segments"] == 0
    assert rep["route_leakage_count"] == 0
    assert rep["total_anchors"] > 500
    assert rep["cutoff_zone_pct"] > 0.0
    assert rep["object_class_instances"]["motorbike_bicycle"] > 0
