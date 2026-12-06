"""Unit & Integration Tests for the HWA (LCC) 40 Hz Holistic Data Pipeline."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from data_pipeline.audit_hwa_dataset import audit_hwa_dataset
from data_pipeline.build_hwa_dataset import merge_hwa_sources
from data_pipeline.hwa_augment import (
    inject_hwa_lane_faults,
    inject_hwa_object_noise,
    mirror_hwa_window,
    perturb_hwa_window,
)
from data_pipeline.hwa_dataset import HwaWindowDataset, build_hwa_balanced_sampler
from data_pipeline.hwa_scenario_gen import _generate_episode, generate_procedural_hwa
from data_pipeline.schema_hwa import (
    ACC_TARGET_SLOT,
    DT_S,
    GT_IDX,
    HISTORY_STEPS,
    LCC_MODE_TRUCK_AVOID_LEFT,
    LCC_MODE_TRUCK_AVOID_RIGHT,
    MAX_OBJECTS,
    NUM_GT_FEATURES,
    NUM_OBS_FEATURES,
    OBJ_CLASS_CAR,
    OBJ_CLASS_MOTO_BIKE,
    OBJ_CLASS_TRUCK_BUS,
    OBJ_FEATURES,
    OBJ_IDX,
    OBS_IDX,
    check_lead_follow_entry_6,
    check_lead_follow_maintain_6,
    check_opposite_lane_blocked,
    is_truck_for_avoidance,
    is_valid_lead_follow_vehicle,
    pack_objects_hwa,
    upsample_perception_20hz_to_40hz_zoh,
)


def test_vehicle_size_bands_and_acc_slot_packing() -> None:
    # Lead-Follow excludes motorbikes/3-wheelers AND oversized containers (>12m)
    assert is_valid_lead_follow_vehicle(4.5, 1.85, OBJ_CLASS_CAR)
    assert is_valid_lead_follow_vehicle(9.5, 2.45, OBJ_CLASS_TRUCK_BUS)
    assert not is_valid_lead_follow_vehicle(2.1, 0.85, OBJ_CLASS_MOTO_BIKE)
    assert not is_valid_lead_follow_vehicle(2.4, 1.25, OBJ_CLASS_CAR)  # 3-wheeler
    assert not is_valid_lead_follow_vehicle(16.5, 2.55, OBJ_CLASS_TRUCK_BUS)  # oversized container

    # Truck Avoidance INCLUDES oversized containers (no upper cap)
    assert is_truck_for_avoidance(16.5, 2.55, OBJ_CLASS_TRUCK_BUS)
    assert is_truck_for_avoidance(7.5, 2.30, OBJ_CLASS_CAR)
    assert not is_truck_for_avoidance(2.0, 0.80, OBJ_CLASS_MOTO_BIKE)

    # Slot 8 reserved for ACC target; 4 motorbikes on left must NOT starve out a truck on left
    raw = [
        {"x": 15.0, "y": 0.1, "vx_rel": 0.0, "vy_rel": 0.0, "length": 4.6, "width": 1.85, "class_id": OBJ_CLASS_CAR, "is_acc_target": True},
        {"x": 2.0, "y": 2.2, "length": 2.0, "width": 0.8, "class_id": OBJ_CLASS_MOTO_BIKE},
        {"x": 4.0, "y": 2.3, "length": 2.0, "width": 0.8, "class_id": OBJ_CLASS_MOTO_BIKE},
        {"x": 6.0, "y": 2.4, "length": 2.0, "width": 0.8, "class_id": OBJ_CLASS_MOTO_BIKE},
        {"x": 8.0, "y": 2.5, "length": 2.0, "width": 0.8, "class_id": OBJ_CLASS_MOTO_BIKE},
        {"x": 12.0, "y": 3.5, "length": 14.0, "width": 2.55, "class_id": OBJ_CLASS_TRUCK_BUS},
    ]
    packed = pack_objects_hwa(raw, ego_lane_center_y=0.0)
    assert packed.shape == (MAX_OBJECTS, OBJ_FEATURES)
    assert packed[ACC_TARGET_SLOT, OBJ_IDX["is_acc_target"]] == 1.0
    assert abs(packed[ACC_TARGET_SLOT, OBJ_IDX["x_m"]] - 15.0) < 1e-4
    # Truck must be preserved in left slots 0..3
    left_classes = {int(round(packed[i, OBJ_IDX["class_id"]])) for i in range(4)}
    assert OBJ_CLASS_TRUCK_BUS in left_classes
    assert check_opposite_lane_blocked(packed, opp_sign=+1.0)
    assert not check_opposite_lane_blocked(packed, opp_sign=-1.0)


def test_lead_follow_6_entry_and_6_maintain_rules() -> None:
    lead = np.array([18.0, 0.2, 0.0, 0.1, 4.6, 1.85, 0.0, OBJ_CLASS_CAR, 1.0, 1.0], dtype=np.float32)
    assert check_lead_follow_entry_6(lead, both_lanes_lost=True)
    assert not check_lead_follow_entry_6(lead, both_lanes_lost=False)

    # Violate each entry condition one by one
    bad_x = lead.copy(); bad_x[OBJ_IDX["x_m"]] = 55.0
    assert not check_lead_follow_entry_6(bad_x, True)
    bad_y = lead.copy(); bad_y[OBJ_IDX["y_m"]] = 1.2
    assert not check_lead_follow_entry_6(bad_y, True)
    bad_vy = lead.copy(); bad_vy[OBJ_IDX["vy_rel_mps"]] = 0.75
    assert not check_lead_follow_entry_6(bad_vy, True)
    bad_acc = lead.copy(); bad_acc[OBJ_IDX["is_acc_target"]] = 0.0
    assert not check_lead_follow_entry_6(bad_acc, True)
    bad_container = lead.copy(); bad_container[OBJ_IDX["length_m"]] = 15.0
    assert not check_lead_follow_entry_6(bad_container, True)

    # Maintain conditions
    assert check_lead_follow_maintain_6(lead, True, 0.3, 12.0, 0.1, 15.0)
    assert not check_lead_follow_maintain_6(lead, True, 0.85, 12.0, 0.1, 15.0)  # origin dev >= 0.8m
    assert not check_lead_follow_maintain_6(lead, True, 0.3, 17.0, 0.1, 15.0)   # speed >= 60 kph
    assert not check_lead_follow_maintain_6(lead, True, 0.3, 12.0, 0.40, 15.0)  # swa >= 20 deg
    assert not check_lead_follow_maintain_6(lead, True, 0.3, 12.0, 0.1, 30.5)   # dist >= 30 m


def test_zoh_40hz_and_mirror_fault_invariance() -> None:
    p20 = np.arange(10, dtype=np.float32)[:, None]
    p40, age = upsample_perception_20hz_to_40hz_zoh(p20, start_phase=0)
    assert p40.shape == (20, 1)
    assert np.allclose(age[:4], [0.0, DT_S, 0.0, DT_S])

    rng = np.random.default_rng(123)
    noise_prof = {"c0_jitter_std_m": 0.03, "c1_jitter_std_rad": 0.003, "c2_jitter_std_inv_m": 0.0003}
    obs, objs, gt, anc, _ = _generate_episode("truck_avoid_clear_opp", rng, noise_prof, duration_s=12.0)
    t = int(anc[len(anc) // 2])
    w_obs = obs[t - HISTORY_STEPS + 1 : t + 1]
    w_obj = objs[t - HISTORY_STEPS + 1 : t + 1]
    w_gt = gt[t]

    m_obs, m_obj, m_gt = mirror_hwa_window(w_obs, w_obj, w_gt)
    assert np.allclose(m_gt[0:5], -w_gt[0:5])
    assert np.allclose(m_gt[GT_IDX["desired_offset_m"]], -w_gt[GT_IDX["desired_offset_m"]])
    if int(round(float(w_gt[GT_IDX["lcc_mode_id"]]))) == LCC_MODE_TRUCK_AVOID_LEFT:
        assert int(round(float(m_gt[GT_IDX["lcc_mode_id"]]))) == LCC_MODE_TRUCK_AVOID_RIGHT

    # Perturb & Fault injection must preserve clean wp5 during fault injection
    f_obs, f_gt, f_mode = inject_hwa_lane_faults(w_obs, w_gt, rng, noise_prof)
    assert 0 <= f_mode <= 7
    assert np.allclose(f_gt[0:5], w_gt[0:5])  # clean trajectory target untouched!
    assert float(f_gt[18:24].sum()) >= 1.0    # anomaly flag raised!

    p_obs, p_obj, p_gt = perturb_hwa_window(w_obs, w_obj, w_gt, delta_y=0.25, delta_yaw=0.01)
    assert np.all(np.isfinite(p_obs)) and np.all(np.isfinite(p_gt))
    n_obj = inject_hwa_object_noise(w_obj, rng)
    assert n_obj.shape == w_obj.shape and np.all(np.isfinite(n_obj))


def test_end_to_end_procedural_merge_dataset_and_audit(tmp_path: Path) -> None:
    proc_dir = tmp_path / "procedural_hwa"
    bench_dir = tmp_path / "benchmark_fixed_faults"
    unified_dir = tmp_path / "unified_hwa"
    report_dir = tmp_path / "audit_report"

    generate_procedural_hwa(
        output_dir=proc_dir,
        benchmark_dir=bench_dir,
        episodes_per_scenario=2,
        benchmark_episodes_per_scenario=1,
        noise_profile_path=None,
        seed=42,
    )
    merge_hwa_sources([proc_dir, bench_dir], unified_dir)
    report = audit_hwa_dataset(unified_dir, report_dir, make_plots=False)

    assert report["nan_or_inf_segments"] == 0
    assert report["num_segments"] > 0
    assert report["total_anchors"] > 0

    ds = HwaWindowDataset(
        unified_dir, split="train",
        mirror_prob=0.5, perturb_prob=0.5, fault_prob=0.5, obj_noise_prob=0.5,
        cache_in_memory=True,
    )
    sampler = build_hwa_balanced_sampler(ds, max_straight_fraction=0.15, num_samples=16)
    assert len(list(sampler)) == 16
    obs_t, obj_t, gt_t, meta = ds[0]
    assert obs_t.shape == (HISTORY_STEPS, NUM_OBS_FEATURES)
    assert obj_t.shape == (HISTORY_STEPS, MAX_OBJECTS, OBJ_FEATURES)
    assert gt_t.shape == (NUM_GT_FEATURES,)
    assert np.all(np.isfinite(obs_t.numpy()))
    assert np.all(np.isfinite(gt_t.numpy()))
