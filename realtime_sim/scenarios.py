"""Scenario definitions for Nominal, LCC, LKA, and ELK edge-case testing."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any


@dataclass
class SimObject:
    obj_id: int
    kind: str  # "car", "truck", "motorbike"
    s: float
    d_world: float  # lateral offset relative to reference road centerline (left > 0)
    v_s: float
    length: float
    width: float


@dataclass
class ScenarioDef:
    key: str
    category: str  # "Nominal", "LCC", "LKA", "ELK"
    title: str
    description: str
    default_hwa_on: bool
    v_ego: float
    init_d: float
    init_v_lat: float
    lane_width_base: float
    left_type: str  # "dashed" | "solid"
    right_type: str  # "dashed" | "solid"
    variants: dict[str, list[str]] = field(default_factory=dict)
    default_variants: dict[str, str] = field(default_factory=dict)
    disturbance_profiles: list[dict] = field(default_factory=list)
    base_mu: float = 1.0


VEHICLE_PROFILES = ["VP-0", "VP-1", "VP-2", "VP-3", "VP-4", "VP-5"]


SCENARIOS: dict[str, ScenarioDef] = {
    "nominal_highway": ScenarioDef(
        key="nominal_highway",
        category="Nominal",
        title="1. Nominal: Highway Cruise (Bình thường)",
        description="Cao tốc thẳng chuyển cong nhẹ, giao thông thưa bình thường, gió nhẹ.",
        default_hwa_on=True,
        v_ego=25.0,
        init_d=0.05,
        init_v_lat=0.0,
        lane_width_base=3.50,
        left_type="dashed",
        right_type="solid",
        disturbance_profiles=[
            {"type": "crosswind", "start_s": 4.0, "duration_s": 3.5, "peak_wind_mps": 5.0, "direction": 1.0, "turbulence_intensity": 0.10},
        ],
    ),
    "nominal_curve": ScenarioDef(
        key="nominal_curve",
        category="Nominal",
        title="2. Nominal: S-Curve + Traffic (Bình thường)",
        description="Đường cong chữ S mượt (R=450 m) kèm xe con chạy làn bên cạnh và nghiêng mặt đường 0.8°.",
        default_hwa_on=True,
        v_ego=22.0,
        init_d=-0.04,
        init_v_lat=0.0,
        lane_width_base=3.50,
        left_type="dashed",
        right_type="dashed",
        disturbance_profiles=[
            {"type": "road_bank", "start_s": 1.0, "duration_s": 10.0, "peak_angle_deg": 0.8, "direction": 1.0},
        ],
    ),
    "lcc_truck_pass": ScenarioDef(
        key="lcc_truck_pass",
        category="LCC",
        title="3. LCC Edge: Xe to vượt bên cạnh (Trống / Kẹp 2 bên / Làn hẹp)",
        description="Xe tải lớn đi qua ở làn trái; kiểm tra né offset khi làn phải trống, có xe con/xe tải khác kẹp, hoặc làn hẹp.",
        default_hwa_on=True,
        v_ego=24.0,
        init_d=0.0,
        init_v_lat=0.0,
        lane_width_base=3.50,
        left_type="dashed",
        right_type="dashed",
        variants={
            "other_side": ["empty", "car", "truck"],
            "lane_width": ["3.50m", "2.95m (Narrow)"],
        },
        default_variants={"other_side": "empty", "lane_width": "3.50m"},
    ),
    "lcc_line_fault": ScenarioDef(
        key="lcc_line_fault",
        category="LCC",
        title="4. LCC Edge: Mất 1 làn / Perception nhảy line sai thực tế",
        description="Mất hẳn vạch trái hoặc perception trả về vạch bị nhảy bậc (±0.50 m) so với mặt đường thật.",
        default_hwa_on=True,
        v_ego=24.0,
        init_d=0.02,
        init_v_lat=0.0,
        lane_width_base=3.50,
        left_type="dashed",
        right_type="solid",
        variants={"fault_mode": ["jump", "loss"]},
        default_variants={"fault_mode": "jump"},
    ),
    "lcc_curvature_error": ScenarioDef(
        key="lcc_curvature_error",
        category="LCC",
        title="5. LCC Edge: Độ cong làn bị estimate sai (c2 Mismatch)",
        description="Perception ước lượng sai độ cong c2 (gấp 2.4x và lệch dấu) khi vào cua.",
        default_hwa_on=True,
        v_ego=23.0,
        init_d=0.0,
        init_v_lat=0.0,
        lane_width_base=3.50,
        left_type="dashed",
        right_type="solid",
    ),
    "lka_drift_curve": ScenarioDef(
        key="lka_drift_curve",
        category="LKA",
        title="6. LKA Edge: Lệch làn trong đường cong (R=320 m, μ=0.70)",
        description="Xe trôi lệch ra vạch ngoài trong đường cong mặt đường trơn μ=0.70; ELK/LKA tự phát hiện, cứu làn và cắt khi |d|<0.10m & |v_lat|<0.15m/s.",
        default_hwa_on=False,
        v_ego=22.0,
        init_d=-0.52,
        init_v_lat=-0.42,
        lane_width_base=3.50,
        left_type="dashed",
        right_type="dashed",
        base_mu=0.70,
        disturbance_profiles=[],
    ),
    "lka_drift_straight": ScenarioDef(
        key="lka_drift_straight",
        category="LKA",
        title="7. LKA Edge: Lệch làn trong đường thẳng (Gió ngang 22 m/s)",
        description="Xe bị gió ngang 22 m/s đẩy lệch sang trái về phía vạch đứt; LKA can thiệp kéo về tâm và cắt đúng ngưỡng.",
        default_hwa_on=False,
        v_ego=24.0,
        init_d=0.55,
        init_v_lat=0.40,
        lane_width_base=3.50,
        left_type="dashed",
        right_type="dashed",
        disturbance_profiles=[
            {"type": "crosswind", "start_s": 0.2, "duration_s": 5.0, "peak_wind_mps": 22.0, "direction": 1.0, "turbulence_intensity": 0.2},
        ],
    ),
    "elk_widening_lane": ScenarioDef(
        key="elk_widening_lane",
        category="ELK",
        title="8. ELK Edge: Widening Lane (Mở rộng làn bất thường)",
        description="Xe chạy ổn định ~5 s (110 m) ở làn 3.5 m, sau đó làn phải mở rộng dần lên 5.4 m và giữ nguyên độ rộng (không thu hẹp lại).",
        default_hwa_on=True,
        v_ego=22.0,
        init_d=-0.10,
        init_v_lat=0.0,
        lane_width_base=3.50,
        left_type="solid",
        right_type="solid",
    ),
    "elk_mixed_45m": ScenarioDef(
        key="elk_mixed_45m",
        category="ELK",
        title="9. ELK Edge: Làn hỗn hợp 4.5 m (Ô tô >3 m + Xe máy, nét đứt)",
        description="Làn tổng rộng 4.5 m (3.15 m ô tô + 1.35 m xe máy, ngăn bởi nét đứt nhấp nháy); chống perception nhảy qua lại 3.15m <-> 4.5m.",
        default_hwa_on=True,
        v_ego=20.0,
        init_d=0.08,
        init_v_lat=0.0,
        lane_width_base=3.15,
        left_type="solid",
        right_type="dashed",
    ),
    "lcc_both_lines_lost": ScenarioDef(
        key="lcc_both_lines_lost",
        category="LCC",
        title="10. LCC Edge: Mất cả 2 vạch làn + Xe trước (Lead-Follow ODD ≤60 km/h)",
        description="Vùng mất cả 2 vạch dài 60 m (30m entry + 30m follow) ở 54 km/h với xe trước cách 20 m dịch ngang ±0.65 m trong ngưỡng ODD (≤0.8m, vy≤0.6m/s); kiểm tra HWA bám đuôi và hồi làn.",
        default_hwa_on=True,
        v_ego=15.0,
        init_d=0.0,
        init_v_lat=0.0,
        lane_width_base=3.50,
        left_type="dashed",
        right_type="dashed",
        variants={
            "lead_behavior": ["shift_left", "weave", "straight"],
        },
        default_variants={"lead_behavior": "shift_left"},
    ),
}


def road_curvature_at(key: str, s: float) -> float:
    """Ground-truth road curvature kappa(s) [1/m] (positive = curving left)."""
    if key == "nominal_highway":
        if s < 90.0:
            return 0.0
        return 0.0007 * math.sin(min(1.0, (s - 90.0) / 140.0) * math.pi)
    if key == "nominal_curve":
        return 0.0014 * math.sin(s / 85.0)
    if key == "lcc_curvature_error":
        if s < 55.0:
            return 0.0
        return 0.0015 * math.sin(min(1.0, (s - 55.0) / 110.0) * math.pi)
    if key == "lka_drift_curve":
        return 1.0 / 450.0  # curve R=450 m with mu=0.70
    return 0.0


def build_scenario_objects(key: str, variants: dict[str, str], s_ego: float) -> list[SimObject]:
    """Create initial traffic actors for the scenario."""
    if key == "nominal_highway":
        return [
            SimObject(1, "car", s_ego + 48.0, 0.0, 24.5, 4.6, 1.85),
            SimObject(2, "car", s_ego + 18.0, 3.5, 27.0, 4.5, 1.85),
        ]
    if key == "nominal_curve":
        return [
            SimObject(1, "car", s_ego + 14.0, 3.5, 24.5, 4.6, 1.85),
            SimObject(2, "car", s_ego + 55.0, 0.0, 22.0, 4.6, 1.85),
        ]
    if key == "lcc_truck_pass":
        lw = 2.95 if "2.95" in variants.get("lane_width", "3.50m") else 3.50
        # Position large truck slightly toward the ego-lane boundary (gap < 1.20m triggers C11 truck_offset)
        truck_d = lw - 0.35
        objs = [
            SimObject(10, "truck", s_ego - 8.0, truck_d, 26.2, 12.0, 2.55),
        ]
        other = variants.get("other_side", "empty")
        if other == "car":
            objs.append(SimObject(11, "car", s_ego + 5.0, -(lw - 0.25), 24.0, 4.6, 1.88))
        elif other == "truck":
            objs.append(SimObject(11, "truck", s_ego + 3.0, -(lw - 0.35), 24.1, 11.5, 2.55))
        return objs
    if key == "elk_mixed_45m":
        return [
            SimObject(21, "motorbike", s_ego + 18.0, -2.22, 15.5, 2.1, 0.78),
            SimObject(22, "motorbike", s_ego + 44.0, -2.18, 16.0, 2.1, 0.78),
            SimObject(23, "car", s_ego + 55.0, 0.0, 20.0, 4.6, 1.85),
        ]
    if key == "lcc_both_lines_lost":
        return [
            SimObject(31, "car", s_ego + 20.0, 0.0, 15.0, 4.6, 1.85),
        ]
    return []


def list_scenarios_meta() -> list[dict[str, Any]]:
    out = []
    for s in SCENARIOS.values():
        out.append(
            {
                "key": s.key,
                "category": s.category,
                "title": s.title,
                "description": s.description,
                "default_hwa_on": s.default_hwa_on,
                "variants": s.variants,
                "default_variants": s.default_variants,
            }
        )
    return out
