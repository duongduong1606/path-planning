"""Bridge to the two separate C11 planner DLLs: HWA and ELK/LKA."""

from __future__ import annotations

import ctypes
import math
import pathlib
import sys
from collections import deque
from dataclasses import dataclass
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
BENCH_ROOT = ROOT / "Path-planning-for-the-L2-lateral-feature"
if str(BENCH_ROOT) not in sys.path:
    sys.path.insert(0, str(BENCH_ROOT))

from adapters.sil.sil_planner import PlannerLibrary  # noqa: E402
from interfaces import (  # noqa: E402
    ActiveFunction,
    BasicHeader,
    CancelReason,
    Direction,
    EgoMotionRequest,
    EgoMotionResponse,
    ElkReason,
    FrameId,
    FunctionRequest,
    FunctionRequests,
    Header,
    ImuSignals,
    InitResult,
    InterventionPhase,
    LaneLine,
    LaneModel,
    LaneWidthSource,
    LineStatus,
    LineType,
    LongitudinalMode,
    LongitudinalPlan,
    LongitudinalPoint,
    Object,
    ObjectList,
    PlannerInputs,
    Received,
    RequestState,
    RoadEdge,
    RoadEdgeType,
    Side,
    SpeedSignals,
    SteeringSignals,
    VehicleConfig,
    VehicleStateEstimate,
)

HWA_DLL_NANO_V4 = ROOT / "HWA" / "build" / "planner_win" / "libpp_hwa_nano_v4_cilqr.dll"
HWA_DLL_NANO_V3 = ROOT / "HWA" / "build" / "planner_win" / "libpp_hwa_nano_v3_cilqr.dll"
HWA_DLL_HOLISTIC_V2 = ROOT / "HWA" / "build" / "planner_win" / "libpp_hwa_holistic_v2_cilqr.dll"
HWA_DLL_TCN_V11 = ROOT / "CILQR" / "build" / "planner_win" / "libpp_tcn_v11_cilqr.dll"
HWA_DLL_HFSM_V28 = BENCH_ROOT / "build" / "planner_win" / "libpp_hfsm_v28.dll"
HWA_DLL_DEFAULT = HWA_DLL_HFSM_V28
ELK_DLL_DEFAULT = ROOT / "ELK_LKA" / "build" / "planner_win" / "libpp_lka_elk.dll"

HWA_ENGINES = {
    "hfsm_v28": ("HFSM v28 (Rule-Based C11)", HWA_DLL_HFSM_V28),
    "tcn_v11": ("TCN v11 + CILQR (C11)", HWA_DLL_TCN_V11),
    "nano_v4": ("HWA Nano v4 + CILQR (C11)", HWA_DLL_NANO_V4),
}


class CilqrTuningC(ctypes.Structure):
    _fields_ = [
        ("w_d", ctypes.c_float),
        ("w_psi", ctypes.c_float),
        ("w_u", ctypes.c_float),
        ("w_ay", ctypes.c_float),
        ("nn_weight", ctypes.c_float),
        ("ay_limit", ctypes.c_float),
        ("jerk_limit", ctypes.c_float),
    ]


DEFAULT_CILQR_TUNING: dict[str, float] = {
    "w_d": 0.42,
    "w_psi": 3.20,
    "w_u": 0.10,
    "w_ay": 3.60,
    "nn_weight": 4.00,
    "ay_limit": 2.50,
    "jerk_limit": 5.00,
}

CILQR_TUNING_BOUNDS: dict[str, tuple[float, float]] = {
    "w_d": (0.0, 50.0),
    "w_psi": (0.0, 50.0),
    "w_u": (0.001, 20.0),
    "w_ay": (0.0, 50.0),
    "nn_weight": (0.0, 20.0),
    "ay_limit": (0.5, 6.0),
    "jerk_limit": (0.5, 15.0),
}


def default_vehicle_config() -> VehicleConfig:
    return VehicleConfig(
        wheelbase=2.80,
        rear_axle_to_cg=1.35,
        vehicle_width=1.92,
        steering_ratio=15.5,
        max_wheel_angle=0.55,
        max_steering_wheel_rate=8.5,
        actuator_delay=0.08,
    )


@dataclass
class DualPlannerStepResult:
    hwa_active_fn: str
    hwa_phase: str
    hwa_path_valid: bool
    hwa_traj: object | None
    hwa_traj_xy: list[tuple[float, float]]
    hwa_compute_ms: float
    elk_active_fn: str
    elk_phase: str
    elk_path_valid: bool
    elk_traj: object | None
    elk_traj_xy: list[tuple[float, float]]
    elk_compute_ms: float
    hwa_version: str
    elk_version: str


class DualC11Bridge:
    """Hosts independent C11 instances for HWA and ELK/LKA at 40 Hz."""

    def __init__(
        self,
        hwa_dll: pathlib.Path = HWA_DLL_DEFAULT,
        elk_dll: pathlib.Path = ELK_DLL_DEFAULT,
    ) -> None:
        self.hwa_lib = PlannerLibrary(hwa_dll)
        self.elk_lib = PlannerLibrary(elk_dll)
        self.hwa_version = (self.hwa_lib.version() if callable(self.hwa_lib.version) else self.hwa_lib.version) or "hwa_c11"
        self.elk_version = (self.elk_lib.version() if callable(self.elk_lib.version) else self.elk_lib.version) or "elk_lka_c11"
        self.cfg = default_vehicle_config()
        self.hwa_inst = None
        self.elk_inst = None
        self.ego_hist: deque[tuple[int, float, float, float]] = deque(maxlen=40)
        self.counter = 0
        self.hwa_engine_key = "hfsm_v28"
        self.cilqr_tuning: dict[str, float] = dict(DEFAULT_CILQR_TUNING)
        self.reset(self.cfg)

    def supports_cilqr_tuning(self) -> bool:
        return self.hwa_inst is not None and hasattr(self.hwa_inst._lib, "pp_set_cilqr_tuning")

    def apply_cilqr_tuning(self, tuning: dict[str, float] | None = None) -> bool:
        if tuning is not None:
            for k, (lo, hi) in CILQR_TUNING_BOUNDS.items():
                if k in tuning:
                    try:
                        val = float(tuning[k])
                    except (TypeError, ValueError):
                        continue
                    if math.isfinite(val):
                        self.cilqr_tuning[k] = max(lo, min(hi, val))
        if not self.supports_cilqr_tuning():
            return False
        fn = self.hwa_inst._lib.pp_set_cilqr_tuning
        fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(CilqrTuningC)]
        fn.restype = ctypes.c_int
        c_t = CilqrTuningC(
            w_d=self.cilqr_tuning["w_d"],
            w_psi=self.cilqr_tuning["w_psi"],
            w_u=self.cilqr_tuning["w_u"],
            w_ay=self.cilqr_tuning["w_ay"],
            nn_weight=self.cilqr_tuning["nn_weight"],
            ay_limit=self.cilqr_tuning["ay_limit"],
            jerk_limit=self.cilqr_tuning["jerk_limit"],
        )
        return fn(self.hwa_inst._state, ctypes.byref(c_t)) == 0

    def reset_cilqr_tuning(self) -> bool:
        self.cilqr_tuning = dict(DEFAULT_CILQR_TUNING)
        return self.apply_cilqr_tuning()

    def set_hwa_engine(self, engine_key: str) -> None:
        if engine_key not in HWA_ENGINES:
            return
        self.hwa_engine_key = engine_key
        _, dll_path = HWA_ENGINES[engine_key]
        self.hwa_lib = PlannerLibrary(dll_path)
        self.hwa_version = (self.hwa_lib.version() if callable(self.hwa_lib.version) else self.hwa_lib.version) or engine_key
        self.hwa_inst = self.hwa_lib(self.cfg)
        self.apply_cilqr_tuning()

    def reset(self, vehicle_cfg: VehicleConfig | None = None) -> None:
        if vehicle_cfg is not None:
            self.cfg = vehicle_cfg
        self.hwa_inst = self.hwa_lib(self.cfg)
        self.elk_inst = self.elk_lib(self.cfg)
        if self.hwa_inst is None or self.hwa_inst.init_result != InitResult.OK:
            raise RuntimeError("Failed to initialize HWA C11 planner")
        if self.elk_inst is None or self.elk_inst.init_result != InitResult.OK:
            raise RuntimeError("Failed to initialize ELK/LKA C11 planner")
        self.apply_cilqr_tuning()
        self.ego_hist.clear()
        self.counter = 0

    def prefill_ego_history(self, v_x: float, x0: float, y0: float, yaw0: float, steps: int = 24, base_us: int = 1_000_000) -> None:
        """Populate [-0.60s .. 0.0s] ego poses around base_us so ego_motion queries succeed at t=0."""
        self.ego_hist.clear()
        dt_us = 25_000
        for k in range(-steps, 1):
            t_us = base_us + k * dt_us
            dt_s = k * 0.025
            xk = x0 + v_x * dt_s * math.cos(yaw0)
            yk = y0 + v_x * dt_s * math.sin(yaw0)
            self.ego_hist.append((t_us, xk, yk, yaw0))

    def record_ego_pose(self, t_us: int, x: float, y: float, yaw: float) -> None:
        self.ego_hist.append((int(t_us), float(x), float(y), float(yaw)))

    def _query_ego_motion(self, req: EgoMotionRequest) -> EgoMotionResponse:
        if req.t1_us == req.t2_us:
            return EgoMotionResponse(True, 0.0, 0.0, 0.0)
        if len(self.ego_hist) < 2:
            return EgoMotionResponse(False, 0.0, 0.0, 0.0)
        p1 = self._interp_pose(req.t1_us)
        p2 = self._interp_pose(req.t2_us)
        if p1 is None or p2 is None:
            return EgoMotionResponse(False, 0.0, 0.0, 0.0)
        dx_w = p2[0] - p1[0]
        dy_w = p2[1] - p1[1]
        dyaw = (p2[2] - p1[2] + math.pi) % (2.0 * math.pi) - math.pi
        c1, s1 = math.cos(p1[2]), math.sin(p1[2])
        dx_loc = dx_w * c1 + dy_w * s1
        dy_loc = -dx_w * s1 + dy_w * c1
        return EgoMotionResponse(True, dx_loc, dy_loc, dyaw)

    def _interp_pose(self, t_us: int) -> tuple[float, float, float] | None:
        if not self.ego_hist:
            return None
        if t_us < self.ego_hist[0][0] or t_us > self.ego_hist[-1][0]:
            return None
        if t_us == self.ego_hist[0][0]:
            _, x, y, yaw = self.ego_hist[0]
            return x, y, yaw
        if t_us == self.ego_hist[-1][0]:
            _, x, y, yaw = self.ego_hist[-1]
            return x, y, yaw
        prev = self.ego_hist[0]
        for cur in self.ego_hist:
            if cur[0] >= t_us:
                dt = max(1, cur[0] - prev[0])
                a = (t_us - prev[0]) / dt
                x = prev[1] + a * (cur[1] - prev[1])
                y = prev[2] + a * (cur[2] - prev[2])
                dy = (cur[3] - prev[3] + math.pi) % (2.0 * math.pi) - math.pi
                yaw = prev[3] + a * dy
                return x, y, yaw
            prev = cur
        return None

    @staticmethod
    def _dummy_line(c0: float, status: LineStatus = LineStatus.LOST) -> LaneLine:
        return LaneLine(
            c0=float(c0),
            c1=0.0,
            c2=0.0,
            c3=0.0,
            variance=(0.02, 0.02, 0.002, 0.0002),
            view_range_start=0.0,
            view_range_end=60.0,
            confidence=0.0 if status == LineStatus.LOST else 0.9,
            type=LineType.DASHED,
            crossable=True,
            status=status,
            predicted_duration=0.0,
        )

    def step(
        self,
        *,
        t_us: int,
        v_x: float,
        v_lat: float,
        yaw_rate: float,
        accel_y: float,
        steer_wheel_rad: float,
        steer_rate_rps: float,
        left_line: LaneLine,
        right_line: LaneLine,
        left_edge: RoadEdge,
        right_edge: RoadEdge,
        lane_width: float,
        width_remembered: bool,
        objects: list[Object],
        hwa_enabled: bool,
        lka_request: FunctionRequest,
        elk_request: FunctionRequest,
        a_lon: float = 0.0,
        acc_target_id: int = 0,
    ) -> DualPlannerStepResult:
        self.counter = (self.counter + 1) % 256
        hdr = Header(stamp_us=t_us, counter=self.counter, valid=True, frame_id=FrameId.BASE_LINK)
        bhdr = BasicHeader(stamp_us=t_us, counter=self.counter, valid=True)

        lane_model = LaneModel(
            header=hdr,
            lines=[
                self._dummy_line(left_line.c0 + 3.5, LineStatus.LOST),
                left_line,
                right_line,
                self._dummy_line(right_line.c0 - 3.5, LineStatus.LOST),
            ],
            road_edges=[left_edge, right_edge],
            lane_width=float(lane_width),
            lane_width_source=LaneWidthSource.REMEMBERED if width_remembered else LaneWidthSource.MEASURED,
            lane_change=Side.NONE,
        )

        padded_objs = list(objects[:32])
        while len(padded_objs) < 32:
            padded_objs.append(Object(0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0))
        obj_list = ObjectList(header=hdr, num_objects=min(len(objects), 32), objects=padded_objs)

        imu = ImuSignals(header=bhdr, yaw_rate_rps=float(yaw_rate), accel_x_mps2=float(a_lon), accel_y_mps2=float(accel_y))
        steering = SteeringSignals(
            header=bhdr,
            steering_wheel_angle_rad=float(steer_wheel_rad),
            steering_wheel_rate_rps=float(steer_rate_rps),
        )
        speed = SpeedSignals(header=bhdr, speed_mps=float(v_x), direction=Direction.FORWARD)
        veh_state = VehicleStateEstimate(
            header=hdr,
            lateral_velocity=float(v_lat),
            lateral_velocity_variance=0.01,
            slip_angle=float(math.atan2(v_lat, max(v_x, 1.0))),
        )
        long_pts = [
            LongitudinalPoint(v=float(max(0.0, v_x + a_lon * (i * 0.1))), a=float(a_lon))
            for i in range(31)
        ]
        l_mode = LongitudinalMode.FOLLOW if acc_target_id > 0 else LongitudinalMode.CRUISE
        long_plan = LongitudinalPlan(header=hdr, mode=l_mode, points=long_pts, target_id=int(acc_target_id))

        off_req = FunctionRequest(
            state=RequestState.OFF,
            side=Side.NONE,
            tlc=10.0,
            elk_reason=ElkReason.NONE,
            cancel_reason=CancelReason.NONE,
        )
        hwa_req = FunctionRequest(
            state=RequestState.REQUEST if hwa_enabled else RequestState.OFF,
            side=Side.NONE,
            tlc=10.0,
            elk_reason=ElkReason.NONE,
            cancel_reason=CancelReason.NONE,
        )

        # 1. Step ELK/LKA C11 planner (always scanning; HWA disabled on this instance)
        elk_inputs = PlannerInputs(
            t0_us=t_us,
            lane_model=Received(lane_model, t_us),
            object_list=Received(obj_list, t_us),
            imu=Received(imu, t_us),
            steering=Received(steering, t_us),
            speed=Received(speed, t_us),
            vehicle_state=Received(veh_state, t_us),
            function_requests=Received(
                FunctionRequests(header=bhdr, requests=[off_req, lka_request, elk_request], driver_override=False), t_us
            ),
            longitudinal_plan=Received(long_plan, t_us),
        )
        t0 = time.perf_counter_ns()
        elk_out = self.elk_inst.step(elk_inputs, self._query_ego_motion)
        elk_ms = (time.perf_counter_ns() - t0) / 1e6

        # 2. Step HWA C11 planner (user ON/OFF; LKA/ELK disabled on this instance)
        hwa_inputs = PlannerInputs(
            t0_us=t_us,
            lane_model=Received(lane_model, t_us),
            object_list=Received(obj_list, t_us),
            imu=Received(imu, t_us),
            steering=Received(steering, t_us),
            speed=Received(speed, t_us),
            vehicle_state=Received(veh_state, t_us),
            function_requests=Received(
                FunctionRequests(header=bhdr, requests=[hwa_req, off_req, off_req], driver_override=False), t_us
            ),
            longitudinal_plan=Received(long_plan, t_us),
        )
        t1 = time.perf_counter_ns()
        hwa_out = self.hwa_inst.step(hwa_inputs, self._query_ego_motion)
        hwa_ms = (time.perf_counter_ns() - t1) / 1e6

        def _fn_name(ps) -> str:
            if ps is None:
                return "NONE"
            return ps.active_function.name

        def _phase_name(ps) -> str:
            if ps is None:
                return "NONE"
            if ps.active_function.name == "ELK":
                return ps.elk_phase.name
            if ps.active_function.name == "LKA":
                return ps.lka_phase.name
            return "NONE"

        def _traj_xy(traj) -> list[tuple[float, float]]:
            if traj is None or not traj.points:
                return []
            return [(float(p.pose.x), float(p.pose.y)) for p in traj.points]

        return DualPlannerStepResult(
            hwa_active_fn=_fn_name(hwa_out.path_status),
            hwa_phase=_phase_name(hwa_out.path_status),
            hwa_path_valid=bool(hwa_out.path_status and hwa_out.path_status.path_valid and hwa_out.trajectory is not None),
            hwa_traj=hwa_out.trajectory,
            hwa_traj_xy=_traj_xy(hwa_out.trajectory),
            hwa_compute_ms=round(hwa_ms, 3),
            elk_active_fn=_fn_name(elk_out.path_status),
            elk_phase=_phase_name(elk_out.path_status),
            elk_path_valid=bool(elk_out.path_status and elk_out.path_status.path_valid and elk_out.trajectory is not None),
            elk_traj=elk_out.trajectory,
            elk_traj_xy=_traj_xy(elk_out.trajectory),
            elk_compute_ms=round(elk_ms, 3),
            hwa_version=self.hwa_version,
            elk_version=self.elk_version,
        )
