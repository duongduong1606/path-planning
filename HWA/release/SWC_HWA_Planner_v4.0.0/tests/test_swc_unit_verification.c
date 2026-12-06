/*
 * SWC_HWA_Planner v4.0.0 — Unit & SWC Verification Test Suite (C11, TDD)
 * Covers SWU-1..SWU-5 and SWC end-to-end requirements (HWA-SWR-001..HWA-SWR-012).
 */
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
static double now_ms(void) {
    static LARGE_INTEGER freq = {0};
    if (freq.QuadPart == 0) {
        QueryPerformanceFrequency(&freq);
    }
    LARGE_INTEGER cnt;
    QueryPerformanceCounter(&cnt);
    return (double)cnt.QuadPart * 1000.0 / (double)freq.QuadPart;
}
#else
#include <time.h>
static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}
#endif

#include "pp_planner.h"
#include "hwa_tcn_inference.h"
#include "neural_cilqr_opt.h"

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg) do { \
    if (cond) { \
        g_pass++; \
    } else { \
        g_fail++; \
        fprintf(stderr, "  [FAIL] %s (line %d)\n", (msg), __LINE__); \
    } \
} while (0)

typedef struct {
    float v_mps;
    float yr_rps;
} ego_motion_ctx_t;

static void mock_ego_motion(void *context,
                            const pp_ego_motion_request_t *req,
                            pp_ego_motion_response_t *res) {
    const ego_motion_ctx_t *ctx = (const ego_motion_ctx_t *)context;
    memset(res, 0, sizeof(*res));
    if (!ctx || !req || req->t2_us < req->t1_us) {
        res->valid = false;
        return;
    }
    float dt = (float)(req->t2_us - req->t1_us) * 1e-6f;
    res->valid = true;
    res->dx = ctx->v_mps * dt;
    res->dy = 0.0f;
    res->dyaw = ctx->yr_rps * dt;
}

static pp_vehicle_config_t make_nominal_vehicle(void) {
    pp_vehicle_config_t v;
    memset(&v, 0, sizeof(v));
    v.wheelbase = 2.85f;
    v.rear_axle_to_cg = 1.42f;
    v.vehicle_width = 2.05f;
    v.steering_ratio = 15.0f;
    v.max_wheel_angle = 0.55f;
    v.max_steering_wheel_rate = 6.0f;
    v.actuator_delay = 0.08f;
    return v;
}

static void fill_nominal_inputs(pp_planner_inputs_t *in,
                                uint64_t t0_us,
                                uint8_t ctr,
                                float v_mps,
                                float c0_center,
                                float c1_center,
                                float c2_center,
                                float lane_w,
                                bool left_lost,
                                bool right_lost,
                                pp_request_state_t hwa_req,
                                pp_request_state_t lka_req,
                                pp_request_state_t elk_req,
                                pp_side_t drift_side,
                                bool driver_override) {
    memset(in, 0, sizeof(*in));
    in->t0_us = t0_us;

    /* Lane model */
    in->lane_model.present = true;
    in->lane_model.rx_us = t0_us;
    in->lane_model.message.header.stamp_us = t0_us;
    in->lane_model.message.header.counter = ctr;
    in->lane_model.message.header.valid = true;
    in->lane_model.message.header.frame_id = PP_FRAME_ID_BASE_LINK;
    in->lane_model.message.lane_width = lane_w;
    in->lane_model.message.lane_width_source = PP_LANE_WIDTH_SOURCE_MEASURED;
    in->lane_model.message.lane_change = PP_SIDE_NONE;

    /* L1 = index 1, R1 = index 2 */
    in->lane_model.message.lines[1].c0 = c0_center + 0.5f * lane_w;
    in->lane_model.message.lines[1].c1 = c1_center;
    in->lane_model.message.lines[1].c2 = c2_center;
    in->lane_model.message.lines[1].c3 = 0.0f;
    in->lane_model.message.lines[1].view_range_start = 0.0f;
    in->lane_model.message.lines[1].view_range_end = 80.0f;
    in->lane_model.message.lines[1].confidence = left_lost ? 0.0f : 0.95f;
    in->lane_model.message.lines[1].type = PP_LINE_TYPE_DASHED;
    in->lane_model.message.lines[1].crossable = true;
    in->lane_model.message.lines[1].status = left_lost ? PP_LINE_STATUS_LOST : PP_LINE_STATUS_MEASURED;

    in->lane_model.message.lines[2].c0 = c0_center - 0.5f * lane_w;
    in->lane_model.message.lines[2].c1 = c1_center;
    in->lane_model.message.lines[2].c2 = c2_center;
    in->lane_model.message.lines[2].c3 = 0.0f;
    in->lane_model.message.lines[2].view_range_start = 0.0f;
    in->lane_model.message.lines[2].view_range_end = 80.0f;
    in->lane_model.message.lines[2].confidence = right_lost ? 0.0f : 0.95f;
    in->lane_model.message.lines[2].type = PP_LINE_TYPE_SOLID;
    in->lane_model.message.lines[2].crossable = false;
    in->lane_model.message.lines[2].status = right_lost ? PP_LINE_STATUS_LOST : PP_LINE_STATUS_MEASURED;

    /* Road edges */
    in->lane_model.message.road_edges[0].c0 = c0_center + 0.5f * lane_w + 1.5f;
    in->lane_model.message.road_edges[0].c1 = c1_center;
    in->lane_model.message.road_edges[0].c2 = c2_center;
    in->lane_model.message.road_edges[0].view_range_end = 80.0f;
    in->lane_model.message.road_edges[0].confidence = 0.90f;
    in->lane_model.message.road_edges[0].type = PP_ROAD_EDGE_TYPE_GUARDRAIL;
    in->lane_model.message.road_edges[0].status = PP_LINE_STATUS_MEASURED;

    in->lane_model.message.road_edges[1].c0 = c0_center - 0.5f * lane_w - 1.5f;
    in->lane_model.message.road_edges[1].c1 = c1_center;
    in->lane_model.message.road_edges[1].c2 = c2_center;
    in->lane_model.message.road_edges[1].view_range_end = 80.0f;
    in->lane_model.message.road_edges[1].confidence = 0.90f;
    in->lane_model.message.road_edges[1].type = PP_ROAD_EDGE_TYPE_GUARDRAIL;
    in->lane_model.message.road_edges[1].status = PP_LINE_STATUS_MEASURED;

    /* Object list (empty) */
    in->object_list.present = true;
    in->object_list.rx_us = t0_us;
    in->object_list.message.header.stamp_us = t0_us;
    in->object_list.message.header.counter = ctr;
    in->object_list.message.header.valid = true;
    in->object_list.message.header.frame_id = PP_FRAME_ID_BASE_LINK;
    in->object_list.message.num_objects = 0;

    /* IMU */
    in->imu.present = true;
    in->imu.rx_us = t0_us;
    in->imu.message.header.stamp_us = t0_us;
    in->imu.message.header.counter = ctr;
    in->imu.message.header.valid = true;
    in->imu.message.yaw_rate_rps = v_mps * (2.0f * c2_center);
    in->imu.message.accel_x_mps2 = 0.0f;
    in->imu.message.accel_y_mps2 = v_mps * v_mps * (2.0f * c2_center);

    /* Steering */
    in->steering.present = true;
    in->steering.rx_us = t0_us;
    in->steering.message.header.stamp_us = t0_us;
    in->steering.message.header.counter = ctr;
    in->steering.message.header.valid = true;
    in->steering.message.steering_wheel_angle_rad = 15.0f * atanf(2.85f * 2.0f * c2_center);
    in->steering.message.steering_wheel_rate_rps = 0.0f;

    /* Speed */
    in->speed.present = true;
    in->speed.rx_us = t0_us;
    in->speed.message.header.stamp_us = t0_us;
    in->speed.message.header.counter = ctr;
    in->speed.message.header.valid = true;
    in->speed.message.speed_mps = v_mps;
    in->speed.message.direction = PP_DIRECTION_FORWARD;

    /* Vehicle state */
    in->vehicle_state.present = true;
    in->vehicle_state.rx_us = t0_us;
    in->vehicle_state.message.header.stamp_us = t0_us;
    in->vehicle_state.message.header.counter = ctr;
    in->vehicle_state.message.header.valid = true;
    in->vehicle_state.message.header.frame_id = PP_FRAME_ID_BASE_LINK;
    in->vehicle_state.message.lateral_velocity = 0.0f;
    in->vehicle_state.message.lateral_velocity_variance = 0.01f;
    in->vehicle_state.message.slip_angle = 0.0f;

    /* Function requests */
    in->function_requests.present = true;
    in->function_requests.rx_us = t0_us;
    in->function_requests.message.header.stamp_us = t0_us;
    in->function_requests.message.header.counter = ctr;
    in->function_requests.message.header.valid = true;
    in->function_requests.message.driver_override = driver_override;
    in->function_requests.message.requests[0].state = hwa_req;
    in->function_requests.message.requests[0].side = PP_SIDE_NONE;
    in->function_requests.message.requests[1].state = lka_req;
    in->function_requests.message.requests[1].side = drift_side;
    in->function_requests.message.requests[1].tlc = 0.8f;
    in->function_requests.message.requests[2].state = elk_req;
    in->function_requests.message.requests[2].side = drift_side;
    in->function_requests.message.requests[2].tlc = 0.4f;
    in->function_requests.message.requests[2].elk_reason = PP_ELK_REASON_ROAD_EDGE;

    /* Longitudinal plan */
    in->longitudinal_plan.present = true;
    in->longitudinal_plan.rx_us = t0_us;
    in->longitudinal_plan.message.header.stamp_us = t0_us;
    in->longitudinal_plan.message.header.counter = ctr;
    in->longitudinal_plan.message.header.valid = true;
    in->longitudinal_plan.message.header.frame_id = PP_FRAME_ID_BASE_LINK;
    in->longitudinal_plan.message.mode = PP_LONGITUDINAL_MODE_CRUISE;
    for (uint32_t i = 0; i < PP_LONGITUDINAL_PLAN_POINTS; ++i) {
        in->longitudinal_plan.message.points[i].v = v_mps;
        in->longitudinal_plan.message.points[i].a = 0.0f;
    }
}

/* UT-01: API, Footprint, Initialization & Uninit Safety (HWA-SWR-001, PP-SWR-146) */
static void test_ut01_init_and_footprint(void) {
    printf("[UT-01] API, Footprint & Init Validation...\n");
    size_t sz = pp_state_size();
    printf("        pp_state_size() = %zu bytes (limit: 32768)\n", sz);
    CHECK(sz > 0 && sz < 32768U, "pp_state_size < 32 KB");
    CHECK(pp_version() != NULL && strlen(pp_version()) > 5U, "pp_version non-empty");

    uint64_t *mem = (uint64_t *)calloc(1, sz + 64U);
    pp_vehicle_config_t cfg = make_nominal_vehicle();

    CHECK(pp_init(NULL, sz, &cfg) == PP_INIT_RESULT_BAD_ARGUMENT, "NULL mem rejected");
    CHECK(pp_init(mem, sz - 1U, &cfg) == PP_INIT_RESULT_BAD_ARGUMENT, "Undersized mem rejected");
    CHECK(pp_init(mem, sz, NULL) == PP_INIT_RESULT_BAD_ARGUMENT, "NULL cfg rejected");

    pp_vehicle_config_t bad = cfg;
    bad.wheelbase = 0.0f;
    CHECK(pp_init(mem, sz, &bad) == PP_INIT_RESULT_BAD_VEHICLE_CONFIG, "Zero wheelbase rejected");

    bad = cfg;
    bad.vehicle_width = 2.60f;
    CHECK(pp_init(mem, sz, &bad) == PP_INIT_RESULT_BAD_VEHICLE_CONFIG, "Width > 2.5m rejected");

    bad = cfg;
    bad.rear_axle_to_cg = cfg.wheelbase + 0.1f;
    CHECK(pp_init(mem, sz, &bad) == PP_INIT_RESULT_BAD_VEHICLE_CONFIG, "CG > wheelbase rejected");

    /* Uninitialized state must NEVER send a trajectory (PP-SWR-146) */
    memset(mem, 0, sz);
    pp_planner_inputs_t in;
    pp_planner_outputs_t out;
    ego_motion_ctx_t ctx = {25.0f, 0.0f};
    fill_nominal_inputs(&in, 1000000ULL, 1, 25.0f, 0.0f, 0.0f, 0.0f, 3.6f, false, false,
                        PP_REQUEST_STATE_REQUEST, PP_REQUEST_STATE_STANDBY, PP_REQUEST_STATE_STANDBY,
                        PP_SIDE_NONE, false);
    pp_step(mem, &in, mock_ego_motion, &ctx, &out);
    CHECK(!out.trajectory_sent, "Uninitialized pp_step sends no trajectory");
    CHECK(!out.path_status.path_valid, "Uninitialized path_valid == false");

    CHECK(pp_init(mem, sz, &cfg) == PP_INIT_RESULT_OK, "Nominal pp_init succeeds");
    free(mem);
}

/* UT-02: SWU-1 Input Monitor, Timeout, NaN & E2E Counter (HWA-SWR-002) */
static void test_ut02_input_monitor_and_faults(void) {
    printf("[UT-02] SWU-1 Input Monitor, Timeout & Invalid Inputs...\n");
    size_t sz = pp_state_size();
    uint64_t *mem = (uint64_t *)calloc(1, sz + 64U);
    pp_vehicle_config_t cfg = make_nominal_vehicle();
    pp_init(mem, sz, &cfg);

    pp_planner_inputs_t in;
    pp_planner_outputs_t out;
    ego_motion_ctx_t ctx = {25.0f, 0.0f};

    /* Stale speed timeout (> 60 ms) */
    fill_nominal_inputs(&in, 2000000ULL, 1, 25.0f, 0.0f, 0.0f, 0.0f, 3.6f, false, false,
                        PP_REQUEST_STATE_REQUEST, PP_REQUEST_STATE_STANDBY, PP_REQUEST_STATE_STANDBY,
                        PP_SIDE_NONE, false);
    in.speed.rx_us = 2000000ULL - 100000ULL;
    pp_step(mem, &in, mock_ego_motion, &ctx, &out);
    CHECK(!out.path_status.path_valid && out.path_status.active_function == PP_ACTIVE_FUNCTION_NONE,
          "Stale speed sets path_valid=false & active=NONE");

    /* Invalid function_requests header (fresh state, no prior valid cache) */
    pp_init(mem, sz, &cfg);
    fill_nominal_inputs(&in, 2025000ULL, 1, 25.0f, 0.0f, 0.0f, 0.0f, 3.6f, false, false,
                        PP_REQUEST_STATE_REQUEST, PP_REQUEST_STATE_STANDBY, PP_REQUEST_STATE_STANDBY,
                        PP_SIDE_NONE, false);
    in.function_requests.message.header.valid = false;
    pp_step(mem, &in, mock_ego_motion, &ctx, &out);
    CHECK(!out.path_status.path_valid && out.path_status.active_function == PP_ACTIVE_FUNCTION_NONE,
          "Invalid function_requests sets path_valid=false & active=NONE");

    /* NaN in lane & road_edges (fresh state, total perception corruption) */
    pp_init(mem, sz, &cfg);
    fill_nominal_inputs(&in, 2050000ULL, 1, 25.0f, 0.0f, 0.0f, 0.0f, 3.6f, false, false,
                        PP_REQUEST_STATE_REQUEST, PP_REQUEST_STATE_STANDBY, PP_REQUEST_STATE_STANDBY,
                        PP_SIDE_NONE, false);
    in.lane_model.message.lines[1].c0 = NAN;
    in.lane_model.message.lines[2].c0 = NAN;
    in.lane_model.message.road_edges[0].c0 = NAN;
    in.lane_model.message.road_edges[1].c0 = NAN;
    pp_step(mem, &in, mock_ego_motion, &ctx, &out);
    CHECK(!out.path_status.path_valid && out.path_status.active_function == PP_ACTIVE_FUNCTION_NONE,
          "NaN lane & road-edge polynomials set path_valid=false safely");

    free(mem);
}

/* UT-03: SWU-2 HFSM Arbitration, Driver Override & Narrow Lane (HWA-SWR-003) */
static void test_ut03_hfsm_arbitration(void) {
    printf("[UT-03] SWU-2 HFSM Arbitration & Driver Override...\n");
    size_t sz = pp_state_size();
    uint64_t *mem = (uint64_t *)calloc(1, sz + 64U);
    pp_vehicle_config_t cfg = make_nominal_vehicle();
    pp_init(mem, sz, &cfg);

    pp_planner_inputs_t in;
    pp_planner_outputs_t out;
    ego_motion_ctx_t ctx = {25.0f, 0.0f};

    /* Warm up 5 ticks in HWA */
    for (int k = 0; k < 5; ++k) {
        fill_nominal_inputs(&in, 1000000ULL + (uint64_t)k * 25000ULL, (uint8_t)(k + 1),
                            25.0f, 0.0f, 0.0f, 0.0f, 3.6f, false, false,
                            PP_REQUEST_STATE_REQUEST, PP_REQUEST_STATE_STANDBY, PP_REQUEST_STATE_STANDBY,
                            PP_SIDE_NONE, false);
        pp_step(mem, &in, mock_ego_motion, &ctx, &out);
    }
    CHECK(out.trajectory_sent && out.path_status.active_function == PP_ACTIVE_FUNCTION_HWA,
          "HWA active on nominal request");

    /* Driver override keeps stitched trajectory attached to ego (|y0| <= 15 mm) */
    fill_nominal_inputs(&in, 1125000ULL, 6, 25.0f, 0.0f, 0.0f, 0.0f, 3.6f, false, false,
                        PP_REQUEST_STATE_REQUEST, PP_REQUEST_STATE_STANDBY, PP_REQUEST_STATE_STANDBY,
                        PP_SIDE_NONE, true);
    pp_step(mem, &in, mock_ego_motion, &ctx, &out);
    CHECK(out.path_status.path_valid && fabsf(out.trajectory.points[0].pose.y) <= 0.016f,
          "Driver override attaches trajectory point 0 to ego (<= 15 mm)");

    /* ELK overrides HWA when drifting toward right edge */
    fill_nominal_inputs(&in, 1150000ULL, 7, 25.0f, 0.85f, -0.04f, 0.0f, 3.6f, false, false,
                        PP_REQUEST_STATE_REQUEST, PP_REQUEST_STATE_REQUEST, PP_REQUEST_STATE_REQUEST,
                        PP_SIDE_RIGHT, false);
    pp_step(mem, &in, mock_ego_motion, &ctx, &out);
    CHECK(out.trajectory_sent && out.path_status.active_function == PP_ACTIVE_FUNCTION_ELK,
          "ELK takes priority over LKA and HWA");

    /* Lane too narrow (width = 2.55 m: valid lane, free space 0.25 m < FREE_SPACE_MIN 0.30 m) */
    pp_init(mem, sz, &cfg);
    fill_nominal_inputs(&in, 2000000ULL, 1, 25.0f, 0.0f, 0.0f, 0.0f, 2.55f, false, false,
                        PP_REQUEST_STATE_REQUEST, PP_REQUEST_STATE_STANDBY, PP_REQUEST_STATE_STANDBY,
                        PP_SIDE_NONE, false);
    pp_step(mem, &in, mock_ego_motion, &ctx, &out);
    CHECK(out.path_status.lane_too_narrow, "Lane narrower than vehicle+2*0.30m flags lane_too_narrow");

    free(mem);
}

/* UT-04: SWU-3 Holistic TCN-v4 Neural Inference Core (HWA-SWR-004) */
static void test_ut04_tcn_v4_core(void) {
    printf("[UT-04] SWU-3 Holistic TCN-v4 Core Symmetry & Bounds...\n");
    hwa_tcn_state_t st1, st2;
    hwa_tcn_reset(&st1);
    hwa_tcn_reset(&st2);

    float obs[HWA_NUM_OBS];
    float objs[HWA_MAX_OBJECTS][HWA_OBJ_FEATURES];
    memset(obs, 0, sizeof(obs));
    memset(objs, 0, sizeof(objs));

    /* Straight centered highway, v=25 m/s, lw=3.6 m, zero road edge (exact 34-feat layout) */
    obs[0] = 1.8f;  /* L1 c0 */
    obs[4] = -1.8f; /* R1 c0 */
    obs[8] = 1.0f;  /* L1 conf */
    obs[9] = 1.0f;  /* R1 conf */
    obs[22] = 3.6f; /* lane_width */
    obs[25] = 25.0f * 0.025f; /* ego_dx */
    obs[28] = 25.0f; /* v_mps */

    hwa_tcn_output_t out1, out2;
    for (int k = 0; k < 20; ++k) {
        hwa_tcn_step(&st1, obs, objs, 1U, &out1);
        hwa_tcn_step(&st2, obs, objs, 1U, &out2);
    }

    CHECK(memcmp(&out1, &out2, sizeof(out1)) == 0, "TCN-v4 inference is bitwise deterministic");
    CHECK(isfinite(out1.wp5[0]) && isfinite(out1.wp5[4]), "TCN-v4 wp5 finite");
    CHECK(fabsf(out1.wp5[0]) < 0.05f && fabsf(out1.wp5[4]) < 0.05f,
          "TCN-v4 straight-center zero-road-edge bias < 5 cm");
    CHECK(out1.log_sigma_y >= -4.5f && out1.log_sigma_y <= 2.0f, "log_sigma_y within [-4.5, 2.0]");
    bool probs_ok = true;
    for (int i = 0; i < 6; ++i) {
        if (!isfinite(out1.anom_probs[i]) || out1.anom_probs[i] < 0.0f || out1.anom_probs[i] > 1.0f) {
            probs_ok = false;
        }
    }
    CHECK(probs_ok, "anom_probs all finite in [0, 1]");
}

/* UT-05: SWU-4 Nonlinear AL-CILQR Optimizer (HWA-SWR-005) */
static void test_ut05_cilqr_optimizer(void) {
    printf("[UT-05] SWU-4 Nonlinear AL-CILQR Optimizer...\n");
    neural_cilqr_input_t in;
    cilqr_warm_start_t warm;
    neural_cilqr_output_t out;

    memset(&in, 0, sizeof(in));
    cilqr_warm_start_reset(&warm);

    in.d0 = 0.40f;
    in.d_dot0 = 0.0f;
    in.d_ddot0 = 0.0f;
    in.delta0 = 0.0f;
    in.has_delta0 = true;
    in.tcn_y_T = 0.0f;
    in.tcn_log_sigma_y = -2.0f;
    in.has_waypoints = true;
    in.tcn_y_wp[0] = 0.30f;
    in.tcn_y_wp[1] = 0.18f;
    in.tcn_y_wp[2] = 0.08f;
    in.tcn_y_wp[3] = 0.02f;
    in.tcn_y_wp[4] = 0.00f;

    in.vehicle_width_m = 2.05f;
    in.actuator_delay_s = 0.08f;
    in.wheelbase_m = 2.85f;
    in.steering_ratio = 15.0f;
    in.max_wheel_angle_rad = 0.55f;
    in.max_steering_wheel_rate_rps = 6.0f;
    in.ay_limit_mps2 = 3.0f;
    in.jerk_limit_mps3 = 2.5f;
    in.lane_width_m = 3.6f;

    for (int i = 0; i < CILQR_NUM_POINTS; ++i) {
        float t = 0.1f * (float)i;
        in.v_pts[i] = 25.0f;
        in.x_pts[i] = 25.0f * t;
        in.center_y[i] = 0.0f;
        in.center_slope[i] = 0.0f;
        in.road_kappa[i] = 0.0f;
    }

    neural_cilqr_solve(&in, &warm, &out);
    CHECK(out.total_ilqr_iters > 0, "CILQR executed iterations");
    CHECK(fabsf(out.d[CILQR_HORIZON_STEPS]) < fabsf(in.d0), "CILQR converges toward centerline");
    bool bounds_ok = true;
    for (int i = 0; i < CILQR_NUM_POINTS; ++i) {
        if (!isfinite(out.d[i]) || !isfinite(out.kappa[i]) ||
            fabsf(out.delta[i]) > in.max_wheel_angle_rad + 1e-3f) {
            bounds_ok = false;
        }
    }
    CHECK(bounds_ok, "CILQR trajectory finite and within steering bounds");

    /* Adjacent truck on left (d = +3.3 m, width = 2.5 m) -> nudges ego slightly right */
    in.d0 = 0.0f;
    for (int i = 0; i < 5; ++i) in.tcn_y_wp[i] = -0.25f;
    in.num_objects = 1;
    in.objects[0].x = 25.0f;
    in.objects[0].d_frenet = 3.3f;
    in.objects[0].vx = 20.0f;
    in.objects[0].length = 12.0f;
    in.objects[0].width = 2.5f;
    neural_cilqr_solve(&in, &warm, &out);
    CHECK(out.d[15] < 0.0f && out.d[15] > -0.75f, "CILQR nudges away from adjacent truck within lane");
}

/* UT-06 & UT-07: SWU-5 Stitcher & Closed-Loop Scenarios (HWA-SWR-006..010) */
static void test_ut06_07_closed_loop_and_contract(void) {
    printf("[UT-06/07] SWU-5 Output Contract & Closed-Loop Scenarios...\n");
    size_t sz = pp_state_size();
    uint64_t *mem = (uint64_t *)calloc(1, sz + 64U);
    pp_vehicle_config_t cfg = make_nominal_vehicle();
    pp_init(mem, sz, &cfg);

    pp_planner_inputs_t in;
    pp_planner_outputs_t out;
    ego_motion_ctx_t ctx = {25.0f, 0.0f};

    /* 7a: Straight highway 60 steps */
    uint8_t prev_traj_ctr = 0;
    bool contract_ok = true;
    for (int k = 0; k < 60; ++k) {
        fill_nominal_inputs(&in, 1000000ULL + (uint64_t)k * 25000ULL, (uint8_t)(k + 1),
                            25.0f, 0.0f, 0.0f, 0.0f, 3.6f, false, false,
                            PP_REQUEST_STATE_REQUEST, PP_REQUEST_STATE_STANDBY, PP_REQUEST_STATE_STANDBY,
                            PP_SIDE_NONE, false);
        pp_step(mem, &in, mock_ego_motion, &ctx, &out);
        if (!out.trajectory_sent || !out.path_status_sent || !out.lateral_limits_sent) {
            contract_ok = false;
        }
        if (k > 0 && (uint8_t)(prev_traj_ctr + 1U) != out.trajectory.header.counter) {
            contract_ok = false;
        }
        prev_traj_ctr = out.trajectory.header.counter;
        for (uint32_t p = 0; p < PP_TRAJECTORY_POINTS; ++p) {
            if (fabsf(out.trajectory.points[p].time_from_start - 0.1f * (float)p) > 1e-4f ||
                out.trajectory.points[p].rear_wheel_angle_rad != 0.0f ||
                !isfinite(out.trajectory.points[p].pose.y)) {
                contract_ok = false;
            }
        }
    }
    CHECK(contract_ok, "Output contract: 31 pts, 0.1s grid, rear_wheel=0, monotonic counter");
    CHECK(out.trajectory.observed_horizon_s > 0.5f && out.trajectory.observed_horizon_s <= 3.01f,
          "observed_horizon_s valid within [0.5, 3.0]s");
    CHECK(fabsf(out.trajectory.points[30].pose.y) < 0.15f, "Straight highway terminal |y| < 0.15 m");

    /* 7b: Curve R = 350 m (c2 = 1/(2*350) = 0.0014286) */
    pp_init(mem, sz, &cfg);
    float c2_curve = 1.0f / 700.0f;
    ctx.yr_rps = 25.0f * (2.0f * c2_curve);
    bool curve_ok = true;
    for (int k = 0; k < 40; ++k) {
        fill_nominal_inputs(&in, 5000000ULL + (uint64_t)k * 25000ULL, (uint8_t)(k + 1),
                            25.0f, 0.0f, 0.0f, c2_curve, 3.6f, false, false,
                            PP_REQUEST_STATE_REQUEST, PP_REQUEST_STATE_STANDBY, PP_REQUEST_STATE_STANDBY,
                            PP_SIDE_NONE, false);
        pp_step(mem, &in, mock_ego_motion, &ctx, &out);
        if (!out.trajectory_sent || !out.path_status.path_valid) curve_ok = false;
    }
    CHECK(curve_ok, "Curve R=350m stays valid across 40 cycles");

    /* 7c: Single-line loss (right line lost) */
    fill_nominal_inputs(&in, 6000000ULL, 41, 25.0f, 0.0f, 0.0f, c2_curve, 3.6f, false, true,
                        PP_REQUEST_STATE_REQUEST, PP_REQUEST_STATE_STANDBY, PP_REQUEST_STATE_STANDBY,
                        PP_SIDE_NONE, false);
    pp_step(mem, &in, mock_ego_motion, &ctx, &out);
    CHECK(out.trajectory_sent && out.path_status.path_valid,
          "Single-line loss continues validly with remembered width");

    /* 7d: Both lines & road edges lost beyond coasting/integrity hold (120 ticks = 3.0 s > 2.5 s) -> safe disengage */
    ctx.yr_rps = 0.0f;
    for (int k = 0; k < 120; ++k) {
        fill_nominal_inputs(&in, 6025000ULL + (uint64_t)k * 25000ULL, (uint8_t)(42 + k),
                            25.0f, 0.0f, 0.0f, 0.0f, 3.6f, true, true,
                            PP_REQUEST_STATE_REQUEST, PP_REQUEST_STATE_STANDBY, PP_REQUEST_STATE_STANDBY,
                            PP_SIDE_NONE, false);
        in.lane_model.message.road_edges[0].status = PP_LINE_STATUS_LOST;
        in.lane_model.message.road_edges[0].confidence = 0.0f;
        in.lane_model.message.road_edges[1].status = PP_LINE_STATUS_LOST;
        in.lane_model.message.road_edges[1].confidence = 0.0f;
        pp_step(mem, &in, mock_ego_motion, &ctx, &out);
    }
    CHECK(!out.path_status.path_valid && out.path_status.active_function == PP_ACTIVE_FUNCTION_NONE,
          "Prolonged both-lines-lost safely disengages (path_valid=false, active=NONE)");

    free(mem);
}

/* UT-08: Timing / WCET & Full SWC Bitwise Determinism (HWA-SWR-011) */
static void test_ut08_timing_and_determinism(void) {
    printf("[UT-08] Single-Thread Timing (WCET) & Full SWC Determinism...\n");
    size_t sz = pp_state_size();
    uint64_t *memA = (uint64_t *)calloc(1, sz + 64U);
    uint64_t *memB = (uint64_t *)calloc(1, sz + 64U);
    pp_vehicle_config_t cfg = make_nominal_vehicle();
    pp_init(memA, sz, &cfg);
    pp_init(memB, sz, &cfg);

    pp_planner_inputs_t in;
    pp_planner_outputs_t outA, outB;
    ego_motion_ctx_t ctx = {25.0f, 0.0f};

    double sum_ms = 0.0, max_ms = 0.0;
    bool det_ok = true;
    const int N = 200;
    for (int k = 0; k < N; ++k) {
        fill_nominal_inputs(&in, 1000000ULL + (uint64_t)k * 25000ULL, (uint8_t)(k + 1),
                            25.0f, 0.05f * sinf(0.1f * (float)k), 0.0f, 0.0005f, 3.6f,
                            false, false,
                            PP_REQUEST_STATE_REQUEST, PP_REQUEST_STATE_STANDBY, PP_REQUEST_STATE_STANDBY,
                            PP_SIDE_NONE, false);
        double t0 = now_ms();
        pp_step(memA, &in, mock_ego_motion, &ctx, &outA);
        double dt = now_ms() - t0;
        if (k >= 10) { /* exclude initial cold-cache warmup */
            sum_ms += dt;
            if (dt > max_ms) max_ms = dt;
        }
        pp_step(memB, &in, mock_ego_motion, &ctx, &outB);
        if (memcmp(&outA, &outB, sizeof(outA)) != 0) {
            det_ok = false;
        }
    }
    double mean_ms = sum_ms / (double)(N - 10);
    printf("        200-step single-thread latency: mean = %.3f ms, max = %.3f ms (40 Hz budget = 25.0 ms)\n",
           mean_ms, max_ms);
    CHECK(det_ok, "Full SWC pp_step is 100% bitwise deterministic");
    CHECK(mean_ms < 10.0 && max_ms < 25.0, "Mean < 10 ms and WCET < 25 ms (40 Hz real-time)");

    free(memA);
    free(memB);
}

int main(void) {
    printf("=== SWC_HWA_Planner v4.0.0 Unit & SWC Verification ===\n");
    test_ut01_init_and_footprint();
    test_ut02_input_monitor_and_faults();
    test_ut03_hfsm_arbitration();
    test_ut04_tcn_v4_core();
    test_ut05_cilqr_optimizer();
    test_ut06_07_closed_loop_and_contract();
    test_ut08_timing_and_determinism();

    printf("\n=== SUMMARY: %d PASSED, %d FAILED ===\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
