/*
 * SWC_HWA_Planner v4.0.0 — Real-Hardware & Cross-ECU Benchmark Harness (C11)
 *
 * Portable across:
 *   - Windows x86_64 (QueryPerformanceCounter + __rdtscp + core pinning)
 *   - Linux / QNX AArch64 (NVIDIA DRIVE Orin / TI TDA4VM: clock_gettime + cntvct_el0)
 *
 * Measures:
 *   - End-to-end pp_step() across 6 workload profiles (P1..P6, warm & cold-cache)
 *   - Per-SWU isolated latency & cycles: SWU-2 (TCN FP32) and SWU-4 (AL-CILQR FP64)
 *   - Mean, p50, p95, p99, Stddev, Jitter (p99-p50, max-min), WCET (max)
 *   - Exact pp_state_size(), zero-NaN verification, and JSON output for analysis
 */

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <intrin.h>
#elif defined(__linux__) || defined(__QNX__)
#include <time.h>
#include <sched.h>
#endif

#include "pp_planner.h"
#include "hwa_tcn_inference.h"
#include "neural_cilqr_opt.h"

/* ---- Portable High-Resolution Timer & Cycle Counter ---- */

#if defined(_WIN32)
static LARGE_INTEGER g_qpc_freq;

static void timer_init(void) {
    QueryPerformanceFrequency(&g_qpc_freq);
    /* Pin to core 0 and elevate priority to reduce OS scheduling jitter */
    SetThreadAffinityMask(GetCurrentThread(), (DWORD_PTR)1U);
    SetPriorityClass(GetCurrentProcess(), HIGH_PRIORITY_CLASS);
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
}

static inline double now_us(void) {
    LARGE_INTEGER c;
    QueryPerformanceCounter(&c);
    return (double)c.QuadPart * 1e6 / (double)g_qpc_freq.QuadPart;
}

static inline uint64_t read_cycles(void) {
    unsigned int aux = 0;
    return __rdtscp(&aux);
}
#else
static void timer_init(void) {
#if defined(__linux__)
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    CPU_SET(0, &cpuset);
    (void)sched_setaffinity(0, sizeof(cpuset), &cpuset);
#endif
}

static inline double now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}

static inline uint64_t read_cycles(void) {
#if defined(__aarch64__)
    uint64_t v = 0;
    __asm__ __volatile__("isb; mrs %0, cntvct_el0" : "=r"(v));
    return v;
#elif defined(__x86_64__)
    unsigned int lo = 0, hi = 0;
    __asm__ __volatile__("rdtscp" : "=a"(lo), "=d"(hi) : : "rcx");
    return ((uint64_t)hi << 32) | lo;
#else
    return (uint64_t)(now_us() * 1000.0);
#endif
}
#endif

/* Calibrate cycle counter tick frequency in GHz over ~50 ms */
static double calibrate_tsc_ghz(void) {
    const double t0 = now_us();
    const uint64_t c0 = read_cycles();
    volatile uint64_t sink = 0;
    while ((now_us() - t0) < 50000.0) {
        sink += 1U;
    }
    const uint64_t c1 = read_cycles();
    const double t1 = now_us();
    (void)sink;
    const double dt_us = t1 - t0;
    if (dt_us <= 0.0) {
        return 1.0;
    }
    return (double)(c1 - c0) / (dt_us * 1000.0); /* cycles / ns = GHz */
}

/* ---- Cache Thrash Buffer (8 MB > L2/L3 working set) ---- */
#define THRASH_BYTES (8U * 1024U * 1024U)
static uint8_t g_thrash_buf[THRASH_BYTES];
static volatile uint32_t g_thrash_sink = 0;

static void thrash_caches(uint32_t seed) {
    uint32_t acc = seed;
    for (size_t i = 0; i < THRASH_BYTES; i += 64U) {
        g_thrash_buf[i] = (uint8_t)(g_thrash_buf[i] + 1U);
        acc += g_thrash_buf[i];
    }
    g_thrash_sink ^= acc;
}

/* ---- Statistics Helper ---- */
typedef struct {
    int count;
    double mean_us;
    double std_us;
    double min_us;
    double p50_us;
    double p95_us;
    double p99_us;
    double max_us;
    double mean_cycles;
    double max_cycles;
    int valid_traj_count;
    int nan_count;
} bench_stats_t;

static int cmp_double(const void *a, const void *b) {
    const double da = *(const double *)a;
    const double db = *(const double *)b;
    return (da < db) ? -1 : ((da > db) ? 1 : 0);
}

static bench_stats_t compute_stats(double *times_us, double *cycles, int n,
                                   int valid_traj_count, int nan_count) {
    bench_stats_t s;
    memset(&s, 0, sizeof(s));
    s.count = n;
    s.valid_traj_count = valid_traj_count;
    s.nan_count = nan_count;
    if (n <= 0) {
        return s;
    }

    double sum_t = 0.0, sum_c = 0.0, max_c = 0.0;
    for (int i = 0; i < n; ++i) {
        sum_t += times_us[i];
        sum_c += cycles[i];
        if (cycles[i] > max_c) {
            max_c = cycles[i];
        }
    }
    s.mean_us = sum_t / (double)n;
    s.mean_cycles = sum_c / (double)n;
    s.max_cycles = max_c;

    double var = 0.0;
    for (int i = 0; i < n; ++i) {
        const double d = times_us[i] - s.mean_us;
        var += d * d;
    }
    s.std_us = sqrt(var / (double)n);

    qsort(times_us, (size_t)n, sizeof(double), cmp_double);
    s.min_us = times_us[0];
    s.p50_us = times_us[(int)(0.50 * (double)(n - 1))];
    s.p95_us = times_us[(int)(0.95 * (double)(n - 1))];
    s.p99_us = times_us[(int)(0.99 * (double)(n - 1))];
    s.max_us = times_us[n - 1];
    return s;
}

/* ---- Planner Helpers ---- */
typedef struct {
    float v_mps;
    float yr_rps;
} ego_motion_ctx_t;

static void bench_ego_motion(void *context,
                             const pp_ego_motion_request_t *req,
                             pp_ego_motion_response_t *res) {
    const ego_motion_ctx_t *ctx = (const ego_motion_ctx_t *)context;
    memset(res, 0, sizeof(*res));
    if (!ctx || !req || req->t2_us < req->t1_us) {
        res->valid = false;
        return;
    }
    const float dt = (float)(req->t2_us - req->t1_us) * 1e-6f;
    res->valid = true;
    res->dx = ctx->v_mps * dt;
    res->dy = 0.0f;
    res->dyaw = ctx->yr_rps * dt;
}

static pp_vehicle_config_t make_ev_vehicle(void) {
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

static void add_object(pp_planner_inputs_t *in, uint32_t id,
                       float x, float y, float vx, float vy,
                       float length, float width) {
    if (in->object_list.message.num_objects >= PP_MAX_OBJECTS) {
        return;
    }
    pp_object_t *o = &in->object_list.message.objects[in->object_list.message.num_objects++];
    o->id = id;
    o->x = x;
    o->y = y;
    o->vx = vx;
    o->vy = vy;
    o->heading = 0.0f;
    o->length = length;
    o->width = width;
    o->existence_probability = 0.95f;
}

static void fill_profile_inputs(pp_planner_inputs_t *in,
                                int profile_id,
                                int step_idx,
                                uint64_t t0_us,
                                uint8_t ctr,
                                ego_motion_ctx_t *em_ctx) {
    memset(in, 0, sizeof(*in));
    in->t0_us = t0_us;

    float v_mps = 25.0f;
    float c0 = 0.0f;
    float c1 = 0.0f;
    float c2 = 0.0f;
    float lane_w = 3.5f;
    bool left_lost = false;
    bool right_lost = false;
    bool dense_objs = false;
    bool lead_only = false;

    const float phase = 0.03f * (float)step_idx;

    switch (profile_id) {
        case 0: /* P1_STRAIGHT_NOMINAL */
            v_mps = 25.0f;
            c0 = 0.02f * sinf(phase);
            c2 = 0.0f;
            lane_w = 3.6f;
            break;
        case 1: /* P2_CURVE_HIGH_SPEED */
            v_mps = 30.0f;
            c0 = 0.08f * sinf(phase);
            c1 = 0.01f * cosf(phase);
            c2 = 0.0020f; /* R = 250 m, ay = 3.6 m/s^2 -> triggers ay limit */
            lane_w = 3.5f;
            break;
        case 2: /* P3_DENSE_TRAFFIC_8OBJ */
            v_mps = 26.0f;
            c0 = 0.12f * sinf(phase);
            c1 = 0.015f * cosf(phase);
            c2 = 0.0014f;
            lane_w = 3.5f;
            dense_objs = true;
            break;
        case 3: /* P4_CORRIDOR_SQUEEZE_WCET */
        case 5: /* P6_COLD_CACHE_STRESS (same worst-case workload) */
            v_mps = 30.0f;
            c0 = 0.45f * sinf(0.05f * (float)step_idx);
            c1 = 0.035f * cosf(0.05f * (float)step_idx);
            c2 = 0.0022f; /* tight curve + large offset + narrow lane + 8 objs */
            lane_w = 3.1f;
            dense_objs = true;
            break;
        case 4: /* P5_LEAD_FOLLOW_BLIND */
            v_mps = 22.0f;
            c0 = 0.0f;
            c2 = 0.0008f;
            lane_w = 3.5f;
            left_lost = true;
            right_lost = true;
            lead_only = true;
            break;
        default:
            break;
    }

    em_ctx->v_mps = v_mps;
    em_ctx->yr_rps = v_mps * (2.0f * c2);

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

    in->lane_model.message.lines[1].c0 = c0 + 0.5f * lane_w;
    in->lane_model.message.lines[1].c1 = c1;
    in->lane_model.message.lines[1].c2 = c2;
    in->lane_model.message.lines[1].view_range_end = 80.0f;
    in->lane_model.message.lines[1].confidence = left_lost ? 0.0f : 0.95f;
    in->lane_model.message.lines[1].type = PP_LINE_TYPE_DASHED;
    in->lane_model.message.lines[1].crossable = true;
    in->lane_model.message.lines[1].status = left_lost ? PP_LINE_STATUS_LOST : PP_LINE_STATUS_MEASURED;

    in->lane_model.message.lines[2].c0 = c0 - 0.5f * lane_w;
    in->lane_model.message.lines[2].c1 = c1;
    in->lane_model.message.lines[2].c2 = c2;
    in->lane_model.message.lines[2].view_range_end = 80.0f;
    in->lane_model.message.lines[2].confidence = right_lost ? 0.0f : 0.95f;
    in->lane_model.message.lines[2].type = PP_LINE_TYPE_SOLID;
    in->lane_model.message.lines[2].crossable = false;
    in->lane_model.message.lines[2].status = right_lost ? PP_LINE_STATUS_LOST : PP_LINE_STATUS_MEASURED;

    in->lane_model.message.road_edges[0].c0 = c0 + 0.5f * lane_w + 1.5f;
    in->lane_model.message.road_edges[0].c1 = c1;
    in->lane_model.message.road_edges[0].c2 = c2;
    in->lane_model.message.road_edges[0].view_range_end = 80.0f;
    in->lane_model.message.road_edges[0].confidence = 0.90f;
    in->lane_model.message.road_edges[0].type = PP_ROAD_EDGE_TYPE_GUARDRAIL;
    in->lane_model.message.road_edges[0].status = PP_LINE_STATUS_MEASURED;

    in->lane_model.message.road_edges[1].c0 = c0 - 0.5f * lane_w - 1.5f;
    in->lane_model.message.road_edges[1].c1 = c1;
    in->lane_model.message.road_edges[1].c2 = c2;
    in->lane_model.message.road_edges[1].view_range_end = 80.0f;
    in->lane_model.message.road_edges[1].confidence = 0.90f;
    in->lane_model.message.road_edges[1].type = PP_ROAD_EDGE_TYPE_GUARDRAIL;
    in->lane_model.message.road_edges[1].status = PP_LINE_STATUS_MEASURED;

    /* Object list */
    in->object_list.present = true;
    in->object_list.rx_us = t0_us;
    in->object_list.message.header.stamp_us = t0_us;
    in->object_list.message.header.counter = ctr;
    in->object_list.message.header.valid = true;
    in->object_list.message.header.frame_id = PP_FRAME_ID_BASE_LINK;
    in->object_list.message.num_objects = 0;

    if (dense_objs) {
        /* 8 surrounding vehicles (lead + encroaching truck + left/right neighbors) */
        add_object(in, 101U, 35.0f, c0 + c2 * 35.0f * 35.0f, v_mps - 1.0f, 0.0f, 4.6f, 1.9f);
        add_object(in, 102U, 18.0f, c0 + 2.55f + c2 * 18.0f * 18.0f, v_mps - 2.0f, 0.0f, 11.0f, 2.5f);
        add_object(in, 103U, 24.0f, c0 - 2.75f + c2 * 24.0f * 24.0f, v_mps + 1.5f, 0.0f, 4.8f, 2.0f);
        add_object(in, 104U, 48.0f, c0 + 3.4f + c2 * 48.0f * 48.0f, v_mps, 0.0f, 4.5f, 1.85f);
        add_object(in, 105U, 55.0f, c0 - 3.4f + c2 * 55.0f * 55.0f, v_mps - 0.5f, 0.0f, 4.7f, 1.9f);
        add_object(in, 106U, 8.0f,  c0 + 3.2f + c2 * 8.0f * 8.0f, v_mps + 2.0f, 0.0f, 4.4f, 1.85f);
        add_object(in, 107U, -10.0f, c0 - 3.3f, v_mps + 1.0f, 0.0f, 4.6f, 1.9f);
        add_object(in, 108U, 68.0f, c0 + c2 * 68.0f * 68.0f, v_mps, 0.0f, 5.0f, 2.0f);
    } else if (lead_only) {
        add_object(in, 201U, 28.0f, c0 + c2 * 28.0f * 28.0f, v_mps, 0.0f, 4.6f, 1.9f);
    }

    /* IMU / Steering / Speed / VehicleState */
    in->imu.present = true;
    in->imu.rx_us = t0_us;
    in->imu.message.header.stamp_us = t0_us;
    in->imu.message.header.counter = ctr;
    in->imu.message.header.valid = true;
    in->imu.message.yaw_rate_rps = v_mps * (2.0f * c2);
    in->imu.message.accel_x_mps2 = 0.0f;
    in->imu.message.accel_y_mps2 = v_mps * v_mps * (2.0f * c2);

    in->steering.present = true;
    in->steering.rx_us = t0_us;
    in->steering.message.header.stamp_us = t0_us;
    in->steering.message.header.counter = ctr;
    in->steering.message.header.valid = true;
    in->steering.message.steering_wheel_angle_rad = 15.0f * atanf(2.85f * 2.0f * c2);
    in->steering.message.steering_wheel_rate_rps = 0.0f;

    in->speed.present = true;
    in->speed.rx_us = t0_us;
    in->speed.message.header.stamp_us = t0_us;
    in->speed.message.header.counter = ctr;
    in->speed.message.header.valid = true;
    in->speed.message.speed_mps = v_mps;
    in->speed.message.direction = PP_DIRECTION_FORWARD;

    in->vehicle_state.present = true;
    in->vehicle_state.rx_us = t0_us;
    in->vehicle_state.message.header.stamp_us = t0_us;
    in->vehicle_state.message.header.counter = ctr;
    in->vehicle_state.message.header.valid = true;
    in->vehicle_state.message.header.frame_id = PP_FRAME_ID_BASE_LINK;
    in->vehicle_state.message.lateral_velocity = 0.0f;
    in->vehicle_state.message.lateral_velocity_variance = 0.01f;
    in->vehicle_state.message.slip_angle = 0.0f;

    /* Function requests: HWA active */
    in->function_requests.present = true;
    in->function_requests.rx_us = t0_us;
    in->function_requests.message.header.stamp_us = t0_us;
    in->function_requests.message.header.counter = ctr;
    in->function_requests.message.header.valid = true;
    in->function_requests.message.driver_override = false;
    in->function_requests.message.requests[0].state = PP_REQUEST_STATE_REQUEST;
    in->function_requests.message.requests[1].state = PP_REQUEST_STATE_STANDBY;
    in->function_requests.message.requests[2].state = PP_REQUEST_STATE_STANDBY;

    /* Longitudinal plan */
    in->longitudinal_plan.present = true;
    in->longitudinal_plan.rx_us = t0_us;
    in->longitudinal_plan.message.header.stamp_us = t0_us;
    in->longitudinal_plan.message.header.counter = ctr;
    in->longitudinal_plan.message.header.valid = true;
    in->longitudinal_plan.message.header.frame_id = PP_FRAME_ID_BASE_LINK;
    in->longitudinal_plan.message.mode = lead_only ? PP_LONGITUDINAL_MODE_FOLLOW : PP_LONGITUDINAL_MODE_CRUISE;
    in->longitudinal_plan.message.target_id = lead_only ? 201U : (dense_objs ? 101U : 0U);
    for (uint32_t i = 0; i < PP_LONGITUDINAL_PLAN_POINTS; ++i) {
        in->longitudinal_plan.message.points[i].v = v_mps;
        in->longitudinal_plan.message.points[i].a = 0.0f;
    }
}

static bool trajectory_has_nan(const pp_planner_outputs_t *out) {
    if (!out->trajectory_sent) {
        return false;
    }
    for (uint32_t i = 0; i < PP_TRAJECTORY_POINTS; ++i) {
        const pp_pose2d_t p = out->trajectory.points[i].pose;
        if (!isfinite(p.x) || !isfinite(p.y) || !isfinite(p.yaw) ||
            !isfinite(out->trajectory.points[i].curvature)) {
            return true;
        }
    }
    return false;
}

static bench_stats_t run_pp_profile(int profile_id, int warmup_steps, int meas_steps, bool cold_cache) {
    static uint64_t state_mem[8192]; /* 64 KB aligned */
    const size_t state_sz = pp_state_size();
    const pp_vehicle_config_t vcfg = make_ev_vehicle();
    (void)pp_init(state_mem, state_sz, &vcfg);

    pp_planner_inputs_t in;
    pp_planner_outputs_t out;
    ego_motion_ctx_t em_ctx = {25.0f, 0.0f};
    uint64_t t0_us = 1000000ULL;
    uint8_t ctr = 1U;

    /* Warmup (also fills the 80-step TCN history ring buffer so steady-state inference runs) */
    for (int i = 0; i < warmup_steps; ++i) {
        fill_profile_inputs(&in, profile_id, i, t0_us, ctr, &em_ctx);
        pp_step(state_mem, &in, bench_ego_motion, &em_ctx, &out);
        t0_us += PP_PLANNER_PERIOD_US;
        ctr = (uint8_t)((ctr + 1U) & 0xFFU);
    }

    double *times = (double *)malloc((size_t)meas_steps * sizeof(double));
    double *cycs  = (double *)malloc((size_t)meas_steps * sizeof(double));
    int valid_cnt = 0;
    int nan_cnt = 0;

    for (int i = 0; i < meas_steps; ++i) {
        fill_profile_inputs(&in, profile_id, warmup_steps + i, t0_us, ctr, &em_ctx);
        if (cold_cache) {
            thrash_caches((uint32_t)i);
        }
        const double ts0 = now_us();
        const uint64_t c0 = read_cycles();
        pp_step(state_mem, &in, bench_ego_motion, &em_ctx, &out);
        const uint64_t c1 = read_cycles();
        const double ts1 = now_us();

        times[i] = ts1 - ts0;
        cycs[i] = (double)(c1 - c0);
        if (out.trajectory_sent) {
            valid_cnt++;
        }
        if (trajectory_has_nan(&out)) {
            nan_cnt++;
        }
        t0_us += PP_PLANNER_PERIOD_US;
        ctr = (uint8_t)((ctr + 1U) & 0xFFU);
    }

    bench_stats_t st = compute_stats(times, cycs, meas_steps, valid_cnt, nan_cnt);
    free(times);
    free(cycs);
    return st;
}

/* Isolated SWU-2 (TCN FP32) benchmark */
static bench_stats_t run_swu2_tcn_isolated(int meas_steps, bool cold_cache) {
    static float raw_obs[HWA_HISTORY_STEPS][HWA_NUM_OBS];
    static float acc_hist[HWA_HISTORY_STEPS][HWA_OBJ_FEATURES];
    static float recent_objs[4][HWA_MAX_OBJECTS][HWA_OBJ_FEATURES];
    float out_flat[HWA_OUT_TOTAL];

    for (int t = 0; t < HWA_HISTORY_STEPS; ++t) {
        for (int f = 0; f < HWA_NUM_OBS; ++f) {
            raw_obs[t][f] = 0.05f * sinf((float)(t + f));
        }
        for (int f = 0; f < HWA_OBJ_FEATURES; ++f) {
            acc_hist[t][f] = 0.02f * cosf((float)(t + f));
        }
    }
    for (int k = 0; k < 4; ++k) {
        for (int o = 0; o < HWA_MAX_OBJECTS; ++o) {
            for (int f = 0; f < HWA_OBJ_FEATURES; ++f) {
                recent_objs[k][o][f] = 0.01f * (float)((k + o + f) % 7);
            }
        }
    }

    /* Warmup */
    for (int i = 0; i < 20; ++i) {
        hwa_tcn_predict_raw(raw_obs, acc_hist, recent_objs, out_flat);
    }

    double *times = (double *)malloc((size_t)meas_steps * sizeof(double));
    double *cycs  = (double *)malloc((size_t)meas_steps * sizeof(double));
    int nan_cnt = 0;

    for (int i = 0; i < meas_steps; ++i) {
        raw_obs[HWA_HISTORY_STEPS - 1][0] = 0.001f * (float)(i & 15);
        if (cold_cache) {
            thrash_caches((uint32_t)i);
        }
        const double ts0 = now_us();
        const uint64_t c0 = read_cycles();
        hwa_tcn_predict_raw(raw_obs, acc_hist, recent_objs, out_flat);
        const uint64_t c1 = read_cycles();
        const double ts1 = now_us();

        times[i] = ts1 - ts0;
        cycs[i] = (double)(c1 - c0);
        if (!isfinite(out_flat[0])) {
            nan_cnt++;
        }
    }

    bench_stats_t st = compute_stats(times, cycs, meas_steps, meas_steps, nan_cnt);
    free(times);
    free(cycs);
    return st;
}

/* Isolated SWU-4 (AL-CILQR FP64) benchmark */
static bench_stats_t run_swu4_cilqr_isolated(int meas_steps, bool stress_8obj, int *out_max_iters) {
    neural_cilqr_input_t in;
    cilqr_warm_start_t warm;
    neural_cilqr_output_t out;
    memset(&in, 0, sizeof(in));
    cilqr_warm_start_reset(&warm);

    in.d0 = stress_8obj ? 0.45f : 0.05f;
    in.d_dot0 = stress_8obj ? 0.35f : 0.02f;
    in.d_ddot0 = 0.0f;
    in.delta0 = 0.01f;
    in.has_delta0 = true;
    in.tcn_y_T = stress_8obj ? -0.25f : 0.0f;
    in.tcn_y_dot_T = 0.0f;
    in.tcn_y_ddot_T = 0.0f;
    in.tcn_log_sigma_y = -2.0f;
    in.has_waypoints = true;
    for (int w = 0; w < 5; ++w) {
        in.tcn_y_wp[w] = in.d0 * (1.0f - 0.2f * (float)(w + 1));
    }
    in.vehicle_width_m = 2.05f;
    in.actuator_delay_s = 0.08f;
    in.wheelbase_m = 2.85f;
    in.steering_ratio = 15.0f;
    in.max_wheel_angle_rad = 0.55f;
    in.max_steering_wheel_rate_rps = 6.0f;
    in.ay_limit_mps2 = 3.0f;
    in.jerk_limit_mps3 = 3.0f;
    in.lane_width_m = stress_8obj ? 3.1f : 3.6f;

    const float v = stress_8obj ? 30.0f : 25.0f;
    const float kappa = stress_8obj ? 0.0044f : 0.0f;
    for (int k = 0; k < CILQR_NUM_POINTS; ++k) {
        in.x_pts[k] = v * 0.1f * (float)k;
        in.v_pts[k] = v;
        in.center_y[k] = 0.5f * kappa * in.x_pts[k] * in.x_pts[k];
        in.center_slope[k] = kappa * in.x_pts[k];
        in.road_kappa[k] = kappa;
    }

    if (stress_8obj) {
        in.num_objects = 8;
        const float xs[8] = {35.0f, 18.0f, 24.0f, 48.0f, 55.0f, 8.0f, 65.0f, 75.0f};
        const float ds[8] = {0.0f, 2.55f, -2.75f, 3.4f, -3.4f, 3.2f, -3.3f, 0.0f};
        for (int j = 0; j < 8; ++j) {
            in.objects[j].x = xs[j];
            in.objects[j].d_frenet = ds[j];
            in.objects[j].vx = v - 1.0f;
            in.objects[j].length = (j == 1) ? 11.0f : 4.6f;
            in.objects[j].width = (j == 1) ? 2.5f : 1.9f;
        }
    }

    for (int i = 0; i < 20; ++i) {
        neural_cilqr_solve(&in, &warm, &out);
    }

    double *times = (double *)malloc((size_t)meas_steps * sizeof(double));
    double *cycs  = (double *)malloc((size_t)meas_steps * sizeof(double));
    int nan_cnt = 0;
    int max_iters = 0;

    for (int i = 0; i < meas_steps; ++i) {
        if (stress_8obj) {
            /* Cold warm-start forces full outer*inner AL-CILQR iterations */
            cilqr_warm_start_reset(&warm);
            in.d0 = 0.45f * sinf(0.1f * (float)i);
        }
        const double ts0 = now_us();
        const uint64_t c0 = read_cycles();
        neural_cilqr_solve(&in, &warm, &out);
        const uint64_t c1 = read_cycles();
        const double ts1 = now_us();

        times[i] = ts1 - ts0;
        cycs[i] = (double)(c1 - c0);
        if (out.total_ilqr_iters > max_iters) {
            max_iters = out.total_ilqr_iters;
        }
        if (!isfinite(out.d[15])) {
            nan_cnt++;
        }
    }

    if (out_max_iters) {
        *out_max_iters = max_iters;
    }
    bench_stats_t st = compute_stats(times, cycs, meas_steps, meas_steps, nan_cnt);
    free(times);
    free(cycs);
    return st;
}

static void write_stats_json(FILE *fp, const char *name, const bench_stats_t *s, bool trailing_comma) {
    fprintf(fp,
        "    \"%s\": {\n"
        "      \"count\": %d,\n"
        "      \"mean_us\": %.3f,\n"
        "      \"std_us\": %.3f,\n"
        "      \"min_us\": %.3f,\n"
        "      \"p50_us\": %.3f,\n"
        "      \"p95_us\": %.3f,\n"
        "      \"p99_us\": %.3f,\n"
        "      \"max_us\": %.3f,\n"
        "      \"jitter_p99_p50_us\": %.3f,\n"
        "      \"jitter_max_min_us\": %.3f,\n"
        "      \"mean_cycles\": %.1f,\n"
        "      \"max_cycles\": %.1f,\n"
        "      \"valid_traj_count\": %d,\n"
        "      \"nan_count\": %d\n"
        "    }%s\n",
        name, s->count,
        s->mean_us, s->std_us, s->min_us, s->p50_us, s->p95_us, s->p99_us, s->max_us,
        s->p99_us - s->p50_us, s->max_us - s->min_us,
        s->mean_cycles, s->max_cycles,
        s->valid_traj_count, s->nan_count,
        trailing_comma ? "," : "");
}

int main(int argc, char **argv) {
    const char *build_label = (argc >= 2) ? argv[1] : "portable";
    const char *out_path = (argc >= 3) ? argv[2] : "bench_result.json";

    timer_init();
    const double tsc_ghz = calibrate_tsc_ghz();
    const size_t state_bytes = pp_state_size();

    printf("=== SWC_HWA_Planner Hardware Benchmark [%s] ===\n", build_label);
    printf("Version      : %s\n", pp_version());
    printf("State Size   : %zu bytes\n", state_bytes);
    printf("TSC Freq     : %.4f GHz\n", tsc_ghz);

    /* 6 end-to-end profiles (100-step warmup fills 80-step TCN ring) */
    const char *profile_names[6] = {
        "P1_STRAIGHT_NOMINAL",
        "P2_CURVE_HIGH_SPEED",
        "P3_DENSE_TRAFFIC_8OBJ",
        "P4_CORRIDOR_SQUEEZE_WCET",
        "P5_LEAD_FOLLOW_BLIND",
        "P6_COLD_CACHE_STRESS"
    };
    const int profile_steps[6] = {1000, 1000, 1000, 1000, 1000, 200};
    bench_stats_t prof_stats[6];

    for (int p = 0; p < 6; ++p) {
        const bool cold = (p == 5);
        prof_stats[p] = run_pp_profile(p, 100, profile_steps[p], cold);
        printf("  %-26s | mean=%7.1f us | p50=%7.1f | p99=%7.1f | WCET=%7.1f us | cyc=%.0f\n",
               profile_names[p],
               prof_stats[p].mean_us, prof_stats[p].p50_us,
               prof_stats[p].p99_us, prof_stats[p].max_us,
               prof_stats[p].mean_cycles);
    }

    /* Per-SWU isolated measurements */
    const bench_stats_t tcn_warm = run_swu2_tcn_isolated(500, false);
    const bench_stats_t tcn_cold = run_swu2_tcn_isolated(200, true);
    int cilqr_nom_iters = 0, cilqr_wc_iters = 0;
    const bench_stats_t cilqr_nom = run_swu4_cilqr_isolated(500, false, &cilqr_nom_iters);
    const bench_stats_t cilqr_wc  = run_swu4_cilqr_isolated(500, true,  &cilqr_wc_iters);

    printf("  %-26s | mean=%7.1f us | p99=%7.1f | WCET=%7.1f us\n",
           "SWU2_TCN_WARM", tcn_warm.mean_us, tcn_warm.p99_us, tcn_warm.max_us);
    printf("  %-26s | mean=%7.1f us | p99=%7.1f | WCET=%7.1f us\n",
           "SWU2_TCN_COLD", tcn_cold.mean_us, tcn_cold.p99_us, tcn_cold.max_us);
    printf("  %-26s | mean=%7.1f us | p99=%7.1f | WCET=%7.1f us (max_iters=%d)\n",
           "SWU4_CILQR_NOMINAL", cilqr_nom.mean_us, cilqr_nom.p99_us, cilqr_nom.max_us, cilqr_nom_iters);
    printf("  %-26s | mean=%7.1f us | p99=%7.1f | WCET=%7.1f us (max_iters=%d)\n",
           "SWU4_CILQR_STRESS_8OBJ", cilqr_wc.mean_us, cilqr_wc.p99_us, cilqr_wc.max_us, cilqr_wc_iters);

    FILE *fp = fopen(out_path, "w");
    if (!fp) {
        fprintf(stderr, "ERROR: cannot open %s for writing\n", out_path);
        return 1;
    }

    fprintf(fp, "{\n");
    fprintf(fp, "  \"build_label\": \"%s\",\n", build_label);
    fprintf(fp, "  \"pp_version\": \"%s\",\n", pp_version());
    fprintf(fp, "  \"pp_state_size_bytes\": %zu,\n", state_bytes);
    fprintf(fp, "  \"tsc_freq_ghz\": %.6f,\n", tsc_ghz);
    fprintf(fp, "  \"cilqr_nominal_max_iters\": %d,\n", cilqr_nom_iters);
    fprintf(fp, "  \"cilqr_stress_max_iters\": %d,\n", cilqr_wc_iters);
    fprintf(fp, "  \"profiles\": {\n");
    for (int p = 0; p < 6; ++p) {
        write_stats_json(fp, profile_names[p], &prof_stats[p], p < 5);
    }
    fprintf(fp, "  },\n");
    fprintf(fp, "  \"swu_isolated\": {\n");
    write_stats_json(fp, "SWU2_TCN_WARM", &tcn_warm, true);
    write_stats_json(fp, "SWU2_TCN_COLD", &tcn_cold, true);
    write_stats_json(fp, "SWU4_CILQR_NOMINAL", &cilqr_nom, true);
    write_stats_json(fp, "SWU4_CILQR_STRESS_8OBJ", &cilqr_wc, false);
    fprintf(fp, "  }\n");
    fprintf(fp, "}\n");
    fclose(fp);
    printf("Saved JSON -> %s\n", out_path);
    return 0;
}
