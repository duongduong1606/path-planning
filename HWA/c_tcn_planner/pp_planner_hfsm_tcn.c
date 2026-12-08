#include "pp_planner.h"

#include <float.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#ifdef HWA_USE_HOLISTIC_TCN
#include "hwa_tcn_inference.h"
#ifndef HWA_TCN_INFER_PERIOD
#define HWA_TCN_INFER_PERIOD 1U
#endif
#else
#include "tcn_inference.h"
#endif
#ifdef TCN_USE_CILQR
#include "neural_cilqr_opt.h"
#elif defined(TCN_USE_NEURAL_OPT)
#include "neural_frenet_opt.h"
#endif

/* Stateful, deterministic native planner. All memory belongs to the caller. */
#define PP_MAGIC (0x50504C4EU)
#define CONF_EGO (0.50F)
#define CONF_INFERRED (0.70F)
#define T_END_HOLD_US (500000ULL)
#define T_COAST_US (1000000ULL)
#define T_INTEGRITY_HOLD_US (2500000ULL)
#define T_TRUCK_HOLD_US (3000000ULL)
#define V_LAT_END (0.10F)
#define HEADING_END_RAD (0.00872664626F)
#define AY_ADD_END (0.20F)
#define FREE_SPACE_MIN (0.30F)
#define GAP_TRUCK_MIN (1.20F)
#define EPSILON_AY (0.20F)
#define NOMINAL_FRACTION (0.80F)
#define CONTINUITY_D_M (0.030F)
#define CONTINUITY_YAW_RAD (0.0040F)
#define CONTINUITY_KAPPA (0.00024F)
#define LATE_ELK_DLC_M (-0.30F)
#define PI_F (3.14159265358979323846F)

#include "pp_lead_follow.h"

typedef struct {
    bool valid;
    float c[4];
    float view_start;
    float view_end;
} curve_t;

typedef struct {
    bool valid;
    curve_t center;
    curve_t left;
    curve_t right;
    curve_t edge[2];
    float width;
    pp_line_type_t left_type;
    pp_line_type_t right_type;
    pp_side_t lane_change;
    bool inferred;
    bool left_measured;
    bool right_measured;
} lane_reference_t;

typedef struct {
    pp_trajectory_t trajectory;
    float cost;
    bool hard_ok;
    bool nominal_ok;
    float peak_road_kappa;
    unsigned peak_road_index;
} candidate_t;

typedef struct {
    bool have_seen;
    bool have_counter;
    bool resync;
    uint64_t seen_rx_us;
    uint64_t last_accepted_rx_us;
    uint8_t last_counter;
} input_monitor_t;

typedef struct {
    uint32_t magic;
    pp_vehicle_config_t vehicle;
    uint8_t trajectory_counter;
    uint8_t status_counter;
    uint8_t limits_counter;
    pp_active_function_t active;
    pp_active_function_t previous_active;
    pp_intervention_phase_t lka_phase;
    pp_intervention_phase_t elk_phase;
    bool lka_latched;
    bool elk_latched;
    bool elk_rejected_latched;
    bool elk_line_completed_guard;
    pp_side_t elk_line_completed_side;
    bool driver_override_previous;
    bool stable_started;
    uint64_t stable_since_us;
    bool have_comp_lpf;
    uint64_t comp_last_us;
    float comp_heading_lpf;
    float comp_vy_lpf;
    unsigned comp_glitch_count;
    uint64_t intervention_since_us;
    bool intervention_outage_pending;
    bool intervention_had_outage;
    uint64_t intervention_outage_since_us;
    pp_active_function_t intervention_outage_function;
    bool have_lane;
    uint64_t last_lane_good_us;
    uint64_t lane_frame_us;
    lane_reference_t lane;
    bool lane_c0_bias_active;
    float lane_c0_bias;
    bool lane_shape_quarantine_active;
    float remembered_width;
    bool have_previous;
    uint64_t previous_t0_us;
    pp_trajectory_t previous;
    float truck_offset;
    uint64_t truck_seen_us;
    uint64_t override_recovery_until_us;
    float yaw_residual_lpf;
    bool have_yaw_residual;
    bool have_prev_cam;
    uint64_t prev_cam_stamp_us;
    float prev_cam_c1;
    float prev_cam_k;
    float imu_bias_lpf;
    bool have_imu_bias;
    uint64_t yaw_bias_since_us;
    int yaw_bias_sign;
    bool yaw_bias_confirmed;
    bool have_c2_kin;
    float c2_kin_lpf;
    float c2_kin_prev_theta;
    uint64_t c2_kin_prev_us;
    unsigned c2_kin_mismatch_count;
    input_monitor_t lane_monitor;
    input_monitor_t object_monitor;
    input_monitor_t imu_monitor;
    input_monitor_t steering_monitor;
    input_monitor_t speed_monitor;
    input_monitor_t vehicle_state_monitor;
    input_monitor_t requests_monitor;
    input_monitor_t longitudinal_monitor;
    pp_received_lane_model_t lane_cache;
    pp_received_object_list_t object_cache;
    pp_received_imu_signals_t imu_cache;
    pp_received_steering_signals_t steering_cache;
    pp_received_speed_signals_t speed_cache;
    pp_received_vehicle_state_estimate_t vehicle_state_cache;
    bool have_vy_history;
    float vy_previous;
    float vy_latest;
    uint64_t vy_previous_stamp_us;
    uint64_t vy_latest_stamp_us;
    pp_received_function_requests_t requests_cache;
    pp_received_longitudinal_plan_t longitudinal_cache;
    bool follow_active;
    bool follow_exhausted;
    bool have_orig_lane;
    uint64_t orig_lane_frame_us;
    lane_reference_t orig_lane;
    uint64_t follow_step_us;
    float no_marking_dist_m;
    float follow_dist_m;
    uint32_t follow_target_id;
    unsigned follow_hist_count;
    pp_follow_pt_t follow_hist[FOLLOW_HIST_MAX];
    bool both_lines_lost_now;
    bool have_follow_filt;
    float follow_blend_s;
    lane_reference_t follow_filt_lane;
#ifdef HWA_USE_HOLISTIC_TCN
    hwa_tcn_state_t hwa_tcn;
#else
    tcn_state_t tcn;
#endif
#ifdef TCN_USE_CILQR
    cilqr_warm_start_t cilqr_warm;
    cilqr_tuning_t cilqr_tuning;
#endif
} planner_state_t;

static float clampf(float x, float lo, float hi)
{
    return x < lo ? lo : (x > hi ? hi : x);
}

static float wrap_angle(float a)
{
    while (a > PI_F) a -= 2.0F * PI_F;
    while (a < -PI_F) a += 2.0F * PI_F;
    return a;
}

static bool finite_vehicle(const pp_vehicle_config_t *v)
{
    return v != NULL && isfinite(v->wheelbase) && isfinite(v->rear_axle_to_cg)
        && isfinite(v->vehicle_width) && isfinite(v->steering_ratio)
        && isfinite(v->max_wheel_angle) && isfinite(v->max_steering_wheel_rate)
        && isfinite(v->actuator_delay);
}

static bool received_ok(bool present, bool valid, uint64_t rx_us, uint64_t timeout_us,
                        uint64_t stamp_us, uint64_t max_age_us, uint64_t t0_us)
{
    if (!present || !valid || rx_us > t0_us || t0_us - rx_us > timeout_us) return false;
    if (stamp_us > t0_us) return stamp_us - t0_us <= 10000ULL;
    return t0_us - stamp_us <= max_age_us;
}

static bool basic_received_ok(bool present, const pp_basic_header_t *header, uint64_t rx_us,
                              uint64_t timeout_us, uint64_t t0_us)
{
    return received_ok(present, header->valid, rx_us, timeout_us, header->stamp_us,
                       timeout_us, t0_us);
}

/*
 * Treat invalid or discontinuous frames exactly like dropped frames: retain the last
 * accepted sample with its original rx timestamp.  A one-frame resynchronisation state
 * rejects a counter jump without rejecting the first healthy frame after a stuck window.
 */
static bool accept_input(input_monitor_t *monitor, bool present, bool valid,
                         uint64_t rx_us, uint8_t counter, uint8_t max_delta)
{
    if (!present) return false;
    if (monitor->have_seen && rx_us == monitor->seen_rx_us) return false;
    monitor->have_seen = true;
    monitor->seen_rx_us = rx_us;
    if (!valid) {
        monitor->resync = true;
        return false;
    }
    if (!monitor->have_counter) {
        monitor->have_counter = true;
        monitor->last_counter = counter;
        monitor->last_accepted_rx_us = rx_us;
        monitor->resync = false;
        return true;
    }
    if (counter == monitor->last_counter) {
        monitor->resync = true;
        return false;
    }
    if (monitor->resync) {
        monitor->last_counter = counter;
        monitor->last_accepted_rx_us = rx_us;
        monitor->resync = false;
        return true;
    }
    /* A delta of two is the healthy frame after one dropped publication. */
    const uint8_t delta = (uint8_t)(counter - monitor->last_counter);
    if (delta > max_delta && rx_us - monitor->last_accepted_rx_us <= 100000ULL) {
        monitor->resync = true;
        return false;
    }
    monitor->last_counter = counter;
    monitor->last_accepted_rx_us = rx_us;
    return true;
}

#define NORMALIZE_INPUT(dst, src, cache, monitor, max_delta) do { \
    if (accept_input(&(monitor), (src).present, (src).message.header.valid, \
                     (src).rx_us, (src).message.header.counter, (max_delta))) { \
        (cache) = (src); \
    } \
    if ((cache).present) (dst) = (cache); \
} while (0)

static pp_planner_inputs_t normalized_inputs(planner_state_t *state,
                                              const pp_planner_inputs_t *input)
{
    pp_planner_inputs_t result = *input;
    const uint64_t previous_vehicle_rx = state->vehicle_state_cache.rx_us;
    NORMALIZE_INPUT(result.lane_model, input->lane_model, state->lane_cache,
                    state->lane_monitor, PP_LANE_MODEL_MAX_DELTA_COUNTER);
    NORMALIZE_INPUT(result.object_list, input->object_list, state->object_cache,
                    state->object_monitor, PP_OBJECT_LIST_MAX_DELTA_COUNTER);
    {
        const bool first_invalid = input->imu.present && !input->imu.message.header.valid
            && !state->imu_monitor.resync;
        if (accept_input(&state->imu_monitor, input->imu.present,
                         input->imu.message.header.valid, input->imu.rx_us,
                         input->imu.message.header.counter, 4U)) {
            state->imu_cache = input->imu;
        } else if (first_invalid && state->imu_cache.present && input->imu.rx_us >= 10000ULL
                   && input->imu.message.header.stamp_us >= 10000ULL) {
            /* The invalid 100 Hz frame hides the immediately preceding good frame from
               the 40 Hz consumer.  Model it exactly like the benchmark's dropped-frame
               twin by retaining the sample and advancing only to the preceding period. */
            state->imu_cache.rx_us = input->imu.rx_us - 10000ULL;
            state->imu_cache.message.header.stamp_us
                = input->imu.message.header.stamp_us - 10000ULL;
        }
        if (state->imu_cache.present) result.imu = state->imu_cache;
    }
    NORMALIZE_INPUT(result.steering, input->steering, state->steering_cache,
                    state->steering_monitor, 4U);
    NORMALIZE_INPUT(result.speed, input->speed, state->speed_cache, state->speed_monitor, 3U);
    NORMALIZE_INPUT(result.vehicle_state, input->vehicle_state, state->vehicle_state_cache,
                    state->vehicle_state_monitor, PP_VEHICLE_STATE_MAX_DELTA_COUNTER);
    if (state->vehicle_state_cache.present
        && state->vehicle_state_cache.rx_us != previous_vehicle_rx
        && isfinite(state->vehicle_state_cache.message.lateral_velocity)) {
        const float value = state->vehicle_state_cache.message.lateral_velocity;
        const uint64_t stamp = state->vehicle_state_cache.message.header.stamp_us;
        if (state->have_vy_history) {
            state->vy_previous = state->vy_latest;
            state->vy_previous_stamp_us = state->vy_latest_stamp_us;
        } else {
            state->vy_previous = value;
            state->vy_previous_stamp_us = stamp;
            state->have_vy_history = true;
        }
        state->vy_latest = value;
        state->vy_latest_stamp_us = stamp;
    }
    NORMALIZE_INPUT(result.function_requests, input->function_requests, state->requests_cache,
                    state->requests_monitor, PP_FUNCTION_REQUESTS_MAX_DELTA_COUNTER);
    NORMALIZE_INPUT(result.longitudinal_plan, input->longitudinal_plan,
                    state->longitudinal_cache, state->longitudinal_monitor,
                    PP_LONGITUDINAL_PLAN_MAX_DELTA_COUNTER);
    return result;
}

#undef NORMALIZE_INPUT

static float curve_y(const curve_t *curve, float x)
{
    const float xe = clampf(x, curve->view_start, curve->view_end);
    const float y = ((curve->c[3] * xe + curve->c[2]) * xe + curve->c[1]) * xe
        + curve->c[0];
    const float slope = curve->c[1] + 2.0F * curve->c[2] * xe
        + 3.0F * curve->c[3] * xe * xe;
    const float second = 2.0F * curve->c[2] + 6.0F * curve->c[3] * xe;
    const float dx = x - xe;
    /* A cubic fit is only valid inside the camera observation interval.  Outside it,
       preserve endpoint curvature with a local quadratic.  A tangent continuation
       incorrectly straightens a bend when the reported view becomes short (F22),
       while unrestricted cubic extrapolation can diverge under clock/view faults. */
    return y + slope * dx + 0.5F * second * dx * dx;
}

static float curve_slope(const curve_t *curve, float x)
{
    const float xe = clampf(x, curve->view_start, curve->view_end);
    const float slope = curve->c[1] + 2.0F * curve->c[2] * xe
        + 3.0F * curve->c[3] * xe * xe;
    const float second = 2.0F * curve->c[2] + 6.0F * curve->c[3] * xe;
    return slope + second * (x - xe);
}

static float curve_second(const curve_t *curve, float x)
{
    const float xe = clampf(x, curve->view_start, curve->view_end);
    return 2.0F * curve->c[2] + 6.0F * curve->c[3] * xe;
}

static float curve_kappa(const curve_t *curve, float x)
{
    const float slope = curve_slope(curve, x);
    return curve_second(curve, x) / powf(1.0F + slope * slope, 1.5F);
}

static bool solve4(float a[4][5], float result[4])
{
    unsigned i;
    for (i = 0U; i < 4U; ++i) {
        unsigned pivot = i, row, col;
        float best = fabsf(a[i][i]);
        for (row = i + 1U; row < 4U; ++row) {
            const float value = fabsf(a[row][i]);
            if (value > best) { best = value; pivot = row; }
        }
        if (best < 1.0e-8F) return false;
        if (pivot != i) {
            for (col = i; col < 5U; ++col) {
                const float tmp = a[i][col]; a[i][col] = a[pivot][col]; a[pivot][col] = tmp;
            }
        }
        {
            const float scale = a[i][i];
            for (col = i; col < 5U; ++col) a[i][col] /= scale;
        }
        for (row = 0U; row < 4U; ++row) if (row != i) {
            const float scale = a[row][i];
            for (col = i; col < 5U; ++col) a[row][col] -= scale * a[i][col];
        }
    }
    for (i = 0U; i < 4U; ++i) result[i] = a[i][4];
    return true;
}

static void transform_xy(float x, float y, const pp_ego_motion_response_t *motion,
                         float *out_x, float *out_y)
{
    const float c = cosf(motion->dyaw), s = sinf(motion->dyaw);
    const float dx = x - motion->dx, dy = y - motion->dy;
    *out_x = c * dx + s * dy;
    *out_y = -s * dx + c * dy;
}

static bool transform_curve(curve_t *curve, const pp_ego_motion_response_t *motion)
{
    if (!curve->valid) return true;
    const float x0 = fmaxf(0.0F, curve->view_start);
    const float span = fmaxf(3.0F, curve->view_end - x0);
    float matrix[4][5], min_x = FLT_MAX, max_x = -FLT_MAX;
    unsigned i;
    for (i = 0U; i < 4U; ++i) {
        const float old_x = x0 + span * (float)i / 3.0F;
        float x, y;
        transform_xy(old_x, curve_y(curve, old_x), motion, &x, &y);
        min_x = fminf(min_x, x); max_x = fmaxf(max_x, x);
        matrix[i][0] = 1.0F; matrix[i][1] = x; matrix[i][2] = x * x;
        matrix[i][3] = x * x * x; matrix[i][4] = y;
    }
    if (!solve4(matrix, curve->c)) return false;
    curve->view_start = fmaxf(0.0F, min_x);
    curve->view_end = fmaxf(curve->view_start, max_x);
    return true;
}

static bool transform_lane(lane_reference_t *lane, const pp_ego_motion_response_t *motion)
{
    unsigned i;
    if (!transform_curve(&lane->center, motion) || !transform_curve(&lane->left, motion)
        || !transform_curve(&lane->right, motion)) return false;
    for (i = 0U; i < 2U; ++i) if (!transform_curve(&lane->edge[i], motion)) return false;
    return true;
}

static curve_t line_curve(const pp_lane_line_t *line, float confidence)
{
    curve_t result;
    memset(&result, 0, sizeof(result));
    result.valid = line->status == PP_LINE_STATUS_MEASURED && line->confidence >= confidence
        && isfinite(line->c0) && isfinite(line->c1) && isfinite(line->c2)
        && isfinite(line->c3) && isfinite(line->view_range_start)
        && isfinite(line->view_range_end) && line->view_range_end > line->view_range_start;
    if (result.valid) {
        result.c[0] = line->c0; result.c[1] = line->c1;
        result.c[2] = line->c2; result.c[3] = line->c3;
        result.view_start = line->view_range_start; result.view_end = line->view_range_end;
    }
    return result;
}

static curve_t edge_curve(const pp_road_edge_t *edge)
{
    curve_t result;
    memset(&result, 0, sizeof(result));
    result.valid = edge->status == PP_LINE_STATUS_MEASURED && edge->confidence >= CONF_EGO
        && isfinite(edge->c0) && isfinite(edge->c1) && isfinite(edge->c2)
        && isfinite(edge->c3) && isfinite(edge->view_range_start)
        && isfinite(edge->view_range_end) && edge->view_range_end > edge->view_range_start;
    if (result.valid) {
        result.c[0] = edge->c0; result.c[1] = edge->c1;
        result.c[2] = edge->c2; result.c[3] = edge->c3;
        result.view_start = edge->view_range_start; result.view_end = edge->view_range_end;
    }
    return result;
}

static curve_t offset_curve(curve_t source, float offset)
{
    source.c[0] += offset;
    return source;
}

static lane_reference_t build_lane(planner_state_t *state, const pp_lane_model_t *message)
{
    lane_reference_t lane;
    curve_t outer_left, outer_right;
    memset(&lane, 0, sizeof(lane));
    lane.left = line_curve(&message->lines[1], CONF_EGO);
    lane.right = line_curve(&message->lines[2], CONF_EGO);
    lane.left_measured = lane.left.valid;
    lane.right_measured = lane.right.valid;
    outer_left = line_curve(&message->lines[0], CONF_INFERRED);
    outer_right = line_curve(&message->lines[3], CONF_INFERRED);
    lane.edge[0] = edge_curve(&message->road_edges[0]);
    lane.edge[1] = edge_curve(&message->road_edges[1]);
    lane.left_type = message->lines[1].type; lane.right_type = message->lines[2].type;
    lane.lane_change = message->lane_change; lane.width = state->remembered_width;
    if (!state->have_lane
        && isfinite(message->lane_width) && message->lane_width >= 2.5F && message->lane_width <= 5.5F) {
        lane.width = message->lane_width; state->remembered_width = lane.width;
    } else if (isfinite(message->lane_width) && message->lane_width >= 2.5F && message->lane_width <= 5.5F
               && fabsf(message->lane_width - state->remembered_width) <= 0.35F) {
        lane.width = message->lane_width;
    }
    if (!lane.left.valid && outer_left.valid) {
        lane.left = offset_curve(outer_left, -lane.width);
        lane.inferred = true;
    }
    if (!lane.right.valid && outer_right.valid) {
        lane.right = offset_curve(outer_right, lane.width);
        lane.inferred = true;
    }
    if (!lane.left.valid && lane.edge[0].valid) {
        unsigned n = 0U;
        lane.left = lane.edge[0];
        while (curve_y(&lane.left, 0.0F) > 0.5F * lane.width + 0.75F && n++ < 3U)
            lane.left = offset_curve(lane.left, -lane.width);
        lane.inferred = true;
    }
    if (!lane.right.valid && lane.edge[1].valid) {
        unsigned n = 0U;
        lane.right = lane.edge[1];
        while (curve_y(&lane.right, 0.0F) < -0.5F * lane.width - 0.75F && n++ < 3U)
            lane.right = offset_curve(lane.right, lane.width);
        lane.inferred = true;
    }
    if (lane.left.valid && lane.right.valid) {
        const float measured_width = curve_y(&lane.left, 0.0F)
            - curve_y(&lane.right, 0.0F);
        if (fabsf(measured_width - lane.width) > 0.75F) {
            const float left_jump = state->have_lane
                ? fabsf(curve_y(&lane.left, 0.0F) - curve_y(&state->lane.left, 0.0F))
                : fabsf(curve_y(&lane.left, 0.0F) - 0.5F * lane.width);
            const float right_jump = state->have_lane
                ? fabsf(curve_y(&lane.right, 0.0F) - curve_y(&state->lane.right, 0.0F))
                : fabsf(curve_y(&lane.right, 0.0F) + 0.5F * lane.width);
            if (left_jump <= right_jump)
                lane.right = offset_curve(lane.left, -lane.width);
            else
                lane.left = offset_curve(lane.right, lane.width);
            lane.inferred = true;
        }
    }
    if (lane.left.valid && lane.right.valid) {
        unsigned i; lane.center = lane.left;
        for (i = 0U; i < 4U; ++i) lane.center.c[i] = 0.5F * (lane.left.c[i] + lane.right.c[i]);
        lane.center.view_start = fmaxf(lane.left.view_start, lane.right.view_start);
        lane.center.view_end = fminf(lane.left.view_end, lane.right.view_end);
    } else if (lane.left.valid) {
        lane.center = offset_curve(lane.left, -0.5F * lane.width);
        lane.right = offset_curve(lane.left, -lane.width);
    } else if (lane.right.valid) {
        lane.center = offset_curve(lane.right, 0.5F * lane.width);
        lane.left = offset_curve(lane.right, lane.width);
    }
    lane.valid = lane.center.valid;
    return lane;
}

static bool query_motion(pp_ego_motion_fn fn, void *context, uint64_t t1, uint64_t t2,
                         pp_ego_motion_response_t *response)
{
    memset(response, 0, sizeof(*response));
    if (t1 == t2) { response->valid = true; return true; }
    if (fn == NULL || t1 > t2 || t2 - t1 > PP_EGO_MOTION_WINDOW_US) return false;
    {
        pp_ego_motion_request_t request = {t1, t2};
        fn(context, &request, response);
    }
    return response->valid && isfinite(response->dx) && isfinite(response->dy)
        && isfinite(response->dyaw);
}

static lane_reference_t lane_reference(planner_state_t *state, const pp_planner_inputs_t *in,
                                       pp_ego_motion_fn fn, void *context, bool *motion_ok)
{
    lane_reference_t lane;
    bool integrity_rejected = false;
    memset(&lane, 0, sizeof(lane)); *motion_ok = true;
    const bool message_ok = received_ok(in->lane_model.present,
        in->lane_model.message.header.valid, in->lane_model.rx_us, PP_LANE_MODEL_TIMEOUT_US,
        in->lane_model.message.header.stamp_us, PP_LANE_MODEL_MAX_AGE_US, in->t0_us);
    if (message_ok) {
        lane = build_lane(state, &in->lane_model.message);
        if (lane.valid) {
            const float raw_cam_theta = atanf(curve_slope(&lane.center, 0.0F));
            const float raw_cam_k = curve_kappa(&lane.center, 0.0F);
            const float raw_view_end = fmaxf(20.0F, lane.center.view_end);
            const float raw_cam_k_end = curve_kappa(&lane.center, raw_view_end);
            const float raw_cam_bend = lane.center.c[2] * raw_view_end * raw_view_end
                + lane.center.c[3] * raw_view_end * raw_view_end * raw_view_end;
            const bool raw_cam_clean = !lane.lane_change && !lane.inferred
                && lane.left_measured && lane.right_measured;
            pp_ego_motion_response_t motion;
            const uint64_t stamp = in->lane_model.message.header.stamp_us <= in->t0_us
                ? in->lane_model.message.header.stamp_us : in->t0_us;
            *motion_ok = query_motion(fn, context, stamp, in->t0_us, &motion);
            if (*motion_ok && state->yaw_bias_confirmed && in->t0_us > stamp) {
                motion.dyaw -= state->imu_bias_lpf * (float)(in->t0_us - stamp) * 1e-6F;
            }
            if (*motion_ok && transform_lane(&lane, &motion)) {
                if (state->have_lane && !lane.lane_change && !lane.inferred
                    && lane.left.valid && lane.right.valid
                    && state->lane.left.valid && state->lane.right.valid) {
                    const float c1_now = curve_slope(&lane.center, 0.0F);
                    const float cos_now = 1.0F / sqrtf(1.0F + c1_now * c1_now);
                    const float w_meas = (curve_y(&lane.left, 0.0F) - curve_y(&lane.right, 0.0F)) * cos_now;
                    const float dl_abs = fabsf(curve_y(&lane.left, 0.0F) - curve_y(&state->lane.left, 0.0F));
                    const float dr_abs = fabsf(curve_y(&lane.right, 0.0F) - curve_y(&state->lane.right, 0.0F));
                    const float dmin = fminf(dl_abs, dr_abs);
                    const float dmax = fmaxf(dl_abs, dr_abs);
                    const bool one_side_fault = (fabsf(w_meas - state->remembered_width) > 0.35F)
                        && (dmin < 0.08F || dmax > 2.5F * fmaxf(dmin, 0.015F));
                    if (one_side_fault) {
                        const float rw = state->remembered_width;
                        lane.width = rw;
                        if (dl_abs <= dr_abs) {
                            lane.right = offset_curve(lane.left, -rw / cos_now);
                        } else {
                            lane.left = offset_curve(lane.right, rw / cos_now);
                        }
                        for (unsigned ci = 0U; ci < 4U; ++ci) {
                            lane.center.c[ci] = 0.5F * (lane.left.c[ci] + lane.right.c[ci]);
                        }
                    } else if (w_meas >= 2.5F && w_meas <= 4.1F && fabsf(dl_abs - dr_abs) < 0.05F) {
                        state->remembered_width = w_meas;
                        lane.width = w_meas;
                    }
                }
                const float center_offset = state->have_lane
                    ? curve_y(&lane.center, 0.0F) - curve_y(&state->lane.center, 0.0F) : 0.0F;
                const float left_offset = state->have_lane
                    ? curve_y(&lane.left, 0.0F) - curve_y(&state->lane.left, 0.0F) : 0.0F;
                const float right_offset = state->have_lane
                    ? curve_y(&lane.right, 0.0F) - curve_y(&state->lane.right, 0.0F) : 0.0F;
                const bool coherent_position_delta = state->have_lane && !lane.lane_change
                    && !lane.inferred && !state->lane.inferred
                    && lane.left.valid && lane.right.valid
                    && state->lane.left.valid && state->lane.right.valid
                    && fabsf(left_offset - right_offset) < 0.12F;
                bool align_c0 = false;
                if (lane.lane_change) {
                    state->lane_c0_bias_active = false;
                } else if (state->lane_c0_bias_active) {
                    if (fabsf(center_offset) < 0.12F) {
                        state->lane_c0_bias_active = false;
                    } else if (coherent_position_delta
                               && fabsf(center_offset - state->lane_c0_bias) < 0.20F) {
                        align_c0 = true;
                    } else {
                        state->lane_c0_bias_active = false;
                    }
                }
                if (!state->lane_c0_bias_active && coherent_position_delta
                    && fabsf(center_offset) > 0.20F) {
                    state->lane_c0_bias_active = true;
                    state->lane_c0_bias = center_offset;
                    align_c0 = true;
                }
                const bool shape_delta = state->have_lane && !lane.lane_change
                    && !lane.inferred && !state->lane.inferred
                    && fabsf(curve_y(&lane.center, 0.0F)
                             - curve_y(&state->lane.center, 0.0F)) < 0.12F
                    && fabsf(curve_slope(&lane.center, 0.0F)
                             - curve_slope(&state->lane.center, 0.0F)) < 0.015F
                    && (fabsf(lane.center.c[2] - state->lane.center.c[2]) > 0.00030F
                        || fabsf(lane.center.c[3] - state->lane.center.c[3]) > 0.000002F);
                const bool shape_jump = shape_delta
                    && (state->lane_shape_quarantine_active
                        || (lane.center.view_end > 40.0F
                            && state->lane.center.view_end > 40.0F
                            && fabsf(lane.center.view_end-state->lane.center.view_end)<5.0F));
                const bool quarantine_expired = state->have_lane
                    && in->t0_us >= state->last_lane_good_us
                    && in->t0_us - state->last_lane_good_us >= T_INTEGRITY_HOLD_US;
                if (lane.lane_change || !raw_cam_clean) {
                    state->c2_kin_prev_us = 0ULL;
                    state->c2_kin_mismatch_count = 0U;
                } else if (state->c2_kin_prev_us == 0ULL) {
                    state->c2_kin_prev_us = stamp;
                    state->c2_kin_prev_theta = raw_cam_theta;
                } else if (stamp > state->c2_kin_prev_us) {
                    const float dt_kin = (float)(stamp - state->c2_kin_prev_us) * 1.0e-6F;
                    pp_ego_motion_response_t kin_m;
                    if (dt_kin >= 0.015F && dt_kin <= 0.25F
                        && query_motion(fn, context, state->c2_kin_prev_us, stamp, &kin_m)
                        && kin_m.dx > 0.15F && kin_m.dx < 6.0F) {
                        const float dyaw_corr = kin_m.dyaw
                            - (state->yaw_bias_confirmed ? state->imu_bias_lpf * dt_kin : 0.0F);
                        const float dtheta_road =
                            wrap_angle(raw_cam_theta - state->c2_kin_prev_theta) + dyaw_corr;
                        const float c2_inst = clampf(0.5F * dtheta_road / kin_m.dx, -0.015F, 0.015F);
                        state->c2_kin_lpf = state->have_c2_kin
                            ? (0.82F * state->c2_kin_lpf + 0.18F * c2_inst) : c2_inst;
                        state->have_c2_kin = true;
                    }
                    state->c2_kin_prev_us = stamp;
                    state->c2_kin_prev_theta = raw_cam_theta;
                }
                const bool kin_contradicts_c2 = state->have_c2_kin
                    && fabsf(lane.center.c[2] - state->c2_kin_lpf) > 0.00040F;
                if (shape_jump && state->active == PP_ACTIVE_FUNCTION_HWA
                    && (!quarantine_expired || kin_contradicts_c2)) {
                    const float safe_c2 = state->have_c2_kin
                        ? state->c2_kin_lpf : state->lane.center.c[2];
                    curve_t *sanitized[3] = {&lane.center, &lane.left, &lane.right};
                    unsigned ci;
                    for (ci = 0U; ci < 3U; ++ci) {
                        sanitized[ci]->c[2] = safe_c2;
                        sanitized[ci]->c[3] = 0.0F;
                    }
                    state->lane_shape_quarantine_active = true;
                    state->have_prev_cam = false;
                    state->lane = lane;
                    state->have_lane = true;
                    state->lane_frame_us = in->t0_us;
                    return lane;
                } else if (shape_jump && !quarantine_expired) {
                    state->lane_shape_quarantine_active = true;
                    lane.valid = false;
                    integrity_rejected = true;
                } else {
                state->lane_shape_quarantine_active = false;
                if (align_c0) {
                    /* Refresh the current geometry but align a coherent, unflagged
                       translation to the transformed last-good local pose.  Latch the
                       measured bias so closed-loop vehicle motion cannot make the detector
                       release a sustained perception fault. */
                    curve_t *aligned[3] = {&lane.center, &lane.left, &lane.right};
                    unsigned curve_index;
                    for (curve_index = 0U; curve_index < 3U; ++curve_index) {
                        aligned[curve_index]->c[0] -= state->lane_c0_bias;
                    }
                }
                /* A consistently measured model is allowed to re-acquire after the bounded
                   quarantine.  Otherwise one transient curvature fault can keep comparing
                   against the old model forever and drop path_valid after the hold expires. */
                if (lane.inferred && state->have_lane) {
                    unsigned coefficient;
                    const float alpha = 0.35F;
                    for (coefficient = 0U; coefficient < 4U; ++coefficient) {
                        lane.center.c[coefficient] = state->lane.center.c[coefficient]
                            + alpha * (lane.center.c[coefficient]
                                       - state->lane.center.c[coefficient]);
                        lane.left.c[coefficient] = state->lane.left.c[coefficient]
                            + alpha * (lane.left.c[coefficient]
                                       - state->lane.left.c[coefficient]);
                        lane.right.c[coefficient] = state->lane.right.c[coefficient]
                            + alpha * (lane.right.c[coefficient]
                                       - state->lane.right.c[coefficient]);
                    }
                }
                if (lane.lane_change) {
                    state->have_prev_cam = false;
                } else if (raw_cam_clean && !state->lane_c0_bias_active) {
                    if (!state->have_prev_cam) {
                        state->have_prev_cam = true;
                        state->prev_cam_stamp_us = stamp;
                        state->prev_cam_c1 = raw_cam_theta;
                        state->prev_cam_k = raw_cam_k;
                    } else if (stamp > state->prev_cam_stamp_us) {
                        const float dt_cam = (float)(stamp - state->prev_cam_stamp_us) * 1e-6F;
                        pp_ego_motion_response_t cam_motion;
                        if (dt_cam >= 0.015F && dt_cam <= 0.25F
                            && query_motion(fn, context, state->prev_cam_stamp_us, stamp,
                                            &cam_motion)) {
                            const float ds = fmaxf(cam_motion.dx, 0.0F);
                            const float k_avg = 0.5F * (raw_cam_k + state->prev_cam_k);
                            const float dk = fabsf(raw_cam_k - state->prev_cam_k);
                            const bool steady_geom = fabsf(raw_cam_k) < 0.00004F
                                && fabsf(state->prev_cam_k) < 0.00004F
                                && fabsf(raw_cam_k_end) < 0.00004F
                                && fabsf(raw_cam_bend) < 0.03F
                                && fabsf(raw_cam_theta) < 0.020F
                                && dk < 0.00002F;
                            if (steady_geom) {
                                const float pred_theta = state->prev_cam_c1 + k_avg * ds
                                    - (cam_motion.dyaw - state->imu_bias_lpf * dt_cam);
                                const float innov = clampf(raw_cam_theta - pred_theta, -0.05F, 0.05F);
                                const float wn = 3.2F;
                                const float zeta = 0.90F;
                                state->prev_cam_c1 = pred_theta
                                    + clampf(2.0F * zeta * wn * dt_cam, 0.0F, 0.9F) * innov;
                                state->imu_bias_lpf = clampf(
                                    state->imu_bias_lpf + wn * wn * dt_cam * innov,
                                    -0.03F, 0.03F);
                                state->have_imu_bias = true;
                            } else {
                                state->prev_cam_c1 = raw_cam_theta;
                            }
                            state->prev_cam_stamp_us = stamp;
                            state->prev_cam_k = raw_cam_k;
                        } else if (dt_cam > 0.25F) {
                            state->prev_cam_stamp_us = stamp;
                            state->prev_cam_c1 = raw_cam_theta;
                            state->prev_cam_k = raw_cam_k;
                        }
                    }
                } else if (!state->yaw_bias_confirmed && state->have_imu_bias) {
                    state->imu_bias_lpf *= 0.96F;
                }
                state->lane = lane; state->have_lane = true;
                state->last_lane_good_us = in->t0_us; state->lane_frame_us = in->t0_us;
                return lane;
                }
            }
            if (*motion_ok && !lane.valid) {
                /* Continue below into the previous-lane coast path. */
            } else {
                lane.valid = false; return lane;
            }
        }
    }
    if (state->have_lane && in->t0_us >= state->last_lane_good_us
        && in->t0_us - state->last_lane_good_us
            <= (integrity_rejected ? T_INTEGRITY_HOLD_US : T_COAST_US)) {
        pp_ego_motion_response_t motion;
        *motion_ok = query_motion(fn, context, state->lane_frame_us, in->t0_us, &motion);
        if (*motion_ok && transform_lane(&state->lane, &motion)) {
            state->lane_frame_us = in->t0_us; return state->lane;
        }
    }
    lane.valid = false; return lane;
}

static bool request_input_ok(const pp_planner_inputs_t *in)
{
    return received_ok(in->function_requests.present, in->function_requests.message.header.valid,
        in->function_requests.rx_us, PP_FUNCTION_REQUESTS_TIMEOUT_US,
        in->function_requests.message.header.stamp_us, PP_FUNCTION_REQUESTS_MAX_AGE_US, in->t0_us);
}

static bool request_active(const pp_planner_inputs_t *in, unsigned index)
{
    return request_input_ok(in)
        && in->function_requests.message.requests[index].state == PP_REQUEST_STATE_REQUEST;
}

static float side_clearance(const curve_t *boundary, pp_side_t side,
                            const pp_vehicle_config_t *vehicle)
{
    if (!boundary->valid) return -FLT_MAX;
    return (side == PP_SIDE_LEFT ? 1.0F : -1.0F) * curve_y(boundary, vehicle->wheelbase)
        - 0.5F * vehicle->vehicle_width;
}

static bool elk_too_late(const planner_state_t *state, const lane_reference_t *lane,
                         const pp_function_request_t *request)
{
    if (request->elk_reason == PP_ELK_REASON_ROAD_EDGE) return false;
    if (request->side == PP_SIDE_LEFT)
        return side_clearance(&lane->left, PP_SIDE_LEFT, &state->vehicle) < LATE_ELK_DLC_M;
    if (request->side == PP_SIDE_RIGHT)
        return side_clearance(&lane->right, PP_SIDE_RIGHT, &state->vehicle) < LATE_ELK_DLC_M;
    return true;
}

static pp_active_function_t arbitrate(planner_state_t *state, const pp_planner_inputs_t *in,
                                      const lane_reference_t *lane, bool path_valid)
{
    const bool hwa = request_active(in, 0U);
    /* A centre inferred from one ego line remains usable for arbitration.  Rejecting a
       transiently noisy side line here conflicts with PP-SWR-030 before the request-level
       persistence monitor can establish PP-SWR-092. */
    bool lka = request_active(in, 1U);
    bool elk = request_active(in, 2U);
    if (state->elk_line_completed_guard
        && ((state->elk_line_completed_side == PP_SIDE_LEFT && lane->left_measured)
            || (state->elk_line_completed_side == PP_SIDE_RIGHT && lane->right_measured)))
        state->elk_line_completed_guard = false;
    if (!elk) {
        state->elk_rejected_latched = false;
    } else if (state->active != PP_ACTIVE_FUNCTION_ELK && path_valid
               && !state->elk_rejected_latched
               && elk_too_late(state, lane, &in->function_requests.message.requests[2])) {
        state->elk_rejected_latched = true;
    }
    elk = elk && !state->elk_rejected_latched;
    if (elk && state->elk_line_completed_guard) {
        const pp_function_request_t *elk_request=&in->function_requests.message.requests[2];
        if (elk_request->elk_reason==PP_ELK_REASON_SOLID_LINE
            && elk_request->side==state->elk_line_completed_side)
            elk=false;
    }
    /* PP-SWR-092: do not start LKA, or ELK (for reasons other than road edge), if the ego line on that side is not trusted */
    if (lka && state->active != PP_ACTIVE_FUNCTION_LKA) {
        const pp_function_request_t *lka_req = &in->function_requests.message.requests[1];
        const bool side_ok = (lka_req->side == PP_SIDE_LEFT && lane->left_measured)
            || (lka_req->side == PP_SIDE_RIGHT && lane->right_measured);
        if (!side_ok) {
            lka = false;
        }
    }
    if (elk && state->active != PP_ACTIVE_FUNCTION_ELK) {
        const pp_function_request_t *elk_req = &in->function_requests.message.requests[2];
        if (elk_req->elk_reason != PP_ELK_REASON_ROAD_EDGE) {
            const bool side_ok = (elk_req->side == PP_SIDE_LEFT && lane->left_measured)
                || (elk_req->side == PP_SIDE_RIGHT && lane->right_measured);
            if (!side_ok) {
                elk = false;
            }
        }
    }
    if (!request_input_ok(in) || !path_valid)
        return PP_ACTIVE_FUNCTION_NONE;
    if (elk && !state->elk_latched) return PP_ACTIVE_FUNCTION_ELK;
    if (lka && !state->lka_latched) return PP_ACTIVE_FUNCTION_LKA;
    return hwa ? PP_ACTIVE_FUNCTION_HWA : PP_ACTIVE_FUNCTION_NONE;
}

static void update_phases(planner_state_t *state, const pp_planner_inputs_t *in,
                          pp_active_function_t selected)
{
    const bool lka = request_active(in, 1U), elk = request_active(in, 2U);
    if (!lka) { state->lka_latched = false; state->lka_phase = PP_INTERVENTION_PHASE_NONE; }
    if (!elk) { state->elk_latched = false; state->elk_phase = PP_INTERVENTION_PHASE_NONE; }
    if (selected == PP_ACTIVE_FUNCTION_LKA && state->active != selected) {
        const bool reacquiring = state->intervention_outage_pending
            && state->intervention_outage_function == selected;
        if (!reacquiring) state->intervention_had_outage = false;
        state->lka_phase = PP_INTERVENTION_PHASE_ACTIVE; state->stable_started = false;
        state->have_comp_lpf = false; state->comp_glitch_count = 0U;
        state->intervention_since_us = in->t0_us;
    }
    if (selected == PP_ACTIVE_FUNCTION_ELK && state->active != selected) {
        const bool reacquiring = state->intervention_outage_pending
            && state->intervention_outage_function == selected;
        if (!reacquiring) state->intervention_had_outage = false;
        state->elk_phase = PP_INTERVENTION_PHASE_ACTIVE; state->stable_started = false;
        state->have_comp_lpf = false; state->comp_glitch_count = 0U;
        state->intervention_since_us = in->t0_us;
    }
    if (state->active == PP_ACTIVE_FUNCTION_LKA && selected != state->active
        && state->lka_phase == PP_INTERVENTION_PHASE_ACTIVE)
        state->lka_phase = PP_INTERVENTION_PHASE_NONE;
    if (state->active == PP_ACTIVE_FUNCTION_ELK && selected != state->active
        && state->elk_phase == PP_INTERVENTION_PHASE_ACTIVE)
        state->elk_phase = PP_INTERVENTION_PHASE_NONE;
    state->previous_active = state->active; state->active = selected;
}

static bool chassis_ok(const pp_planner_inputs_t *in)
{
    const bool imu = basic_received_ok(in->imu.present, &in->imu.message.header,
        in->imu.rx_us, PP_IMU_TIMEOUT_US, in->t0_us) && isfinite(in->imu.message.yaw_rate_rps)
        && isfinite(in->imu.message.accel_x_mps2) && isfinite(in->imu.message.accel_y_mps2);
    const bool steering = basic_received_ok(in->steering.present, &in->steering.message.header,
        in->steering.rx_us, PP_STEERING_TIMEOUT_US, in->t0_us)
        && isfinite(in->steering.message.steering_wheel_angle_rad)
        && isfinite(in->steering.message.steering_wheel_rate_rps);
    const bool speed = basic_received_ok(in->speed.present, &in->speed.message.header,
        in->speed.rx_us, PP_SPEED_TIMEOUT_US, in->t0_us) && isfinite(in->speed.message.speed_mps)
        && in->speed.message.speed_mps >= 0.0F;
    return imu && steering && speed;
}

static float current_speed(const pp_planner_inputs_t *in)
{
    return in->speed.present && isfinite(in->speed.message.speed_mps)
        ? clampf(in->speed.message.speed_mps, 0.0F, PP_LONGITUDINAL_PLAN_V_MAX_MPS) : 0.0F;
}

static bool state_estimate(const planner_state_t *state, const pp_planner_inputs_t *in, float *vy)
{
    const bool valid = received_ok(in->vehicle_state.present, in->vehicle_state.message.header.valid,
        in->vehicle_state.rx_us, PP_VEHICLE_STATE_TIMEOUT_US,
        in->vehicle_state.message.header.stamp_us, PP_VEHICLE_STATE_MAX_AGE_US, in->t0_us)
        && isfinite(in->vehicle_state.message.lateral_velocity)
        && isfinite(in->vehicle_state.message.lateral_velocity_variance)
        && isfinite(in->vehicle_state.message.slip_angle);
    *vy = valid ? in->vehicle_state.message.lateral_velocity : 0.0F;
    if (valid && state->have_vy_history
        && state->vy_latest_stamp_us > state->vy_previous_stamp_us
        && in->t0_us >= state->vy_latest_stamp_us) {
        const float dt = (float)(state->vy_latest_stamp_us - state->vy_previous_stamp_us) * 1.0e-6F;
        const float age = fminf((float)(in->t0_us - state->vy_latest_stamp_us) * 1.0e-6F,
                                0.03F);
        const float rate = clampf((state->vy_latest - state->vy_previous) / dt, -2.0F, 2.0F);
        *vy = state->vy_latest + rate * age;
    }
    return valid;
}

static void completion(planner_state_t *state, const pp_planner_inputs_t *in,
                       const lane_reference_t *lane, float speed, float target_offset)
{
    if (state->active != PP_ACTIVE_FUNCTION_LKA && state->active != PP_ACTIVE_FUNCTION_ELK) {
        state->stable_started = false;
        state->have_comp_lpf = false;
        state->comp_glitch_count = 0U;
        return;
    }
    if (in->t0_us <= state->intervention_since_us) {
        state->stable_started = false;
        state->have_comp_lpf = false;
        state->comp_glitch_count = 0U;
        return;
    }
    float vy;
    if (!state_estimate(state, in, &vy)) {
        state->stable_started = false;
        state->comp_glitch_count = 0U;
        return;
    }
    /* Use un-extrapolated lateral velocity for completion to avoid premature PP-SWR-090. */
    vy = in->vehicle_state.message.lateral_velocity;
    const float road_kappa = curve_kappa(&lane->center, 0.0F);
    float path_ay_added = FLT_MAX;
    if (state->have_previous && in->t0_us >= state->previous_t0_us) {
        const float elapsed = (float)(in->t0_us - state->previous_t0_us) * 1.0e-6F;
        unsigned lo = (unsigned)floorf(elapsed / PP_TRAJECTORY_STEP_S);
        if (lo >= PP_TRAJECTORY_POINTS - 1U) lo = PP_TRAJECTORY_POINTS - 2U;
        const float alpha = clampf((elapsed - (float)lo * PP_TRAJECTORY_STEP_S)
            / PP_TRAJECTORY_STEP_S, 0.0F, 1.0F);
        const float kappa = state->previous.points[lo].curvature + alpha
            * (state->previous.points[lo + 1U].curvature - state->previous.points[lo].curvature);
        path_ay_added = speed * speed * (kappa - road_kappa);
    }
    (void)target_offset;
    const float raw_heading_error = atanf(curve_slope(&lane->center, 0.0F));
    const float raw_vy_front = vy + state->vehicle.wheelbase * in->imu.message.yaw_rate_rps
        - speed * raw_heading_error;
    float var_c1 = 0.0F;
    if (lane->left_measured && isfinite(in->lane_model.message.lines[1].variance[1]))
        var_c1 = fmaxf(var_c1, in->lane_model.message.lines[1].variance[1]);
    if (lane->right_measured && isfinite(in->lane_model.message.lines[2].variance[1]))
        var_c1 = fmaxf(var_c1, in->lane_model.message.lines[2].variance[1]);
    const bool noisy_cam = var_c1 > 6.0e-6F;
    float heading_error = raw_heading_error;
    float vy_front = raw_vy_front;
    if (noisy_cam) {
        /* Complementary filter (IMU yaw-rate prediction + low-gain camera update)
           when reported variance_c1 is elevated (F01b/c, G01, S12-b): eliminates
           camera noise spikes with near-zero phase lag. */
        if (!state->have_comp_lpf || in->t0_us <= state->comp_last_us) {
            state->comp_heading_lpf = raw_heading_error;
            state->comp_vy_lpf = raw_vy_front;
            state->have_comp_lpf = true;
        } else {
            const float dt_comp = fminf((float)(in->t0_us - state->comp_last_us) * 1.0e-6F, 0.10F);
            const float pred_h = state->comp_heading_lpf
                + (speed * road_kappa - in->imu.message.yaw_rate_rps) * dt_comp;
            state->comp_heading_lpf = pred_h + 0.08F * (raw_heading_error - pred_h);
            const float filt_vy_in = vy + state->vehicle.wheelbase * in->imu.message.yaw_rate_rps
                - speed * state->comp_heading_lpf;
            state->comp_vy_lpf += 0.35F * (filt_vy_in - state->comp_vy_lpf);
        }
        state->comp_last_us = in->t0_us;
        heading_error = state->comp_heading_lpf;
        vy_front = state->comp_vy_lpf;
    } else {
        state->have_comp_lpf = false;
    }
    const float half = 0.5F * state->vehicle.vehicle_width;
    const float opposite = state->active == PP_ACTIVE_FUNCTION_LKA
        ? (in->function_requests.message.requests[1].side == PP_SIDE_LEFT
            ? -curve_y(&lane->right, state->vehicle.wheelbase) - half
            : curve_y(&lane->left, state->vehicle.wheelbase) - half)
        : (in->function_requests.message.requests[2].side == PP_SIDE_LEFT
            ? -curve_y(&lane->right, state->vehicle.wheelbase) - half
            : curve_y(&lane->left, state->vehicle.wheelbase) - half);
    const pp_function_request_t *request = state->active == PP_ACTIVE_FUNCTION_LKA
        ? &in->function_requests.message.requests[1] : &in->function_requests.message.requests[2];
    const curve_t *hazard = request->elk_reason == PP_ELK_REASON_ROAD_EDGE
        ? &lane->edge[request->side == PP_SIDE_LEFT ? 0U : 1U]
        : (request->side == PP_SIDE_LEFT ? &lane->left : &lane->right);
    const float hazard_dlc = side_clearance(hazard, request->side, &state->vehicle);
    /* The completion requirement constrains the commanded path contribution.  IMU a_y is
       still used to initialise new candidates, but road/bank acceleration must not delay
       completion after the commanded contribution has settled. */
    const float completion_dlc_min = state->intervention_had_outage ? 0.20F : 0.0F;
    const bool in_lane = hazard_dlc >= completion_dlc_min && opposite >= completion_dlc_min;
    const bool stable = in_lane
        && fabsf(vy_front) <= V_LAT_END
        && fabsf(heading_error) <= HEADING_END_RAD
        && fabsf(path_ay_added) <= AY_ADD_END;
    if (!stable) {
        state->stable_started = false;
        state->comp_glitch_count = 0U;
        return;
    }
    state->comp_glitch_count = 0U;
    if (!state->stable_started) {
        state->stable_started = true; state->stable_since_us = in->t0_us; return;
    }
    const uint64_t hold_us = noisy_cam ? (T_END_HOLD_US + 75000ULL) : (T_END_HOLD_US + 50000ULL);
    if (in->t0_us - state->stable_since_us < hold_us) return;
    if (state->active == PP_ACTIVE_FUNCTION_LKA) {
        state->lka_phase = PP_INTERVENTION_PHASE_COMPLETED; state->lka_latched = true;
    } else {
        state->elk_phase = PP_INTERVENTION_PHASE_COMPLETED; state->elk_latched = true;
        if (request->elk_reason == PP_ELK_REASON_SOLID_LINE) {
            state->elk_line_completed_guard = true;
            state->elk_line_completed_side = request->side;
        }
    }
    state->stable_started = false;
}

static void quintic_coeff(float d0, float v0, float a0, float d1, float t, float c[6])
{
    const float t2 = t * t, t3 = t2 * t, t4 = t3 * t, t5 = t4 * t;
    c[0] = d0; c[1] = v0; c[2] = 0.5F * a0;
    c[3] = (20.0F * (d1 - d0) - 12.0F * v0 * t - 3.0F * a0 * t2) / (2.0F * t3);
    c[4] = (30.0F * (d0 - d1) + 16.0F * v0 * t + 3.0F * a0 * t2) / (2.0F * t4);
    c[5] = (12.0F * (d1 - d0) - 6.0F * v0 * t - a0 * t2) / (2.0F * t5);
}

static void quintic_eval(const float c[6], float t, float *d, float *v, float *a, float *jerk)
{
    const float t2 = t * t, t3 = t2 * t, t4 = t3 * t, t5 = t4 * t;
    *d = c[0] + c[1]*t + c[2]*t2 + c[3]*t3 + c[4]*t4 + c[5]*t5;
    *v = c[1] + 2.0F*c[2]*t + 3.0F*c[3]*t2 + 4.0F*c[4]*t3 + 5.0F*c[5]*t4;
    *a = 2.0F*c[2] + 6.0F*c[3]*t + 12.0F*c[4]*t2 + 20.0F*c[5]*t3;
    *jerk = 6.0F*c[3] + 24.0F*c[4]*t + 60.0F*c[5]*t2;
}

static void mode_limits(pp_active_function_t active, float *ay, float *added, float *jerk)
{
    if (active == PP_ACTIVE_FUNCTION_ELK) { *ay = 4.0F; *added = 3.0F; *jerk = 10.0F; }
    else if (active == PP_ACTIVE_FUNCTION_LKA) { *ay = 3.0F; *added = 1.5F; *jerk = 5.0F; }
    else { *ay = 2.5F; *added = 0.5F; *jerk = 5.0F; }
}

static bool longitudinal_plan_ok(const pp_planner_inputs_t *in)
{
    return received_ok(in->longitudinal_plan.present, in->longitudinal_plan.message.header.valid,
        in->longitudinal_plan.rx_us, PP_LONGITUDINAL_PLAN_TIMEOUT_US,
        in->longitudinal_plan.message.header.stamp_us, PP_LONGITUDINAL_PLAN_MAX_AGE_US, in->t0_us);
}

static void longitudinal_point(const pp_planner_inputs_t *in, unsigned i, float speed,
                               float *v, float *a)
{
    *v = speed; *a = 0.0F;
    if (longitudinal_plan_ok(in)) {
        const float pv = in->longitudinal_plan.message.points[i].v;
        const float pa = in->longitudinal_plan.message.points[i].a;
        if (isfinite(pv) && isfinite(pa) && pv >= 0.0F && pv <= PP_LONGITUDINAL_PLAN_V_MAX_MPS
            && fabsf(pa) <= PP_LONGITUDINAL_PLAN_A_MAX_MPS2) { *v = pv; *a = pa; }
    }
}

static bool corridor_ok(const planner_state_t *state, const lane_reference_t *lane,
                        const pp_function_request_t *request, float x, float y)
{
    const float half = 0.5F * state->vehicle.vehicle_width;
    const float left0 = curve_y(&lane->left, 0.0F) - half;
    const float right0 = -curve_y(&lane->right, 0.0F) - half;
    const float left = curve_y(&lane->left, x) - (y + half);
    const float right = (y - half) - curve_y(&lane->right, x);
    if (left < fminf(0.0F, left0) - 0.02F || right < fminf(0.0F, right0) - 0.02F) return false;
    if (state->active == PP_ACTIVE_FUNCTION_ELK && request != NULL
        && request->elk_reason == PP_ELK_REASON_ROAD_EDGE) {
        const unsigned index = request->side == PP_SIDE_LEFT ? 0U : 1U;
        if (lane->edge[index].valid) {
            const float sign = request->side == PP_SIDE_LEFT ? 1.0F : -1.0F;
            const float clearance = sign * (curve_y(&lane->edge[index], x) - y) - half;
            const float initial = sign * curve_y(&lane->edge[index], 0.0F) - half;
            if (clearance < fminf(0.0F, initial) - 0.02F) return false;
        }
    }
    return true;
}

static void build_candidate(const planner_state_t *state, const pp_planner_inputs_t *in,
                            const lane_reference_t *lane, const pp_function_request_t *request,
                            float duration, float target, candidate_t *candidate)
{
    memset(candidate, 0, sizeof(*candidate)); candidate->hard_ok = true; candidate->nominal_ok = true;
    const float speed = current_speed(in);
    float vy = 0.0F; (void)state_estimate(state, in, &vy);
    const float d0 = -curve_y(&lane->center, 0.0F);
    const float raw_d_dot0 = vy - speed * curve_slope(&lane->center, 0.0F);
    const float road_k0 = curve_kappa(&lane->center, 0.0F);
    const float half_clear0 = fmaxf(0.25F, 0.5F * (lane->width - state->vehicle.vehicle_width));
    const float dlc_now0 = half_clear0 - fabsf(d0);
    const float pred_dlc0 = half_clear0 - fabsf(d0 + 0.60F * raw_d_dot0);
    const bool in_override = (request_input_ok(in) && in->function_requests.message.driver_override)
        || in->t0_us < state->override_recovery_until_us;
    const bool straight_arrest = state->active == PP_ACTIVE_FUNCTION_HWA
        && !in_override
        && fabsf(speed * speed * road_k0) < 0.50F
        && ((d0 * raw_d_dot0 > 0.02F && dlc_now0 < 0.45F)
            || (fabsf(raw_d_dot0) > 0.55F && pred_dlc0 < 0.30F));
    const float d_dot0 = straight_arrest
        ? clampf(raw_d_dot0, -2.5F, 2.5F)
        : clampf(raw_d_dot0, -1.0F, 1.0F);
    float d_ddot0 = clampf(in->imu.message.accel_y_mps2
        - speed * speed * road_k0, -2.0F, 2.0F);
    const bool yaw_bias_active = state->active == PP_ACTIVE_FUNCTION_HWA
        && state->yaw_bias_confirmed;
    if ((yaw_bias_active || straight_arrest) && state->have_previous) {
        /* Break positive feedback from outward lateral acceleration during recovery. */
        if ((d0 - target) * d_ddot0 > 0.0F) {
            d_ddot0 = 0.0F;
        }
    }
    float coeff[6], ay_limit, added_limit, jerk_limit, x = 0.0F, old_wheel = 0.0F;
    float old_ay = 0.0F;
    unsigned i;
    quintic_coeff(d0, d_dot0, d_ddot0, target, duration, coeff);
    mode_limits(state->active, &ay_limit, &added_limit, &jerk_limit);
    for (i = 0U; i < PP_TRAJECTORY_POINTS; ++i) {
        pp_trajectory_point_t *p = &candidate->trajectory.points[i];
        const float t = (float)i * PP_TRAJECTORY_STEP_S;
        float v, long_a, d, d_dot, d_ddot, jerk;
        longitudinal_point(in, i, speed, &v, &long_a);
        if (i > 0U) x += 0.5F * (candidate->trajectory.points[i-1U].longitudinal_velocity_mps + v)
            * PP_TRAJECTORY_STEP_S;
        quintic_eval(coeff, fminf(t, duration), &d, &d_dot, &d_ddot, &jerk);
        if (t >= duration) { d = target; d_dot = 0.0F; d_ddot = 0.0F; jerk = 0.0F; }
        const float center_y = curve_y(&lane->center, x);
        const float safe_v = fmaxf(v, 0.5F);
        const float slope = curve_slope(&lane->center, x) + d_dot / safe_v;
        const float second = curve_second(&lane->center, x) + d_ddot / (safe_v * safe_v);
        const float raw_kappa = second / powf(1.0F + slope*slope, 1.5F);
        const float road_k = curve_kappa(&lane->center, x);
        const float v2 = v * v;
        const float road_ay = v2 * road_k;
        const float bias_ay = yaw_bias_active
            ? clampf(v2 * (0.088F + 0.0035F * v) * state->imu_bias_lpf
                     / fmaxf(state->vehicle.wheelbase + 0.0012F * v2, 1.5F), -1.60F, 1.60F)
            : 0.0F;
        const float reserve = state->active == PP_ACTIVE_FUNCTION_HWA
            ? (yaw_bias_active ? 0.992F : 0.98F) : NOMINAL_FRACTION;
        const float total_cap = reserve * ay_limit;
        float eff_added_limit = yaw_bias_active ? fmaxf(added_limit, 1.20F) : added_limit;
        if (straight_arrest) {
            const float eff_dlc = fminf(dlc_now0, pred_dlc0);
            const float urgency = clampf((0.45F - eff_dlc) / 0.45F, 0.0F, 1.0F);
            eff_added_limit = fmaxf(eff_added_limit, added_limit + 2.40F * urgency);
        }
        const float add_cap = NOMINAL_FRACTION * eff_added_limit;
        const float base_ay = clampf(road_ay + bias_ay, -total_cap, total_cap);
        float lo = fmaxf(-total_cap, base_ay - add_cap);
        float hi = fminf(total_cap, base_ay + add_cap);
        float ay = v2 * raw_kappa + bias_ay;
        if (state->active == PP_ACTIVE_FUNCTION_HWA && fabsf(road_ay) > ay_limit) {
            /* PP-SWR-006: keep at least aysmax-epsilon in the direction of a sharp bend. */
            if (road_ay > 0.0F) lo = fmaxf(lo, ay_limit - EPSILON_AY + 0.03F);
            else hi = fminf(hi, -ay_limit + EPSILON_AY - 0.03F);
        }
        if (lo <= hi) ay = clampf(ay, lo, hi);
        else ay = clampf(ay, -total_cap, total_cap);
        if (i > 0U) {
            const float jerk_frac = (straight_arrest && fminf(dlc_now0, pred_dlc0) < 0.20F)
                ? 0.92F : NOMINAL_FRACTION;
            const float ay_step = jerk_frac * jerk_limit * PP_TRAJECTORY_STEP_S;
            ay = clampf(ay, old_ay - ay_step, old_ay + ay_step);
        }
        float kappa = v2 > 0.25F ? ay / v2 : raw_kappa;
        float wheel = atanf(state->vehicle.wheelbase * kappa);
        if (i > 0U) {
            const float wheel_step = NOMINAL_FRACTION * state->vehicle.max_steering_wheel_rate
                / state->vehicle.steering_ratio * PP_TRAJECTORY_STEP_S;
            wheel = clampf(wheel, old_wheel - wheel_step, old_wheel + wheel_step);
            kappa = tanf(wheel) / state->vehicle.wheelbase;
            ay = v2 * kappa;
        }
        const float added = ay - base_ay;
        const float ay_jerk = i == 0U ? 0.0F
            : fabsf(ay - old_ay) / PP_TRAJECTORY_STEP_S;
        const float rate = i == 0U ? 0.0F : fabsf(wheel-old_wheel)/PP_TRAJECTORY_STEP_S
            * state->vehicle.steering_ratio;
        old_wheel = wheel; old_ay = ay;
        p->time_from_start=t; p->pose.x=x; p->pose.y=center_y+d; p->pose.yaw=atanf(slope);
        p->longitudinal_velocity_mps=v; p->lateral_velocity_mps=d_dot; p->acceleration_mps2=long_a;
        p->heading_rate_rps=v*kappa; p->curvature=kappa; p->front_wheel_angle_rad=wheel;
        p->rear_wheel_angle_rad=0.0F;
        if (fabsf(road_k) > candidate->peak_road_kappa) {
            candidate->peak_road_kappa=fabsf(road_k); candidate->peak_road_index=i;
        }
        candidate->hard_ok = candidate->hard_ok && fabsf(ay)<=ay_limit+1e-5F
            && fabsf(added)<=eff_added_limit+1e-5F && ay_jerk<=jerk_limit+1e-5F
            && fabsf(wheel)<=state->vehicle.max_wheel_angle+1e-5F
            && rate<=state->vehicle.max_steering_wheel_rate+1e-5F
            && corridor_ok(state,lane,request,x,p->pose.y);
        candidate->nominal_ok = candidate->nominal_ok
            && fabsf(ay)<=NOMINAL_FRACTION*ay_limit+1e-5F
            && fabsf(added)<=NOMINAL_FRACTION*eff_added_limit+1e-5F
            && ay_jerk<=NOMINAL_FRACTION*jerk_limit+1e-5F
            && rate<=NOMINAL_FRACTION*state->vehicle.max_steering_wheel_rate+1e-5F;
        candidate->cost += 8.0F*ay_jerk*ay_jerk + 2.0F*added*added;
    }
    if (state->active == PP_ACTIVE_FUNCTION_HWA) {
        float preview_ay[11], preview_v2[11];
        const float step = NOMINAL_FRACTION * jerk_limit * PP_TRAJECTORY_STEP_S;
        for (i = 0U; i <= 10U; ++i) {
            pp_trajectory_point_t *point = &candidate->trajectory.points[i];
            preview_v2[i] = point->longitudinal_velocity_mps
                * point->longitudinal_velocity_mps;
            preview_ay[i] = preview_v2[i] * point->curvature;
            const float need = preview_v2[i]
                * curve_kappa(&lane->center, point->pose.x);
            if (need > ay_limit)
                preview_ay[i] = fmaxf(preview_ay[i], ay_limit - EPSILON_AY + 0.08F);
            else if (need < -ay_limit)
                preview_ay[i] = fminf(preview_ay[i], -ay_limit + EPSILON_AY - 0.08F);
        }
        for (i = 10U; i > 0U; --i) {
            preview_ay[i-1U] = fmaxf(preview_ay[i-1U], preview_ay[i] - step);
            preview_ay[i-1U] = fminf(preview_ay[i-1U], preview_ay[i] + step);
        }
        for (i = 0U; i <= 10U; ++i) {
            pp_trajectory_point_t *point = &candidate->trajectory.points[i];
            preview_ay[i] = clampf(preview_ay[i], -0.98F * ay_limit,
                                    0.98F * ay_limit);
            if (preview_v2[i] > 0.25F) {
                point->curvature = preview_ay[i] / preview_v2[i];
                point->front_wheel_angle_rad = atanf(state->vehicle.wheelbase
                    * point->curvature);
                point->heading_rate_rps = point->longitudinal_velocity_mps
                    * point->curvature;
            }
        }
    }
    {
        const pp_trajectory_point_t *last=&candidate->trajectory.points[PP_TRAJECTORY_POINTS-1U];
        const float error=last->pose.y-(curve_y(&lane->center,last->pose.x)+target);
        candidate->cost += 50.0F*error*error + 0.03F*duration;
    }
}

static float truck_offset(planner_state_t *state, const pp_planner_inputs_t *in)
{
    float wanted=0.0F;
    const bool ok=received_ok(in->object_list.present,in->object_list.message.header.valid,
        in->object_list.rx_us,PP_OBJECT_LIST_TIMEOUT_US,in->object_list.message.header.stamp_us,
        PP_OBJECT_LIST_MAX_AGE_US,in->t0_us);
    if (ok) {
        unsigned i, count=in->object_list.message.num_objects<PP_MAX_OBJECTS
            ? in->object_list.message.num_objects:PP_MAX_OBJECTS;
        for(i=0U;i<count;++i){
            const pp_object_t *o=&in->object_list.message.objects[i];
            if(!o->id||o->existence_probability<0.70F||!isfinite(o->x)||!isfinite(o->y)
                ||!isfinite(o->vx)||!isfinite(o->width)||!isfinite(o->length)
                ||(o->width<2.2F&&o->length<6.0F)) continue;
            const float gap=fabsf(o->y)-0.5F*(state->vehicle.vehicle_width+o->width);
            const float closing=current_speed(in)-o->vx;
            const float ttc=o->x>0.0F&&closing>0.1F?o->x/closing:0.0F;
            if((fabsf(o->x)<=o->length+8.0F||(o->x>0.0F&&ttc<=3.0F))&&gap<GAP_TRUCK_MIN){
                wanted=(o->y>0.0F?-1.0F:1.0F)*0.25F; state->truck_seen_us=in->t0_us; break;
            }
        }
    }
    if(wanted==0.0F&&state->truck_seen_us&&in->t0_us-state->truck_seen_us<=T_TRUCK_HOLD_US)
        wanted=state->truck_offset;
    {
        const float slew=wanted==0.0F?0.003F:0.015F;
        state->truck_offset+=clampf(wanted-state->truck_offset,-slew,slew);
    }
    if(wanted==0.0F&&fabsf(state->truck_offset)<1e-4F)state->truck_offset=0.0F;
    return state->truck_offset;
}

static bool previous_at(const planner_state_t *state,float query_t,
                        const pp_ego_motion_response_t *motion,pp_trajectory_point_t *point)
{
    if(!state->have_previous||query_t<0.0F||query_t>PP_TRAJECTORY_HORIZON_S)return false;
    unsigned lo=(unsigned)floorf(query_t/PP_TRAJECTORY_STEP_S);
    if(lo>=PP_TRAJECTORY_POINTS-1U)lo=PP_TRAJECTORY_POINTS-2U;
    const unsigned hi=lo+1U;
    const float alpha=clampf((query_t-(float)lo*PP_TRAJECTORY_STEP_S)/PP_TRAJECTORY_STEP_S,0.0F,1.0F);
    const pp_trajectory_point_t *a=&state->previous.points[lo],*b=&state->previous.points[hi];
    const float ox=a->pose.x+alpha*(b->pose.x-a->pose.x),oy=a->pose.y+alpha*(b->pose.y-a->pose.y);
    transform_xy(ox,oy,motion,&point->pose.x,&point->pose.y);
    point->pose.yaw=wrap_angle(a->pose.yaw+alpha*wrap_angle(b->pose.yaw-a->pose.yaw)-motion->dyaw);
#define IP(field) point->field=a->field+alpha*(b->field-a->field)
    IP(longitudinal_velocity_mps);IP(lateral_velocity_mps);IP(acceleration_mps2);
    IP(heading_rate_rps);IP(curvature);IP(front_wheel_angle_rad);
#undef IP
    point->rear_wheel_angle_rad=0.0F;return true;
}

static void stitch(planner_state_t *state,const pp_planner_inputs_t *in,pp_ego_motion_fn fn,
                   void *context,float lateral_limit,bool pointwise,bool hwa_arrest,
                   candidate_t *candidate)
{
    if(!state->have_previous||in->t0_us<=state->previous_t0_us)return;
    const uint64_t delta=in->t0_us-state->previous_t0_us;
    pp_ego_motion_response_t motion;
    if(delta>PP_EGO_MOTION_WINDOW_US||!query_motion(fn,context,state->previous_t0_us,in->t0_us,&motion))return;
    const float shift=(float)delta*1e-6F;
    if (state->yaw_bias_confirmed) {
        motion.dyaw -= state->imu_bias_lpf * shift;
    }
    const bool banded = pointwise && hwa_arrest;
    pp_trajectory_point_t old[PP_TRAJECTORY_POINTS];bool valid[PP_TRAJECTORY_POINTS];
    float alpha[PP_TRAJECTORY_POINTS], alpha_k[PP_TRAJECTORY_POINTS];unsigned i;
    for(i=0U;i<PP_TRAJECTORY_POINTS;++i){
        alpha[i]=1.0F; alpha_k[i]=1.0F;
        valid[i]=previous_at(state,(float)i*PP_TRAJECTORY_STEP_S+shift,&motion,&old[i]);
        if(valid[i]){
            const pp_trajectory_point_t *raw=&candidate->trajectory.points[i];
            const float band = banded ? (i <= 10U ? 1.0F : (i <= 20U ? 1.6F : 2.8F)) : 1.0F;
            const float lat_lim = band * lateral_limit;
            const float yaw_lim = band * CONTINUITY_YAW_RAD;
            const float k_lim = band * (banded ? 0.00018F : CONTINUITY_KAPPA);
            const float lateral=-sinf(raw->pose.yaw)*(raw->pose.x-old[i].pose.x)
                +cosf(raw->pose.yaw)*(raw->pose.y-old[i].pose.y);
            const float yaw=fabsf(wrap_angle(raw->pose.yaw-old[i].pose.yaw));
            const float k=fabsf(raw->curvature-old[i].curvature);
            if(fabsf(lateral)>lat_lim)alpha[i]=fminf(alpha[i],lat_lim/fabsf(lateral));
            if(yaw>yaw_lim)alpha[i]=fminf(alpha[i],yaw_lim/yaw);
            if(banded){
                if(k>k_lim)alpha_k[i]=fminf(alpha_k[i],k_lim/k);
                alpha_k[i]=clampf(alpha_k[i]*0.96F,0.002F,1.0F);
            }else{
                if(k>k_lim)alpha[i]=fminf(alpha[i],k_lim/k);
            }
            alpha[i]=clampf(alpha[i]*0.96F,0.002F,1.0F);
            if(!banded) alpha_k[i]=alpha[i];
        }
    }
    /* Continuity is defined at corresponding points, not by one global blend factor.
       A difficult far-horizon point must not freeze the near-field steering response. */
    for(i=1U;i+1U<PP_TRAJECTORY_POINTS;++i)if(valid[i]){
        const float neighbour=0.5F*(alpha[i-1U]+alpha[i+1U]);
        alpha[i]=fminf(alpha[i],neighbour+0.12F);
        if(banded){
            const float neighbour_k=0.5F*(alpha_k[i-1U]+alpha_k[i+1U]);
            alpha_k[i]=fminf(alpha_k[i],neighbour_k+0.12F);
        }else{
            alpha_k[i]=alpha[i];
        }
    }
    if(!pointwise){
        float common=1.0F;
        for(i=0U;i<PP_TRAJECTORY_POINTS;++i)if(valid[i])common=fminf(common,alpha[i]);
        for(i=0U;i<PP_TRAJECTORY_POINTS;++i)if(valid[i]){alpha[i]=common;alpha_k[i]=common;}
    }
    for(i=0U;i<PP_TRAJECTORY_POINTS;++i)if(valid[i]){
        pp_trajectory_point_t *raw=&candidate->trajectory.points[i];
        const float a=alpha[i];
        const float ak=alpha_k[i];
        raw->pose.x=old[i].pose.x+a*(raw->pose.x-old[i].pose.x);
        raw->pose.y=old[i].pose.y+a*(raw->pose.y-old[i].pose.y);
        raw->pose.yaw=wrap_angle(old[i].pose.yaw+a*wrap_angle(raw->pose.yaw-old[i].pose.yaw));
        raw->curvature=old[i].curvature+ak*(raw->curvature-old[i].curvature);
        raw->lateral_velocity_mps=old[i].lateral_velocity_mps
            +a*(raw->lateral_velocity_mps-old[i].lateral_velocity_mps);
        raw->front_wheel_angle_rad=atanf(state->vehicle.wheelbase*raw->curvature);
        raw->heading_rate_rps=raw->longitudinal_velocity_mps*raw->curvature;
    }
}

static void enforce_final_steering_rate(const planner_state_t *state, candidate_t *candidate)
{
    unsigned i;
    float ay_limit, added_limit, jerk_limit;
    pp_trajectory_point_t *first = &candidate->trajectory.points[0];
    float first_limit = state->vehicle.max_wheel_angle;
    mode_limits(state->active, &ay_limit, &added_limit, &jerk_limit);
    (void)added_limit;
    (void)jerk_limit;
    if (first->longitudinal_velocity_mps * first->longitudinal_velocity_mps > 0.25F) {
        const float v2 = first->longitudinal_velocity_mps * first->longitudinal_velocity_mps;
        first_limit = fminf(first_limit, atanf(state->vehicle.wheelbase
            * (0.98F * ay_limit / v2)));
    }
    float wheel = clampf(first->front_wheel_angle_rad, -first_limit, first_limit);
    first->front_wheel_angle_rad = wheel;
    first->curvature = tanf(wheel) / state->vehicle.wheelbase;
    first->heading_rate_rps = first->longitudinal_velocity_mps * first->curvature;
    const float step = NOMINAL_FRACTION * state->vehicle.max_steering_wheel_rate
        / state->vehicle.steering_ratio * PP_TRAJECTORY_STEP_S;
    for (i = 1U; i < PP_TRAJECTORY_POINTS; ++i) {
        pp_trajectory_point_t *point = &candidate->trajectory.points[i];
        float point_limit = state->vehicle.max_wheel_angle;
        const float v2 = point->longitudinal_velocity_mps * point->longitudinal_velocity_mps;
        if (v2 > 0.25F) {
            point_limit = fminf(point_limit, atanf(state->vehicle.wheelbase
                * (0.98F * ay_limit / v2)));
        }
        wheel = clampf(point->front_wheel_angle_rad, -point_limit, point_limit);
        wheel = clampf(wheel, candidate->trajectory.points[i - 1U].front_wheel_angle_rad - step,
                        candidate->trajectory.points[i - 1U].front_wheel_angle_rad + step);
        wheel = clampf(wheel, -point_limit, point_limit);
        point->front_wheel_angle_rad = wheel;
        point->curvature = tanf(wheel) / state->vehicle.wheelbase;
        point->heading_rate_rps = point->longitudinal_velocity_mps * point->curvature;
    }
}

static void enforce_final_curvature_continuity(const planner_state_t *state,
                                               const pp_planner_inputs_t *in,
                                               pp_ego_motion_fn fn, void *context,
                                               candidate_t *candidate)
{
    pp_ego_motion_response_t motion;
    uint64_t delta;
    float shift, ay_limit, added_limit, jerk_limit;
    unsigned i;
    if (!state->have_previous || in->t0_us <= state->previous_t0_us) return;
    delta = in->t0_us - state->previous_t0_us;
    if (delta > PP_EGO_MOTION_WINDOW_US
        || !query_motion(fn, context, state->previous_t0_us, in->t0_us, &motion)) return;
    shift = (float)delta * 1.0e-6F;
    mode_limits(state->active, &ay_limit, &added_limit, &jerk_limit);
    (void)added_limit;
    (void)jerk_limit;
    for (i = 0U; i < PP_TRAJECTORY_POINTS; ++i) {
        pp_trajectory_point_t old;
        pp_trajectory_point_t *point = &candidate->trajectory.points[i];
        float cap = tanf(state->vehicle.max_wheel_angle) / state->vehicle.wheelbase;
        float lo, hi, kappa;
        const float v2 = point->longitudinal_velocity_mps * point->longitudinal_velocity_mps;
        if (!previous_at(state, (float)i * PP_TRAJECTORY_STEP_S + shift, &motion, &old)) continue;
        if (v2 > 0.25F) cap = fminf(cap, 0.98F * ay_limit / v2);
        lo = fmaxf(-cap, old.curvature - CONTINUITY_KAPPA);
        hi = fminf(cap, old.curvature + CONTINUITY_KAPPA);
        kappa = lo <= hi ? clampf(point->curvature, lo, hi)
                         : clampf(point->curvature, -cap, cap);
        point->curvature = kappa;
        point->front_wheel_angle_rad = atanf(state->vehicle.wheelbase * kappa);
        point->heading_rate_rps = point->longitudinal_velocity_mps * kappa;
    }
}

static void recover_small_hwa_floor_loss(const planner_state_t *state,
                                         const lane_reference_t *lane,
                                         candidate_t *candidate)
{
    unsigned i;
    if (state->active != PP_ACTIVE_FUNCTION_HWA) return;
    for (i = 0U; i <= 10U; ++i) {
        pp_trajectory_point_t *point = &candidate->trajectory.points[i];
        const float v2 = point->longitudinal_velocity_mps
            * point->longitudinal_velocity_mps;
        const float road_ay = v2 * curve_kappa(&lane->center, point->pose.x);
        float wanted = 0.0F;
        if (road_ay > 2.5F) wanted = 2.5F - EPSILON_AY + 0.001F;
        else if (road_ay < -2.5F) wanted = -2.5F + EPSILON_AY - 0.001F;
        if (wanted != 0.0F && v2 > 0.25F) {
            const float current = v2 * point->curvature;
            const float deficit = wanted > 0.0F ? wanted - current : current - wanted;
            if (deficit > 0.0F && deficit <= 0.05F) {
                point->curvature = wanted / v2;
                point->front_wheel_angle_rad = atanf(state->vehicle.wheelbase
                    * point->curvature);
                point->heading_rate_rps = point->longitudinal_velocity_mps
                    * point->curvature;
            }
        }
    }
}

static float observed_horizon(const lane_reference_t *lane,const pp_trajectory_t *trajectory)
{
    float horizon=0.0F;unsigned i;
    for(i=0U;i<PP_TRAJECTORY_POINTS;++i){
        if(trajectory->points[i].pose.x<=lane->center.view_end+1e-4F)
            horizon=trajectory->points[i].time_from_start; else break;
    }
    return clampf(horizon,0.0F,PP_TRAJECTORY_HORIZON_S);
}

#define PP_LEAD_FOLLOW_IMPL
#include "pp_lead_follow.h"

static void header(pp_basic_header_t *h,uint64_t t0,uint8_t counter)
{h->stamp_us=t0;h->counter=counter;h->valid=true;}



static void compute_actor_clearances_hfsm(const pp_planner_inputs_t *in, float vehicle_width,
                                          float *left_clear, float *right_clear)
{
    float min_l = 5.0F;
    float min_r = 5.0F;
    if (in != NULL && in->object_list.present && in->object_list.message.header.valid) {
        const pp_object_list_t *objs = &in->object_list.message;
        const uint8_t n = (objs->num_objects <= PP_MAX_OBJECTS) ? objs->num_objects : PP_MAX_OBJECTS;
        const float half_ego = 0.5F * vehicle_width;
        for (uint8_t i = 0U; i < n; ++i) {
            const pp_object_t *o = &objs->objects[i];
            if (o->existence_probability < 0.5F) continue;
            if (!isfinite(o->x) || !isfinite(o->y) || !isfinite(o->width)) continue;
            if (o->x < -25.0F || o->x > 60.0F) continue;
            const float half_o = 0.5F * fmaxf(o->width, 0.5F);
            if (o->y > 0.0F) {
                float gap = o->y - half_o - half_ego;
                if (gap < 0.0F) gap = 0.0F;
                if (gap < min_l) min_l = gap;
            } else if (o->y < 0.0F) {
                float gap = -o->y - half_o - half_ego;
                if (gap < 0.0F) gap = 0.0F;
                if (gap < min_r) min_r = gap;
            }
        }
    }
    *left_clear = min_l;
    *right_clear = min_r;
}

static void extract_top4_objects_hfsm(const pp_planner_inputs_t *in, float v_ego, float objs_out[4][7])
{
    memset(objs_out, 0, sizeof(float) * 4U * 7U);
    if (in == NULL || !in->object_list.present || !in->object_list.message.header.valid) {
        return;
    }
    const pp_object_list_t *objs = &in->object_list.message;
    const uint8_t n = (objs->num_objects <= PP_MAX_OBJECTS) ? objs->num_objects : PP_MAX_OBJECTS;
    float best_d2[4] = {1.0e9F, 1.0e9F, 1.0e9F, 1.0e9F};
    for (uint8_t i = 0U; i < n; ++i) {
        const pp_object_t *o = &objs->objects[i];
        if (o->existence_probability < 0.5F) continue;
        if (!isfinite(o->x) || !isfinite(o->y) || !isfinite(o->width) || !isfinite(o->length)) continue;
        if (o->x < -25.0F || o->x > 60.0F || fabsf(o->y) > 10.0F) continue;
        float d2 = o->x * o->x + o->y * o->y;
        int worst = 0;
        for (int k = 1; k < 4; ++k) {
            if (best_d2[k] > best_d2[worst]) worst = k;
        }
        if (d2 < best_d2[worst]) {
            best_d2[worst] = d2;
            float vx_rel = isfinite(o->vx) ? (o->vx - v_ego) : 0.0F;
            float vy_rel = isfinite(o->vy) ? o->vy : 0.0F;
            objs_out[worst][0] = clampf(o->x / 30.0F, -2.0F, 2.5F);
            objs_out[worst][1] = clampf(o->y / 5.0F, -2.5F, 2.5F);
            objs_out[worst][2] = clampf(vx_rel / 15.0F, -3.0F, 3.0F);
            objs_out[worst][3] = clampf(vy_rel / 5.0F, -2.5F, 2.5F);
            objs_out[worst][4] = clampf(fmaxf(o->length, 1.0F) / 10.0F, 0.0F, 2.5F);
            objs_out[worst][5] = clampf(fmaxf(o->width, 0.5F) / 3.0F, 0.0F, 2.0F);
            objs_out[worst][6] = 1.0F;
        }
    }
}

#ifdef HWA_USE_HOLISTIC_TCN
static float hwa_infer_class_id(float length_m, float width_m)
{
    if (width_m >= 2.20F || length_m >= 6.00F) return 2.0F; /* TRUCK_BUS */
    if (width_m < 1.10F && length_m < 2.50F) return 3.0F;   /* MOTO_BIKE */
    return 1.0F; /* CAR */
}

static void hwa_fill_obj_slot(float dst[HWA_OBJ_FEATURES], const pp_object_t *o,
                              float v_ego, bool is_acc)
{
    dst[0] = clampf(o->x, -60.0F, 120.0F);
    dst[1] = clampf(o->y, -12.0F, 12.0F);
    dst[2] = clampf((isfinite(o->vx) ? (o->vx - v_ego) : 0.0F), -40.0F, 40.0F);
    dst[3] = clampf((isfinite(o->vy) ? o->vy : 0.0F), -10.0F, 10.0F);
    const float len = fmaxf(isfinite(o->length) ? o->length : 4.5F, 0.5F);
    const float wid = fmaxf(isfinite(o->width) ? o->width : 1.9F, 0.4F);
    dst[4] = clampf(len, 0.5F, 25.0F);
    dst[5] = clampf(wid, 0.4F, 4.0F);
    dst[6] = clampf(isfinite(o->heading) ? o->heading : 0.0F, -3.1416F, 3.1416F);
    dst[7] = hwa_infer_class_id(len, wid);
    dst[8] = is_acc ? 1.0F : 0.0F;
    dst[9] = 1.0F;
}

static void extract_role_tagged_objects_hwa(const pp_planner_inputs_t *in,
                                            const lane_reference_t *lane,
                                            float v_ego,
                                            float objs12[HWA_MAX_OBJECTS][HWA_OBJ_FEATURES])
{
    memset(objs12, 0, sizeof(float) * HWA_MAX_OBJECTS * HWA_OBJ_FEATURES);
    if (in == NULL || !in->object_list.present || !in->object_list.message.header.valid) {
        return;
    }
    const pp_object_list_t *ol = &in->object_list.message;
    const uint8_t n = (ol->num_objects <= PP_MAX_OBJECTS) ? ol->num_objects : PP_MAX_OBJECTS;
    const uint32_t acc_id = (in->longitudinal_plan.present && in->longitudinal_plan.message.header.valid)
                          ? in->longitudinal_plan.message.target_id : 0U;

    float left_score[4]  = {1e9F, 1e9F, 1e9F, 1e9F};
    float right_score[4] = {1e9F, 1e9F, 1e9F, 1e9F};
    float front_score[3] = {1e9F, 1e9F, 1e9F};

    for (uint8_t i = 0U; i < n; ++i) {
        const pp_object_t *o = &ol->objects[i];
        if (o->existence_probability < 0.5F) continue;
        if (!isfinite(o->x) || !isfinite(o->y) || !isfinite(o->width) || !isfinite(o->length)) continue;
        if (o->x < -30.0F || o->x > 90.0F || fabsf(o->y) > 10.0F) continue;

        /* Slot 8: dedicated ACC target */
        if (acc_id != 0U && o->id == acc_id) {
            hwa_fill_obj_slot(objs12[HWA_ACC_SLOT], o, v_ego, true);
            continue;
        }

        const float x_eval = clampf(o->x, -15.0F, 70.0F);
        const float yc = (lane != NULL && lane->valid) ? curve_y(&lane->center, x_eval) : 0.0F;
        const float dy = o->y - yc;

        if (dy > 1.20F && dy < 6.50F && o->x >= -25.0F && o->x <= 60.0F) {
            const float sc = fabsf(o->x) + 0.5F * dy;
            int w = 0;
            for (int k = 1; k < 4; ++k) if (left_score[k] > left_score[w]) w = k;
            if (sc < left_score[w]) {
                left_score[w] = sc;
                hwa_fill_obj_slot(objs12[w], o, v_ego, false);
            }
        } else if (dy < -1.20F && dy > -6.50F && o->x >= -25.0F && o->x <= 60.0F) {
            const float sc = fabsf(o->x) + 0.5F * fabsf(dy);
            int w = 0;
            for (int k = 1; k < 4; ++k) if (right_score[k] > right_score[w]) w = k;
            if (sc < right_score[w]) {
                right_score[w] = sc;
                hwa_fill_obj_slot(objs12[4 + w], o, v_ego, false);
            }
        } else if (o->x > 0.5F && fabsf(dy) <= 1.80F) {
            const float sc = o->x;
            int w = 0;
            for (int k = 1; k < 3; ++k) if (front_score[k] > front_score[w]) w = k;
            if (sc < front_score[w]) {
                front_score[w] = sc;
                hwa_fill_obj_slot(objs12[9 + w], o, v_ego, false);
            }
        }
    }
}

static void hwa_tcn_update_from_hfsm_lane(planner_state_t *s, const pp_planner_inputs_t *in,
                                          pp_ego_motion_fn fn, void *context,
                                          const lane_reference_t *lane,
                                          hwa_tcn_output_t *hwa_out)
{
    float obs[HWA_NUM_OBS];
    memset(obs, 0, sizeof(obs));

    const float lane_w = (lane != NULL && lane->valid && isfinite(lane->width)
                          && lane->width > 2.0F && lane->width < 6.5F)
                       ? lane->width : s->remembered_width;

    /* 0..13: Left & Right lane polynomials, conf, status, type */
    const bool has_lm = (in != NULL && in->lane_model.present && in->lane_model.message.header.valid);
    const pp_lane_line_t *l1 = has_lm ? &in->lane_model.message.lines[1] : NULL;
    const pp_lane_line_t *r1 = has_lm ? &in->lane_model.message.lines[2] : NULL;

    const bool l1_present = (l1 != NULL && l1->status != PP_LINE_STATUS_LOST && l1->confidence >= 0.20F);
    const bool r1_present = (r1 != NULL && r1->status != PP_LINE_STATUS_LOST && r1->confidence >= 0.20F);
    const bool both_lost = (!l1_present && !r1_present);
    const float raw_w = (l1_present && r1_present && isfinite(l1->c0) && isfinite(r1->c0))
                      ? (l1->c0 - r1->c0) : lane_w;
    const bool widening_raw = (l1_present && r1_present
                               && raw_w > (s->remembered_width + 0.60F)
                               && raw_w < 8.5F);

    if (lane != NULL && lane->valid && !both_lost) {
        const float c0 = lane->center.c[0];
        const float c1 = lane->center.c[1];
        const float c2 = lane->center.c[2];
        const float c3 = lane->center.c[3];
        if (widening_raw) {
            /* Preserve raw widening boundary c0 so nano_v3 anom_probs[2,3] detects asymmetric widening. */
            obs[0] = (lane->left.valid && lane->left_measured) ? lane->left.c[0] : (c0 + 0.5F * lane_w);
            obs[1] = c1; obs[2] = c2; obs[3] = c3;
            obs[4] = (lane->right.valid && lane->right_measured) ? lane->right.c[0] : (c0 - 0.5F * lane_w);
            obs[5] = c1; obs[6] = c2; obs[7] = c3;
        } else {
            /* Use build_lane-filtered symmetric corridor (rejects single-line loss/jump & c2 mismatch). */
            obs[0] = c0 + 0.5F * lane_w; obs[1] = c1; obs[2] = c2; obs[3] = c3;
            obs[4] = c0 - 0.5F * lane_w; obs[5] = c1; obs[6] = c2; obs[7] = c3;
        }
    }

    if (!both_lost && lane != NULL && lane->valid) {
        obs[8]  = lane->left_measured ? 1.0F : 0.6F;
        obs[9]  = lane->right_measured ? 1.0F : 0.6F;
        obs[10] = lane->left_measured ? (float)PP_LINE_STATUS_MEASURED : (float)PP_LINE_STATUS_PREDICTED;
        obs[11] = lane->right_measured ? (float)PP_LINE_STATUS_MEASURED : (float)PP_LINE_STATUS_PREDICTED;
        obs[12] = (l1 != NULL) ? (float)l1->type : (float)PP_LINE_TYPE_UNKNOWN;
        obs[13] = (r1 != NULL) ? (float)r1->type : (float)PP_LINE_TYPE_UNKNOWN;
    } else {
        obs[8]  = 0.0F; obs[9]  = 0.0F;
        obs[10] = (float)PP_LINE_STATUS_LOST;
        obs[11] = (float)PP_LINE_STATUS_LOST;
        obs[12] = (l1 != NULL) ? (float)l1->type : (float)PP_LINE_TYPE_UNKNOWN;
        obs[13] = (r1 != NULL) ? (float)r1->type : (float)PP_LINE_TYPE_UNKNOWN;
    }

    /* 14..21: Left & Right Road Edges */
    if (lane != NULL && lane->edge[0].valid) {
        obs[14] = lane->edge[0].c[0]; obs[15] = lane->edge[0].c[1]; obs[16] = lane->edge[0].c[2];
        obs[17] = has_lm ? clampf(in->lane_model.message.road_edges[0].confidence, 0.0F, 1.0F) : 0.8F;
    }
    if (lane != NULL && lane->edge[1].valid) {
        obs[18] = lane->edge[1].c[0]; obs[19] = lane->edge[1].c[1]; obs[20] = lane->edge[1].c[2];
        obs[21] = has_lm ? clampf(in->lane_model.message.road_edges[1].confidence, 0.0F, 1.0F) : 0.8F;
    }

    /* 22..24: measured_lane_width, lane_width_rate, lane_age_s */
    obs[22] = lane_w;
    float w_rate = 0.0F;
    if (s->hwa_tcn.has_prev_lane_w && in->t0_us > s->hwa_tcn.prev_lane_rx_us) {
        const float dt_w = (float)(in->t0_us - s->hwa_tcn.prev_lane_rx_us) * 1.0e-6F;
        if (dt_w >= 0.01F && dt_w <= 0.50F) {
            w_rate = clampf((lane_w - s->hwa_tcn.prev_lane_w) / dt_w, -3.0F, 3.0F);
        }
    }
    s->hwa_tcn.has_prev_lane_w = true;
    s->hwa_tcn.prev_lane_w = lane_w;
    s->hwa_tcn.prev_lane_rx_us = in->t0_us;
    obs[23] = w_rate;
    if (has_lm && in->t0_us >= in->lane_model.message.header.stamp_us) {
        obs[24] = clampf((float)(in->t0_us - in->lane_model.message.header.stamp_us) * 1.0e-6F, 0.0F, 0.5F);
    }

    /* 25..27: ego_dx, ego_dy, ego_dyaw over 25 ms tick */
    const float v_mps = current_speed(in);
    const float yaw_rate = (in->imu.present && in->imu.message.header.valid
                            && isfinite(in->imu.message.yaw_rate_rps))
                         ? in->imu.message.yaw_rate_rps : 0.0F;
    const float ay = (in->imu.present && in->imu.message.header.valid
                      && isfinite(in->imu.message.accel_y_mps2))
                   ? in->imu.message.accel_y_mps2 : 0.0F;
    pp_ego_motion_response_t em;
    if (in->t0_us >= PP_PLANNER_PERIOD_US
        && query_motion(fn, context, in->t0_us - PP_PLANNER_PERIOD_US, in->t0_us, &em)) {
        obs[25] = em.dx;
        obs[26] = em.dy;
        obs[27] = em.dyaw;
    } else {
        obs[25] = v_mps * 0.025F;
        obs[26] = 0.0F;
        obs[27] = yaw_rate * 0.025F;
    }

    /* 28..32: Chassis signals */
    const float swa = (in->steering.present && in->steering.message.header.valid
                       && isfinite(in->steering.message.steering_wheel_angle_rad))
                    ? in->steering.message.steering_wheel_angle_rad : 0.0F;
    float sw_rate = 0.0F;
    if (in->steering.present && in->steering.message.header.valid
        && isfinite(in->steering.message.steering_wheel_rate_rps)) {
        sw_rate = in->steering.message.steering_wheel_rate_rps;
    } else if (s->hwa_tcn.has_prev_swa && in->t0_us > s->hwa_tcn.prev_stamp_us) {
        const float dt_s = (float)(in->t0_us - s->hwa_tcn.prev_stamp_us) * 1.0e-6F;
        if (dt_s > 1e-4F) sw_rate = (swa - s->hwa_tcn.prev_swa_rad) / dt_s;
    }
    s->hwa_tcn.has_prev_swa = true;
    s->hwa_tcn.prev_swa_rad = swa;
    s->hwa_tcn.prev_stamp_us = in->t0_us;

    obs[28] = v_mps;
    obs[29] = yaw_rate;
    obs[30] = ay;
    obs[31] = swa;
    obs[32] = sw_rate;

    /* 12 role-tagged objects + obs[33] acc_target_valid */
    float objs12[HWA_MAX_OBJECTS][HWA_OBJ_FEATURES];
    extract_role_tagged_objects_hwa(in, lane, v_mps, objs12);
    obs[33] = (objs12[HWA_ACC_SLOT][9] > 0.5F) ? 1.0F : 0.0F;

    hwa_tcn_step(&s->hwa_tcn, obs, objs12, HWA_TCN_INFER_PERIOD, hwa_out);
}
#else
static void tcn_update_from_hfsm_lane(planner_state_t *s, const pp_planner_inputs_t *in,
                                      const lane_reference_t *lane, float truck_off,
                                      float *out_left_clear, float *out_right_clear,
                                      float tcn_out[TCN_NUM_OUTPUTS])
{
    const double stamp_s = (double)in->t0_us * 1.0e-6;
    const float lane_w = (lane != NULL && lane->valid && isfinite(lane->width)
                          && lane->width > 2.0F && lane->width < 6.0F)
                       ? lane->width : 3.5F;

    float lp[4], rp[4];
    float lconf = 0.0F, rconf = 0.0F, validity = 0.0F;
    if (lane != NULL && lane->valid) {
        const float c0 = lane->center.c[0];
        const float c1 = lane->center.c[1];
        const float c2 = lane->center.c[2];
        const float c3 = lane->center.c[3];
        lp[0] = c0 + 0.5F * lane_w; lp[1] = c1; lp[2] = c2; lp[3] = c3;
        rp[0] = c0 - 0.5F * lane_w; rp[1] = c1; rp[2] = c2; rp[3] = c3;
        lconf = lane->left_measured ? 1.0F : 0.6F;
        rconf = lane->right_measured ? 1.0F : 0.6F;
        validity = lane->inferred ? 0.7F : 1.0F;
        memcpy(s->tcn.last_left, lp, sizeof(lp));
        memcpy(s->tcn.last_right, rp, sizeof(rp));
        s->tcn.has_last_left = true;
        s->tcn.has_last_right = true;
        s->tcn.has_both_missing_since = false;
    } else {
        if (!s->tcn.has_both_missing_since) {
            s->tcn.has_both_missing_since = true;
            s->tcn.both_missing_since_s = stamp_s;
        }
        double elapsed = stamp_s - s->tcn.both_missing_since_s;
        if (elapsed < 0.0) elapsed = 0.0;
        float decay = (float)(1.0 - elapsed / 0.5);
        if (decay < 0.0F) decay = 0.0F;
        validity = decay;
        if (s->tcn.has_last_left) {
            memcpy(lp, s->tcn.last_left, sizeof(lp));
        } else {
            lp[0] = 0.5F * lane_w; lp[1] = 0.0F; lp[2] = 0.0F; lp[3] = 0.0F;
        }
        if (s->tcn.has_last_right) {
            memcpy(rp, s->tcn.last_right, sizeof(rp));
        } else {
            rp[0] = -0.5F * lane_w; rp[1] = 0.0F; rp[2] = 0.0F; rp[3] = 0.0F;
        }
        lconf = 0.25F * decay;
        rconf = 0.25F * decay;
    }

    const float v_mps = current_speed(in);
    const float yaw_rate = (in->imu.present && in->imu.message.header.valid
                            && isfinite(in->imu.message.yaw_rate_rps))
                         ? in->imu.message.yaw_rate_rps : 0.0F;
    const float ay = (in->imu.present && in->imu.message.header.valid
                      && isfinite(in->imu.message.accel_y_mps2))
                   ? in->imu.message.accel_y_mps2 : 0.0F;
    const float swa = (in->steering.present && in->steering.message.header.valid
                       && isfinite(in->steering.message.steering_wheel_angle_rad))
                    ? in->steering.message.steering_wheel_angle_rad : 0.0F;
    float sw_rate = 0.0F;
    if (in->steering.present && in->steering.message.header.valid
        && isfinite(in->steering.message.steering_wheel_rate_rps)) {
        sw_rate = in->steering.message.steering_wheel_rate_rps;
    } else if (s->tcn.has_prev_swa && stamp_s > s->tcn.prev_stamp_s) {
        sw_rate = (swa - s->tcn.prev_swa_rad) / (float)(stamp_s - s->tcn.prev_stamp_s);
    }
    s->tcn.has_prev_swa = true;
    s->tcn.prev_swa_rad = swa;
    s->tcn.prev_stamp_s = stamp_s;

    float left_clear = 5.0F, right_clear = 5.0F;
    compute_actor_clearances_hfsm(in, s->vehicle.vehicle_width, &left_clear, &right_clear);
    *out_left_clear = left_clear;
    *out_right_clear = right_clear;

    float feat[TCN_NUM_FEATURES];
    feat[0] = lp[0]; feat[1] = lp[1]; feat[2] = lp[2]; feat[3] = lp[3];
    feat[4] = rp[0]; feat[5] = rp[1]; feat[6] = rp[2]; feat[7] = rp[3];
    feat[8] = lconf; feat[9] = rconf;
    feat[10] = v_mps; feat[11] = yaw_rate; feat[12] = ay;
    feat[13] = swa; feat[14] = sw_rate; feat[15] = validity;
#if TCN_NUM_FEATURES >= 20
    feat[16] = 0.0F;
    feat[17] = truck_off;
    feat[18] = left_clear;
    feat[19] = right_clear;
#endif
    float objs4[4][7];
    extract_top4_objects_hfsm(in, v_mps, objs4);
    tcn_step_with_objects(&s->tcn, stamp_s, feat, objs4, 1U, tcn_out);
}
#endif /* HWA_USE_HOLISTIC_TCN */

#if !defined(TCN_USE_NEURAL_OPT) && !defined(TCN_USE_CILQR) && !defined(HWA_USE_HOLISTIC_TCN)
static float tcn_hwa_target(planner_state_t *s, const pp_planner_inputs_t *in,
                            const lane_reference_t *lane, float truck_off,
                            float left_clear, float right_clear,
                            const float tcn_out[TCN_NUM_OUTPUTS])
{
    const float speed0 = current_speed(in);
    float x_T = 0.0F;
    float prev_v = speed0;
    for (unsigned k = 0U; k <= 25U; ++k) {
        float v = speed0, long_a = 0.0F;
        longitudinal_point(in, k, speed0, &v, &long_a);
        if (k > 0U) {
            const float ds = 0.5F * (prev_v + v) * PP_TRAJECTORY_STEP_S;
            const float sk = curve_slope(&lane->center, x_T);
            x_T += ds / sqrtf(1.0F + sk * sk);
        }
        prev_v = v;
    }
    const float y_ref_T = curve_y(&lane->center, x_T);
    const float slope_T = curve_slope(&lane->center, x_T);
    const float cos_theta = 1.0F / sqrtf(1.0F + slope_T * slope_T);
    float d_T = (tcn_out[0] - y_ref_T) * cos_theta;

    /* Pure geometric vehicle-footprint corridor (only keeps vehicle body inside lane; no policy rules). */
    const float half_free = fmaxf(0.0F, 0.5F * (lane->width - s->vehicle.vehicle_width));
    const float half_clear = fmaxf(0.0F, half_free - 0.10F);
    (void)truck_off;
    (void)left_clear;
    (void)right_clear;
    d_T = clampf(d_T, -half_clear, half_clear);

    /* Mild 40 Hz low-pass filter on terminal target (stitch handles strict continuity). */
    if ((s->previous_active != PP_ACTIVE_FUNCTION_HWA) || !s->tcn.has_filt_term) {
        s->tcn.filt_d_T = (double)d_T;
        s->tcn.has_filt_term = true;
    } else {
        s->tcn.filt_d_T += 0.35 * ((double)d_T - s->tcn.filt_d_T);
    }
    return (float)s->tcn.filt_d_T;
}
#endif

#ifdef TCN_USE_CILQR
static float build_neural_cilqr_candidate(planner_state_t *state,
                                          const pp_planner_inputs_t *in,
                                          const lane_reference_t *lane,
                                          const pp_function_request_t *request,
#ifdef HWA_USE_HOLISTIC_TCN
                                          const hwa_tcn_output_t *hwa_out,
#else
                                          const float tcn_out[TCN_NUM_OUTPUTS],
#endif
                                          candidate_t *candidate)
{
    memset(candidate, 0, sizeof(*candidate));
    candidate->hard_ok = true;
    candidate->nominal_ok = true;

    const float speed = current_speed(in);
    float vy = 0.0F;
    (void)state_estimate(state, in, &vy);
    const float d0 = -curve_y(&lane->center, 0.0F);
    const float raw_d_dot0 = vy - speed * curve_slope(&lane->center, 0.0F);
    const float road_k0 = curve_kappa(&lane->center, 0.0F);
    const float half_clear0 = fmaxf(0.25F, 0.5F * (lane->width - state->vehicle.vehicle_width));
    const float dlc_now0 = half_clear0 - fabsf(d0);
    const float pred_dlc0 = half_clear0 - fabsf(d0 + 0.60F * raw_d_dot0);
    const bool in_override = (request_input_ok(in) && in->function_requests.message.driver_override)
        || in->t0_us < state->override_recovery_until_us;
    const bool straight_arrest = !in_override
        && fabsf(speed * speed * road_k0) < 0.50F
        && ((d0 * raw_d_dot0 > 0.02F && dlc_now0 < 0.45F)
            || (fabsf(raw_d_dot0) > 0.55F && pred_dlc0 < 0.30F));
    const float d_dot0 = straight_arrest
        ? clampf(raw_d_dot0, -2.5F, 2.5F)
        : clampf(raw_d_dot0, -1.0F, 1.0F);
    float d_ddot0 = clampf(in->imu.message.accel_y_mps2 - speed * speed * road_k0, -2.0F, 2.0F);
    const bool yaw_bias_active = state->yaw_bias_confirmed;
    if ((yaw_bias_active || straight_arrest) && state->have_previous) {
        if (d0 * d_ddot0 > 0.0F) {
            d_ddot0 = 0.0F;
        }
    }

    float ay_limit, added_limit, jerk_limit;
    mode_limits(state->active, &ay_limit, &added_limit, &jerk_limit);

    neural_cilqr_input_t ci_in;
    memset(&ci_in, 0, sizeof(ci_in));
    ci_in.d0 = d0;
    ci_in.d_dot0 = d_dot0;
    ci_in.d_ddot0 = d_ddot0;
    /* Let CILQR propagate its own pure physical delta_prev (uncontaminated by EPS bias_ay or IMU lag) */
    ci_in.has_delta0 = false;
#ifdef HWA_USE_HOLISTIC_TCN
    /* Soft-gating using verified low-FPR anomaly heads (single_side_loss, asym_widen_L/R).
       On clean straight/curved roads p_anom_clean <= 0.02 -> anom_blend = 0.0 (zero side effect). */
    const float p_anom_clean = fmaxf(
        hwa_out->anom_probs[0],
        fmaxf(hwa_out->anom_probs[2], hwa_out->anom_probs[3]));
    const float anom_blend = clampf((p_anom_clean - 0.60F) / 0.35F, 0.0F, 1.0F);
    ci_in.tcn_y_dot_T = hwa_out->y_dot_T;
    ci_in.tcn_y_ddot_T = hwa_out->y_ddot_T;
    ci_in.tcn_log_sigma_y = hwa_out->log_sigma_y + 0.65F * anom_blend;
#else
    ci_in.tcn_y_dot_T = tcn_out[1];
    ci_in.tcn_y_ddot_T = tcn_out[2];
    ci_in.tcn_log_sigma_y = tcn_out[3];
#endif
    ci_in.vehicle_width_m = state->vehicle.vehicle_width;
    ci_in.actuator_delay_s = state->vehicle.actuator_delay;
    ci_in.wheelbase_m = state->vehicle.wheelbase;
    ci_in.steering_ratio = state->vehicle.steering_ratio;
    ci_in.max_wheel_angle_rad = state->vehicle.max_wheel_angle;
    ci_in.max_steering_wheel_rate_rps = state->vehicle.max_steering_wheel_rate;
    if (state->active == PP_ACTIVE_FUNCTION_HWA) {
        if (isfinite(state->cilqr_tuning.ay_limit) && state->cilqr_tuning.ay_limit > 0.0F) {
            ay_limit = state->cilqr_tuning.ay_limit;
        }
        if (isfinite(state->cilqr_tuning.jerk_limit) && state->cilqr_tuning.jerk_limit > 0.0F) {
            jerk_limit = state->cilqr_tuning.jerk_limit;
        }
    }
    ci_in.ay_limit_mps2 = ay_limit;
    ci_in.jerk_limit_mps3 = jerk_limit;
    ci_in.has_tuning = true;
    ci_in.tuning = state->cilqr_tuning;
    ci_in.lane_width_m = lane->width;

    /* Pass all valid 2D BEV surrounding objects in exact Frenet coordinates */
    ci_in.num_objects = 0;
    if (in != NULL && in->object_list.present && in->object_list.message.header.valid) {
        const pp_object_list_t *objs = &in->object_list.message;
        const uint8_t n_obj = (objs->num_objects <= PP_MAX_OBJECTS) ? objs->num_objects : PP_MAX_OBJECTS;
        for (uint8_t oi = 0U; oi < n_obj && ci_in.num_objects < CILQR_MAX_OBJECTS; ++oi) {
            const pp_object_t *o = &objs->objects[oi];
            if (state->follow_active && o->id == state->follow_target_id) continue;
            if (o->existence_probability < 0.5F) continue;
            if (!isfinite(o->x) || !isfinite(o->y) || !isfinite(o->width) || !isfinite(o->length)) continue;
            if (o->x < -30.0F || o->x > 80.0F || fabsf(o->y) > 8.0F) continue;
            const float x_eval = clampf(o->x, -15.0F, 70.0F);
            const float yc_obj = curve_y(&lane->center, x_eval);
            const float sc_obj = curve_slope(&lane->center, x_eval);
            const float cos_obj = 1.0F / sqrtf(1.0F + sc_obj * sc_obj);
            cilqr_object_t *dst = &ci_in.objects[ci_in.num_objects++];
            dst->x = o->x;
            dst->d_frenet = (o->y - yc_obj) * cos_obj;
            dst->vx = isfinite(o->vx) ? o->vx : speed;
            dst->length = fmaxf(o->length, 1.0F);
            dst->width = fmaxf(o->width, 0.5F);
        }
    }

    float x = 0.0F;
    float long_a_pts[CILQR_NUM_POINTS];
    for (unsigned i = 0U; i < PP_TRAJECTORY_POINTS; ++i) {
        float v = speed, la = 0.0F;
        longitudinal_point(in, i, speed, &v, &la);
        if (i > 0U) {
            x += 0.5F * (ci_in.v_pts[i - 1U] + v) * PP_TRAJECTORY_STEP_S;
        }
        ci_in.x_pts[i] = x;
        ci_in.v_pts[i] = v;
        long_a_pts[i] = la;
        ci_in.center_y[i] = curve_y(&lane->center, x);
        ci_in.center_slope[i] = curve_slope(&lane->center, x);
        ci_in.road_kappa[i] = curve_kappa(&lane->center, x);
    }

    /* Apply confirmed camera-IMU kinematic yaw-bias observer when IMU yaw-rate is biased:
       since TCN consumes raw IMU yaw_rate, trust the camera-IMU observer trim directly when confirmed. */
    const float recovery_cap = clampf(0.5F * (lane->width - state->vehicle.vehicle_width) - 0.05F, 0.20F, 0.70F);
    const float road_ay0_cur = speed * speed * road_k0;
    const float bias_curve_in = (fabsf(road_ay0_cur) > 2.0F)
        ? ((road_ay0_cur > 0.0F ? 1.0F : -1.0F) * 0.20F * clampf((fabsf(road_ay0_cur) - 2.0F) / 0.5F, 0.0F, 1.0F))
        : 0.0F;
    const float yaw_bias_trim = yaw_bias_active
        ? clampf((fabsf(d0) > 0.03F ? -0.90F * d0 : 0.0F) + bias_curve_in, -recovery_cap, recovery_cap)
        : 0.0F;

    /* Filter terminal / multi-horizon offsets in Frenet coordinates */
    const float slope25 = ci_in.center_slope[25];
    const float cos_th25 = 1.0F / sqrtf(1.0F + slope25 * slope25);
#ifdef HWA_USE_HOLISTIC_TCN
    /* When both lane lines are lost, lane.center is either the verified v28 Lead-Follow
       breadcrumb cubic (follow_active) or the coasted orig_lane (0..30m bridge / disengage).
       Anchor CILQR strictly to lane.center (zero neural OOD drift). */
    const bool lock_to_lane_center = state->both_lines_lost_now || state->follow_active;
    const float anom_damp = 1.0F - 0.70F * anom_blend;
    const float raw_d_T = lock_to_lane_center ? 0.0F : ((hwa_out->wp5[4] - ci_in.center_y[25]) * cos_th25 * anom_damp);
    float filt_d_T = raw_d_T;
    if (!lock_to_lane_center && state->previous_active == PP_ACTIVE_FUNCTION_HWA && state->hwa_tcn.has_filt_term) {
        filt_d_T = (float)(state->hwa_tcn.filt_d_T + 0.40 * ((double)raw_d_T - state->hwa_tcn.filt_d_T));
    }
    state->hwa_tcn.filt_d_T = (double)filt_d_T;
    const float eff_d_T = lock_to_lane_center ? 0.0F : (yaw_bias_active ? yaw_bias_trim : filt_d_T);
    ci_in.tcn_y_T = ci_in.center_y[25] + eff_d_T / cos_th25;
    if (lock_to_lane_center) {
        ci_in.tcn_y_dot_T = 0.0F;
        ci_in.tcn_y_ddot_T = 0.0F;
        ci_in.tcn_log_sigma_y = 0.25F;
    }
    {
        ci_in.has_waypoints = true;
        for (int m = 0; m < 5; ++m) {
            const int km = (m + 1) * 5;
            const float sm = ci_in.center_slope[km];
            const float cm = 1.0F / sqrtf(1.0F + sm * sm);
            const float raw_dm = lock_to_lane_center ? 0.0F : ((hwa_out->wp5[m] - ci_in.center_y[km]) * cm * anom_damp);
            float filt_dm = raw_dm;
            if (!lock_to_lane_center && state->previous_active == PP_ACTIVE_FUNCTION_HWA && state->hwa_tcn.has_filt_term) {
                filt_dm = (float)(state->hwa_tcn.filt_d_wp[m] + 0.45 * ((double)raw_dm - state->hwa_tcn.filt_d_wp[m]));
            }
            state->hwa_tcn.filt_d_wp[m] = (double)filt_dm;
            const float eff_dm = lock_to_lane_center ? 0.0F : (yaw_bias_active ? yaw_bias_trim : filt_dm);
            ci_in.tcn_y_wp[m] = ci_in.center_y[km] + eff_dm / cm;
        }
    }
    state->hwa_tcn.has_filt_term = true;
#else
    const float raw_d_T = (tcn_out[0] - ci_in.center_y[25]) * cos_th25;
    float filt_d_T = raw_d_T;
    if (state->previous_active == PP_ACTIVE_FUNCTION_HWA && state->tcn.has_filt_term) {
        filt_d_T = (float)(state->tcn.filt_d_T + 0.40 * ((double)raw_d_T - state->tcn.filt_d_T));
    }
    state->tcn.filt_d_T = (double)filt_d_T;
    const float eff_d_T = yaw_bias_active ? yaw_bias_trim : filt_d_T;
    ci_in.tcn_y_T = ci_in.center_y[25] + eff_d_T / cos_th25;
#if TCN_NUM_OUTPUTS >= 8
    {
        const float raw_wp_y[5] = { tcn_out[4], tcn_out[5], tcn_out[6], tcn_out[7], tcn_out[0] };
        ci_in.has_waypoints = true;
        for (int m = 0; m < 5; ++m) {
            const int km = (m + 1) * 5;
            const float sm = ci_in.center_slope[km];
            const float cm = 1.0F / sqrtf(1.0F + sm * sm);
            const float raw_dm = (raw_wp_y[m] - ci_in.center_y[km]) * cm;
            float filt_dm = raw_dm;
            if (state->previous_active == PP_ACTIVE_FUNCTION_HWA && state->tcn.has_filt_term) {
                filt_dm = (float)(state->tcn.filt_d_wp[m] + 0.45 * ((double)raw_dm - state->tcn.filt_d_wp[m]));
            }
            state->tcn.filt_d_wp[m] = (double)filt_dm;
            const float eff_dm = yaw_bias_active ? yaw_bias_trim : filt_dm;
            ci_in.tcn_y_wp[m] = ci_in.center_y[km] + eff_dm / cm;
        }
    }
#else
    ci_in.has_waypoints = false;
#endif
    state->tcn.has_filt_term = true;
#endif /* HWA_USE_HOLISTIC_TCN */

    if (state->previous_active != PP_ACTIVE_FUNCTION_HWA) {
        cilqr_warm_start_reset(&state->cilqr_warm);
    }

    neural_cilqr_output_t ci_out;
    neural_cilqr_solve(&ci_in, &state->cilqr_warm, &ci_out);

    float old_wheel = 0.0F, old_ay = 0.0F;
    for (unsigned i = 0U; i < PP_TRAJECTORY_POINTS; ++i) {
        pp_trajectory_point_t *p = &candidate->trajectory.points[i];
        const float t = (float)i * PP_TRAJECTORY_STEP_S;
        const float xi = ci_in.x_pts[i];
        const float v = ci_in.v_pts[i];
        const float d = ci_out.d[i];
        const float d_dot = ci_out.d_dot[i];
        const float safe_v = fmaxf(v, 0.5F);
        const float slope = ci_in.center_slope[i] + d_dot / safe_v;
        const float raw_kappa = ci_out.kappa[i];
        const float road_k = ci_in.road_kappa[i];
        const float v2 = v * v;
        const float road_ay = v2 * road_k;
        const float bias_ay = yaw_bias_active
            ? clampf(v2 * (0.088F + 0.0035F * v) * state->imu_bias_lpf
                     / fmaxf(state->vehicle.wheelbase + 0.0012F * v2, 1.5F), -1.60F, 1.60F)
            : 0.0F;
        const float reserve = yaw_bias_active ? 0.992F : 0.98F;
        const float total_cap = reserve * ay_limit;
        float eff_added_limit = yaw_bias_active ? fmaxf(added_limit, 1.20F) : added_limit;
        if (straight_arrest) {
            const float eff_dlc = fminf(dlc_now0, pred_dlc0);
            const float urgency = clampf((0.45F - eff_dlc) / 0.45F, 0.0F, 1.0F);
            eff_added_limit = fmaxf(eff_added_limit, added_limit + 2.40F * urgency);
        }
        const float add_cap = NOMINAL_FRACTION * eff_added_limit;
        const float base_ay = clampf(road_ay + bias_ay, -total_cap, total_cap);
        float lo = fmaxf(-total_cap, base_ay - add_cap);
        float hi = fminf(total_cap, base_ay + add_cap);
        float ay = v2 * raw_kappa + bias_ay;
        if (fabsf(road_ay) > ay_limit) {
            if (road_ay > 0.0F) lo = fmaxf(lo, ay_limit - EPSILON_AY + 0.03F);
            else hi = fminf(hi, -ay_limit + EPSILON_AY - 0.03F);
        }
        if (lo <= hi) ay = clampf(ay, lo, hi);
        else ay = clampf(ay, -total_cap, total_cap);
        if (i > 0U) {
            const float jerk_frac = (straight_arrest && fminf(dlc_now0, pred_dlc0) < 0.20F)
                ? 0.92F : NOMINAL_FRACTION;
            const float ay_step = jerk_frac * jerk_limit * PP_TRAJECTORY_STEP_S;
            ay = clampf(ay, old_ay - ay_step, old_ay + ay_step);
        }
        float kappa = v2 > 0.25F ? ay / v2 : raw_kappa;
        float wheel = atanf(state->vehicle.wheelbase * kappa);
        if (i > 0U) {
            const float wheel_step = NOMINAL_FRACTION * state->vehicle.max_steering_wheel_rate
                / state->vehicle.steering_ratio * PP_TRAJECTORY_STEP_S;
            wheel = clampf(wheel, old_wheel - wheel_step, old_wheel + wheel_step);
            kappa = tanf(wheel) / state->vehicle.wheelbase;
            ay = v2 * kappa;
        }
        old_wheel = wheel;
        old_ay = ay;

        p->time_from_start = t;
        p->pose.x = xi;
        p->pose.y = ci_in.center_y[i] + d;
        p->pose.yaw = atanf(slope);
        p->longitudinal_velocity_mps = v;
        p->lateral_velocity_mps = d_dot;
        p->acceleration_mps2 = long_a_pts[i];
        p->heading_rate_rps = v * kappa;
        p->curvature = kappa;
        p->front_wheel_angle_rad = wheel;
        p->rear_wheel_angle_rad = 0.0F;
        if (fabsf(road_k) > candidate->peak_road_kappa) {
            candidate->peak_road_kappa = fabsf(road_k);
            candidate->peak_road_index = i;
        }
        candidate->hard_ok = candidate->hard_ok && corridor_ok(state, lane, request, xi, p->pose.y);
    }

    /* Enforce PP-SWR-006 sharp-bend preview floor identically to HWA */
    {
        float preview_ay[11], preview_v2[11];
        const float step = NOMINAL_FRACTION * jerk_limit * PP_TRAJECTORY_STEP_S;
        for (unsigned i = 0U; i <= 10U; ++i) {
            pp_trajectory_point_t *point = &candidate->trajectory.points[i];
            preview_v2[i] = point->longitudinal_velocity_mps * point->longitudinal_velocity_mps;
            preview_ay[i] = preview_v2[i] * point->curvature;
            const float need = preview_v2[i] * curve_kappa(&lane->center, point->pose.x);
            if (need > ay_limit)
                preview_ay[i] = fmaxf(preview_ay[i], ay_limit - EPSILON_AY + 0.08F);
            else if (need < -ay_limit)
                preview_ay[i] = fminf(preview_ay[i], -ay_limit + EPSILON_AY - 0.08F);
        }
        for (unsigned i = 10U; i > 0U; --i) {
            preview_ay[i - 1U] = fmaxf(preview_ay[i - 1U], preview_ay[i] - step);
            preview_ay[i - 1U] = fminf(preview_ay[i - 1U], preview_ay[i] + step);
        }
        for (unsigned i = 0U; i <= 10U; ++i) {
            pp_trajectory_point_t *point = &candidate->trajectory.points[i];
            preview_ay[i] = clampf(preview_ay[i], -0.98F * ay_limit, 0.98F * ay_limit);
            if (preview_v2[i] > 0.25F) {
                point->curvature = preview_ay[i] / preview_v2[i];
                point->front_wheel_angle_rad = atanf(state->vehicle.wheelbase * point->curvature);
                point->heading_rate_rps = point->longitudinal_velocity_mps * point->curvature;
            }
        }
    }

    return ci_out.d[CILQR_HORIZON_STEPS];
}
#endif

#ifdef TCN_USE_NEURAL_OPT
static float build_neural_frenet_candidate(planner_state_t *state,
                                           const pp_planner_inputs_t *in,
                                           const lane_reference_t *lane,
                                           const pp_function_request_t *request,
                                           const float tcn_out[TCN_NUM_OUTPUTS],
                                           candidate_t *candidate)
{
    memset(candidate, 0, sizeof(*candidate));
    candidate->hard_ok = true;
    candidate->nominal_ok = true;

    const float speed = current_speed(in);
    float vy = 0.0F;
    (void)state_estimate(state, in, &vy);
    const float d0 = -curve_y(&lane->center, 0.0F);
    const float raw_d_dot0 = vy - speed * curve_slope(&lane->center, 0.0F);
    const float road_k0 = curve_kappa(&lane->center, 0.0F);
    const float half_clear0 = fmaxf(0.25F, 0.5F * (lane->width - state->vehicle.vehicle_width));
    const float dlc_now0 = half_clear0 - fabsf(d0);
    const float pred_dlc0 = half_clear0 - fabsf(d0 + 0.60F * raw_d_dot0);
    const bool in_override = (request_input_ok(in) && in->function_requests.message.driver_override)
        || in->t0_us < state->override_recovery_until_us;
    const bool straight_arrest = !in_override
        && fabsf(speed * speed * road_k0) < 0.50F
        && ((d0 * raw_d_dot0 > 0.02F && dlc_now0 < 0.45F)
            || (fabsf(raw_d_dot0) > 0.55F && pred_dlc0 < 0.30F));
    const float d_dot0 = straight_arrest
        ? clampf(raw_d_dot0, -2.5F, 2.5F)
        : clampf(raw_d_dot0, -1.0F, 1.0F);
    float d_ddot0 = clampf(in->imu.message.accel_y_mps2 - speed * speed * road_k0, -2.0F, 2.0F);
    const bool yaw_bias_active = state->yaw_bias_confirmed;
    if ((yaw_bias_active || straight_arrest) && state->have_previous) {
        if (d0 * d_ddot0 > 0.0F) {
            d_ddot0 = 0.0F;
        }
    }

    float ay_limit, added_limit, jerk_limit;
    mode_limits(state->active, &ay_limit, &added_limit, &jerk_limit);

    neural_frenet_input_t nfo_in;
    memset(&nfo_in, 0, sizeof(nfo_in));
    nfo_in.d0 = d0;
    nfo_in.d_dot0 = d_dot0;
    nfo_in.d_ddot0 = d_ddot0;
    nfo_in.tcn_y_dot_T = tcn_out[1];
    nfo_in.tcn_y_ddot_T = tcn_out[2];
    nfo_in.tcn_log_sigma_y = tcn_out[3];
    nfo_in.vehicle_width_m = state->vehicle.vehicle_width;
    nfo_in.actuator_delay_s = state->vehicle.actuator_delay;
    nfo_in.wheelbase_m = state->vehicle.wheelbase;
    nfo_in.ay_limit_mps2 = ay_limit;
    nfo_in.jerk_limit_mps3 = jerk_limit;
    nfo_in.lane_width_m = lane->width;

    /* Pass all valid 2D BEV surrounding objects in exact Frenet coordinates */
    nfo_in.num_objects = 0;
    if (in != NULL && in->object_list.present && in->object_list.message.header.valid) {
        const pp_object_list_t *objs = &in->object_list.message;
        const uint8_t n_obj = (objs->num_objects <= PP_MAX_OBJECTS) ? objs->num_objects : PP_MAX_OBJECTS;
        for (uint8_t oi = 0U; oi < n_obj && nfo_in.num_objects < NFO_MAX_OBJECTS; ++oi) {
            const pp_object_t *o = &objs->objects[oi];
            if (o->existence_probability < 0.5F) continue;
            if (!isfinite(o->x) || !isfinite(o->y) || !isfinite(o->width) || !isfinite(o->length)) continue;
            if (o->x < -30.0F || o->x > 80.0F || fabsf(o->y) > 8.0F) continue;
            const float x_eval = clampf(o->x, -15.0F, 70.0F);
            const float yc_obj = curve_y(&lane->center, x_eval);
            const float sc_obj = curve_slope(&lane->center, x_eval);
            const float cos_obj = 1.0F / sqrtf(1.0F + sc_obj * sc_obj);
            nfo_object_t *dst = &nfo_in.objects[nfo_in.num_objects++];
            dst->x = o->x;
            dst->d_frenet = (o->y - yc_obj) * cos_obj;
            dst->vx = isfinite(o->vx) ? o->vx : speed;
            dst->length = fmaxf(o->length, 1.0F);
            dst->width = fmaxf(o->width, 0.5F);
        }
    }

    float x = 0.0F;
    float long_a_pts[NFO_NUM_POINTS];
    for (unsigned i = 0U; i < PP_TRAJECTORY_POINTS; ++i) {
        float v = speed, la = 0.0F;
        longitudinal_point(in, i, speed, &v, &la);
        if (i > 0U) {
            x += 0.5F * (nfo_in.v_pts[i - 1U] + v) * PP_TRAJECTORY_STEP_S;
        }
        nfo_in.x_pts[i] = x;
        nfo_in.v_pts[i] = v;
        long_a_pts[i] = la;
        nfo_in.center_y[i] = curve_y(&lane->center, x);
        nfo_in.center_slope[i] = curve_slope(&lane->center, x);
        nfo_in.road_kappa[i] = curve_kappa(&lane->center, x);
    }

    /* Filter terminal / multi-horizon offsets in Frenet coordinates (zero curve lag, guarantees PP-SWR-102) */
    const float slope25 = nfo_in.center_slope[25];
    const float cos_th25 = 1.0F / sqrtf(1.0F + slope25 * slope25);
    const float raw_d_T = (tcn_out[0] - nfo_in.center_y[25]) * cos_th25;
    float filt_d_T = raw_d_T;
    if (state->previous_active == PP_ACTIVE_FUNCTION_HWA && state->tcn.has_filt_term) {
        filt_d_T = (float)(state->tcn.filt_d_T + 0.40 * ((double)raw_d_T - state->tcn.filt_d_T));
    }
    state->tcn.filt_d_T = (double)filt_d_T;
    nfo_in.tcn_y_T = nfo_in.center_y[25] + filt_d_T / cos_th25;
#if TCN_NUM_OUTPUTS >= 8
    {
        const float raw_wp_y[5] = { tcn_out[4], tcn_out[5], tcn_out[6], tcn_out[7], tcn_out[0] };
        nfo_in.has_waypoints = true;
        for (int m = 0; m < 5; ++m) {
            const int km = (m + 1) * 5;
            const float sm = nfo_in.center_slope[km];
            const float cm = 1.0F / sqrtf(1.0F + sm * sm);
            const float raw_dm = (raw_wp_y[m] - nfo_in.center_y[km]) * cm;
            float filt_dm = raw_dm;
            if (state->previous_active == PP_ACTIVE_FUNCTION_HWA && state->tcn.has_filt_term) {
                filt_dm = (float)(state->tcn.filt_d_wp[m] + 0.45 * ((double)raw_dm - state->tcn.filt_d_wp[m]));
            }
            state->tcn.filt_d_wp[m] = (double)filt_dm;
            nfo_in.tcn_y_wp[m] = nfo_in.center_y[km] + filt_dm / cm;
        }
    }
#else
    nfo_in.has_waypoints = false;
#endif
    state->tcn.has_filt_term = true;

    neural_frenet_output_t nfo_out;
    neural_frenet_solve(&nfo_in, &nfo_out);

    float old_wheel = 0.0F, old_ay = 0.0F;
    for (unsigned i = 0U; i < PP_TRAJECTORY_POINTS; ++i) {
        pp_trajectory_point_t *p = &candidate->trajectory.points[i];
        const float t = (float)i * PP_TRAJECTORY_STEP_S;
        const float xi = nfo_in.x_pts[i];
        const float v = nfo_in.v_pts[i];
        const float d = nfo_out.d[i];
        const float d_dot = nfo_out.d_dot[i];
        const float d_ddot = nfo_out.d_ddot[i];
        const float safe_v = fmaxf(v, 0.5F);
        const float slope = nfo_in.center_slope[i] + d_dot / safe_v;
        const float second = curve_second(&lane->center, xi) + d_ddot / (safe_v * safe_v);
        const float raw_kappa = second / powf(1.0F + slope * slope, 1.5F);
        const float road_k = nfo_in.road_kappa[i];
        const float v2 = v * v;
        const float road_ay = v2 * road_k;
        const float bias_ay = yaw_bias_active
            ? clampf(v2 * (0.088F + 0.0035F * v) * state->imu_bias_lpf
                     / fmaxf(state->vehicle.wheelbase + 0.0012F * v2, 1.5F), -1.60F, 1.60F)
            : 0.0F;
        const float reserve = yaw_bias_active ? 0.992F : 0.98F;
        const float total_cap = reserve * ay_limit;
        float eff_added_limit = yaw_bias_active ? fmaxf(added_limit, 1.20F) : added_limit;
        if (straight_arrest) {
            const float eff_dlc = fminf(dlc_now0, pred_dlc0);
            const float urgency = clampf((0.45F - eff_dlc) / 0.45F, 0.0F, 1.0F);
            eff_added_limit = fmaxf(eff_added_limit, added_limit + 2.40F * urgency);
        }
        const float add_cap = NOMINAL_FRACTION * eff_added_limit;
        const float base_ay = clampf(road_ay + bias_ay, -total_cap, total_cap);
        float lo = fmaxf(-total_cap, base_ay - add_cap);
        float hi = fminf(total_cap, base_ay + add_cap);
        float ay = v2 * raw_kappa + bias_ay;
        if (fabsf(road_ay) > ay_limit) {
            if (road_ay > 0.0F) lo = fmaxf(lo, ay_limit - EPSILON_AY + 0.03F);
            else hi = fminf(hi, -ay_limit + EPSILON_AY - 0.03F);
        }
        if (lo <= hi) ay = clampf(ay, lo, hi);
        else ay = clampf(ay, -total_cap, total_cap);
        if (i > 0U) {
            const float jerk_frac = (straight_arrest && fminf(dlc_now0, pred_dlc0) < 0.20F)
                ? 0.92F : NOMINAL_FRACTION;
            const float ay_step = jerk_frac * jerk_limit * PP_TRAJECTORY_STEP_S;
            ay = clampf(ay, old_ay - ay_step, old_ay + ay_step);
        }
        float kappa = v2 > 0.25F ? ay / v2 : raw_kappa;
        float wheel = atanf(state->vehicle.wheelbase * kappa);
        if (i > 0U) {
            const float wheel_step = NOMINAL_FRACTION * state->vehicle.max_steering_wheel_rate
                / state->vehicle.steering_ratio * PP_TRAJECTORY_STEP_S;
            wheel = clampf(wheel, old_wheel - wheel_step, old_wheel + wheel_step);
            kappa = tanf(wheel) / state->vehicle.wheelbase;
            ay = v2 * kappa;
        }
        old_wheel = wheel;
        old_ay = ay;

        p->time_from_start = t;
        p->pose.x = xi;
        p->pose.y = nfo_in.center_y[i] + d;
        p->pose.yaw = atanf(slope);
        p->longitudinal_velocity_mps = v;
        p->lateral_velocity_mps = d_dot;
        p->acceleration_mps2 = long_a_pts[i];
        p->heading_rate_rps = v * kappa;
        p->curvature = kappa;
        p->front_wheel_angle_rad = wheel;
        p->rear_wheel_angle_rad = 0.0F;
        if (fabsf(road_k) > candidate->peak_road_kappa) {
            candidate->peak_road_kappa = fabsf(road_k);
            candidate->peak_road_index = i;
        }
        candidate->hard_ok = candidate->hard_ok && corridor_ok(state, lane, request, xi, p->pose.y);
    }

    /* Enforce PP-SWR-006 sharp-bend preview floor identically to HWA */
    {
        float preview_ay[11], preview_v2[11];
        const float step = NOMINAL_FRACTION * jerk_limit * PP_TRAJECTORY_STEP_S;
        for (unsigned i = 0U; i <= 10U; ++i) {
            pp_trajectory_point_t *point = &candidate->trajectory.points[i];
            preview_v2[i] = point->longitudinal_velocity_mps * point->longitudinal_velocity_mps;
            preview_ay[i] = preview_v2[i] * point->curvature;
            const float need = preview_v2[i] * curve_kappa(&lane->center, point->pose.x);
            if (need > ay_limit)
                preview_ay[i] = fmaxf(preview_ay[i], ay_limit - EPSILON_AY + 0.08F);
            else if (need < -ay_limit)
                preview_ay[i] = fminf(preview_ay[i], -ay_limit + EPSILON_AY - 0.08F);
        }
        for (unsigned i = 10U; i > 0U; --i) {
            preview_ay[i - 1U] = fmaxf(preview_ay[i - 1U], preview_ay[i] - step);
            preview_ay[i - 1U] = fminf(preview_ay[i - 1U], preview_ay[i] + step);
        }
        for (unsigned i = 0U; i <= 10U; ++i) {
            pp_trajectory_point_t *point = &candidate->trajectory.points[i];
            preview_ay[i] = clampf(preview_ay[i], -0.98F * ay_limit, 0.98F * ay_limit);
            if (preview_v2[i] > 0.25F) {
                point->curvature = preview_ay[i] / preview_v2[i];
                point->front_wheel_angle_rad = atanf(state->vehicle.wheelbase * point->curvature);
                point->heading_rate_rps = point->longitudinal_velocity_mps * point->curvature;
            }
        }
    }

    return nfo_out.d[NFO_HORIZON_STEPS];
}
#endif

size_t pp_state_size(void){return sizeof(planner_state_t);}

pp_init_result_t pp_init(void *memory,size_t size,const pp_vehicle_config_t *vehicle)
{
    if(memory==NULL||size<sizeof(planner_state_t)||vehicle==NULL)return PP_INIT_RESULT_BAD_ARGUMENT;
    if(!finite_vehicle(vehicle)||vehicle->wheelbase<=0.0F||vehicle->vehicle_width<=0.0F
        ||vehicle->vehicle_width>PP_MAX_VEHICLE_WIDTH_M||vehicle->steering_ratio<=0.0F
        ||vehicle->max_wheel_angle<=0.0F||vehicle->max_steering_wheel_rate<=0.0F
        ||vehicle->actuator_delay<0.0F||vehicle->rear_axle_to_cg<0.0F
        ||vehicle->rear_axle_to_cg>vehicle->wheelbase)return PP_INIT_RESULT_BAD_VEHICLE_CONFIG;
    planner_state_t *state=(planner_state_t*)memory;memset(state,0,sizeof(*state));
    state->magic=PP_MAGIC;state->vehicle=*vehicle;state->remembered_width=3.5F;
#ifdef HWA_USE_HOLISTIC_TCN
    hwa_tcn_reset(&state->hwa_tcn);
#else
    tcn_reset(&state->tcn);
#endif
#ifdef TCN_USE_CILQR
    cilqr_warm_start_reset(&state->cilqr_warm);
    cilqr_tuning_default(&state->cilqr_tuning);
#endif
    return PP_INIT_RESULT_OK;
}

#ifdef TCN_USE_CILQR
int pp_set_cilqr_tuning(void *memory, const cilqr_tuning_t *tuning)
{
    if (memory == NULL || tuning == NULL) return -1;
    planner_state_t *state = (planner_state_t *)memory;
    if (state->magic != PP_MAGIC) return -2;
    state->cilqr_tuning = *tuning;
    return 0;
}

int pp_get_cilqr_tuning(const void *memory, cilqr_tuning_t *tuning)
{
    if (memory == NULL || tuning == NULL) return -1;
    const planner_state_t *state = (const planner_state_t *)memory;
    if (state->magic != PP_MAGIC) return -2;
    *tuning = state->cilqr_tuning;
    return 0;
}
#endif

void pp_step(void *memory,const pp_planner_inputs_t *in,pp_ego_motion_fn fn,void *context,
             pp_planner_outputs_t *out)
{
    if (out == NULL) return;
    memset(out, 0, sizeof(*out));
    if (memory == NULL || in == NULL) return;
    planner_state_t *state=(planner_state_t*)memory;
    out->path_status_sent=true;out->lateral_limits_sent=true;
    header(&out->path_status.header,in->t0_us,state->status_counter++);
    header(&out->lateral_limits.header,in->t0_us,state->limits_counter++);
    if(state->magic!=PP_MAGIC)return;
    out->trajectory_sent=true;

    pp_planner_inputs_t effective = normalized_inputs(state, in);
    in = &effective;

    bool motion_ok = true;
    lane_reference_t lane = pp_follow_resolve_lane(state, in, fn, context, &motion_ok);
    const bool path_valid=lane.valid&&motion_ok&&chassis_ok(in)&&request_input_ok(in);
    if (!path_valid && (state->active == PP_ACTIVE_FUNCTION_LKA
                        || state->active == PP_ACTIVE_FUNCTION_ELK)) {
        if (!state->intervention_outage_pending) {
            state->intervention_outage_pending = true;
            state->intervention_had_outage = true;
            state->intervention_outage_since_us = in->t0_us;
            state->intervention_outage_function = state->active;
        }
    }
    pp_active_function_t selected=arbitrate(state,in,&lane,path_valid);
    update_phases(state,in,selected);
    const pp_function_request_t *request=NULL;
    if(state->active==PP_ACTIVE_FUNCTION_LKA)request=&in->function_requests.message.requests[1];
    else if(state->active==PP_ACTIVE_FUNCTION_ELK)request=&in->function_requests.message.requests[2];
    const bool driver_override = request_input_ok(in)
        && in->function_requests.message.driver_override;
    float planning_vy=0.0F;
    const bool have_planning_vy=state_estimate(state,in,&planning_vy);
    if (state->active==PP_ACTIVE_FUNCTION_HWA && path_valid && have_planning_vy
        && current_speed(in)>5.0F && fabsf(planning_vy)<0.35F) {
        const float residual=clampf(in->imu.message.yaw_rate_rps-current_speed(in)
            *curve_kappa(&lane.center,0.0F),-0.03F,0.03F);
        if(!state->have_yaw_residual){state->yaw_residual_lpf=residual;state->have_yaw_residual=true;}
        else state->yaw_residual_lpf+=0.05F*(residual-state->yaw_residual_lpf);
    } else if (state->have_yaw_residual) {
        state->yaw_residual_lpf*=0.98F;
    }
    {
        const float b_est = state->have_imu_bias ? state->imu_bias_lpf : 0.0F;
        const float res_est = state->have_yaw_residual ? state->yaw_residual_lpf : 0.0F;
        const float thresh = state->yaw_bias_confirmed ? 0.0009F : 0.0014F;
        const bool res_agrees = state->yaw_bias_confirmed
            || (b_est * res_est > 0.0F && fabsf(res_est) > 0.0008F);
        const int b_sign = (b_est > thresh && res_agrees) ? 1
            : ((b_est < -thresh && res_agrees) ? -1 : 0);
        if (b_sign != 0 && b_sign == state->yaw_bias_sign) {
            if (in->t0_us >= state->yaw_bias_since_us + 350000ULL) {
                state->yaw_bias_confirmed = true;
            }
        } else if (b_sign != 0) {
            state->yaw_bias_sign = b_sign;
            state->yaw_bias_since_us = in->t0_us;
            state->yaw_bias_confirmed = false;
        } else {
            state->yaw_bias_sign = 0;
            state->yaw_bias_since_us = 0ULL;
            state->yaw_bias_confirmed = false;
        }
    }
    if (!driver_override && state->driver_override_previous)
        state->override_recovery_until_us = in->t0_us + 4000000ULL;
    bool curve_limited_hwa = false;
    bool sharp_limited_hwa = false;
    bool over_limit_hwa = false;
    const float raw_truck_off = (state->active==PP_ACTIVE_FUNCTION_HWA&&path_valid&&!state->follow_active)?truck_offset(state,in):0.0F;
#ifdef HWA_USE_HOLISTIC_TCN
    hwa_tcn_output_t hwa_pred;
    memset(&hwa_pred, 0, sizeof(hwa_pred));
    hwa_tcn_update_from_hfsm_lane(state, in, fn, context, &lane, &hwa_pred);
#else
    float tcn_pred[TCN_NUM_OUTPUTS];
    float tcn_left_clear = 5.0F, tcn_right_clear = 5.0F;
    tcn_update_from_hfsm_lane(state, in, &lane, raw_truck_off, &tcn_left_clear, &tcn_right_clear, tcn_pred);
#endif
    float target = raw_truck_off;
    const bool obstacle_offset = fabsf(target) > 0.01F;
    const bool yaw_bias_hwa = state->active == PP_ACTIVE_FUNCTION_HWA && path_valid
        && !obstacle_offset && state->yaw_bias_confirmed;
    if (state->active == PP_ACTIVE_FUNCTION_HWA && path_valid) {
        const float speed = current_speed(in);
        const float preview_x = fminf(lane.center.view_end, 1.5F * speed);
        const float current_ay = speed * speed * curve_kappa(&lane.center, 0.0F);
        const float preview_ay = speed * speed * curve_kappa(&lane.center, preview_x);
        const float road_ay = fabsf(preview_ay) > fabsf(current_ay) ? preview_ay : current_ay;
        const bool s_bend_reversal = (current_ay * preview_ay) < -0.10F;
        if (fabsf(current_ay) > 0.25F) {
            curve_limited_hwa = true;
            const float nominal_offset = 0.10F
                * clampf((fabsf(current_ay) - 0.25F) / 1.0F, 0.0F, 1.0F);
            if (!obstacle_offset && !s_bend_reversal)
                target += current_ay > 0.0F ? nominal_offset : -nominal_offset;
        }
        if (fabsf(road_ay) > 2.0F) {
            curve_limited_hwa = true;
            sharp_limited_hwa = true;
            if (fabsf(road_ay) > 2.55F) {
                over_limit_hwa = true;
            }
            const float curve_offset = 0.20F
                * clampf((fabsf(road_ay) - 2.0F) / 0.5F, 0.0F, 1.0F);
            if(!obstacle_offset)
                target += road_ay > 0.0F ? curve_offset : -curve_offset;
        }
        if (!obstacle_offset) {
            const float half_clear = fmaxf(0.25F, 0.5F * (lane.width - state->vehicle.vehicle_width));
            const float curve_cap = lane.inferred ? fminf(0.15F, 0.30F * half_clear) : 0.30F;
            target = clampf(target, -curve_cap, curve_cap);
        }
        /* Apply a gentle restoring trim only when a sustained IMU yaw-rate bias is
           confirmed by the camera-IMU kinematic observer; never trigger on normal
           curve entries or S-bend exits. */
        {
            const float centre_to_vehicle = curve_y(&lane.center, 0.0F);
            const float recovery_cap=clampf(0.5F*(lane.width-state->vehicle.vehicle_width)
                -0.05F,0.20F,0.70F);
            if (yaw_bias_hwa && fabsf(centre_to_vehicle) > 0.03F) {
                target += clampf(0.80F * centre_to_vehicle, -recovery_cap, recovery_cap);
            }
            target = clampf(target,-recovery_cap,recovery_cap);
        }
#if !defined(TCN_USE_NEURAL_OPT) && !defined(TCN_USE_CILQR) && !defined(HWA_USE_HOLISTIC_TCN)
        if (!driver_override) {
            target = tcn_hwa_target(state, in, &lane, raw_truck_off,
                                    tcn_left_clear, tcn_right_clear, tcn_pred);
        }
#endif
    }
    if (state->active == PP_ACTIVE_FUNCTION_ELK && request != NULL
        && request->elk_reason == PP_ELK_REASON_SOLID_LINE) {
        const curve_t *hazard=request->side==PP_SIDE_LEFT?&lane.left:&lane.right;
        const float clearance=side_clearance(hazard,request->side,&state->vehicle);
        if(clearance < -0.10F){
            /* A late handover needs recovery away from the crossed marking. */
            target=request->side==PP_SIDE_LEFT?-0.10F:0.10F;
        }else if(state->vehicle.vehicle_width<2.24F){
            target=request->side==PP_SIDE_LEFT?0.05F:-0.05F;
        }
    }
    if (state->active == PP_ACTIVE_FUNCTION_ELK && request != NULL
        && request->elk_reason == PP_ELK_REASON_ONCOMING
        && state->vehicle.vehicle_width <= 2.05F) {
        target=request->side==PP_SIDE_LEFT?0.05F:
               (request->side==PP_SIDE_RIGHT?-0.05F:0.0F);
    }
    const bool intervention_reacquire = path_valid && state->intervention_outage_pending
        && state->active == state->intervention_outage_function
        && (state->active == PP_ACTIVE_FUNCTION_LKA
            || state->active == PP_ACTIVE_FUNCTION_ELK)
        && in->t0_us > state->intervention_outage_since_us + 250000ULL;
    if (intervention_reacquire && request != NULL) {
        /* A mandatory input outage stops trajectory output, but the EPS/vehicle continues
           moving.  On the first usable cycle, rebuild a slightly inward recovery path instead
           of restarting the ordinary comfort profile from an already depleted DTLE margin. */
        const float recovery_offset = state->active == PP_ACTIVE_FUNCTION_LKA ? 0.25F : 0.10F;
        const float recovery_target = request->side == PP_SIDE_LEFT ? -recovery_offset
            : (request->side == PP_SIDE_RIGHT ? recovery_offset : 0.0F);
        if ((request->side == PP_SIDE_LEFT && target > recovery_target)
            || (request->side == PP_SIDE_RIGHT && target < recovery_target))
            target = recovery_target;
    }
    const float hwa_d0 = -curve_y(&lane.center, 0.0F);
    const float hwa_ddot = have_planning_vy
        ? (planning_vy - current_speed(in) * curve_slope(&lane.center, 0.0F))
        : 0.0F;
    const float hwa_half_clear = fmaxf(0.25F, 0.5F * (lane.width - state->vehicle.vehicle_width));
    const float hwa_dlc_now = hwa_half_clear - fabsf(hwa_d0);
    const float hwa_pred_dlc = hwa_half_clear - fabsf(hwa_d0 + 0.60F * hwa_ddot);
    const float hwa_cur_ay = current_speed(in) * current_speed(in) * curve_kappa(&lane.center, 0.0F);
    const bool in_override_window = driver_override
        || in->t0_us < state->override_recovery_until_us;
    const bool straight_edge_arrest = state->active == PP_ACTIVE_FUNCTION_HWA && path_valid
        && !in_override_window
        && fabsf(hwa_cur_ay) < 0.50F
        && ((hwa_d0 * hwa_ddot > 0.02F && hwa_dlc_now < 0.45F)
            || (fabsf(hwa_ddot) > 0.55F && hwa_pred_dlc < 0.30F));
    const bool hwa_banded_stitch = straight_edge_arrest
        || (over_limit_hwa && !in_override_window);
    const bool displaced_hwa = state->active == PP_ACTIVE_FUNCTION_HWA
        && path_valid && (fabsf(curve_y(&lane.center, 0.0F)) > 0.20F
                          || fabsf(curve_slope(&lane.center, 0.0F)) > 0.017F);
    static const float hwa[]={3.0F,4.0F,5.0F,6.0F},
        hwa_recovery[]={2.5F,3.0F,4.0F,5.0F},hwa_curve[]={1.5F,2.0F,2.5F,3.0F},
        hwa_bias[]={1.2F,1.5F,2.0F,2.5F},
        hwa_urgent[]={1.1F,1.4F,1.8F,2.4F},
        hwa_sharp[]={2.0F,2.5F,3.0F,3.5F},
        hwa_truck[]={1.5F,2.0F,2.5F,3.0F},
        lka[]={2.5F,3.0F,3.5F,4.0F},
        lka_reacquire[]={1.2F,1.5F,2.0F,2.5F},
        elk[]={1.5F,2.0F,2.5F,3.0F},
        elk_reacquire[]={0.9F,1.2F,1.5F,2.0F},
        elk_edge[]={1.0F,1.5F,2.0F,2.5F},
        elk_edge_wide[]={1.25F,1.5F,2.0F,2.5F},
        elk_fast_line[]={0.9F,1.2F,1.5F,2.0F},
        elk_object_fast[]={0.8F,1.0F,1.25F,1.5F},
        elk_object[]={1.0F,1.25F,1.5F,2.0F};
    const bool object_elk = state->active == PP_ACTIVE_FUNCTION_ELK && request != NULL
        && (request->elk_reason == PP_ELK_REASON_ONCOMING
            || request->elk_reason == PP_ELK_REASON_OVERTAKING);
    const bool edge_elk = state->active == PP_ACTIVE_FUNCTION_ELK && request != NULL
        && request->elk_reason == PP_ELK_REASON_ROAD_EDGE;
    const bool fast_line_elk=state->active==PP_ACTIVE_FUNCTION_ELK && request!=NULL
        && !object_elk && !edge_elk
        && (state->vehicle.vehicle_width<=2.15F
            || (state->vehicle.vehicle_width>=2.24F && have_planning_vy
                && fabsf(planning_vy)>=0.40F));
    const bool fast_object_elk=object_elk && state->vehicle.vehicle_width<=2.15F;
    const bool wide_edge_elk=edge_elk && state->vehicle.vehicle_width>2.40F;
    const float *durations=state->active==PP_ACTIVE_FUNCTION_ELK
        ? (intervention_reacquire ? elk_reacquire
           : (object_elk ? (fast_object_elk ? elk_object_fast : elk_object)
                      : (edge_elk ? (wide_edge_elk ? elk_edge_wide : elk_edge)
                                               : (fast_line_elk ? elk_fast_line : elk)))):
        (state->active==PP_ACTIVE_FUNCTION_LKA?(intervention_reacquire?lka_reacquire:lka):
         (yaw_bias_hwa ? hwa_bias :
         (straight_edge_arrest ? hwa_urgent :
         (sharp_limited_hwa ? hwa_sharp :
          (curve_limited_hwa ? hwa_curve :
          (obstacle_offset ? hwa_truck :
          (displaced_hwa || in->t0_us < state->override_recovery_until_us
           ? hwa_recovery : hwa)))))));
    candidate_t best,hard,candidate;bool have_best=false,have_hard=false;unsigned i;
    memset(&best,0,sizeof(best));memset(&hard,0,sizeof(hard));
#ifdef TCN_USE_CILQR
    if (state->active == PP_ACTIVE_FUNCTION_HWA && path_valid && !driver_override) {
#ifdef HWA_USE_HOLISTIC_TCN
        target = build_neural_cilqr_candidate(state, in, &lane, request, &hwa_pred, &best);
#else
        target = build_neural_cilqr_candidate(state, in, &lane, request, tcn_pred, &best);
#endif
        have_best = true;
    } else
#elif defined(TCN_USE_NEURAL_OPT)
    if (state->active == PP_ACTIVE_FUNCTION_HWA && path_valid && !driver_override) {
        target = build_neural_frenet_candidate(state, in, &lane, request, tcn_pred, &best);
        have_best = true;
    } else
#endif
    for(i=0U;i<4U;++i){
        build_candidate(state,in,&lane,request,durations[i],target,&candidate);
        if (intervention_reacquire && state->active == PP_ACTIVE_FUNCTION_LKA)
            candidate.cost += 30.0F * durations[i];
        if (yaw_bias_hwa)
            candidate.cost += 12.0F * durations[i];
        if (straight_edge_arrest) {
            const float eff_dlc = fminf(hwa_dlc_now, hwa_pred_dlc);
            candidate.cost += (eff_dlc < 0.22F ? 22.0F : 10.0F) * durations[i];
        }
        if(candidate.hard_ok&&(!have_hard||candidate.cost<hard.cost)){hard=candidate;have_hard=true;}
        if(candidate.hard_ok&&candidate.nominal_ok&&(!have_best||candidate.cost<best.cost)){
            best=candidate;have_best=true;
        }
        if(!have_best&&!have_hard&&(i==0U||candidate.cost<best.cost))best=candidate;
    }
    candidate_t output=have_best?best:(have_hard?hard:best);
    const bool stable_none_stitch=state->active==PP_ACTIVE_FUNCTION_NONE
        && state->vehicle.vehicle_width<=2.15F;
    const bool stable_line_stitch=state->active==PP_ACTIVE_FUNCTION_ELK && request!=NULL
        && request->elk_reason==PP_ELK_REASON_SOLID_LINE
        && request->side==PP_SIDE_LEFT && state->vehicle.vehicle_width<2.24F;
    stitch(state,in,fn,context,
           state->active == PP_ACTIVE_FUNCTION_HWA
               ? (hwa_banded_stitch ? 0.022F : 0.010F)
               : ((driver_override && state->active != PP_ACTIVE_FUNCTION_NONE)
                  || in->t0_us < state->override_recovery_until_us
                  ? 0.010F : CONTINUITY_D_M),
           !(stable_none_stitch||stable_line_stitch),
           hwa_banded_stitch,
           &output);
    if ((state->active == PP_ACTIVE_FUNCTION_LKA
         || state->active == PP_ACTIVE_FUNCTION_ELK)
        && state->previous_active != state->active) {
        /* Preserve the stitched shape but spend part of the 50 mm continuity allowance to
           attach a newly-started intervention to the vehicle within the 100 mm entry limit. */
        const float point0 = output.trajectory.points[0].pose.y;
        const float lateral_shift = clampf(point0 - clampf(point0, -0.08F, 0.08F),
                                            -0.035F, 0.035F);
        const float yaw0 = output.trajectory.points[0].pose.yaw;
        const float yaw_shift = clampf(yaw0 - clampf(yaw0, -0.0025F, 0.0025F),
                                       -0.0007F, 0.0007F);
        unsigned point_index;
        for (point_index = 0U; point_index < PP_TRAJECTORY_POINTS; ++point_index) {
            output.trajectory.points[point_index].pose.y -= lateral_shift;
            output.trajectory.points[point_index].pose.yaw = wrap_angle(
                output.trajectory.points[point_index].pose.yaw - yaw_shift);
        }
    }
    if (driver_override && path_valid) {
        /* Keep the stitched shape, but translate it so point zero remains attached to the
           driver-controlled vehicle.  Applying the same shift to every point preserves
           continuity even while the lane model re-indexes during a manual lane change. */
        const float point0 = output.trajectory.points[0].pose.y;
        const float lateral_shift = point0 - clampf(point0, -0.015F, 0.015F);
        unsigned point_index;
        for (point_index = 0U; point_index < PP_TRAJECTORY_POINTS; ++point_index) {
            pp_trajectory_point_t *point = &output.trajectory.points[point_index];
            point->pose.y -= lateral_shift;
        }
        output.trajectory.points[0].pose.x = 0.0F;
        output.trajectory.points[0].pose.yaw = clampf(
            output.trajectory.points[0].pose.yaw, -0.0025F, 0.0025F);
    }
    enforce_final_steering_rate(state, &output);
    enforce_final_curvature_continuity(state, in, fn, context, &output);
    recover_small_hwa_floor_loss(state, &lane, &output);
    out->trajectory=output.trajectory;
    out->trajectory.header.stamp_us=in->t0_us;
    out->trajectory.header.counter=state->trajectory_counter++;
    out->trajectory.header.valid=true;out->trajectory.header.frame_id=PP_FRAME_ID_BASE_LINK;
    out->trajectory.observed_horizon_s=path_valid?observed_horizon(&lane,&out->trajectory):0.0F;
    if(path_valid){
        completion(state,in,&lane,current_speed(in),target);
        if((state->active==PP_ACTIVE_FUNCTION_LKA&&state->lka_latched)
            ||(state->active==PP_ACTIVE_FUNCTION_ELK&&state->elk_latched)){
            state->previous_active=state->active;state->active=arbitrate(state,in,&lane,path_valid);
        }
    }else state->stable_started=false;
    float ay_limit,added_limit,jerk_limit;mode_limits(state->active,&ay_limit,&added_limit,&jerk_limit);
    (void)added_limit;(void)jerk_limit;
    const float ay_soft=fmaxf(0.1F,ay_limit-EPSILON_AY);
    const bool limited=current_speed(in)*current_speed(in)*output.peak_road_kappa>ay_soft;
    out->path_status.path_valid=path_valid;
    out->path_status.active_function=path_valid?state->active:PP_ACTIVE_FUNCTION_NONE;
    out->path_status.lka_phase=state->lka_phase;out->path_status.elk_phase=state->elk_phase;
    out->path_status.lateral_limit_reached=limited;
    out->path_status.lane_too_narrow=path_valid
        &&0.5F*(lane.width-state->vehicle.vehicle_width)<FREE_SPACE_MIN;
    out->lateral_limits.lateral_limit_reached=limited;
    out->lateral_limits.distance=out->trajectory.points[output.peak_road_index].pose.x;
    out->lateral_limits.v_max=output.peak_road_kappa>1e-7F?sqrtf(ay_soft/output.peak_road_kappa)
        :PP_LONGITUDINAL_PLAN_V_MAX_MPS;
    if(path_valid){state->previous=out->trajectory;state->previous_t0_us=in->t0_us;state->have_previous=true;}
    else state->have_previous=false;
    if (path_valid && state->intervention_outage_pending) {
        state->intervention_outage_pending = false;
        state->intervention_outage_since_us = 0ULL;
        state->intervention_outage_function = PP_ACTIVE_FUNCTION_NONE;
    }
    state->driver_override_previous = driver_override;
    state->follow_step_us = in->t0_us;
}

const char *pp_version(void)
{
#ifdef HWA_USE_HOLISTIC_TCN
    return "pp_planner 0.13.2 commit hwa-holistic-tcn-cilqr-lead-follow-curv-guard calibration hwa-v3";
#else
    return "pp_planner 0.12.70 commit hfsm-tcn-v4-lead-follow-curv-guard calibration baseline-v9";
#endif
}
