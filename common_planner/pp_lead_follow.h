#ifndef PP_LEAD_FOLLOW_H
#define PP_LEAD_FOLLOW_H

/*
 * Shared Lead-Vehicle Following (No-Marking Fallback) C11 Module
 * PP-ADR-013 compliant: zero malloc, zero mutable globals, 100% deterministic.
 *
 * Single source of truth shared across:
 *   - HFSM v28 (rule-based Frenet quintic)
 *   - CILQR    (TCN v11 + AL-CILQR)
 *   - HWA      (Holistic v2 / Nano v3 + AL-CILQR)
 *
 * Architecture (4 decoupled layers):
 *   1) Original-lane road-frame target validation (eliminates BASE_LINK yaw lever-arm error).
 *   2) Smoothly-windowed bending-energy regularized cubic estimator with direct
 *      lead-heading tangent constraint (zero breadcrumb pop-off jumps, zero tail twisting).
 *   3) Ego-motion propagated temporal low-pass filter + C2 quintic smoothstep activation
 *      homotopy from orig_lane -> follow_filt_lane (zero step jump at 30 m entry,
 *      preventing pointwise stitch saturation and tail kinks).
 *   4) Unified feature-level maintain gates & handback.
 */

#ifndef FOLLOW_NO_MARKING_ENTRY_M
/* Entry conditions (LCC -> Lead-Vehicle Follow, planner-side):
 * 1) After 30 m without any sign of road marking
 * 2) Preceding vehicle is a truck or small car
 * 3) Longitudinal distance in [2 m, 50 m]
 * 4) Lateral distance < 1.0 m (tunable)
 * 5) Preceding vehicle lateral speed < 0.6 m/s (tunable)
 * 6) Preceding vehicle is the ACC target vehicle
 * 7) Both lane lines are lost
 *
 * Maintain conditions (feature-level):
 * 1) Distance from original lane center to current following path center < 0.8 m
 * 2) Both lane lines lost during LCC active + valid lateral following path
 * 3) Ego driving speed < 60 kph
 * 4) Steering wheel angle < 20 deg
 * 5) Driving distance in following state < 30 m
 * 6) Target vehicle is truck or small car
 *
 * Handback: if both lines are lost and no valid vehicle to follow (or any
 * maintain condition breaks), return invalid path to hand back to driver.
 */
#define FOLLOW_NO_MARKING_ENTRY_M (30.0F)
#define FOLLOW_MIN_DIST_X_M (2.0F)
#define FOLLOW_MAX_DIST_X_M (50.0F)
#define FOLLOW_MAX_LAT_OFFSET_M (1.0F)
#define FOLLOW_MAX_LEAD_VY_MPS (0.6F)
#define FOLLOW_MAX_ORIG_DEV_M (0.8F)
#define FOLLOW_MAX_SPEED_MPS (60.0F / 3.6F)
#define FOLLOW_MAX_STEER_RAD (20.0F * 3.14159265358979323846F / 180.0F)
#define FOLLOW_MAX_DIST_M (30.0F)
#define FOLLOW_VEH_LEN_MIN_M (2.5F)
#define FOLLOW_VEH_LEN_MAX_M (22.0F)
#define FOLLOW_VEH_WID_MIN_M (1.4F)
#define FOLLOW_VEH_WID_MAX_M (3.2F)
#define FOLLOW_EXIST_MIN (0.70F)
#define FOLLOW_HIST_MAX (48U)
#define FOLLOW_HIST_SPACING_M (1.0F)
#define FOLLOW_ENTRY_BLEND_M (14.0F)
#define FOLLOW_REF_TAU_S (0.20F)

typedef struct {
    float x;
    float y;
} pp_follow_pt_t;
#endif /* FOLLOW_NO_MARKING_ENTRY_M */

#endif /* PP_LEAD_FOLLOW_H */

#ifdef PP_LEAD_FOLLOW_IMPL
#ifndef PP_LEAD_FOLLOW_IMPL_INCLUDED
#define PP_LEAD_FOLLOW_IMPL_INCLUDED

static bool pp_follow_is_car_or_truck(const pp_object_t *o)
{
    return o != NULL && o->id != 0U && isfinite(o->existence_probability)
        && o->existence_probability >= FOLLOW_EXIST_MIN
        && isfinite(o->x) && isfinite(o->y) && isfinite(o->vx) && isfinite(o->vy)
        && isfinite(o->heading) && isfinite(o->length) && isfinite(o->width)
        && o->length >= FOLLOW_VEH_LEN_MIN_M && o->length <= FOLLOW_VEH_LEN_MAX_M
        && o->width >= FOLLOW_VEH_WID_MIN_M && o->width <= FOLLOW_VEH_WID_MAX_M;
}

/* Layer 1: Road-frame (orig_lane Frenet) ACC target lookup & validation */
static bool pp_follow_find_acc_target(const planner_state_t *state,
                                      const pp_planner_inputs_t *in,
                                      pp_ego_motion_fn fn, void *context,
                                      pp_object_t *out_obj)
{
    const bool plan_ok = received_ok(in->longitudinal_plan.present,
        in->longitudinal_plan.message.header.valid, in->longitudinal_plan.rx_us,
        PP_LONGITUDINAL_PLAN_TIMEOUT_US, in->longitudinal_plan.message.header.stamp_us,
        PP_LONGITUDINAL_PLAN_MAX_AGE_US, in->t0_us);
    const bool obj_ok = received_ok(in->object_list.present,
        in->object_list.message.header.valid, in->object_list.rx_us,
        PP_OBJECT_LIST_TIMEOUT_US, in->object_list.message.header.stamp_us,
        PP_OBJECT_LIST_MAX_AGE_US, in->t0_us);
    if (!plan_ok || !obj_ok) return false;
    const uint32_t acc_id = in->longitudinal_plan.message.target_id;
    if (acc_id == 0U) return false;
    const unsigned count = in->object_list.message.num_objects < PP_MAX_OBJECTS
        ? in->object_list.message.num_objects : PP_MAX_OBJECTS;
    unsigned i;
    for (i = 0U; i < count; ++i) {
        const pp_object_t *o = &in->object_list.message.objects[i];
        if (o->id != acc_id || !pp_follow_is_car_or_truck(o)) continue;
        pp_object_t synced = *o;
        const uint64_t stamp = in->object_list.message.header.stamp_us <= in->t0_us
            ? in->object_list.message.header.stamp_us : in->t0_us;
        if (stamp < in->t0_us) {
            pp_ego_motion_response_t m;
            if (query_motion(fn, context, stamp, in->t0_us, &m)) {
                const float dt = (float)(in->t0_us - stamp) * 1.0e-6F;
                const float ox = o->x + o->vx * dt;
                const float oy = o->y + o->vy * dt;
                transform_xy(ox, oy, &m, &synced.x, &synced.y);
                synced.heading = wrap_angle(o->heading - m.dyaw);
            }
        }
        float lat_sep = fabsf(synced.y);
        float lead_vy_road = fabsf(synced.vy);
        if (state != NULL && state->have_orig_lane && state->orig_lane.valid) {
            const float x_eval = clampf(synced.x, 0.0F, 60.0F);
            const float y_o = curve_y(&state->orig_lane.center, x_eval);
            const float s_o = curve_slope(&state->orig_lane.center, x_eval);
            const float cos_o = 1.0F / sqrtf(1.0F + s_o * s_o);
            const float d_lead = (synced.y - y_o) * cos_o;
            const float s_0 = curve_slope(&state->orig_lane.center, 0.0F);
            const float cos_0 = 1.0F / sqrtf(1.0F + s_0 * s_0);
            const float d_ego = -curve_y(&state->orig_lane.center, 0.0F) * cos_0;
            lat_sep = fabsf(d_lead - d_ego);
            lead_vy_road = fabsf((synced.vy - synced.vx * s_o) * cos_o);
        }
        if (synced.x >= FOLLOW_MIN_DIST_X_M && synced.x <= FOLLOW_MAX_DIST_X_M
            && lat_sep < FOLLOW_MAX_LAT_OFFSET_M
            && lead_vy_road < FOLLOW_MAX_LEAD_VY_MPS) {
            *out_obj = synced;
            return true;
        }
        return false;
    }
    return false;
}

static void pp_follow_update_history(planner_state_t *state, const pp_planner_inputs_t *in,
                                     pp_ego_motion_fn fn, void *context,
                                     bool have_target, const pp_object_t *target)
{
    if (state->follow_step_us > 0ULL && in->t0_us > state->follow_step_us
        && state->follow_hist_count > 0U) {
        pp_ego_motion_response_t m;
        if (query_motion(fn, context, state->follow_step_us, in->t0_us, &m)) {
            unsigned i, kept = 0U;
            for (i = 0U; i < state->follow_hist_count; ++i) {
                float nx, ny;
                transform_xy(state->follow_hist[i].x, state->follow_hist[i].y, &m, &nx, &ny);
                if (nx >= -1.0F && nx <= FOLLOW_MAX_DIST_X_M + 10.0F) {
                    state->follow_hist[kept].x = nx;
                    state->follow_hist[kept].y = ny;
                    ++kept;
                }
            }
            state->follow_hist_count = kept;
        } else {
            state->follow_hist_count = 0U;
        }
    }
    if (!have_target) {
        state->follow_target_id = 0U;
        state->follow_hist_count = 0U;
        return;
    }
    if (target->id != state->follow_target_id) {
        state->follow_target_id = target->id;
        state->follow_hist_count = 0U;
    }
    if (state->follow_hist_count == 0U
        || hypotf(target->x - state->follow_hist[state->follow_hist_count - 1U].x,
                  target->y - state->follow_hist[state->follow_hist_count - 1U].y)
               >= FOLLOW_HIST_SPACING_M) {
        if (state->follow_hist_count >= FOLLOW_HIST_MAX) {
            memmove(&state->follow_hist[0], &state->follow_hist[1],
                    (FOLLOW_HIST_MAX - 1U) * sizeof(pp_follow_pt_t));
            state->follow_hist_count = FOLLOW_HIST_MAX - 1U;
        }
        state->follow_hist[state->follow_hist_count].x = target->x;
        state->follow_hist[state->follow_hist_count].y = target->y;
        state->follow_hist_count++;
    }
}

/* Layer 2: Smoothly-windowed bending-energy regularized cubic estimator */
static bool pp_follow_build_lane(const planner_state_t *state, const pp_object_t *target,
                                 lane_reference_t *out_lane)
{
    memset(out_lane, 0, sizeof(*out_lane));
    if (target == NULL || !isfinite(target->x) || !isfinite(target->y)
        || target->x < FOLLOW_MIN_DIST_X_M) return false;
    const float x_L = target->x;
    const float y_L = target->y;
    const float lead_slope = clampf(tanf(target->heading), -0.35F, 0.35F);

    float m[4][5];
    memset(m, 0, sizeof(m));
    unsigned i, r, c;
    float hist_w_sum = 0.0F;

    /* 1. Smoothly-windowed breadcrumb points: C1 ramp-in over [0, 2.5 m] prevents
          discrete jumps as old breadcrumbs exit behind the ego vehicle. */
    for (i = 0U; i < state->follow_hist_count; ++i) {
        const float xi = state->follow_hist[i].x;
        const float yi = state->follow_hist[i].y;
        if (xi <= 0.0F || xi >= x_L - 0.25F) continue;
        const float tn = clampf(xi / 2.5F, 0.0F, 1.0F);
        const float w_near = tn * tn * (3.0F - 2.0F * tn);
        const float w_rec = 0.35F + 0.65F * clampf(xi / fmaxf(x_L, 2.0F), 0.0F, 1.0F);
        const float w = w_near * w_rec;
        const float b[4] = {1.0F, xi, xi * xi, xi * xi * xi};
        for (r = 0U; r < 4U; ++r) {
            for (c = 0U; c < 4U; ++c) m[r][c] += w * b[r] * b[c];
            m[r][4] += w * b[r] * yi;
        }
        hist_w_sum += w;
    }

    /* 2. Soft ego anchor ONLY when breadcrumb support is sparse (< 1 effective pt).
          When breadcrumbs exist, let the estimator reconstruct the leader's true spatial
          path without contradicting nearby breadcrumbs (which would spike curvature at x=0);
          Layer 3's spatial C2 homotopy handles the smooth ego-to-leader transition. */
    if (hist_w_sum < 1.0F) {
        const float w_ego = 1.0F - hist_w_sum;
        m[0][0] += 2.0F * w_ego;
        m[1][1] += 2.0F * w_ego;
    }

    /* 3. Strong anchor at current leader position (x_L, y_L). */
    {
        const float w_L = 6.0F;
        const float bL[4] = {1.0F, x_L, x_L * x_L, x_L * x_L * x_L};
        for (r = 0U; r < 4U; ++r) {
            for (c = 0U; c < 4U; ++c) m[r][c] += w_L * bL[r] * bL[c];
            m[r][4] += w_L * bL[r] * y_L;
        }
    }

    /* 4. Direct derivative constraint y'(x_L) = lead_slope (replaces stiff straight
          extrapolation points so the cubic does not twist near ego). */
    {
        const float w_s = 10.0F;
        const float dL[4] = {0.0F, 1.0F, 2.0F * x_L, 3.0F * x_L * x_L};
        for (r = 0U; r < 4U; ++r) {
            for (c = 0U; c < 4U; ++c) m[r][c] += w_s * dL[r] * dL[c];
            m[r][4] += w_s * dL[r] * lead_slope;
        }
    }

    /* 5. Mild analytical bending-energy regularization:
          weight_bend * integral_0^{L_reg} (y''(x))^2 dx
          = weight_bend * (4*L*c2^2 + 12*L^2*c2*c3 + 12*L^3*c3^2). */
    {
        const float L_reg = clampf(x_L, 6.0F, 35.0F);
        const float wb = 45.0F;
        const float L2 = L_reg * L_reg;
        const float L3 = L2 * L_reg;
        m[2][2] += wb * 4.0F * L_reg;
        m[2][3] += wb * 12.0F * L2;
        m[3][2] += wb * 12.0F * L2;
        m[3][3] += wb * 12.0F * L3;
    }

    float coeff[4];
    bool solved = solve4(m, coeff);
    if (!solved) {
        const float L = fmaxf(x_L, 2.0F);
        coeff[0] = 0.0F;
        coeff[1] = 0.0F;
        coeff[2] = (3.0F * y_L - lead_slope * L) / (L * L);
        coeff[3] = (lead_slope * L - 2.0F * y_L) / (L * L * L);
    }
    for (i = 0U; i < 4U; ++i) {
        if (!isfinite(coeff[i])) return false;
    }
    out_lane->center.valid = true;
    for (i = 0U; i < 4U; ++i) out_lane->center.c[i] = coeff[i];
    out_lane->center.view_start = 0.0F;
    out_lane->center.view_end = clampf(x_L + 15.0F, 35.0F, 80.0F);
    if (fabsf(curve_kappa(&out_lane->center, 0.0F)) > 0.05F) return false;
    out_lane->width = state->remembered_width;
    out_lane->left = offset_curve(out_lane->center, 0.5F * out_lane->width);
    out_lane->right = offset_curve(out_lane->center, -0.5F * out_lane->width);
    out_lane->inferred = true;
    out_lane->left_measured = false;
    out_lane->right_measured = false;
    out_lane->valid = true;
    return true;
}

static bool pp_follow_maintain_ok(const planner_state_t *state, const pp_planner_inputs_t *in,
                                  const lane_reference_t *follow_lane, const pp_object_t *target)
{
    if (!state->have_orig_lane || !follow_lane->valid || target == NULL) return false;
    if (current_speed(in) >= FOLLOW_MAX_SPEED_MPS) return false;
    if (!isfinite(in->steering.message.steering_wheel_angle_rad)
        || fabsf(in->steering.message.steering_wheel_angle_rad) >= FOLLOW_MAX_STEER_RAD)
        return false;
    if (state->follow_dist_m >= FOLLOW_MAX_DIST_M) return false;
    const float xs[3] = {0.0F, fminf(10.0F, target->x), fminf(20.0F, target->x)};
    unsigned i;
    for (i = 0U; i < 3U; ++i) {
        const float dev = fabsf(curve_y(&follow_lane->center, xs[i])
                                - curve_y(&state->orig_lane.center, xs[i]));
        if (!isfinite(dev) || dev >= FOLLOW_MAX_ORIG_DEV_M) return false;
    }
    return true;
}

/* Layer 3 helper: blend orig_lane -> follow_filt_lane with speed-invariant spatial C2 smoothstep */
static lane_reference_t pp_follow_blend_lane(const lane_reference_t *orig_lane,
                                             const lane_reference_t *filt_lane,
                                             float follow_dist_m)
{
    lane_reference_t out = *filt_lane;
    const float u = clampf(follow_dist_m / FOLLOW_ENTRY_BLEND_M, 0.0F, 1.0F);
    const float lam = 0.5F * (1.0F - cosf(3.14159265358979323846F * u));
    unsigned ci;
    for (ci = 0U; ci < 4U; ++ci) {
        out.center.c[ci] = (1.0F - lam) * orig_lane->center.c[ci]
                         + lam * filt_lane->center.c[ci];
    }
    out.center.valid = true;
    out.center.view_start = 0.0F;
    out.center.view_end = fmaxf(orig_lane->center.view_end, filt_lane->center.view_end);
    out.left = offset_curve(out.center, 0.5F * out.width);
    out.right = offset_curve(out.center, -0.5F * out.width);
    out.inferred = true;
    out.left_measured = false;
    out.right_measured = false;
    out.valid = true;
    return out;
}

/* Unified lane-or-lead-follow resolution step shared by HFSM, CILQR, and HWA planners. */
static lane_reference_t pp_follow_resolve_lane(planner_state_t *state,
                                               const pp_planner_inputs_t *in,
                                               pp_ego_motion_fn fn, void *context,
                                               bool *motion_ok)
{
    *motion_ok = true;
    float ds_step = 0.0F;
    float dt_step = 0.025F;
    bool have_step_m = false;
    pp_ego_motion_response_t step_m;
    memset(&step_m, 0, sizeof(step_m));
    if (state->follow_step_us > 0ULL && in->t0_us > state->follow_step_us) {
        dt_step = clampf((float)(in->t0_us - state->follow_step_us) * 1.0e-6F, 0.005F, 0.10F);
        if (query_motion(fn, context, state->follow_step_us, in->t0_us, &step_m)) {
            ds_step = fmaxf(step_m.dx, 0.0F);
            have_step_m = true;
        } else {
            ds_step = current_speed(in) * dt_step;
        }
    }
    if (state->have_orig_lane && in->t0_us > state->orig_lane_frame_us) {
        pp_ego_motion_response_t orig_m;
        if (query_motion(fn, context, state->orig_lane_frame_us, in->t0_us, &orig_m)
            && transform_lane(&state->orig_lane, &orig_m)) {
            state->orig_lane_frame_us = in->t0_us;
        } else {
            state->have_orig_lane = false;
        }
    }
    const bool lane_msg_ok = received_ok(in->lane_model.present,
        in->lane_model.message.header.valid, in->lane_model.rx_us, PP_LANE_MODEL_TIMEOUT_US,
        in->lane_model.message.header.stamp_us, PP_LANE_MODEL_MAX_AGE_US, in->t0_us);
    lane_reference_t raw_probe;
    memset(&raw_probe, 0, sizeof(raw_probe));
    if (lane_msg_ok) {
        raw_probe = build_lane(state, &in->lane_model.message);
    }
    const bool both_lines_lost = lane_msg_ok && !raw_probe.valid
        && !raw_probe.left_measured && !raw_probe.right_measured;
    state->both_lines_lost_now = both_lines_lost;

    pp_object_t follow_target;
    memset(&follow_target, 0, sizeof(follow_target));
    const bool have_follow_target = pp_follow_find_acc_target(state, in, fn, context, &follow_target);
    pp_follow_update_history(state, in, fn, context, have_follow_target, &follow_target);

    lane_reference_t lane;
    memset(&lane, 0, sizeof(lane));
    const bool lcc_only_req = request_active(in, 0U) && !request_active(in, 1U)
        && !request_active(in, 2U) && chassis_ok(in);

    if (!both_lines_lost) {
        if (state->follow_active || state->no_marking_dist_m > 0.0F) {
            /* Returning from no-marking / lead-follow: drop pre-outage c0 memory so
               returning real lane markings are not falsely latched as a c0 jump bias. */
            state->have_lane = false;
            state->lane_c0_bias_active = false;
            state->lane_c0_bias = 0.0F;
        }
        state->no_marking_dist_m = 0.0F;
        state->follow_active = false;
        state->follow_exhausted = false;
        state->follow_dist_m = 0.0F;
        state->have_follow_filt = false;
        state->follow_blend_s = 0.0F;
        lane = lane_reference(state, in, fn, context, motion_ok);
        if (lane.valid && (lane.left_measured || lane.right_measured)) {
            state->orig_lane = lane;
            state->have_orig_lane = true;
            state->orig_lane_frame_us = in->t0_us;
        }
    } else {
        state->no_marking_dist_m += ds_step;
        if (state->follow_active) {
            state->follow_dist_m += ds_step;
            lane_reference_t raw_follow;
            if (lcc_only_req && have_follow_target && state->have_orig_lane
                && pp_follow_build_lane(state, &follow_target, &raw_follow)) {
                if (state->have_follow_filt && have_step_m
                    && transform_lane(&state->follow_filt_lane, &step_m)) {
                    const float beta = 1.0F - expf(-dt_step / FOLLOW_REF_TAU_S);
                    unsigned ci;
                    for (ci = 0U; ci < 4U; ++ci) {
                        state->follow_filt_lane.center.c[ci] += beta
                            * (raw_follow.center.c[ci] - state->follow_filt_lane.center.c[ci]);
                    }
                    state->follow_filt_lane.center.view_end = raw_follow.center.view_end;
                    state->follow_filt_lane.width = raw_follow.width;
                    state->follow_filt_lane.left = offset_curve(
                        state->follow_filt_lane.center, 0.5F * state->follow_filt_lane.width);
                    state->follow_filt_lane.right = offset_curve(
                        state->follow_filt_lane.center, -0.5F * state->follow_filt_lane.width);
                    state->follow_filt_lane.valid = true;
                } else {
                    state->follow_filt_lane = raw_follow;
                    state->have_follow_filt = true;
                }
                state->follow_blend_s = fminf(state->follow_dist_m, FOLLOW_ENTRY_BLEND_M);
                lane_reference_t blended = pp_follow_blend_lane(
                    &state->orig_lane, &state->follow_filt_lane, state->follow_blend_s);
                if (pp_follow_maintain_ok(state, in, &blended, &follow_target)) {
                    lane = blended;
                    *motion_ok = true;
                } else {
                    state->follow_active = false;
                    state->follow_exhausted = true;
                    state->have_follow_filt = false;
                    state->follow_blend_s = 0.0F;
                    lane.valid = false;
                }
            } else {
                state->follow_active = false;
                state->follow_exhausted = true;
                state->have_follow_filt = false;
                state->follow_blend_s = 0.0F;
                lane.valid = false;
            }
        } else if (!state->follow_exhausted
                   && state->no_marking_dist_m >= FOLLOW_NO_MARKING_ENTRY_M) {
            lane_reference_t raw_follow;
            if (lcc_only_req && have_follow_target && state->have_orig_lane
                && pp_follow_build_lane(state, &follow_target, &raw_follow)
                && pp_follow_maintain_ok(state, in, &raw_follow, &follow_target)) {
                state->follow_active = true;
                state->follow_dist_m = 0.0F;
                state->follow_filt_lane = raw_follow;
                state->have_follow_filt = true;
                state->follow_blend_s = 0.0F;
                lane = pp_follow_blend_lane(&state->orig_lane, &state->follow_filt_lane, 0.0F);
                *motion_ok = true;
            } else {
                state->follow_exhausted = true;
                lane.valid = false;
            }
        } else {
            lane = lane_reference(state, in, fn, context, motion_ok);
            if (!lane.valid && !state->follow_exhausted && lcc_only_req
                && have_follow_target && state->have_orig_lane
                && current_speed(in) < FOLLOW_MAX_SPEED_MPS
                && isfinite(in->steering.message.steering_wheel_angle_rad)
                && fabsf(in->steering.message.steering_wheel_angle_rad) < FOLLOW_MAX_STEER_RAD) {
                lane = state->orig_lane;
                *motion_ok = true;
            }
        }
    }
    return lane;
}

#endif /* PP_LEAD_FOLLOW_IMPL_INCLUDED */
#endif /* PP_LEAD_FOLLOW_IMPL */
