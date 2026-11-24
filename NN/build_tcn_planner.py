"""Generate pp_planner_tcn.c from upstream pp_planner.c and compile C11 TCN planner DLLs."""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess

NN_C_DIR = Path(__file__).resolve().parent / "c_tcn_planner"
BENCH_ROOT = Path(r"C:\Users\PC\Path_planning\Path-planning-for-the-L2-lateral-feature")
UPSTREAM_C = BENCH_ROOT / "planner" / "src" / "pp_planner.c"
BUILD_WIN = BENCH_ROOT / "build" / "planner_win"

TCN_HELPERS = r'''
static void compute_actor_clearances(const pp_object_list_t *objs, float vehicle_width,
                                     float *left_clear, float *right_clear)
{
    float min_l = 5.0F;
    float min_r = 5.0F;
    if (objs != NULL && objs->header.valid) {
        const uint8_t n = (objs->num_objects <= PP_MAX_OBJECTS) ? objs->num_objects : PP_MAX_OBJECTS;
        const float half_ego = 0.5F * vehicle_width;
        for (uint8_t i = 0U; i < n; ++i) {
            const pp_object_t *o = &objs->objects[i];
            if (o->existence_probability < 0.5F) continue;
            if (!isfinite(o->x) || !isfinite(o->y) || !isfinite(o->width)) continue;
            if (o->x < -10.0F || o->x > 60.0F) continue;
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

static void tcn_update_from_ref(pp_state_t *s, const pp_usable_inputs_t *in,
                                const pp_reference_line_t *ref, uint64_t t0_us,
                                double v_mps, double d_target,
                                float tcn_out[TCN_NUM_OUTPUTS])
{
    const double stamp_s = (double)t0_us * 1.0e-6;
    const float lane_w = (ref != NULL && ref->valid && isfinite(ref->width)
                          && ref->width > 2.0 && ref->width < 6.0)
                       ? (float)ref->width : 3.7F;

    float lp[4], rp[4];
    float lconf = 0.0F, rconf = 0.0F, validity = 0.0F;
    if (ref != NULL && ref->valid) {
        const float c0 = (float)ref->centre.c[0];
        const float c1 = (float)ref->centre.c[1];
        const float c2 = (float)ref->centre.c[2];
        const float c3 = (float)ref->centre.c[3];
        lp[0] = c0 + 0.5F * lane_w; lp[1] = c1; lp[2] = c2; lp[3] = c3;
        rp[0] = c0 - 0.5F * lane_w; rp[1] = c1; rp[2] = c2; rp[3] = c3;
        lconf = ref->coasting ? 0.5F : 1.0F;
        rconf = ref->coasting ? 0.5F : 1.0F;
        validity = ref->coasting ? 0.5F : 1.0F;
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

    const float yaw_rate = (in->imu != NULL && isfinite(in->imu->yaw_rate_rps)) ? in->imu->yaw_rate_rps : 0.0F;
    const float ay = (in->imu != NULL && isfinite(in->imu->accel_y_mps2)) ? in->imu->accel_y_mps2 : 0.0F;
    const float swa = (in->steering != NULL && isfinite(in->steering->steering_wheel_angle_rad))
                    ? in->steering->steering_wheel_angle_rad : 0.0F;
    float sw_rate = 0.0F;
    if ((in->steering != NULL) && isfinite(in->steering->steering_wheel_rate_rps)) {
        sw_rate = in->steering->steering_wheel_rate_rps;
    } else if (s->tcn.has_prev_swa && stamp_s > s->tcn.prev_stamp_s) {
        sw_rate = (swa - s->tcn.prev_swa_rad) / (float)(stamp_s - s->tcn.prev_stamp_s);
    }
    s->tcn.has_prev_swa = true;
    s->tcn.prev_swa_rad = swa;
    s->tcn.prev_stamp_s = stamp_s;

    float feat[TCN_NUM_FEATURES];
    feat[0] = lp[0]; feat[1] = lp[1]; feat[2] = lp[2]; feat[3] = lp[3];
    feat[4] = rp[0]; feat[5] = rp[1]; feat[6] = rp[2]; feat[7] = rp[3];
    feat[8] = lconf; feat[9] = rconf;
    feat[10] = (float)v_mps; feat[11] = yaw_rate; feat[12] = ay;
    feat[13] = swa; feat[14] = sw_rate; feat[15] = validity;
#if TCN_NUM_FEATURES >= 20
    float left_clear = 5.0F, right_clear = 5.0F;
    compute_actor_clearances(in->object_list, s->vehicle.vehicle_width, &left_clear, &right_clear);
    feat[16] = 0.0F;               /* maneuver_intent: 0 = HWA keep lane */
    feat[17] = (float)d_target;    /* target_offset_m from T8 */
    feat[18] = left_clear;         /* left_actor_clearance_m (footprint-adjusted) */
    feat[19] = right_clear;        /* right_actor_clearance_m (footprint-adjusted) */
#endif
    /* Run every 40 Hz cycle for smooth continuity (C11 inference ~1.2 ms << 25 ms). */
    tcn_step(&s->tcn, stamp_s, feat, 1U, tcn_out);
}

static bool solve_quintic_terminal(double d0, double v0, double a0,
                                   double d1, double v1, double a1,
                                   double duration, pp_lateral_path_t *out)
{
    if (!(duration > 0.0)) return false;
    const double T = duration;
    const double T2 = T * T;
    const double T3 = T2 * T;
    const double T4 = T3 * T;
    const double T5 = T4 * T;
    const double c0 = d0;
    const double c1 = v0;
    const double c2 = 0.5 * a0;
    const double r0 = d1 - c0 - c1 * T - c2 * T2;
    const double r1 = v1 - c1 - 2.0 * c2 * T;
    const double r2 = a1 - 2.0 * c2;
    const double c3 = (10.0 * r0 / T3) - (4.0 * r1 / T2) + (0.5 * r2 / T);
    const double c4 = (-15.0 * r0 / T4) + (7.0 * r1 / T3) - (r2 / T2);
    const double c5 = (6.0 * r0 / T5) - (3.0 * r1 / T4) + (0.5 * r2 / T3);

    for (uint32_t i = 0U; i < PP_TRAJECTORY_POINTS; ++i) {
        const double t = (double)i * PP_GRID_STEP_S;
        if (t >= T) {
            const double dt_ext = t - T;
            out->d[i] = d1 + v1 * dt_ext;
            out->d_dot[i] = v1;
            out->d_ddot[i] = 0.0;
        } else {
            const double t2 = t * t;
            const double t3 = t2 * t;
            const double t4 = t3 * t;
            const double t5 = t4 * t;
            out->d[i] = c0 + c1 * t + c2 * t2 + c3 * t3 + c4 * t4 + c5 * t5;
            out->d_dot[i] = c1 + 2.0 * c2 * t + 3.0 * c3 * t2 + 4.0 * c4 * t3 + 5.0 * c5 * t4;
            out->d_ddot[i] = 2.0 * c2 + 6.0 * c3 * t + 12.0 * c4 * t2 + 20.0 * c5 * t3;
        }
    }
    return true;
}

static bool generate_hwa(const pp_state_t *s, const pp_reference_line_t *ref,
                         const pp_lateral_state_t *start, const pp_speed_profile_t *speed,
                         double d_target,
                         pp_trajectory_point_t points[PP_TRAJECTORY_POINTS],
                         pp_ref_samples_t *samples);

static bool generate_hwa_tcn(pp_state_t *s, const pp_reference_line_t *ref,
                             const pp_lateral_state_t *start, const pp_speed_profile_t *speed,
                             double d_target, const float tcn_out[TCN_NUM_OUTPUTS],
                             pp_trajectory_point_t points[PP_TRAJECTORY_POINTS],
                             pp_ref_samples_t *samples)
{
    const double T = 2.5;
    const double v0 = fmax(speed->v[0], 1.0);
    const double s_T = (speed->s[25] > 0.5) ? speed->s[25] : (v0 * T);
    const double y_T = (double)tcn_out[0];
    const double y_dot_T = (double)tcn_out[1];

    /* Walk along the true arc-length of the T2+T5 reference line (no cubic blow-up past view_end). */
    pp_ref_walker_t walker;
    pp_ref_point_t pt0, pt_T;
    pp_ref_walk_begin(&walker, ref, &pt0);
    pp_ref_walk_to(&walker, s_T, &pt_T);

    double x_ego_T = s_T;
    if (y_T * y_T < x_ego_T * x_ego_T) {
        x_ego_T = sqrt(x_ego_T * x_ego_T - 0.5 * y_T * y_T);
    }
    /* Signed Frenet offset (left positive) relative to ref point at arc length s_T. */
    double d_T = -(x_ego_T - pt_T.x) * sin(pt_T.theta) + (y_T - pt_T.y) * cos(pt_T.theta);
    double d_dot_T = v0 * sin(atan2(y_dot_T, v0) - pt_T.theta);

    /* Geometric vehicle-footprint corridor clamp (keeps vehicle body edges inside lane markings). */
    const double half_body = 0.5 * (double)s->vehicle.vehicle_width;
    const double margin = 0.15;
    const double safe_corridor = fmax(0.0, 0.5 * ref->width - half_body - margin);
    double d_lo = -safe_corridor;
    double d_hi = safe_corridor;
    if (d_target > 0.02) {
        /* Adjacent vehicle on right: forbid drifting toward right (d < 0) and honour T8 target. */
        d_lo = fmax(d_lo, 0.0);
        d_hi = fmax(d_hi, fmin(d_target, 0.5 * ref->width - half_body - 0.05));
    } else if (d_target < -0.02) {
        /* Adjacent vehicle on left: forbid drifting toward left (d > 0) and honour T8 target. */
        d_hi = fmin(d_hi, 0.0);
        d_lo = fmin(d_lo, fmax(d_target, -(0.5 * ref->width - half_body - 0.05)));
    }
    if (d_T < d_lo) d_T = d_lo;
    if (d_T > d_hi) d_T = d_hi;
    /* Keep terminal Frenet lateral velocity gentle and parallel to the lane on tight curves. */
    const double curv_scale = 1.0 / (1.0 + 400.0 * fabs(pt_T.kappa));
    d_dot_T *= curv_scale;
    if (d_dot_T < -0.20) d_dot_T = -0.20;
    if (d_dot_T > 0.20) d_dot_T = 0.20;

    /* Low-pass filter terminal state across 40 Hz cycles to preserve continuity (PP-SWR-100). */
    if ((s->last_active != PP_ACTIVE_FUNCTION_HWA) || !s->tcn.has_filt_term) {
        s->tcn.filt_d_T = d_T;
        s->tcn.filt_d_dot_T = d_dot_T;
        s->tcn.has_filt_term = true;
    } else {
        const double alpha = 0.25;
        s->tcn.filt_d_T += alpha * (d_T - s->tcn.filt_d_T);
        s->tcn.filt_d_dot_T += alpha * (d_dot_T - s->tcn.filt_d_dot_T);
    }

    const double use_d = s->tcn.filt_d_T;
    const double use_v = s->tcn.filt_d_dot_T;
    double duration = s->recentering ? (double)s->cal->T_recenter : T;
    if (duration < T) duration = T;

    bool ok = false;
    bool done = false;
    for (uint32_t step = 0U; (step < PP_T_MAX_STEPS) && !done; ++step) {
        pp_lateral_path_t lateral;
        ok = solve_quintic_terminal(start->d, start->d_dot, start->d_ddot, use_d, use_v, 0.0, duration, &lateral)
          && pp_output_points(ref, &lateral, speed, (double)s->vehicle.wheelbase, points, samples);
        done = !ok;
        if (ok) {
            pp_path_check_t check;
            pp_feasibility_check(points, samples, &check);
            const bool targets_met = (check.ay_add_max <= (double)s->cal->ay_add_max_hwa)
                                  && (check.jerk_max <= (double)s->cal->jerk_target_hwa);
            done = targets_met || ((duration + PP_T_STEP_S) > ((double)s->cal->T_max + 1.0e-9));
            duration += PP_T_STEP_S;
        }
    }
    if (!ok) {
        /* Fallback only on numerical failure so HWA never drops path validity (PP-SWR-005/030). */
        return generate_hwa(s, ref, start, speed, d_target, points, samples);
    }
#ifdef PP_T7_TCN_GUARDED
    pp_path_check_t check;
    pp_feasibility_check(points, samples, &check);
    if ((check.ay_add_max > (double)s->cal->ay_add_max_hwa)
        || (check.jerk_max > (double)s->cal->jerk_target_hwa)) {
        return generate_hwa(s, ref, start, speed, d_target, points, samples);
    }
#endif
    return true;
}
'''


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prefix", default="libpp_tcn", help="Output DLL base prefix")
    args = parser.parse_args()

    src = UPSTREAM_C.read_text(encoding="utf-8")
    src = src.replace(
        "pp_reference_memory_reset(&s->ref_mem);",
        "pp_reference_memory_reset(&s->ref_mem);\n        tcn_reset(&s->tcn);",
    )
    src = src.replace(
        "static bool generate_hwa(",
        TCN_HELPERS + "\nstatic bool generate_hwa(",
    )
    src = src.replace(
        "const double d_target = override_now ? measured.d : offset;",
        "const double d_target = override_now ? measured.d : offset;\n"
        "            float tcn_pred[TCN_NUM_OUTPUTS];\n"
        "            tcn_update_from_ref(s, in, &out->ref, t0_us, v, d_target, tcn_pred);",
    )
    src = src.replace(
        "out->path_valid = generate_hwa(s, &out->ref, &start, &speed, d_target, out->points,\n"
        "                                           &out->samples);                         /* T7 A, T11 */",
        "out->path_valid = override_now\n"
        "                ? generate_hwa(s, &out->ref, &start, &speed, d_target, out->points, &out->samples)\n"
        "                : generate_hwa_tcn(s, &out->ref, &start, &speed, d_target, tcn_pred, out->points, &out->samples);",
    )

    out_c = NN_C_DIR / "pp_planner_tcn.c"
    out_c.write_text(src, encoding="utf-8")

    unit_sources = [
        str(BENCH_ROOT / "planner" / "src" / u)
        for u in (
            "pp_math.c", "input_check.c", "latency.c", "reference_line.c",
            "curvature.c", "stitching.c", "feasibility.c", "lateral_state.c",
            "offset.c", "generators/quintic.c", "generators/qp.c",
            "arbitration.c", "intervention.c", "output.c",
        )
    ] + [
        str(BUILD_WIN / "generated" / "pp_calibration.c"),
        str(NN_C_DIR / "tcn_weights.c"),
        str(NN_C_DIR / "tcn_inference.c"),
        str(out_c),
    ]
    includes = [
        f"-I{NN_C_DIR}",
        f"-I{BENCH_ROOT / 'interfaces' / 'c'}",
        f"-I{BENCH_ROOT / 'planner' / 'src'}",
        f"-I{BUILD_WIN / 'generated'}",
    ]
    for suffix, extra_defs in (
        ("_raw.dll", []),
        ("_guarded.dll", ["-DPP_T7_TCN_GUARDED"]),
    ):
        dll_path = BUILD_WIN / f"{args.prefix}{suffix}"
        cmd = ["gcc", "-std=c11", "-O2", "-shared", *includes, *extra_defs, *unit_sources,
               "-o", str(dll_path), "-lm"]
        subprocess.run(cmd, check=True)
        print(f"Built {dll_path}")


if __name__ == "__main__":
    main()
