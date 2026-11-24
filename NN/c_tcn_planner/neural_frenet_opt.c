#include "neural_frenet_opt.h"

#include <math.h>
#include <string.h>

static float nfo_clampf(float x, float lo, float hi)
{
    return (x < lo) ? lo : ((x > hi) ? hi : x);
}

void neural_frenet_solve(const neural_frenet_input_t *in, neural_frenet_output_t *out)
{
    const int N = NFO_HORIZON_STEPS;
    const float dt = 0.1F;
    const float inv_dt = 10.0F;
    const float inv_dt2 = 100.0F;
    const float inv_dt3 = 1000.0F;

    memset(out, 0, sizeof(*out));

    /* 1. Vehicle-aware geometric + actuator-delay corridor bounds */
    const float lane_w = (isfinite(in->lane_width_m) && in->lane_width_m > 2.0F && in->lane_width_m < 6.0F)
                         ? in->lane_width_m : 3.5F;
    const float veh_w = nfo_clampf(in->vehicle_width_m, 1.4F, 2.6F);
    const float half_free = fmaxf(0.05F, 0.5F * (lane_w - veh_w));
    const float tau = nfo_clampf(in->actuator_delay_s, 0.0F, 0.50F);

    /* 2. Uncertainty from TCN log_sigma_y + geometric boundary proximity -> adaptive tracking weight */
    const float log_sig = nfo_clampf(in->tcn_log_sigma_y, -3.0F, 2.0F);
    const float sigma_y = expf(log_sig);
    out->sigma_y = sigma_y;

    const float sig_ratio = sigma_y / 0.85F;
    const float disp_ratio = nfo_clampf(fabsf(in->d0) / half_free, 0.0F, 1.5F);
    const float urgency_gain = 1.0F + 3.0F * disp_ratio * disp_ratio;
    const float w_nn_base = fmaxf(5.0F, 10.0F / (1.0F + sig_ratio * sig_ratio)) * urgency_gain;
    out->nn_weight_used = w_nn_base;

    /* Convert TCN ego-frame terminal state [y_T, y_dot_T, y_ddot_T] at T=2.5s into Frenet frame */
    const float slope25 = in->center_slope[25];
    const float cos_th25 = 1.0F / sqrtf(1.0F + slope25 * slope25);
    const float v25 = fmaxf(in->v_pts[25], 0.5F);
    const float d_T = nfo_clampf((in->tcn_y_T - in->center_y[25]) * cos_th25, -half_free, half_free);
    const float d_dot_T = nfo_clampf((in->tcn_y_dot_T - v25 * slope25) * cos_th25, -1.0F, 1.0F);
    const float d_ddot_T = nfo_clampf((in->tcn_y_ddot_T - v25 * v25 * in->road_kappa[25]) * cos_th25, -1.5F, 1.5F);
    (void)d_ddot_T;

    /* Optional 5-waypoint multi-horizon neural Frenet profile d_wp[0..5] at t = 0.0, 0.5, 1.0, 1.5, 2.0, 2.5 s */
    float d_wp[6];
    d_wp[0] = nfo_clampf(in->d0, -half_free, half_free);
    if (in->has_waypoints) {
        for (int m = 0; m < 5; ++m) {
            const int km = (m + 1) * 5;
            const float sm = in->center_slope[km];
            const float cm = 1.0F / sqrtf(1.0F + sm * sm);
            d_wp[m + 1] = nfo_clampf((in->tcn_y_wp[m] - in->center_y[km]) * cm, -half_free, half_free);
        }
        /* When already displaced near the lane boundary (e.g. yaw bias drift), blend near waypoints
           toward terminal target d_wp[5] to prevent double-smoothing the recovery response. */
        const float rec_blend = nfo_clampf((disp_ratio - 0.35F) / 0.35F, 0.0F, 1.0F);
        if (rec_blend > 0.0F) {
            for (int m = 1; m <= 4; ++m) {
                d_wp[m] = d_wp[m] + rec_blend * (d_wp[5] - d_wp[m]);
            }
        }
    } else {
        for (int m = 1; m <= 5; ++m) d_wp[m] = d_T;
    }

    /* Construct direct LTV-MPC Frenet reference d_ref[0..N] with same-sign pre-curve apex margin */
    const float ay_lim = fmaxf(in->ay_limit_mps2, 1.5F);
    float ray_pts[NFO_NUM_POINTS];
    for (int k = 0; k <= N; ++k) {
        const float v = fmaxf(in->v_pts[k], 0.5F);
        ray_pts[k] = v * v * in->road_kappa[k];
    }
    const float ray25 = ray_pts[25];

    for (int k = 0; k <= N; ++k) {
        const float t = (float)k * dt;
        const float ray = ray_pts[k];

        /* Look ahead up to 2.5 s for same-sign peak lateral accel (stop at S-bend zero-crossing) */
        float ray_ahead = ray;
        const int j_end = (k + 25 <= N) ? (k + 25) : N;
        for (int j = k + 1; j <= j_end; ++j) {
            if (ray * ray_pts[j] < -0.25F) break;
            if (fabsf(ray_pts[j]) > fabsf(ray_ahead)) {
                ray_ahead = ray_pts[j];
            }
        }

        /* Asymmetric vehicle-aware corridor: on normal curves (|ray| <= ay_lim), keep symmetric
           EPS-delay margin on both sides; ONLY when road curvature physically exceeds ay_limit
           (|ray_ahead| > 1.02 * ay_lim), unlock full inside width for apex pre-positioning. */
        const float excess = nfo_clampf((fabsf(ray_ahead) - 1.02F * ay_lim) / (0.30F * ay_lim), 0.0F, 1.0F);
        const float base_margin = 0.08F;
        const float delay_margin = 0.22F * tau * (1.0F + 0.25F * fabsf(ray));
        const float outer_margin = nfo_clampf(base_margin + delay_margin, 0.06F, 0.55F * half_free);
        const float inner_margin = outer_margin + excess * (0.02F - outer_margin);
        const float bound_outer = fmaxf(0.04F, half_free - outer_margin);
        const float bound_inner = fmaxf(0.04F, half_free - inner_margin);

        float lo_k = (ray_ahead > 0.3F) ? -bound_outer : -bound_inner;
        float hi_k = (ray_ahead < -0.3F) ? bound_outer : bound_inner;

        float d_ref_raw;
        if (k == 0) {
            d_ref_raw = in->d0;
        } else {
            float d_neural;
            if (in->has_waypoints) {
                /* Smooth Catmull-Rom cubic interpolation through the 5 neural waypoints [0.5..2.5 s] */
                if (k >= 25) {
                    d_neural = d_wp[5];
                } else {
                    const int seg = k / 5;          /* 0..4 */
                    const float u = (float)(k - seg * 5) * 0.2F;
                    const float p0 = d_wp[(seg > 0) ? (seg - 1) : 0];
                    const float p1 = d_wp[seg];
                    const float p2 = d_wp[seg + 1];
                    const float p3 = d_wp[(seg + 2 <= 5) ? (seg + 2) : 5];
                    const float u2 = u * u;
                    const float u3 = u2 * u;
                    d_neural = 0.5F * ((2.0F * p1)
                        + (-p0 + p2) * u
                        + (2.0F * p0 - 5.0F * p1 + 4.0F * p2 - p3) * u2
                        + (-p0 + 3.0F * p1 - 3.0F * p2 + p3) * u3);
                }
            } else {
                d_neural = d_T + 0.15F * d_dot_T * nfo_clampf(t - 1.5F, -0.5F, 0.5F);
            }
            const float d_apex = (ray_ahead >= 0.0F ? 1.0F : -1.0F) * excess * (0.98F * bound_inner);
            if (excess > 0.0F && (ray_ahead * ray25 < -0.5F)) {
                /* S-bend curvature reversal within preview horizon: hug local bend apex before transitioning */
                const float w_t = (float)k / (float)N;
                d_ref_raw = (1.0F - w_t) * d_apex + w_t * d_neural;
            } else {
                d_ref_raw = d_neural + d_apex;
            }
        }

        /* Softly relax near t=0 if vehicle starts already outside the nominal margin so QP stays feasible */
        if (k <= 6) {
            const float relax = (float)(6 - k) / 6.0F;
            const float init_reach = fabsf(in->d0) + 0.05F;
            if (-init_reach < lo_k) {
                lo_k = lo_k + relax * (fmaxf(-init_reach, -half_free) - lo_k);
            }
            if (init_reach > hi_k) {
                hi_k = hi_k + relax * (fminf(init_reach, half_free) - hi_k);
            }
        }
        /* Intersect with geometric adjacent-obstacle safety corridor */
        if (in->obj_d_min > lo_k && in->obj_d_min <= hi_k) {
            lo_k = in->obj_d_min;
        }
        if (in->obj_d_max < hi_k && in->obj_d_max >= lo_k) {
            hi_k = in->obj_d_max;
        }
        out->d_min[k] = lo_k;
        out->d_max[k] = hi_k;
        out->d_ref[k] = nfo_clampf(d_ref_raw, lo_k, hi_k);
    }

    /* 3. Initialize trajectory d[0..N] with smooth interpolation toward clamped neural ref */
    float d[NFO_NUM_POINTS];
    d[0] = in->d0;
    /* Pin d[-1] virtually via initial velocity d_dot0 and acceleration d_ddot0:
       d_dot(0) ~ (d[1] - d[0])/dt, d_ddot(0) ~ (d[2] - 2 d[1] + d[0])/dt^2 */
    const float d1_kin = in->d0 + in->d_dot0 * dt + 0.5F * in->d_ddot0 * dt * dt;
    for (int k = 1; k <= N; ++k) {
        const float alpha = (float)k / (float)N;
        const float blend = (1.0F - alpha) * d1_kin + alpha * out->d_ref[k];
        d[k] = nfo_clampf(blend, out->d_min[k], out->d_max[k]);
    }

    /* Track peak over-limit curve saturation across horizon */
    float peak_excess = 0.0F;
    for (int k = 0; k <= N; ++k) {
        const float ex = nfo_clampf((fabsf(ray_pts[k]) - 1.02F * ay_lim) / (0.30F * ay_lim), 0.0F, 1.0F);
        if (ex > peak_excess) peak_excess = ex;
    }
    const float w_nn_eff_base = w_nn_base * (1.0F + 1.8F * peak_excess);

    /* 4. Solve strongly convex Frenet QP via Projected Gauss-Seidel (coordinate descent):
       J(d) = sum_{k=1..N} [ w_nn*(d_k - d_ref_k)^2 + w_c*d_k^2 ]
            + w_init_v * ((d_1 - d_0)/dt - d_dot0)^2
            + sum_{k=1..N-1} w_a * ((d_{k+1} - 2*d_k + d_{k-1})/dt^2)^2
            + sum_{k=1..N-2} w_j * ((d_{k+2} - 3*d_{k+1} + 3*d_k - d_{k-1})/dt^3)^2
       subject to d_min[k] <= d[k] <= d_max[k].
    */
    const float w_c = 0.35F;          /* mild centering regularizer (never fights truck avoidance) */
    const float w_a = 0.55F;          /* Frenet lateral accel smoothness (TCN provides curve apex) */
    const float w_j = 0.08F;          /* lateral jerk smoothness */
    const float w_init_v = 12.0F;     /* initial velocity continuity at t = 0 */

    /* Scale weights by dt^2 / dt^3 powers for O(1) coordinate updates */
    const float wa_s = w_a * inv_dt2 * inv_dt2;
    const float wj_s = w_j * inv_dt3 * inv_dt3;
    const float wv0_s = w_init_v * inv_dt * inv_dt;

    const int max_iters = 60;
    for (int iter = 0; iter < max_iters; ++iter) {
        for (int k = 1; k <= N; ++k) {
            /* Weight tracking more strongly in mid/far horizon (0.4..2.5 s) */
            const float t_frac = (float)k / (float)N;
            const float near_w = 0.35F + 0.20F * peak_excess;
            const float w_nn = w_nn_eff_base * (near_w + (1.0F - near_w) * t_frac);

            /* Accumulate 1D quadratic: 0.5 * A * d_k^2 - B * d_k -> d_k* = B / A */
            float A = w_nn + w_c;
            float B = w_nn * out->d_ref[k];

            /* Initial velocity term at k = 1: w_init_v * ((d_1 - d_0)/dt - d_dot0)^2 */
            if (k == 1) {
                A += wv0_s;
                B += wv0_s * (d[0] + in->d_dot0 * dt);
            }

            /* Frenet acceleration terms r_m = d[m+1] - 2*d[m] + d[m-1] for m in [1..N-1] */
            /* m = k - 1 (coeff on d_k is +1) */
            if (k - 1 >= 1 && k - 1 <= N - 1) {
                const int m = k - 1;
                const float rest = -2.0F * d[m] + d[m - 1];
                A += wa_s;
                B -= wa_s * rest;
            }
            /* m = k (coeff on d_k is -2) */
            if (k >= 1 && k <= N - 1) {
                const int m = k;
                const float rest = d[m + 1] + d[m - 1];
                A += 4.0F * wa_s;
                B += 2.0F * wa_s * rest;
            }
            /* m = k + 1 (coeff on d_k is +1) */
            if (k + 1 >= 1 && k + 1 <= N - 1) {
                const int m = k + 1;
                const float rest = d[m + 1] - 2.0F * d[m];
                A += wa_s;
                B -= wa_s * rest;
            }

            /* Jerk terms q_m = d[m+2] - 3*d[m+1] + 3*d[m] - d[m-1] for m in [1..N-2] */
            /* m = k - 2 (coeff +1) */
            if (k - 2 >= 1 && k - 2 <= N - 2) {
                const int m = k - 2;
                const float rest = -3.0F * d[m + 1] + 3.0F * d[m] - d[m - 1];
                A += wj_s;
                B -= wj_s * rest;
            }
            /* m = k - 1 (coeff -3) */
            if (k - 1 >= 1 && k - 1 <= N - 2) {
                const int m = k - 1;
                const float rest = d[m + 2] + 3.0F * d[m] - d[m - 1];
                A += 9.0F * wj_s;
                B += 3.0F * wj_s * rest;
            }
            /* m = k (coeff +3) */
            if (k >= 1 && k <= N - 2) {
                const int m = k;
                const float rest = d[m + 2] - 3.0F * d[m + 1] - d[m - 1];
                A += 9.0F * wj_s;
                B -= 3.0F * wj_s * rest;
            }
            /* m = k + 1 (coeff -1) */
            if (k + 1 >= 1 && k + 1 <= N - 2) {
                const int m = k + 1;
                const float rest = d[m + 2] - 3.0F * d[m + 1] + 3.0F * d[m];
                A += wj_s;
                B += wj_s * rest;
            }

            const float d_new = nfo_clampf(B / fmaxf(A, 1e-6F), out->d_min[k], out->d_max[k]);
            /* Successive over-relaxation (omega = 1.2) for faster banded convergence */
            d[k] = nfo_clampf(d[k] + 1.15F * (d_new - d[k]), out->d_min[k], out->d_max[k]);
        }
    }

    /* 5. Compute smooth derivatives d_dot, d_ddot from optimal d[0..N] */
    for (int k = 0; k <= N; ++k) {
        out->d[k] = d[k];
    }
    out->d_dot[0] = in->d_dot0;
    for (int k = 1; k < N; ++k) {
        out->d_dot[k] = 0.5F * (d[k + 1] - d[k - 1]) * inv_dt;
    }
    out->d_dot[N] = (d[N] - d[N - 1]) * inv_dt;

    out->d_ddot[0] = in->d_ddot0;
    for (int k = 1; k < N; ++k) {
        out->d_ddot[k] = (d[k + 1] - 2.0F * d[k] + d[k - 1]) * inv_dt2;
    }
    out->d_ddot[N] = out->d_ddot[N - 1];
}
