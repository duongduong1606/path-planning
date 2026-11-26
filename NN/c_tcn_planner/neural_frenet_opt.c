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
    const float dt2 = dt * dt;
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
    const float ay_lim = fmaxf(in->ay_limit_mps2, 1.5F);

    /* 2. Uncertainty from TCN log_sigma_y + boundary proximity -> adaptive tracking weight */
    const float log_sig = nfo_clampf(in->tcn_log_sigma_y, -3.0F, 2.0F);
    const float sigma_y = expf(log_sig);
    out->sigma_y = sigma_y;

    const float sig_ratio = sigma_y / 0.85F;
    const float disp_ratio = nfo_clampf(fabsf(in->d0) / half_free, 0.0F, 1.5F);
    const float urgency_gain = 1.0F + 0.85F * disp_ratio * disp_ratio;
    const float w_nn_base = fmaxf(4.0F, 8.0F / (1.0F + sig_ratio * sig_ratio)) * urgency_gain;
    out->nn_weight_used = w_nn_base;

    /* 3. Convert TCN outputs directly into Frenet reference d_ref[0..N] (zero scenario heuristics) */
    const float slope25 = in->center_slope[25];
    const float cos_th25 = 1.0F / sqrtf(1.0F + slope25 * slope25);
    const float v25 = fmaxf(in->v_pts[25], 0.5F);
    const float d_T = nfo_clampf((in->tcn_y_T - in->center_y[25]) * cos_th25, -half_free, half_free);
    const float d_dot_T = nfo_clampf((in->tcn_y_dot_T - v25 * slope25) * cos_th25, -1.0F, 1.0F);

    float d_wp[6];
    d_wp[0] = nfo_clampf(in->d0, -half_free, half_free);
    if (in->has_waypoints) {
        for (int m = 0; m < 5; ++m) {
            const int km = (m + 1) * 5;
            const float sm = in->center_slope[km];
            const float cm = 1.0F / sqrtf(1.0F + sm * sm);
            d_wp[m + 1] = nfo_clampf((in->tcn_y_wp[m] - in->center_y[km]) * cm, -half_free, half_free);
        }
    } else {
        for (int m = 1; m <= 5; ++m) d_wp[m] = d_T;
    }

    float road_ay[NFO_NUM_POINTS];
    float w_obs_L[NFO_NUM_POINTS];
    float w_obs_R[NFO_NUM_POINTS];
    float d_rep_L[NFO_NUM_POINTS];
    float d_rep_R[NFO_NUM_POINTS];
    const float r_safe_obs = 1.30F; /* universal 2D lateral clearance potential radius [m] */

    for (int k = 0; k <= N; ++k) {
        const float t = (float)k * dt;
        const float v = fmaxf(in->v_pts[k], 0.5F);
        const float ray = v * v * in->road_kappa[k];
        road_ay[k] = ray;

        /* Pure symmetric vehicle-width + EPS-delay geometric corridor */
        const float base_margin = 0.08F;
        const float delay_margin = 0.22F * tau * (1.0F + 0.25F * fabsf(ray));
        const float total_margin = nfo_clampf(base_margin + delay_margin, 0.06F, 0.55F * half_free);
        const float bound = fmaxf(0.04F, half_free - total_margin);

        float lo_k = -bound;
        float hi_k = bound;
        if (k <= 6) {
            const float relax = (float)(6 - k) / 6.0F;
            const float init_reach = fabsf(in->d0) + 0.05F;
            if (init_reach > bound) {
                const float relaxed_b = bound + relax * (fminf(init_reach, half_free) - bound);
                lo_k = -relaxed_b;
                hi_k = relaxed_b;
            }
        }

        /* Precompute C1-smooth universal Chebyshev-center 2D convex obstacle corridor & potential */
        w_obs_L[k] = 0.0F;
        w_obs_R[k] = 0.0F;
        d_rep_L[k] = hi_k;
        d_rep_R[k] = lo_k;
        float min_edge_L = 10.0F;
        float max_edge_R = -10.0F;
        const int n_obj = (in->num_objects < NFO_MAX_OBJECTS) ? in->num_objects : NFO_MAX_OBJECTS;
        for (int oi = 0; oi < n_obj; ++oi) {
            const nfo_object_t *o = &in->objects[oi];
            const float ox_k = o->x + (o->vx - v) * t;
            const float half_l = 0.5F * o->length;
            const float closing_v = fmaxf(v - o->vx, 0.0F);
            const float lead_full = fmaxf(8.0F, 1.5F * closing_v + 5.0F);
            const float lead_fade = fmaxf(10.0F, 1.5F * closing_v + 6.0F);
            const float rear_full = 3.0F;
            const float rear_fade = 6.0F;
            float w_long = 0.0F;
            if (ox_k >= -(half_l + rear_full) && ox_k <= (half_l + lead_full)) {
                w_long = 1.0F;
            } else if (ox_k > (half_l + lead_full) && ox_k < (half_l + lead_full + lead_fade)) {
                const float u = (ox_k - (half_l + lead_full)) / lead_fade;
                w_long = 0.5F * (1.0F + cosf(3.14159265F * u));
            } else if (ox_k < -(half_l + rear_full) && ox_k > -(half_l + rear_full + rear_fade)) {
                const float u = (-(half_l + rear_full) - ox_k) / rear_fade;
                w_long = 0.5F * (1.0F + cosf(3.14159265F * u));
            }
            if (w_long <= 1e-3F) {
                continue;
            }
            const float oy_c = o->d_frenet;
            if (fabsf(oy_c) < 1.05F || fabsf(oy_c) > 5.5F) {
                continue;
            }
            if (oy_c > 0.0F) {
                const float d_edge_L = oy_c - 0.5F * o->width - 0.5F * veh_w;
                if (d_edge_L < min_edge_L) {
                    min_edge_L = d_edge_L;
                    w_obs_L[k] = w_long;
                }
            } else {
                const float d_edge_R = oy_c + 0.5F * o->width + 0.5F * veh_w;
                if (d_edge_R > max_edge_R) {
                    max_edge_R = d_edge_R;
                    w_obs_R[k] = w_long;
                }
            }
        }
        /* Chebyshev-center projection: if both sides are tight, maximize minimum clearance symmetrically */
        if (w_obs_L[k] > 0.0F && w_obs_R[k] > 0.0F) {
            const float d_mid = nfo_clampf(0.5F * (min_edge_L + max_edge_R), lo_k, hi_k);
            const float hi_target = fmaxf(d_mid, nfo_clampf(min_edge_L - r_safe_obs, lo_k, hi_k));
            const float lo_target = fminf(d_mid, nfo_clampf(max_edge_R + r_safe_obs, lo_k, hi_k));
            d_rep_L[k] = hi_target;
            d_rep_R[k] = lo_target;
            if (k >= 1) {
                const float w_both = fminf(w_obs_L[k], w_obs_R[k]);
                const float hi_c = hi_k + w_both * (hi_target - hi_k);
                const float lo_c = lo_k + w_both * (lo_target - lo_k);
                hi_k = fmaxf(hi_c, d_mid);
                lo_k = fminf(lo_c, d_mid);
            }
        } else if (w_obs_L[k] > 0.0F) {
            const float hi_target = nfo_clampf(min_edge_L - r_safe_obs, lo_k, hi_k);
            d_rep_L[k] = hi_target;
            if (k >= 1) {
                hi_k = hi_k + w_obs_L[k] * (hi_target - hi_k);
            }
        } else if (w_obs_R[k] > 0.0F) {
            const float lo_target = nfo_clampf(max_edge_R + r_safe_obs, lo_k, hi_k);
            d_rep_R[k] = lo_target;
            if (k >= 1) {
                lo_k = lo_k + w_obs_R[k] * (lo_target - lo_k);
            }
        }
        /* Preserve initial-state reachability near k = 0 so box projection is always feasible */
        if (k >= 1 && k <= 5) {
            const float relax = (float)(5 - k) / 5.0F;
            if (in->d0 > hi_k) {
                hi_k = hi_k + relax * (in->d0 - hi_k);
            }
            if (in->d0 < lo_k) {
                lo_k = lo_k + relax * (in->d0 - lo_k);
            }
        }

        float d_ref_raw;
        if (k == 0) {
            d_ref_raw = in->d0;
        } else if (in->has_waypoints) {
            /* Smooth Catmull-Rom cubic interpolation through the 5 neural waypoints [0.5..2.5 s] */
            if (k >= 25) {
                d_ref_raw = d_wp[5];
            } else {
                const int seg = k / 5;
                const float u = (float)(k - seg * 5) * 0.2F;
                const float p0 = d_wp[(seg > 0) ? (seg - 1) : 0];
                const float p1 = d_wp[seg];
                const float p2 = d_wp[seg + 1];
                const float p3 = d_wp[(seg + 2 <= 5) ? (seg + 2) : 5];
                const float u2 = u * u;
                const float u3 = u2 * u;
                d_ref_raw = 0.5F * ((2.0F * p1)
                    + (-p0 + p2) * u
                    + (2.0F * p0 - 5.0F * p1 + 4.0F * p2 - p3) * u2
                    + (-p0 + 3.0F * p1 - 3.0F * p2 + p3) * u3);
            }
        } else {
            d_ref_raw = d_T + 0.15F * d_dot_T * nfo_clampf(t - 1.5F, -0.5F, 0.5F);
        }

        out->d_min[k] = lo_k;
        out->d_max[k] = hi_k;
        out->d_ref[k] = nfo_clampf(d_ref_raw, -half_free, half_free);
    }

    /* 4. Initialize trajectory d[0..N] smoothly inside corridor */
    float d[NFO_NUM_POINTS];
    d[0] = in->d0;
    const float d1_kin = in->d0 + in->d_dot0 * dt + 0.5F * in->d_ddot0 * dt2;
    for (int k = 1; k <= N; ++k) {
        const float alpha = (float)k / (float)N;
        const float blend = (1.0F - alpha) * d1_kin + alpha * out->d_ref[k];
        d[k] = nfo_clampf(blend, out->d_min[k], out->d_max[k]);
    }

    /* 5. Solve C1-smooth strongly convex Frenet QP via Projected Gauss-Seidel:
       J(d) = sum_{k=1..N}   [ w_nn*(d_k - d_ref_k)^2 + w_c*d_k^2 ]
            + w_init_v * ((d_1 - d_0)/dt - d_dot0)^2
            + w_init_a * ((d_2 - 2*d_1 + d_0)/dt^2 - d_ddot0)^2
            + sum_{k=1..N-1} w_a   * ((d_{k+1} - 2*d_k + d_{k-1})/dt^2)^2
            + sum_{k=1..N-2} w_j   * ((d_{k+2} - 3*d_{k+1} + 3*d_k - d_{k-1})/dt^3)^2
            + sum_{k=1..N-1} w_sat * max(0, |(d_{k+1} - 2*d_k + d_{k-1})/dt^2 + road_ay_k| - ay_lim)^2
            + sum_{k=1..N}   w_obs * [ max(0, d_k - d_rep_L[k])^2 + max(0, d_rep_R[k] - d_k)^2 ]
       subject to d_min[k] <= d[k] <= d_max[k].
    */
    const float w_c = 0.25F;          /* mild centering regularizer */
    const float w_a = 1.15F;          /* strong Frenet lateral acceleration comfort */
    const float w_j = 0.14F;          /* strong lateral jerk comfort */
    const float w_sat = 24.0F;        /* convex total lateral accel constraint |d_ddot + v^2*kappa| <= ay_lim */
    const float w_jsat = 0.35F;       /* convex lateral jerk comfort hinge |d_dddot| <= j_comf */
    const float w_obs = 80.0F;        /* universal convex 2D obstacle repulsion potential */
    const float w_init_v = 12.0F;     /* C1 initial velocity continuity at t = 0 */
    const float w_init_a = 2.50F;     /* C2 initial acceleration/curvature continuity at t = 0 */

    const float wa_s = w_a * inv_dt2 * inv_dt2;
    const float wj_s = w_j * inv_dt3 * inv_dt3;
    const float wjsat_s = w_jsat * inv_dt3 * inv_dt3;
    const float wsat_s = w_sat * inv_dt2 * inv_dt2;
    const float wv0_s = w_init_v * inv_dt * inv_dt;
    const float wa0_s = w_init_a * inv_dt2 * inv_dt2;
    const float L_ay = ay_lim * dt2;
    const float L_j = 1.80F * (dt * dt * dt); /* 1.8 m/s^3 comfort jerk hinge */
    const float a0_dt2 = in->d_ddot0 * dt2;

    const int max_iters = 120;
    for (int iter = 0; iter < max_iters; ++iter) {
        for (int k = 1; k <= N; ++k) {
            const float t_frac = (float)k / (float)N;
            const float w_nn = w_nn_base * (0.35F + 0.65F * t_frac);

            float A = w_nn + w_c;
            float B = w_nn * out->d_ref[k];

            /* Universal C1-smooth convex 2D obstacle repulsion potential */
            if (w_obs_L[k] > 0.0F && d[k] > d_rep_L[k]) {
                const float wo = w_obs * w_obs_L[k];
                A += wo;
                B += wo * d_rep_L[k];
            }
            if (w_obs_R[k] > 0.0F && d[k] < d_rep_R[k]) {
                const float wo = w_obs * w_obs_R[k];
                A += wo;
                B += wo * d_rep_R[k];
            }

            /* C1 velocity and C2 acceleration/curvature continuity at t = 0 */
            if (k == 1) {
                A += wv0_s;
                B += wv0_s * (d[0] + in->d_dot0 * dt);
                A += 4.0F * wa0_s;
                B += 2.0F * wa0_s * (d[2] + d[0] - a0_dt2);
            } else if (k == 2) {
                A += wa0_s;
                B += wa0_s * (2.0F * d[1] - d[0] + a0_dt2);
            }

            /* Frenet acceleration smoothness + convex total-ay hinge constraint for m in {k-1, k, k+1} */
            if (k - 1 >= 1 && k - 1 <= N - 1) {
                const int m = k - 1;
                const float rest = -2.0F * d[m] + d[m - 1];
                A += wa_s;
                B -= wa_s * rest;
                const float r_tot = d[k] + rest + dt2 * road_ay[m];
                if (r_tot > L_ay) {
                    A += wsat_s;
                    B -= wsat_s * (rest + dt2 * road_ay[m] - L_ay);
                } else if (r_tot < -L_ay) {
                    A += wsat_s;
                    B -= wsat_s * (rest + dt2 * road_ay[m] + L_ay);
                }
            }
            if (k >= 1 && k <= N - 1) {
                const int m = k;
                const float rest = d[m + 1] + d[m - 1];
                A += 4.0F * wa_s;
                B += 2.0F * wa_s * rest;
                const float r_tot = -2.0F * d[k] + rest + dt2 * road_ay[m];
                if (r_tot > L_ay) {
                    A += 4.0F * wsat_s;
                    B += 2.0F * wsat_s * (rest + dt2 * road_ay[m] - L_ay);
                } else if (r_tot < -L_ay) {
                    A += 4.0F * wsat_s;
                    B += 2.0F * wsat_s * (rest + dt2 * road_ay[m] + L_ay);
                }
            }
            if (k + 1 >= 1 && k + 1 <= N - 1) {
                const int m = k + 1;
                const float rest = d[m + 1] - 2.0F * d[m];
                A += wa_s;
                B -= wa_s * rest;
                const float r_tot = d[k] + rest + dt2 * road_ay[m];
                if (r_tot > L_ay) {
                    A += wsat_s;
                    B -= wsat_s * (rest + dt2 * road_ay[m] - L_ay);
                } else if (r_tot < -L_ay) {
                    A += wsat_s;
                    B -= wsat_s * (rest + dt2 * road_ay[m] + L_ay);
                }
            }

            /* Jerk smoothness + convex comfort-jerk hinge q_m = d[m+2] - 3*d[m+1] + 3*d[m] - d[m-1] */
            if (k - 2 >= 1 && k - 2 <= N - 2) {
                const int m = k - 2;
                const float rest = -3.0F * d[m + 1] + 3.0F * d[m] - d[m - 1];
                A += wj_s;
                B -= wj_s * rest;
                const float q = d[k] + rest;
                if (q > L_j) { A += wjsat_s; B -= wjsat_s * (rest - L_j); }
                else if (q < -L_j) { A += wjsat_s; B -= wjsat_s * (rest + L_j); }
            }
            if (k - 1 >= 1 && k - 1 <= N - 2) {
                const int m = k - 1;
                const float rest = d[m + 2] + 3.0F * d[m] - d[m - 1];
                A += 9.0F * wj_s;
                B += 3.0F * wj_s * rest;
                const float q = -3.0F * d[k] + rest;
                if (q > L_j) { A += 9.0F * wjsat_s; B += 3.0F * wjsat_s * (rest - L_j); }
                else if (q < -L_j) { A += 9.0F * wjsat_s; B += 3.0F * wjsat_s * (rest + L_j); }
            }
            if (k >= 1 && k <= N - 2) {
                const int m = k;
                const float rest = d[m + 2] - 3.0F * d[m + 1] - d[m - 1];
                A += 9.0F * wj_s;
                B -= 3.0F * wj_s * rest;
                const float q = 3.0F * d[k] + rest;
                if (q > L_j) { A += 9.0F * wjsat_s; B -= 3.0F * wjsat_s * (rest - L_j); }
                else if (q < -L_j) { A += 9.0F * wjsat_s; B -= 3.0F * wjsat_s * (rest + L_j); }
            }
            if (k + 1 >= 1 && k + 1 <= N - 2) {
                const int m = k + 1;
                const float rest = d[m + 2] - 3.0F * d[m + 1] + 3.0F * d[m];
                A += wj_s;
                B += wj_s * rest;
                const float q = -d[k] + rest;
                if (q > L_j) { A += wjsat_s; B += wjsat_s * (rest - L_j); }
                else if (q < -L_j) { A += wjsat_s; B += wjsat_s * (rest + L_j); }
            }

            const float d_new = nfo_clampf(B / fmaxf(A, 1e-6F), out->d_min[k], out->d_max[k]);
            d[k] = nfo_clampf(d[k] + 1.25F * (d_new - d[k]), out->d_min[k], out->d_max[k]);
        }
    }

    /* 6. Compute smooth derivatives d_dot, d_ddot from optimal d[0..N] */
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
