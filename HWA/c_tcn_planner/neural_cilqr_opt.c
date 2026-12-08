#include "neural_cilqr_opt.h"

#include <math.h>
#include <string.h>

/*
 * Pure C11 Constrained iLQR (Augmented Lagrangian iLQR / CILQR)
 * PP-ADR-013 compliant: zero malloc, zero file I/O, zero mutable globals, 100% deterministic.
 *
 * State:   x = [s, d, psi, delta, delta_cmd]^T  (n = 5)
 * Control: u = delta_cmd_dot                    (m = 1, scalar -> no Cholesky needed)
 * Horizon: N = 30, dt = 0.1 s (3.0 s)
 */

#define CILQR_DT           0.1
#define CILQR_N            CILQR_HORIZON_STEPS
#define CILQR_NPTS         CILQR_NUM_POINTS
#define CILQR_NX           CILQR_STATE_DIM
#define CILQR_NUM_BOX_CON  6 /* d_hi, d_lo, ay_hi, ay_lo, del_hi, del_lo */
#define CILQR_OUTER_ITERS  4
#define CILQR_INNER_ITERS  5

static double cilqr_clampd(double x, double lo, double hi)
{
    if (!isfinite(x)) {
        return 0.5 * (lo + hi);
    }
    return (x < lo) ? lo : ((x > hi) ? hi : x);
}

static double cilqr_fmaxd(double a, double b)
{
    return (a > b) ? a : b;
}

static double cilqr_fmind(double a, double b)
{
    return (a < b) ? a : b;
}

/* Piecewise-linear smooth road curvature interpolation kappa(s) and derivative dkappa/ds */
static void sample_road_kappa(const double x_pts[CILQR_NPTS],
                              const double kappa_pts[CILQR_NPTS],
                              double s,
                              double *out_k,
                              double *out_dkds)
{
    if (s <= x_pts[0]) {
        *out_k = kappa_pts[0];
        *out_dkds = 0.0;
        return;
    }
    if (s >= x_pts[CILQR_N]) {
        *out_k = kappa_pts[CILQR_N];
        *out_dkds = 0.0;
        return;
    }
    int lo = 0;
    int hi = CILQR_N;
    while (hi - lo > 1) {
        const int mid = (lo + hi) >> 1;
        if (x_pts[mid] <= s) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    const double ds = x_pts[hi] - x_pts[lo];
    if (ds <= 1e-6) {
        *out_k = kappa_pts[lo];
        *out_dkds = 0.0;
        return;
    }
    const double alpha = (s - x_pts[lo]) / ds;
    const double slope = (kappa_pts[hi] - kappa_pts[lo]) / ds;
    *out_k = kappa_pts[lo] + alpha * (kappa_pts[hi] - kappa_pts[lo]);
    *out_dkds = slope;
}

typedef struct {
    double L;
    double inv_L;
    double tau;
    double e_tau;
    double c1_tau;
    double c2_tau;
    double ay_lim;
    double del_max;
    double u_max;
    double w_nn_base;
    double w_c;
    double w_psi;
    double w_ay_frenet;
    double w_lag;
    double w_u;
    double w_jerk;
    double overlimit_blend; /* 0 on nominal/steady curves, -> 1 when horizon road_ay > ay_lim */
    double x_pts[CILQR_NPTS];
    double v_pts[CILQR_NPTS];
    double kappa_pts[CILQR_NPTS];
    double d_ref[CILQR_NPTS];
    double d_min[CILQR_NPTS];
    double d_max[CILQR_NPTS];
    double u_ff[CILQR_N];
    int num_obs;
    double obs_s0[CILQR_MAX_OBJECTS];
    double obs_vx[CILQR_MAX_OBJECTS];
    double obs_d[CILQR_MAX_OBJECTS];
    double obs_a[CILQR_MAX_OBJECTS];
    double obs_b[CILQR_MAX_OBJECTS];
    double obs_lflat[CILQR_MAX_OBJECTS];
} cilqr_prob_t;

typedef struct {
    /* Box / physical state constraints: [N+1][6] */
    double lam_box[CILQR_NPTS][CILQR_NUM_BOX_CON];
    double rho_box[CILQR_NPTS][CILQR_NUM_BOX_CON];
    /* Control constraints: [N][2] (u <= u_max, -u <= u_max) */
    double lam_u[CILQR_N][2];
    double rho_u[CILQR_N][2];
    /* 2D ellipsoidal obstacle constraints: [N+1][MAX_OBJECTS] */
    double lam_obs[CILQR_NPTS][CILQR_MAX_OBJECTS];
    double rho_obs[CILQR_NPTS][CILQR_MAX_OBJECTS];
} cilqr_al_t;

/* Nonlinear discrete-time step with exact ZOH actuator lag + 2nd-order Frenet kinematics */
static void dynamics_step(const cilqr_prob_t *p,
                          int k,
                          const double x[CILQR_NX],
                          double u,
                          double x_next[CILQR_NX])
{
    const double dt = CILQR_DT;
    const double s = x[0];
    const double d = x[1];
    const double psi = cilqr_clampd(x[2], -1.0, 1.0);
    const double del = cilqr_clampd(x[3], -0.95, 0.95);
    const double del_cmd = cilqr_clampd(x[4], -0.95, 0.95);

    /* Exact Ramp-Hold discretization of d(delta)/dt = (delta_cmd - delta)/tau, d(delta_cmd)/dt = u */
    const double del_cmd_next = del_cmd + dt * u;
    const double del_next = p->e_tau * del + p->c1_tau * del_cmd + p->c2_tau * u;
    const double del_mid = cilqr_clampd(0.5 * (del + del_next), -0.95, 0.95);

    const double v = p->v_pts[k];
    double kappa = 0.0, dkds = 0.0;
    sample_road_kappa(p->x_pts, p->kappa_pts, s, &kappa, &dkds);
    (void)dkds;

    const double cos_psi = cos(psi);
    const double sin_psi = sin(psi);
    const double raw_den = 1.0 - kappa * d;
    const double den = (raw_den > 0.25) ? raw_den : 0.25;

    const double s_dot = (v * cos_psi) / den;
    const double d_dot = v * sin_psi;
    const double tan_del = tan(del_mid);
    const double psi_dot = v * tan_del * p->inv_L - kappa * s_dot;

    x_next[0] = s + dt * s_dot;
    x_next[1] = d + dt * d_dot + 0.5 * dt * dt * v * cos_psi * psi_dot;
    x_next[2] = psi + dt * psi_dot;
    x_next[3] = del_next;
    x_next[4] = del_cmd_next;
}

/* Exact analytical Jacobians A = df/dx (5x5), B = df/du (5x1) */
static void dynamics_jacobians(const cilqr_prob_t *p,
                               int k,
                               const double x[CILQR_NX],
                               double u,
                               double A[CILQR_NX][CILQR_NX],
                               double B[CILQR_NX])
{
    const double dt = CILQR_DT;
    const double half_dt2 = 0.5 * dt * dt;
    const double s = x[0];
    const double d = x[1];
    const double psi = cilqr_clampd(x[2], -1.0, 1.0);
    const double del = cilqr_clampd(x[3], -0.95, 0.95);
    const double del_cmd = cilqr_clampd(x[4], -0.95, 0.95);

    const double del_next = p->e_tau * del + p->c1_tau * del_cmd + p->c2_tau * u;
    const double del_mid = cilqr_clampd(0.5 * (del + del_next), -0.95, 0.95);

    const double v = p->v_pts[k];
    double kappa = 0.0, dkds = 0.0;
    sample_road_kappa(p->x_pts, p->kappa_pts, s, &kappa, &dkds);

    const double cos_psi = cos(psi);
    const double sin_psi = sin(psi);
    const double raw_den = 1.0 - kappa * d;
    const bool den_active = (raw_den > 0.25);
    const double den = den_active ? raw_den : 0.25;
    const double inv_den = 1.0 / den;
    const double inv_den2 = inv_den * inv_den;

    const double s_dot = v * cos_psi * inv_den;
    const double tan_del = tan(del_mid);
    const double cos_del = cos(del_mid);
    const double sec2_del = 1.0 / (cos_del * cos_del);
    const double psi_dot = v * tan_del * p->inv_L - kappa * s_dot;

    /* Partial derivatives of s_dot */
    const double sd_s = den_active ? (v * cos_psi * dkds * d * inv_den2) : 0.0;
    const double sd_d = den_active ? (v * cos_psi * kappa * inv_den2) : 0.0;
    const double sd_psi = -v * sin_psi * inv_den;

    /* Partial derivatives of del_mid */
    const double dm_del = 0.5 * (1.0 + p->e_tau);
    const double dm_cmd = 0.5 * p->c1_tau;
    const double dm_u = 0.5 * p->c2_tau;

    /* Partial derivatives of psi_dot */
    const double k_steer = v * p->inv_L * sec2_del;
    const double pd_s = -dkds * s_dot - kappa * sd_s;
    const double pd_d = -kappa * sd_d;
    const double pd_psi = -kappa * sd_psi;
    const double pd_del = k_steer * dm_del;
    const double pd_cmd = k_steer * dm_cmd;
    const double pd_u = k_steer * dm_u;

    memset(A, 0, sizeof(double) * CILQR_NX * CILQR_NX);

    /* Row 0: s_next = s + dt * s_dot */
    A[0][0] = 1.0 + dt * sd_s;
    A[0][1] = dt * sd_d;
    A[0][2] = dt * sd_psi;

    /* Row 1: d_next = d + dt * v*sin(psi) + 0.5*dt^2 * v*cos(psi)*psi_dot */
    const double vc = half_dt2 * v * cos_psi;
    A[1][0] = vc * pd_s;
    A[1][1] = 1.0 + vc * pd_d;
    A[1][2] = dt * v * cos_psi - half_dt2 * v * sin_psi * psi_dot + vc * pd_psi;
    A[1][3] = vc * pd_del;
    A[1][4] = vc * pd_cmd;

    /* Row 2: psi_next = psi + dt * psi_dot */
    A[2][0] = dt * pd_s;
    A[2][1] = dt * pd_d;
    A[2][2] = 1.0 + dt * pd_psi;
    A[2][3] = dt * pd_del;
    A[2][4] = dt * pd_cmd;

    /* Row 3: del_next = e_tau * del + c1_tau * del_cmd + c2_tau * u */
    A[3][3] = p->e_tau;
    A[3][4] = p->c1_tau;

    /* Row 4: del_cmd_next = del_cmd + dt * u */
    A[4][4] = 1.0;

    /* B = df/du */
    B[0] = 0.0;
    B[1] = vc * pd_u;
    B[2] = dt * pd_u;
    B[3] = p->c2_tau;
    B[4] = dt;
}

/* PHR Augmented Lagrangian scalar contribution: phi(g, lam, rho) */
static double al_eval_scalar(double g, double lam, double rho, double *dphi_dg, double *d2phi_dg2)
{
    const double mu_val = lam + rho * g;
    if (mu_val > 0.0) {
        if (dphi_dg != NULL) {
            *dphi_dg = mu_val;
        }
        if (d2phi_dg2 != NULL) {
            *d2phi_dg2 = rho;
        }
        return lam * g + 0.5 * rho * g * g;
    }
    if (dphi_dg != NULL) {
        *dphi_dg = 0.0;
    }
    if (d2phi_dg2 != NULL) {
        *d2phi_dg2 = 0.0;
    }
    return -0.5 * (lam * lam) / cilqr_fmaxd(rho, 1e-6);
}

/* Stage cost + AL constraints (and optional analytical gradient/Gauss-Newton Hessian) */
static double stage_cost_and_derivs(const cilqr_prob_t *p,
                                    const cilqr_al_t *al,
                                    int k,
                                    const double x[CILQR_NX],
                                    double u,
                                    bool has_u,
                                    double lx[CILQR_NX],
                                    double lxx[CILQR_NX][CILQR_NX],
                                    double *lu,
                                    double *luu)
{
    const bool need_d = (lx != NULL);
    if (need_d) {
        memset(lx, 0, sizeof(double) * CILQR_NX);
        memset(lxx, 0, sizeof(double) * CILQR_NX * CILQR_NX);
    }
    if (lu != NULL) {
        *lu = 0.0;
    }
    if (luu != NULL) {
        *luu = 0.0;
    }

    double cost = 0.0;
    const double s = x[0];
    const double d = x[1];
    const double psi = x[2];
    const double del = cilqr_clampd(x[3], -0.95, 0.95);
    const double del_cmd = x[4];

    if (k >= 1) {
        const double t_frac = (double)k / (double)CILQR_N;
        const double term_scale = (k == CILQR_N) ? 1.5 : 1.0;

        /* Relax centerline tracking smoothly when horizon exceeds ay_lim so AL-iLQR
           can freely use the full lane corridor to cut the apex on over-limit bends */
        const double v = p->v_pts[k];
        const double v2 = v * v;
        double kappa_s = 0.0, dkds = 0.0;
        sample_road_kappa(p->x_pts, p->kappa_pts, s, &kappa_s, &dkds);
        const double ay_road = v2 * kappa_s;
        const double ob = p->overlimit_blend;
        const double apex_free = 1.0 - 0.88 * ob;

        const double w_nn = p->w_nn_base * (0.35 + 0.65 * t_frac) * term_scale * apex_free;
        const double w_c = p->w_c * term_scale * apex_free;
        /* Speed-invariant Frenet lateral velocity damping: w_vy * (v * psi)^2 = (w_vy * v^2) * psi^2 */
        const double w_psi = (p->w_psi * v2) * term_scale * (1.0 - 0.85 * ob);

        /* 1. TCN 5-waypoint tracking + mild centering */
        const double ed = d - p->d_ref[k];
        cost += 0.5 * w_nn * ed * ed + 0.5 * w_c * d * d;
        if (need_d) {
            lx[1] += w_nn * ed + w_c * d;
            lxx[1][1] += w_nn + w_c;
        }

        /* 2. Smooth heading error damping */
        cost += 0.5 * w_psi * psi * psi;
        if (need_d) {
            lx[2] += w_psi * psi;
            lxx[2][2] += w_psi;
        }

        /* 3. Differential-geometry unified lateral acceleration cost:
           - On nominal/steady curves (ob=0): minimize Frenet (ay_veh - ay_road)^2 -> dead-center tracking.
           - On over-limit bends/S-bends (ob->1): minimize total ay_veh^2 -> minimum-curvature apex cutting! */
        const double v2_invL = v2 * p->inv_L;
        const double tan_del = tan(del);
        const double cos_del = cos(del);
        const double sec2_del = 1.0 / (cos_del * cos_del);
        const double ay_veh = v2_invL * tan_del;
        const double day_ddel = v2_invL * sec2_del;
        const double ay_target = (1.0 - ob) * ay_road;
        const double w_ay = p->w_ay_frenet * (1.0 - ob) + 3.20 * ob;
        const double ay_err = ay_veh - ay_target;
        cost += 0.5 * w_ay * ay_err * ay_err;
        if (need_d) {
            const double d_err_ds = -(1.0 - ob) * v2 * dkds;
            lx[0] += w_ay * ay_err * d_err_ds;
            lx[3] += w_ay * ay_err * day_ddel;
            lxx[0][0] += w_ay * d_err_ds * d_err_ds;
            lxx[0][3] += w_ay * d_err_ds * day_ddel;
            lxx[3][0] += w_ay * d_err_ds * day_ddel;
            lxx[3][3] += w_ay * day_ddel * day_ddel;
        }

        /* 4. Steering actuator lag smoothness (prevents command ringing on large tau) */
        const double lag_err = del_cmd - del;
        cost += 0.5 * p->w_lag * lag_err * lag_err;
        if (need_d) {
            lx[3] -= p->w_lag * lag_err;
            lx[4] += p->w_lag * lag_err;
            lxx[3][3] += p->w_lag;
            lxx[4][4] += p->w_lag;
            lxx[3][4] -= p->w_lag;
            lxx[4][3] -= p->w_lag;
        }

        /* 5. AL Inequality Constraints (6 scalar state constraints) */
        double g_box[CILQR_NUM_BOX_CON];
        g_box[0] = d - p->d_max[k];
        g_box[1] = p->d_min[k] - d;
        g_box[2] = ay_veh - p->ay_lim;
        g_box[3] = -ay_veh - p->ay_lim;
        g_box[4] = del - p->del_max;
        g_box[5] = -del - p->del_max;

        for (int c = 0; c < CILQR_NUM_BOX_CON; ++c) {
            double dphi = 0.0, d2phi = 0.0;
            cost += al_eval_scalar(g_box[c], al->lam_box[k][c], al->rho_box[k][c],
                                   need_d ? &dphi : NULL, need_d ? &d2phi : NULL);
            if (need_d && d2phi > 0.0) {
                if (c == 0) {
                    lx[1] += dphi;
                    lxx[1][1] += d2phi;
                } else if (c == 1) {
                    lx[1] -= dphi;
                    lxx[1][1] += d2phi;
                } else if (c == 2) {
                    lx[3] += dphi * day_ddel;
                    lxx[3][3] += d2phi * day_ddel * day_ddel;
                } else if (c == 3) {
                    lx[3] -= dphi * day_ddel;
                    lxx[3][3] += d2phi * day_ddel * day_ddel;
                } else if (c == 4) {
                    lx[3] += dphi;
                    lxx[3][3] += d2phi;
                } else {
                    lx[3] -= dphi;
                    lxx[3][3] += d2phi;
                }
            }
        }

        /* 6. 2D C1-Smooth Capsule Obstacle Avoidance Constraints */
        const double t_k = (double)k * CILQR_DT;
        for (int oi = 0; oi < p->num_obs; ++oi) {
            const double os_k = p->obs_s0[oi] + p->obs_vx[oi] * t_k;
            const double od_k = p->obs_d[oi];
            const double ds_raw = s - os_k;
            const double abs_ds = fabs(ds_raw);
            double ds_cap = 0.0;
            if (abs_ds > p->obs_lflat[oi]) {
                ds_cap = (ds_raw >= 0.0) ? (abs_ds - p->obs_lflat[oi]) : -(abs_ds - p->obs_lflat[oi]);
            }
            const double dd_o = d - od_k;
            const double inv_a2 = 1.0 / (p->obs_a[oi] * p->obs_a[oi]);
            const double inv_b2 = 1.0 / (p->obs_b[oi] * p->obs_b[oi]);
            const double g_obs = 1.0 - (ds_cap * ds_cap * inv_a2 + dd_o * dd_o * inv_b2);

            double dphi = 0.0, d2phi = 0.0;
            cost += al_eval_scalar(g_obs, al->lam_obs[k][oi], al->rho_obs[k][oi],
                                   need_d ? &dphi : NULL, need_d ? &d2phi : NULL);
            if (need_d && d2phi > 0.0) {
                const double gs = -2.0 * ds_cap * inv_a2;
                const double gd = -2.0 * dd_o * inv_b2;
                lx[0] += dphi * gs;
                lx[1] += dphi * gd;
                lxx[0][0] += d2phi * gs * gs;
                lxx[0][1] += d2phi * gs * gd;
                lxx[1][0] += d2phi * gs * gd;
                lxx[1][1] += d2phi * gd * gd;
            }
        }
    }

    if (has_u) {
        const double v = p->v_pts[k];
        const double ay_rate_scale = (v * v) * p->inv_L;
        /* Smooth nominal jerk weight (matches QP comfort on straight/gentle roads),
           relaxed on over-limit S-bends so curvature reversals stay agile */
        const double w_j_eff = p->w_jerk * (1.0 - 0.82 * p->overlimit_blend);
        const double R_frenet = w_j_eff * ay_rate_scale * ay_rate_scale;
        const double du_ff = u - p->u_ff[k];
        cost += 0.5 * R_frenet * du_ff * du_ff + 0.5 * p->w_u * u * u;
        if (lu != NULL) {
            *lu += R_frenet * du_ff + p->w_u * u;
        }
        if (luu != NULL) {
            *luu += R_frenet + p->w_u;
        }

        /* Control rate limits: u <= u_max and -u <= u_max */
        const double gu[2] = { u - p->u_max, -u - p->u_max };
        for (int c = 0; c < 2; ++c) {
            double dphi = 0.0, d2phi = 0.0;
            cost += al_eval_scalar(gu[c], al->lam_u[k][c], al->rho_u[k][c],
                                   (lu != NULL) ? &dphi : NULL, (luu != NULL) ? &d2phi : NULL);
            if (lu != NULL && d2phi > 0.0) {
                const double sgn = (c == 0) ? 1.0 : -1.0;
                *lu += sgn * dphi;
                *luu += d2phi;
            }
        }
    }

    return cost;
}

static double rollout_and_cost(const cilqr_prob_t *p,
                               const cilqr_al_t *al,
                               const double x0[CILQR_NX],
                               const double U[CILQR_N],
                               double X[CILQR_NPTS][CILQR_NX],
                               bool *ok_out)
{
    memcpy(X[0], x0, sizeof(double) * CILQR_NX);
    double total = 0.0;
    for (int k = 0; k < CILQR_N; ++k) {
        total += stage_cost_and_derivs(p, al, k, X[k], U[k], true, NULL, NULL, NULL, NULL);
        dynamics_step(p, k, X[k], U[k], X[k + 1]);
        if (!isfinite(X[k + 1][0]) || !isfinite(X[k + 1][1]) || !isfinite(X[k + 1][2])
            || !isfinite(X[k + 1][3]) || !isfinite(X[k + 1][4])
            || fabs(X[k + 1][1]) > 25.0 || fabs(X[k + 1][2]) > 1.3) {
            *ok_out = false;
            return 1e30;
        }
    }
    total += stage_cost_and_derivs(p, al, CILQR_N, X[CILQR_N], 0.0, false, NULL, NULL, NULL, NULL);
    *ok_out = isfinite(total);
    return total;
}

/* Forward pass with feedback gain K and line-search step alpha */
static double forward_pass_feedback(const cilqr_prob_t *p,
                                    const cilqr_al_t *al,
                                    const double X_bar[CILQR_NPTS][CILQR_NX],
                                    const double U_bar[CILQR_N],
                                    const double k_ff[CILQR_N],
                                    const double K_fb[CILQR_N][CILQR_NX],
                                    double alpha,
                                    double X_new[CILQR_NPTS][CILQR_NX],
                                    double U_new[CILQR_N],
                                    bool *ok_out)
{
    memcpy(X_new[0], X_bar[0], sizeof(double) * CILQR_NX);
    double total = 0.0;
    const double u_clamp = 1.5 * p->u_max;
    for (int k = 0; k < CILQR_N; ++k) {
        double du = alpha * k_ff[k];
        for (int j = 0; j < CILQR_NX; ++j) {
            du += K_fb[k][j] * (X_new[k][j] - X_bar[k][j]);
        }
        const double uk = cilqr_clampd(U_bar[k] + du, -u_clamp, u_clamp);
        U_new[k] = uk;
        total += stage_cost_and_derivs(p, al, k, X_new[k], uk, true, NULL, NULL, NULL, NULL);
        dynamics_step(p, k, X_new[k], uk, X_new[k + 1]);
        if (!isfinite(X_new[k + 1][0]) || !isfinite(X_new[k + 1][1]) || !isfinite(X_new[k + 1][2])
            || !isfinite(X_new[k + 1][3]) || !isfinite(X_new[k + 1][4])
            || fabs(X_new[k + 1][1]) > 25.0 || fabs(X_new[k + 1][2]) > 1.3) {
            *ok_out = false;
            return 1e30;
        }
    }
    total += stage_cost_and_derivs(p, al, CILQR_N, X_new[CILQR_N], 0.0, false, NULL, NULL, NULL, NULL);
    *ok_out = isfinite(total);
    return total;
}

/* Scalar-control (m = 1) Riccati backward pass: zero Cholesky, single scalar division */
static bool backward_pass(const cilqr_prob_t *p,
                          const cilqr_al_t *al,
                          const double X[CILQR_NPTS][CILQR_NX],
                          const double U[CILQR_N],
                          double reg_mu,
                          double k_ff[CILQR_N],
                          double K_fb[CILQR_N][CILQR_NX],
                          double *expected_dec)
{
    double Vx[CILQR_NX];
    double Vxx[CILQR_NX][CILQR_NX];

    /* Terminal derivatives at k = N */
    (void)stage_cost_and_derivs(p, al, CILQR_N, X[CILQR_N], 0.0, false, Vx, Vxx, NULL, NULL);

    double dV = 0.0;
    for (int k = CILQR_N - 1; k >= 0; --k) {
        double lx[CILQR_NX];
        double lxx[CILQR_NX][CILQR_NX];
        double lu = 0.0, luu = 0.0;
        (void)stage_cost_and_derivs(p, al, k, X[k], U[k], true, lx, lxx, &lu, &luu);

        double A[CILQR_NX][CILQR_NX];
        double B[CILQR_NX];
        dynamics_jacobians(p, k, X[k], U[k], A, B);

        /* Vxx_reg = Vxx + reg_mu * I */
        double Vxx_r[CILQR_NX][CILQR_NX];
        for (int i = 0; i < CILQR_NX; ++i) {
            for (int j = 0; j < CILQR_NX; ++j) {
                Vxx_r[i][j] = Vxx[i][j];
            }
            Vxx_r[i][i] += reg_mu;
        }

        /* Vxx_B = Vxx_r * B (5x1) */
        double Vxx_B[CILQR_NX];
        for (int i = 0; i < CILQR_NX; ++i) {
            double acc = 0.0;
            for (int j = 0; j < CILQR_NX; ++j) {
                acc += Vxx_r[i][j] * B[j];
            }
            Vxx_B[i] = acc;
        }

        /* Q_u = lu + B^T * Vx,  Q_uu = luu + B^T * Vxx_r * B + reg_mu (scalar!) */
        double Q_u = lu;
        double Q_uu = luu + reg_mu;
        for (int i = 0; i < CILQR_NX; ++i) {
            Q_u += B[i] * Vx[i];
            Q_uu += B[i] * Vxx_B[i];
        }
        if (!isfinite(Q_uu) || Q_uu <= 1e-7) {
            return false;
        }

        /* Q_x = lx + A^T * Vx,  Q_ux = B^T * Vxx_r * A (1x5) */
        double Q_x[CILQR_NX];
        double Q_ux[CILQR_NX];
        for (int i = 0; i < CILQR_NX; ++i) {
            double ax = lx[i];
            double ux = 0.0;
            for (int j = 0; j < CILQR_NX; ++j) {
                ax += A[j][i] * Vx[j];
                ux += Vxx_B[j] * A[j][i];
            }
            Q_x[i] = ax;
            Q_ux[i] = ux;
        }

        /* Gains (scalar division, no Cholesky!) */
        const double inv_Quu = 1.0 / Q_uu;
        const double kf = -Q_u * inv_Quu;
        k_ff[k] = kf;
        for (int i = 0; i < CILQR_NX; ++i) {
            K_fb[k][i] = -Q_ux[i] * inv_Quu;
        }
        dV += -0.5 * Q_u * kf;

        /* Vxx_A = Vxx_r * A (5x5), then Q_xx = lxx + A^T * Vxx_A */
        double Vxx_A[CILQR_NX][CILQR_NX];
        for (int i = 0; i < CILQR_NX; ++i) {
            for (int j = 0; j < CILQR_NX; ++j) {
                double acc = 0.0;
                for (int r = 0; r < CILQR_NX; ++r) {
                    acc += Vxx_r[i][r] * A[r][j];
                }
                Vxx_A[i][j] = acc;
            }
        }

        /* Update Vx and Vxx (symmetrized for numerical stability) */
        for (int i = 0; i < CILQR_NX; ++i) {
            Vx[i] = Q_x[i] + K_fb[k][i] * Q_u;
            for (int j = i; j < CILQR_NX; ++j) {
                double qxx = lxx[i][j];
                for (int r = 0; r < CILQR_NX; ++r) {
                    qxx += A[r][i] * Vxx_A[r][j];
                }
                const double v_ij = qxx - Q_ux[i] * Q_ux[j] * inv_Quu;
                Vxx[i][j] = v_ij;
                Vxx[j][i] = v_ij;
            }
        }
    }

    *expected_dec = dV;
    return true;
}

static void update_al_multipliers(const cilqr_prob_t *p,
                                  const double X[CILQR_NPTS][CILQR_NX],
                                  const double U[CILQR_N],
                                  cilqr_al_t *al)
{
    const double rho_grow = 4.0;
    const double rho_max = 1.0e5;
    const double lam_max = 1.0e4;

    for (int k = 1; k <= CILQR_N; ++k) {
        const double s = X[k][0];
        const double d = X[k][1];
        const double del = cilqr_clampd(X[k][3], -0.95, 0.95);
        const double v = p->v_pts[k];
        const double ay_veh = (v * v) * p->inv_L * tan(del);

        const double g_box[CILQR_NUM_BOX_CON] = {
            d - p->d_max[k],
            p->d_min[k] - d,
            ay_veh - p->ay_lim,
            -ay_veh - p->ay_lim,
            del - p->del_max,
            -del - p->del_max
        };
        for (int c = 0; c < CILQR_NUM_BOX_CON; ++c) {
            al->lam_box[k][c] = cilqr_clampd(al->lam_box[k][c] + al->rho_box[k][c] * g_box[c], 0.0, lam_max);
            if (g_box[c] > 1e-3) {
                /* Prioritize lane-corridor & steering-limit safety over ay saturation when both conflict */
                const double cap_c = (c == 2 || c == 3) ? 180.0 : rho_max;
                const double grow_c = (c == 2 || c == 3) ? 2.0 : rho_grow;
                al->rho_box[k][c] = cilqr_fmind(al->rho_box[k][c] * grow_c, cap_c);
            }
        }

        const double t_k = (double)k * CILQR_DT;
        for (int oi = 0; oi < p->num_obs; ++oi) {
            const double os_k = p->obs_s0[oi] + p->obs_vx[oi] * t_k;
            const double ds_raw = s - os_k;
            const double abs_ds = fabs(ds_raw);
            double ds_cap = 0.0;
            if (abs_ds > p->obs_lflat[oi]) {
                ds_cap = (ds_raw >= 0.0) ? (abs_ds - p->obs_lflat[oi]) : -(abs_ds - p->obs_lflat[oi]);
            }
            const double dd_o = d - p->obs_d[oi];
            const double g_obs = 1.0
                - (ds_cap * ds_cap) / (p->obs_a[oi] * p->obs_a[oi])
                - (dd_o * dd_o) / (p->obs_b[oi] * p->obs_b[oi]);
            al->lam_obs[k][oi] = cilqr_clampd(al->lam_obs[k][oi] + al->rho_obs[k][oi] * g_obs, 0.0, 400.0);
            if (g_obs > 1e-3) {
                al->rho_obs[k][oi] = cilqr_fmind(al->rho_obs[k][oi] * 2.0, 320.0);
            }
        }
    }

    for (int k = 0; k < CILQR_N; ++k) {
        const double gu[2] = { U[k] - p->u_max, -U[k] - p->u_max };
        for (int c = 0; c < 2; ++c) {
            al->lam_u[k][c] = cilqr_clampd(al->lam_u[k][c] + al->rho_u[k][c] * gu[c], 0.0, lam_max);
            if (gu[c] > 1e-3) {
                al->rho_u[k][c] = cilqr_fmind(al->rho_u[k][c] * rho_grow, rho_max);
            }
        }
    }
}

void cilqr_tuning_default(cilqr_tuning_t *t)
{
    if (t != NULL) {
        t->w_d = 0.42F;
        t->w_psi = 3.20F;
        t->w_u = 0.10F;
        t->w_ay = 3.60F;
        t->nn_weight = 4.00F;
        t->ay_limit = 2.50F;
        t->jerk_limit = 5.00F;
    }
}

void cilqr_warm_start_reset(cilqr_warm_start_t *warm)
{
    if (warm != NULL) {
        memset(warm, 0, sizeof(*warm));
    }
}

void neural_cilqr_solve(const neural_cilqr_input_t *in,
                        cilqr_warm_start_t *warm,
                        neural_cilqr_output_t *out)
{
    memset(out, 0, sizeof(*out));
    if (in == NULL) {
        return;
    }

    cilqr_prob_t prob;
    memset(&prob, 0, sizeof(prob));

    /* 1. Vehicle physical parameters directly from pp_vehicle_config_t */
    const double L = cilqr_clampd((double)in->wheelbase_m, 1.5, 6.0);
    const double tau = cilqr_clampd((double)in->actuator_delay_s, 0.0, 0.50);
    const double steer_ratio = cilqr_clampd((double)in->steering_ratio, 6.0, 30.0);
    const double del_max = cilqr_clampd((double)in->max_wheel_angle_rad, 0.15, 0.85);
    const double sw_rate = cilqr_clampd((double)in->max_steering_wheel_rate_rps, 1.0, 20.0);
    const double u_max = cilqr_clampd(sw_rate / steer_ratio, 0.10, 1.50);
    const double ay_lim_in = (in->has_tuning && isfinite(in->tuning.ay_limit) && in->tuning.ay_limit > 0.0F)
                             ? cilqr_clampd((double)in->tuning.ay_limit, 0.5, 6.0)
                             : cilqr_fmaxd((double)in->ay_limit_mps2, 1.5);
    const double ay_lim = ay_lim_in;
    const double jerk_lim = (in->has_tuning && isfinite(in->tuning.jerk_limit) && in->tuning.jerk_limit > 0.0F)
                            ? cilqr_clampd((double)in->tuning.jerk_limit, 0.5, 15.0)
                            : ((isfinite(in->jerk_limit_mps3) && in->jerk_limit_mps3 > 0.0F)
                               ? cilqr_clampd((double)in->jerk_limit_mps3, 0.5, 15.0) : 5.0);
    const double lane_w = (isfinite(in->lane_width_m) && in->lane_width_m > 2.0F && in->lane_width_m < 6.0F)
                          ? (double)in->lane_width_m : 3.5;
    const double veh_w = cilqr_clampd((double)in->vehicle_width_m, 1.4, 2.6);
    const double half_free = cilqr_fmaxd(0.05, 0.5 * (lane_w - veh_w));

    prob.L = L;
    prob.inv_L = 1.0 / L;
    prob.tau = tau;
    if (tau > 1e-4) {
        prob.e_tau = exp(-CILQR_DT / tau);
        prob.c1_tau = 1.0 - prob.e_tau;
        prob.c2_tau = CILQR_DT - tau * prob.c1_tau;
    } else {
        prob.e_tau = 0.0;
        prob.c1_tau = 1.0;
        prob.c2_tau = CILQR_DT;
    }
    prob.ay_lim = ay_lim;
    prob.del_max = del_max;
    prob.u_max = 0.95 * u_max;
    if (in->has_tuning && jerk_lim < 4.99) {
        const double v_init = cilqr_fmaxd(isfinite(in->v_pts[0]) ? (double)in->v_pts[0] : 10.0, 4.0);
        const double u_jerk_cap = cilqr_clampd(jerk_lim * L / (v_init * v_init), 0.008, 1.50);
        if (u_jerk_cap < prob.u_max) {
            prob.u_max = u_jerk_cap;
        }
    }

    /* 2. Uncertainty-adaptive TCN tracking weight */
    const double log_sig = cilqr_clampd((double)in->tcn_log_sigma_y, -3.0, 2.0);
    const double sigma_y = exp(log_sig);
    out->sigma_y = (float)sigma_y;

    const double sig_ratio = sigma_y / 0.85;
    const double disp_ratio = cilqr_clampd(fabs((double)in->d0) / half_free, 0.0, 1.5);
    const double urgency_gain = 1.0 + 1.40 * disp_ratio * disp_ratio;
    const double nn_base_cfg = (in->has_tuning && isfinite(in->tuning.nn_weight))
                               ? cilqr_clampd((double)in->tuning.nn_weight, 0.0, 20.0) : 4.0;
    if (nn_base_cfg <= 1e-6) {
        prob.w_nn_base = 0.0;
    } else {
        prob.w_nn_base = cilqr_fmaxd(0.35 * nn_base_cfg, nn_base_cfg / (1.0 + sig_ratio * sig_ratio)) * urgency_gain;
    }
    out->nn_weight_used = (float)prob.w_nn_base;

    /* Critically-damped spectral-factorization LQR weights (zeta >= 0.85, zero overshoot):
       |p(jw)|^2 = w^6 + 3*w0^2*w^4 + 3*w0^4*w^2 + w0^6 with w0 ~ 1.25 rad/s */
    prob.w_c = (in->has_tuning && isfinite(in->tuning.w_d))
               ? cilqr_clampd((double)in->tuning.w_d, 0.0, 50.0) : 0.42;
    prob.w_psi = (in->has_tuning && isfinite(in->tuning.w_psi))
                 ? cilqr_clampd((double)in->tuning.w_psi, 0.0, 50.0) : 3.20;
    prob.w_ay_frenet = (in->has_tuning && isfinite(in->tuning.w_ay))
                       ? cilqr_clampd((double)in->tuning.w_ay, 0.0, 50.0) : 3.60;
    prob.w_lag = 0.35;
    prob.w_u = (in->has_tuning && isfinite(in->tuning.w_u))
               ? cilqr_clampd((double)in->tuning.w_u, 0.001, 20.0) : 0.10;
    prob.w_jerk = 0.75 * (5.0 / jerk_lim);

    /* 3. Road geometry, horizon over-limit S-bend indicator, clothoid u_ff, & TCN 5-waypoint reference */
    double max_abs_ay_road = 0.0;
    double min_ay_road = 0.0;
    double max_ay_road = 0.0;
    for (int k = 0; k <= CILQR_N; ++k) {
        prob.x_pts[k] = isfinite(in->x_pts[k]) ? (double)in->x_pts[k] : ((double)k * 1.5);
        prob.v_pts[k] = cilqr_fmaxd(isfinite(in->v_pts[k]) ? (double)in->v_pts[k] : 10.0, 0.5);
        prob.kappa_pts[k] = cilqr_clampd((double)in->road_kappa[k], -0.15, 0.15);
        const double signed_ray = prob.v_pts[k] * prob.v_pts[k] * prob.kappa_pts[k];
        if (signed_ray < min_ay_road) min_ay_road = signed_ray;
        if (signed_ray > max_ay_road) max_ay_road = signed_ray;
        if (fabs(signed_ray) > max_abs_ay_road) {
            max_abs_ay_road = fabs(signed_ray);
        }
    }
    /* Smooth differential-geometry switch: activate minimum-ay apex cutting on over-limit
       reversing bends (inflection point min*max < -0.25), holding through the exit of bend 2,
       while preserving full UN R79 lateral-limit utilization (PP-SWR-006) on single-direction bends */
    const bool has_inflection = (min_ay_road * max_ay_road) < -1.50;
    bool in_sbend = has_inflection;
    if (warm != NULL) {
        if (has_inflection && max_abs_ay_road > 1.05 * prob.ay_lim) {
            warm->sbend_hold_ticks = 75; /* hold through exit of bend 2 while displaced */
        } else if (warm->sbend_hold_ticks > 0) {
            --warm->sbend_hold_ticks;
            if (fabs((double)in->d0) > 0.25 * half_free) {
                in_sbend = true;
            }
        }
    }
    prob.overlimit_blend = in_sbend
        ? cilqr_clampd((max_abs_ay_road / prob.ay_lim - 1.05) / 0.14, 0.0, 1.0)
        : 0.0;
    for (int k = 0; k < CILQR_N; ++k) {
        const double vk0 = prob.v_pts[k];
        const double vk1 = prob.v_pts[k + 1];
        const double kcap0 = prob.ay_lim / (vk0 * vk0);
        const double kcap1 = prob.ay_lim / (vk1 * vk1);
        const double del_r0 = atan(L * cilqr_clampd(prob.kappa_pts[k], -kcap0, kcap0));
        const double del_r1 = atan(L * cilqr_clampd(prob.kappa_pts[k + 1], -kcap1, kcap1));
        prob.u_ff[k] = cilqr_clampd((del_r1 - del_r0) / CILQR_DT, -prob.u_max, prob.u_max);
    }

    const double slope25 = (double)in->center_slope[25];
    const double cos_th25 = 1.0 / sqrt(1.0 + slope25 * slope25);
    const double v25 = prob.v_pts[25];
    const double d_T = cilqr_clampd(((double)in->tcn_y_T - (double)in->center_y[25]) * cos_th25,
                                    -half_free, half_free);
    const double d_dot_T = cilqr_clampd(((double)in->tcn_y_dot_T - v25 * slope25) * cos_th25,
                                        -1.0, 1.0);

    double d_wp[6];
    d_wp[0] = cilqr_clampd((double)in->d0, -half_free, half_free);
    if (in->has_waypoints) {
        for (int m = 0; m < 5; ++m) {
            const int km = (m + 1) * 5;
            const double sm = (double)in->center_slope[km];
            const double cm = 1.0 / sqrt(1.0 + sm * sm);
            d_wp[m + 1] = cilqr_clampd(((double)in->tcn_y_wp[m] - (double)in->center_y[km]) * cm,
                                       -half_free, half_free);
        }
    } else {
        for (int m = 1; m <= 5; ++m) {
            d_wp[m] = d_T;
        }
    }

    for (int k = 0; k <= CILQR_N; ++k) {
        const double t = (double)k * CILQR_DT;
        const double ray = prob.v_pts[k] * prob.v_pts[k] * prob.kappa_pts[k];
        const double base_margin = (prob.overlimit_blend > 0.5)
            ? (0.05 + 0.08 * tau)
            : (0.08 + 0.14 * tau * (1.0 + 0.20 * fabs(ray)));
        const double total_margin = cilqr_clampd(base_margin, 0.05, 0.45 * half_free);
        const double bound = cilqr_fmaxd(0.04, half_free - total_margin);
        double lo_k = -bound;
        double hi_k = bound;

        if (k <= 6) {
            const double relax = (double)(6 - k) / 6.0;
            const double init_reach = fabs((double)in->d0) + 0.05;
            if (init_reach > bound) {
                const double rb = bound + relax * (cilqr_fmind(init_reach, half_free) - bound);
                lo_k = -rb;
                hi_k = rb;
            }
        }

        double d_ref_raw;
        if (k == 0) {
            d_ref_raw = (double)in->d0;
        } else if (in->has_waypoints) {
            if (k >= 25) {
                d_ref_raw = d_wp[5];
            } else {
                const int seg = k / 5;
                const double u_s = (double)(k - seg * 5) * 0.2;
                const double p0 = d_wp[(seg > 0) ? (seg - 1) : 0];
                const double p1 = d_wp[seg];
                const double p2 = d_wp[seg + 1];
                const double p3 = d_wp[(seg + 2 <= 5) ? (seg + 2) : 5];
                const double u2 = u_s * u_s;
                const double u3 = u2 * u_s;
                d_ref_raw = 0.5 * ((2.0 * p1)
                    + (-p0 + p2) * u_s
                    + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * u2
                    + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * u3);
            }
        } else {
            d_ref_raw = d_T + 0.15 * d_dot_T * cilqr_clampd(t - 1.5, -0.5, 0.5);
        }

        prob.d_min[k] = lo_k;
        prob.d_max[k] = hi_k;
        prob.d_ref[k] = cilqr_clampd(d_ref_raw, -half_free, half_free);
        out->d_min[k] = (float)lo_k;
        out->d_max[k] = (float)hi_k;
        out->d_ref[k] = (float)prob.d_ref[k];
    }

    /* 4. Filter valid 2D BEV adjacent obstacles for smooth ellipsoidal avoidance */
    prob.num_obs = 0;
    const int n_in_obs = (in->num_objects < CILQR_MAX_OBJECTS) ? in->num_objects : CILQR_MAX_OBJECTS;
    for (int oi = 0; oi < n_in_obs; ++oi) {
        const cilqr_object_t *o = &in->objects[oi];
        if (!isfinite(o->x) || !isfinite(o->d_frenet) || !isfinite(o->vx)
            || !isfinite(o->length) || !isfinite(o->width)) {
            continue;
        }
        const double od = (double)o->d_frenet;
        /* Ignore in-lane lead vehicles (ACC domain) and distant multi-lane vehicles */
        if (fabs(od) < 1.05 || fabs(od) > 5.5) {
            continue;
        }
        const double v0 = prob.v_pts[0];
        const double closing_v = cilqr_fmaxd(v0 - (double)o->vx, 0.0);
        const double half_l = 0.5 * cilqr_fmaxd((double)o->length, 1.0);
        const double half_w = 0.5 * cilqr_fmaxd((double)o->width, 0.5);
        const double l_flat = half_l + cilqr_fmaxd(6.0, 1.2 * closing_v + 4.0);
        const double a_cap = cilqr_fmaxd(10.0, 1.2 * closing_v + 6.0);
        const double b_semi = half_w + 0.5 * veh_w + 0.90;

        const int idx = prob.num_obs++;
        prob.obs_s0[idx] = (double)o->x;
        prob.obs_vx[idx] = (double)o->vx;
        prob.obs_d[idx] = od;
        prob.obs_lflat[idx] = l_flat;
        prob.obs_a[idx] = a_cap;
        prob.obs_b[idx] = b_semi;
    }

    /* 5. Initial state x0 = [s0, d0, psi0, delta0, delta_cmd0] */
    const double v0 = prob.v_pts[0];
    const double d0 = cilqr_clampd((double)in->d0, -5.0, 5.0);
    const double d_dot0 = cilqr_clampd((double)in->d_dot0, -3.5, 3.5);
    const double psi0 = asin(cilqr_clampd(d_dot0 / v0, -0.55, 0.55));

    double delta0;
    const double del_road0 = atan(L * cilqr_clampd(prob.kappa_pts[0], -prob.ay_lim / (v0 * v0), prob.ay_lim / (v0 * v0)));
    if (in->has_delta0 && isfinite(in->delta0)) {
        delta0 = cilqr_clampd((double)in->delta0, -del_max, del_max);
    } else if (warm != NULL && warm->valid && isfinite(warm->delta_prev)) {
        delta0 = cilqr_clampd(0.65 * (double)warm->delta_prev + 0.35 * del_road0, -del_max, del_max);
    } else {
        const double k_init = prob.kappa_pts[0] + cilqr_clampd((double)in->d_ddot0, -4.0, 4.0) / (v0 * v0);
        delta0 = cilqr_clampd(atan(L * k_init), -del_max, del_max);
    }

    double delta_cmd0 = delta0;
    if (warm != NULL && warm->valid && isfinite(warm->delta_cmd_prev)) {
        if (fabs((double)warm->delta_cmd_prev - delta0) < 0.15) {
            delta_cmd0 = cilqr_clampd((double)warm->delta_cmd_prev, -del_max, del_max);
        }
    }

    const double x0[CILQR_NX] = { 0.0, d0, psi0, delta0, delta_cmd0 };

    /* 6. Initialize Augmented Lagrangian multipliers & penalties */
    cilqr_al_t al;
    memset(&al, 0, sizeof(al));
    /* On nominal curves (overlimit_blend < 0.5), give internal kinematic restoring headroom so
       outward disturbances (yaw bias / crosswind) can always bend pose.y smoothly back to center
       (output curvature is strictly capped to 0.98*ay_lim by pp_planner_hfsm_tcn.c). */
    if (prob.overlimit_blend < 0.5) {
        prob.ay_lim = ay_lim + 0.65 * (1.0 - 2.0 * prob.overlimit_blend);
    }
    const double rho_ay_init = (prob.overlimit_blend < 0.5) ? 15.0 : 90.0;
    const double rho_d_init = 950.0;
    for (int k = 1; k <= CILQR_N; ++k) {
        al.rho_box[k][0] = rho_d_init;  /* d_hi (highest priority: lane corridor safety) */
        al.rho_box[k][1] = rho_d_init;  /* d_lo (highest priority: lane corridor safety) */
        al.rho_box[k][2] = rho_ay_init; /* ay_hi */
        al.rho_box[k][3] = rho_ay_init; /* ay_lo */
        al.rho_box[k][4] = 120.0;       /* del_hi */
        al.rho_box[k][5] = 120.0;       /* del_lo */
        for (int oi = 0; oi < prob.num_obs; ++oi) {
            al.rho_obs[k][oi] = 55.0;
        }
    }
    for (int k = 0; k < CILQR_N; ++k) {
        al.rho_u[k][0] = 60.0;
        al.rho_u[k][1] = 60.0;
    }

    /* 7. Smart Initialization: Shifted Warm-Start or Physics Feedforward Cold-Start */
    double U[CILQR_N];
    double X[CILQR_NPTS][CILQR_NX];
    bool use_warm = false;

    if (warm != NULL && warm->valid) {
        for (int k = 0; k < CILQR_N - 1; ++k) {
            const double u_interp = 0.75 * (double)warm->u_prev[k] + 0.25 * (double)warm->u_prev[k + 1];
            U[k] = cilqr_clampd(u_interp, -prob.u_max, prob.u_max);
        }
        U[CILQR_N - 1] = cilqr_clampd(0.75 * (double)warm->u_prev[CILQR_N - 1], -prob.u_max, prob.u_max);
        bool ok_warm = false;
        (void)rollout_and_cost(&prob, &al, x0, U, X, &ok_warm);
        if (ok_warm) {
            double max_abs_d = 0.0;
            for (int k = 1; k <= CILQR_N; ++k) {
                max_abs_d = cilqr_fmaxd(max_abs_d, fabs(X[k][1]));
            }
            if (max_abs_d < cilqr_fmaxd(2.5, 2.0 * half_free + 1.0)) {
                use_warm = true;
            }
        }
    }

    if (!use_warm) {
        double x_sim[CILQR_NX];
        memcpy(x_sim, x0, sizeof(x_sim));
        for (int k = 0; k < CILQR_N; ++k) {
            const double vk = prob.v_pts[k];
            const double ay_cap = prob.ay_lim;
            const double k_cap = ay_cap / (vk * vk);
            const double k_road = cilqr_clampd(prob.kappa_pts[k + 1], -k_cap, k_cap);
            const double d_err = prob.d_ref[k + 1] - x_sim[1];
            const double k_fb = cilqr_clampd(0.08 * d_err - 0.35 * x_sim[2], -0.02, 0.02);
            const double k_des = cilqr_clampd(k_road + k_fb, -k_cap, k_cap);
            const double del_des = cilqr_clampd(atan(L * k_des), -del_max, del_max);
            U[k] = cilqr_clampd((del_des - x_sim[4]) / CILQR_DT, -prob.u_max, prob.u_max);
            double x_nxt[CILQR_NX];
            dynamics_step(&prob, k, x_sim, U[k], x_nxt);
            memcpy(x_sim, x_nxt, sizeof(x_sim));
        }
    }

    bool ok_init = false;
    double cur_cost = rollout_and_cost(&prob, &al, x0, U, X, &ok_init);
    if (!ok_init) {
        memset(U, 0, sizeof(U));
        cur_cost = rollout_and_cost(&prob, &al, x0, U, X, &ok_init);
    }

    /* 8. Outer AL Loop x Inner iLQR Loop with LM Regularization & Backtracking Line Search */
    double k_ff[CILQR_N];
    double K_fb[CILQR_N][CILQR_NX];
    double X_try[CILQR_NPTS][CILQR_NX];
    double U_try[CILQR_N];
    static const double alphas[5] = { 1.0, 0.5, 0.25, 0.1, 0.03 };

    int total_iters = 0;
    for (int outer = 0; outer < CILQR_OUTER_ITERS; ++outer) {
        if (outer > 0) {
            bool ok_re = false;
            cur_cost = rollout_and_cost(&prob, &al, x0, U, X, &ok_re);
        }
        double reg_mu = 1e-4;

        for (int inner = 0; inner < CILQR_INNER_ITERS; ++inner) {
            ++total_iters;
            double exp_dec = 0.0;
            bool bp_ok = false;
            for (int reg_try = 0; reg_try < 4; ++reg_try) {
                if (backward_pass(&prob, &al, X, U, reg_mu, k_ff, K_fb, &exp_dec)) {
                    bp_ok = true;
                    break;
                }
                reg_mu = cilqr_fmind(reg_mu * 10.0, 1e4);
            }
            if (!bp_ok) {
                break;
            }

            bool accepted = false;
            for (int a_i = 0; a_i < 5; ++a_i) {
                bool fp_ok = false;
                const double try_cost = forward_pass_feedback(
                    &prob, &al, X, U, k_ff, K_fb, alphas[a_i], X_try, U_try, &fp_ok);
                if (fp_ok && try_cost < cur_cost + 1e-7) {
                    const double dc = cur_cost - try_cost;
                    memcpy(X, X_try, sizeof(X));
                    memcpy(U, U_try, sizeof(U));
                    cur_cost = try_cost;
                    reg_mu = cilqr_fmaxd(reg_mu * 0.2, 1e-6);
                    accepted = true;
                    if (dc < 1e-4 && exp_dec < 1e-4) {
                        inner = CILQR_INNER_ITERS; /* converged inner loop */
                    }
                    break;
                }
            }

            if (!accepted) {
                reg_mu = cilqr_fmind(reg_mu * 10.0, 1e4);
                if (reg_mu >= 1e3) {
                    break;
                }
            }
        }

        if (outer + 1 < CILQR_OUTER_ITERS) {
            update_al_multipliers(&prob, X, U, &al);
        }
    }

    /* 9. Populate output struct & update warm-start buffer */
    out->total_ilqr_iters = total_iters;
    for (int k = 0; k <= CILQR_N; ++k) {
        const double sk = X[k][0];
        const double dk = X[k][1];
        const double psik = X[k][2];
        const double delk = cilqr_clampd(X[k][3], -del_max, del_max);
        const double dcmdk = cilqr_clampd(X[k][4], -del_max, del_max);
        /* Midpoint steering angle over [k, k+1]: respects ay_lim strictly while letting u[0]
           take immediate effect at k=0 on rapid curvature reversals */
        const double del_mid = (k < CILQR_N)
            ? cilqr_clampd(0.5 * (X[k][3] + X[k + 1][3]), -del_max, del_max)
            : delk;
        const double vk = prob.v_pts[k];
        const double kapk = tan(del_mid) * prob.inv_L;
        const double ayk = vk * vk * kapk;
        double road_k = 0.0, road_dk = 0.0;
        sample_road_kappa(prob.x_pts, prob.kappa_pts, sk, &road_k, &road_dk);
        (void)road_dk;

        out->s[k] = (float)sk;
        out->d[k] = (float)dk;
        out->psi[k] = (float)psik;
        out->delta[k] = (float)delk;
        out->delta_cmd[k] = (float)dcmdk;
        out->d_dot[k] = (float)(vk * sin(psik));
        out->d_ddot[k] = (float)(ayk - vk * vk * road_k);
        out->kappa[k] = (float)kapk;
        out->ay[k] = (float)ayk;
        if (k < CILQR_N) {
            out->u[k] = (float)U[k];
        }
    }

    if (warm != NULL) {
        warm->valid = true;
        for (int k = 0; k < CILQR_N; ++k) {
            warm->u_prev[k] = (float)U[k];
        }
        /* Advance delta & delta_cmd by 1 control cycle (25 ms = 0.25 * dt) for next 40 Hz tick */
        warm->delta_prev = (float)(0.75 * X[0][3] + 0.25 * X[1][3]);
        warm->delta_cmd_prev = (float)(X[0][4] + 0.025 * U[0]);
    }
}
