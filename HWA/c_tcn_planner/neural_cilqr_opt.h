#ifndef NEURAL_CILQR_OPT_H
#define NEURAL_CILQR_OPT_H

#include <stdbool.h>

#define CILQR_HORIZON_STEPS 30
#define CILQR_NUM_POINTS    (CILQR_HORIZON_STEPS + 1)
#define CILQR_STATE_DIM     5
#define CILQR_MAX_OBJECTS   8

typedef struct {
    float x;        /* longitudinal center [m] in ego frame at t=0 */
    float d_frenet; /* exact Frenet lateral offset [m] relative to road centerline at x */
    float vx;       /* longitudinal velocity [m/s] (absolute, ego-aligned) */
    float length;   /* bounding-box length [m] */
    float width;    /* bounding-box width [m] */
} cilqr_object_t;

typedef struct {
    bool valid;
    float u_prev[CILQR_HORIZON_STEPS];
    float delta_prev;
    float delta_cmd_prev;
    int sbend_hold_ticks;
} cilqr_warm_start_t;

typedef struct {
    float w_d;         /* centerline tracking weight (default 0.42) */
    float w_psi;       /* heading alignment weight (default 3.20) */
    float w_u;         /* steering rate / smoothness weight (default 0.10) */
    float w_ay;        /* Frenet lateral acceleration weight (default 3.60) */
    float nn_weight;   /* neural reference trust weight (default 4.00, 0 = off) */
    float ay_limit;    /* lateral acceleration limit [m/s^2] (default 2.50) */
    float jerk_limit;  /* lateral jerk limit [m/s^3] (default 5.00) */
} cilqr_tuning_t;

typedef struct {
    /* Initial Frenet & steering state at t = 0 */
    float d0;
    float d_dot0;
    float d_ddot0;
    float delta0;
    bool has_delta0;

    /* TCN 4-output terminal prediction [y_T, y_dot_T, y_ddot_T, log_sigma_y] */
    float tcn_y_T;
    float tcn_y_dot_T;
    float tcn_y_ddot_T;
    float tcn_log_sigma_y;

    /* Optional 5-waypoint multi-horizon neural predictions [y(0.5)..y(2.5)] */
    bool has_waypoints;
    float tcn_y_wp[5];

    /* Vehicle physical parameters directly from pp_vehicle_config_t */
    float vehicle_width_m;
    float actuator_delay_s;
    float wheelbase_m;
    float steering_ratio;
    float max_wheel_angle_rad;
    float max_steering_wheel_rate_rps;
    float ay_limit_mps2;
    float jerk_limit_mps3;

    /* Road geometry sampled along the 31 trajectory points (t = 0.0 .. 3.0 s) */
    float lane_width_m;
    float x_pts[CILQR_NUM_POINTS];
    float v_pts[CILQR_NUM_POINTS];
    float center_y[CILQR_NUM_POINTS];
    float center_slope[CILQR_NUM_POINTS];
    float road_kappa[CILQR_NUM_POINTS];

    /* 2D BEV surrounding objects in Frenet coordinates */
    int num_objects;
    cilqr_object_t objects[CILQR_MAX_OBJECTS];

    /* Optional runtime AL-CILQR tuning override */
    bool has_tuning;
    cilqr_tuning_t tuning;
} neural_cilqr_input_t;

typedef struct {
    /* Optimal nonlinear state & control trajectories */
    float s[CILQR_NUM_POINTS];
    float d[CILQR_NUM_POINTS];
    float psi[CILQR_NUM_POINTS];
    float delta[CILQR_NUM_POINTS];
    float delta_cmd[CILQR_NUM_POINTS];
    float u[CILQR_HORIZON_STEPS];

    /* Derived Frenet & kinematic trajectory outputs */
    float d_dot[CILQR_NUM_POINTS];
    float d_ddot[CILQR_NUM_POINTS];
    float kappa[CILQR_NUM_POINTS];
    float ay[CILQR_NUM_POINTS];

    /* Reference and corridor diagnostics */
    float d_ref[CILQR_NUM_POINTS];
    float d_min[CILQR_NUM_POINTS];
    float d_max[CILQR_NUM_POINTS];
    float nn_weight_used;
    float sigma_y;
    int total_ilqr_iters;
} neural_cilqr_output_t;

/* Initialize AL-CILQR tuning struct to production defaults. */
void cilqr_tuning_default(cilqr_tuning_t *t);

/* Reset warm-start buffer (zero malloc, deterministic). */
void cilqr_warm_start_reset(cilqr_warm_start_t *warm);

/* Solve nonlinear Constrained iLQR (AL-iLQR) with 5D Frenet+actuator-lag dynamics (pure C11, zero malloc). */
void neural_cilqr_solve(const neural_cilqr_input_t *in,
                        cilqr_warm_start_t *warm,
                        neural_cilqr_output_t *out);

#endif /* NEURAL_CILQR_OPT_H */
