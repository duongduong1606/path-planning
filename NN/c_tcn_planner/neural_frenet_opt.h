#ifndef NEURAL_FRENET_OPT_H
#define NEURAL_FRENET_OPT_H

#include <stdbool.h>

#define NFO_HORIZON_STEPS 30
#define NFO_NUM_POINTS    (NFO_HORIZON_STEPS + 1)

typedef struct {
    /* Initial Frenet state at t = 0 */
    float d0;
    float d_dot0;
    float d_ddot0;

    /* TCN 4-output terminal prediction [y_T, y_dot_T, y_ddot_T, log_sigma_y] */
    float tcn_y_T;
    float tcn_y_dot_T;
    float tcn_y_ddot_T;
    float tcn_log_sigma_y;

    /* Optional 5-waypoint multi-horizon neural predictions [y(0.5), y(1.0), y(1.5), y(2.0), y(2.5)] */
    bool has_waypoints;
    float tcn_y_wp[5];

    /* Vehicle physical parameters from pp_vehicle_config_t */
    float vehicle_width_m;
    float actuator_delay_s;
    float wheelbase_m;
    float ay_limit_mps2;
    float jerk_limit_mps3;

    /* Road geometry sampled along the 31 trajectory points (t = 0.0 .. 3.0 s) */
    float lane_width_m;
    float obj_d_min;      /* geometric obstacle lower bound (-10 if unconstrained) */
    float obj_d_max;      /* geometric obstacle upper bound (+10 if unconstrained) */
    float x_pts[NFO_NUM_POINTS];
    float v_pts[NFO_NUM_POINTS];
    float center_y[NFO_NUM_POINTS];
    float center_slope[NFO_NUM_POINTS];
    float road_kappa[NFO_NUM_POINTS];
} neural_frenet_input_t;

typedef struct {
    float d[NFO_NUM_POINTS];
    float d_dot[NFO_NUM_POINTS];
    float d_ddot[NFO_NUM_POINTS];
    float d_ref[NFO_NUM_POINTS];
    float d_min[NFO_NUM_POINTS];
    float d_max[NFO_NUM_POINTS];
    float nn_weight_used;
    float sigma_y;
} neural_frenet_output_t;

/* Solve the strongly convex vehicle-aware Frenet trajectory QP (pure C11, zero malloc). */
void neural_frenet_solve(const neural_frenet_input_t *in, neural_frenet_output_t *out);

#endif /* NEURAL_FRENET_OPT_H */
