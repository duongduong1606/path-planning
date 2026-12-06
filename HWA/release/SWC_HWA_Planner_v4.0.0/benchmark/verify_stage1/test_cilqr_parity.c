#include <math.h>
#include <stdio.h>
#include <string.h>
#include "neural_cilqr_opt.h"
void solve_fp64(const neural_cilqr_input_t *in, cilqr_warm_start_t *w, neural_cilqr_output_t *out);
void solve_fp32(const neural_cilqr_input_t *in, cilqr_warm_start_t *w, neural_cilqr_output_t *out);
int main(void) {
    neural_cilqr_input_t in; memset(&in, 0, sizeof(in));
    in.d0 = 0.45f; in.d_dot0 = 0.35f; in.delta0 = 0.01f; in.has_delta0 = true;
    in.tcn_y_T = -0.25f; in.tcn_log_sigma_y = -2.0f; in.has_waypoints = true;
    for (int w = 0; w < 5; ++w) in.tcn_y_wp[w] = in.d0 * (1.0f - 0.2f * (float)(w + 1));
    in.vehicle_width_m = 2.05f; in.actuator_delay_s = 0.08f; in.wheelbase_m = 2.85f;
    in.steering_ratio = 15.0f; in.max_wheel_angle_rad = 0.55f; in.max_steering_wheel_rate_rps = 6.0f;
    in.ay_limit_mps2 = 3.0f; in.jerk_limit_mps3 = 3.0f; in.lane_width_m = 3.1f;
    for (int k = 0; k < CILQR_NUM_POINTS; ++k) {
        in.x_pts[k] = 3.0f * (float)k; in.v_pts[k] = 30.0f;
        in.center_y[k] = 0.5f * 0.0044f * in.x_pts[k] * in.x_pts[k];
        in.center_slope[k] = 0.0044f * in.x_pts[k]; in.road_kappa[k] = 0.0044f;
    }
    in.num_objects = 2;
    in.objects[0] = (cilqr_object_t){18.0f, 2.55f, 28.0f, 11.0f, 2.5f};
    in.objects[1] = (cilqr_object_t){24.0f, -2.75f, 31.0f, 4.8f, 2.0f};
    cilqr_warm_start_t w64, w32; cilqr_warm_start_reset(&w64); cilqr_warm_start_reset(&w32);
    neural_cilqr_output_t o64, o32;
    solve_fp64(&in, &w64, &o64);
    solve_fp32(&in, &w32, &o32);
    double max_d = 0.0, max_k = 0.0;
    for (int k = 0; k < CILQR_NUM_POINTS; ++k) {
        double dd = fabs((double)o64.d[k] - (double)o32.d[k]);
        double dk = fabs((double)o64.kappa[k] - (double)o32.kappa[k]);
        if (dd > max_d) max_d = dd;
        if (dk > max_k) max_k = dk;
    }
    printf("CILQR Stress Parity: iters(FP64=%d, FP32=%d) | max|d64-d32|=%.3e m | max|k64-k32|=%.3e 1/m\n",
           o64.total_ilqr_iters, o32.total_ilqr_iters, max_d, max_k);
    return 0;
}
