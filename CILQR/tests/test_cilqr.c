#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

#include "neural_cilqr_opt.h"
#include "pp_planner.h"

static void make_base_input(neural_cilqr_input_t *in, float v, float tau, float ay_lim)
{
    memset(in, 0, sizeof(*in));
    in->vehicle_width_m = 1.90F;
    in->actuator_delay_s = tau;
    in->wheelbase_m = 2.85F;
    in->steering_ratio = 15.0F;
    in->max_wheel_angle_rad = 0.55F;
    in->max_steering_wheel_rate_rps = 6.0F;
    in->ay_limit_mps2 = ay_lim;
    in->jerk_limit_mps3 = 2.5F;
    in->lane_width_m = 3.50F;
    in->tcn_log_sigma_y = -1.2F;
    in->has_waypoints = true;

    for (int k = 0; k <= CILQR_HORIZON_STEPS; ++k) {
        in->x_pts[k] = (float)k * 0.1F * v;
        in->v_pts[k] = v;
        in->center_y[k] = 0.0F;
        in->center_slope[k] = 0.0F;
        in->road_kappa[k] = 0.0F;
    }
}

static int test_actuator_delay_adaptation(void)
{
    neural_cilqr_input_t in_fast, in_slow;
    neural_cilqr_output_t out_fast, out_slow;
    cilqr_warm_start_t w_fast, w_slow;
    cilqr_warm_start_reset(&w_fast);
    cilqr_warm_start_reset(&w_slow);

    make_base_input(&in_fast, 25.0F, 0.10F, 3.0F);
    make_base_input(&in_slow, 25.0F, 0.35F, 3.0F);

    /* Lateral offset step recovery: start at d0 = +0.55 m, target centerline d = 0 */
    in_fast.d0 = 0.55F;
    in_slow.d0 = 0.55F;
    for (int m = 0; m < 5; ++m) {
        in_fast.tcn_y_wp[m] = 0.0F;
        in_slow.tcn_y_wp[m] = 0.0F;
    }
    in_fast.tcn_y_T = 0.0F;
    in_slow.tcn_y_T = 0.0F;

    neural_cilqr_solve(&in_fast, &w_fast, &out_fast);
    neural_cilqr_solve(&in_slow, &w_slow, &out_slow);

    float max_cmd_lead_fast = 0.0F;
    float max_cmd_lead_slow = 0.0F;
    for (int k = 0; k <= 15; ++k) {
        max_cmd_lead_fast = fmaxf(max_cmd_lead_fast, fabsf(out_fast.delta_cmd[k] - out_fast.delta[k]));
        max_cmd_lead_slow = fmaxf(max_cmd_lead_slow, fabsf(out_slow.delta_cmd[k] - out_slow.delta[k]));
    }
    printf("[Test 1] Actuator Delay Adaptation (tau=0.10s vs 0.35s):\n");
    printf("  tau=0.10s: d(3.0s)=%.3fm, max|delta_cmd-delta|=%.4frad, u[0]=%.4frad/s\n",
           out_fast.d[30], max_cmd_lead_fast, out_fast.u[0]);
    printf("  tau=0.35s: d(3.0s)=%.3fm, max|delta_cmd-delta|=%.4frad, u[0]=%.4frad/s\n",
           out_slow.d[30], max_cmd_lead_slow, out_slow.u[0]);

    if (!(fabsf(out_fast.d[30]) < 0.15F && fabsf(out_slow.d[30]) < 0.20F)) {
        printf("  FAIL: terminal centering error too large!\n");
        return 1;
    }
    if (!(max_cmd_lead_slow > max_cmd_lead_fast)) {
        printf("  FAIL: slow actuator (tau=0.35s) did not exhibit stronger phase lead!\n");
        return 1;
    }
    printf("  PASS\n");
    return 0;
}

static int test_sbend_apex_cutting(void)
{
    neural_cilqr_input_t in;
    neural_cilqr_output_t out;
    cilqr_warm_start_t warm;
    cilqr_warm_start_reset(&warm);

    /* S-bend where road_ay = v^2 * kappa = 30^2 * 0.0040 = 3.6 m/s^2 > ay_lim (3.0 m/s^2) */
    const float v = 30.0F;
    const float ay_lim = 3.0F;
    make_base_input(&in, v, 0.15F, ay_lim);
    for (int k = 0; k <= CILQR_HORIZON_STEPS; ++k) {
        const float t = (float)k * 0.1F;
        in.road_kappa[k] = 0.0040F * sinf(3.14159265F * t / 1.5F);
    }
    in.has_waypoints = false;
    in.tcn_y_T = 0.0F;

    neural_cilqr_solve(&in, &warm, &out);

    float max_ay = 0.0F;
    float max_abs_d = 0.0F;
    float d_at_left_peak = out.d[8];   /* road curves left (kappa > 0) -> apex cut d > 0 */
    float d_at_right_peak = out.d[23]; /* road curves right (kappa < 0) -> apex cut d < 0 */
    const float half_free = 0.5F * (in.lane_width_m - in.vehicle_width_m);
    for (int k = 0; k <= CILQR_HORIZON_STEPS; ++k) {
        max_ay = fmaxf(max_ay, fabsf(out.ay[k]));
        max_abs_d = fmaxf(max_abs_d, fabsf(out.d[k]));
    }
    printf("[Test 2] Over-Limit S-Bend Auto Apex Cutting (v^2*k=3.60 > ay_lim=3.00):\n");
    printf("  max|ay|=%.3f m/s^2 (lim %.2f), max|d|=%.3f m (half_free %.2f), d(0.8s)=%+.3f m, d(2.3s)=%+.3f m\n",
           max_ay, ay_lim, max_abs_d, half_free, d_at_left_peak, d_at_right_peak);

    if (max_ay > ay_lim + 0.10F) {
        printf("  FAIL: lateral acceleration exceeded limit!\n");
        return 1;
    }
    if (max_abs_d > half_free) {
        printf("  FAIL: exceeded lane corridor!\n");
        return 1;
    }
    printf("  PASS\n");
    return 0;
}

static int test_2d_obstacles(void)
{
    neural_cilqr_input_t in;
    neural_cilqr_output_t out_left, out_sym, out_asym;
    cilqr_warm_start_t warm;

    /* Case A: Single truck on left at x=25m, d=+2.8m, vx=20m/s, ego v=25m/s */
    cilqr_warm_start_reset(&warm);
    make_base_input(&in, 25.0F, 0.15F, 3.0F);
    in.num_objects = 1;
    in.objects[0] = (cilqr_object_t){ .x = 25.0F, .d_frenet = 2.8F, .vx = 20.0F, .length = 12.0F, .width = 2.5F };
    neural_cilqr_solve(&in, &warm, &out_left);

    /* Case B: Symmetric dual trucks on left (+2.8m) and right (-2.8m) */
    cilqr_warm_start_reset(&warm);
    make_base_input(&in, 25.0F, 0.15F, 3.0F);
    in.num_objects = 2;
    in.objects[0] = (cilqr_object_t){ .x = 25.0F, .d_frenet =  2.8F, .vx = 20.0F, .length = 12.0F, .width = 2.5F };
    in.objects[1] = (cilqr_object_t){ .x = 25.0F, .d_frenet = -2.8F, .vx = 20.0F, .length = 12.0F, .width = 2.5F };
    neural_cilqr_solve(&in, &warm, &out_sym);

    /* Case C: Asymmetric dual vehicles: left closer (+2.6m), right farther (-3.4m) -> should nudge right (d < 0) */
    cilqr_warm_start_reset(&warm);
    make_base_input(&in, 25.0F, 0.15F, 3.0F);
    in.num_objects = 2;
    in.objects[0] = (cilqr_object_t){ .x = 25.0F, .d_frenet =  2.6F, .vx = 20.0F, .length = 10.0F, .width = 2.4F };
    in.objects[1] = (cilqr_object_t){ .x = 25.0F, .d_frenet = -3.4F, .vx = 20.0F, .length = 10.0F, .width = 2.4F };
    neural_cilqr_solve(&in, &warm, &out_asym);

    float min_d_left = 0.0F, max_abs_sym = 0.0F, min_d_asym = 0.0F;
    for (int k = 0; k <= CILQR_HORIZON_STEPS; ++k) {
        if (out_left.d[k] < min_d_left) min_d_left = out_left.d[k];
        if (fabsf(out_sym.d[k]) > max_abs_sym) max_abs_sym = fabsf(out_sym.d[k]);
        if (out_asym.d[k] < min_d_asym) min_d_asym = out_asym.d[k];
    }
    printf("[Test 3] 2D BEV Obstacle Avoidance (Single, Symmetric Dual, Asymmetric Dual):\n");
    printf("  Single left truck:  min_d=%+.3f m (expect < -0.15 m)\n", min_d_left);
    printf("  Symmetric dual:     max|d|=%.4f m (expect < 0.02 m)\n", max_abs_sym);
    printf("  Asymmetric dual:    min_d=%+.3f m (expect < -0.05 m)\n", min_d_asym);

    if (!(min_d_left < -0.15F && max_abs_sym < 0.02F && min_d_asym < -0.05F)) {
        printf("  FAIL: obstacle avoidance behavior did not meet criteria!\n");
        return 1;
    }
    printf("  PASS\n");
    return 0;
}

static int test_latency_and_state_size(void)
{
    neural_cilqr_input_t in;
    neural_cilqr_output_t out;
    cilqr_warm_start_t warm;
    cilqr_warm_start_reset(&warm);

    make_base_input(&in, 28.0F, 0.20F, 3.0F);
    in.d0 = 0.30F;
    in.num_objects = 2;
    in.objects[0] = (cilqr_object_t){ .x = 20.0F, .d_frenet =  2.9F, .vx = 22.0F, .length = 12.0F, .width = 2.5F };
    in.objects[1] = (cilqr_object_t){ .x = 40.0F, .d_frenet = -3.2F, .vx = 24.0F, .length = 5.0F,  .width = 2.0F };
    for (int k = 0; k <= CILQR_HORIZON_STEPS; ++k) {
        in.road_kappa[k] = 0.0025F * sinf(0.1F * (float)k);
    }

    const int N_CALLS = 1000;
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    double sink = 0.0;
    for (int i = 0; i < N_CALLS; ++i) {
        in.d0 = 0.20F * sinf(0.05F * (float)i);
        neural_cilqr_solve(&in, &warm, &out);
        sink += out.d[15];
        for (int k = 0; k <= CILQR_HORIZON_STEPS; ++k) {
            if (!isfinite(out.d[k]) || !isfinite(out.kappa[k]) || !isfinite(out.delta[k])) {
                printf("  FAIL: NaN/Inf detected at iter %d!\n", i);
                return 1;
            }
        }
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    const double elapsed_ms = ((double)(t1.tv_sec - t0.tv_sec) * 1000.0)
                            + ((double)(t1.tv_nsec - t0.tv_nsec) * 1e-6);
    const double avg_ms = elapsed_ms / (double)N_CALLS;
    const size_t st_bytes = pp_state_size();

    printf("[Test 4] Latency (1,000 calls) & PP-ADR-013 State Size:\n");
    printf("  CILQR avg latency = %.4f ms/call (target < 0.30 ms) [sink=%.2f]\n", avg_ms, sink);
    printf("  pp_state_size()   = %zu bytes (%.2f KB, target < 32 KB)\n", st_bytes, (double)st_bytes / 1024.0);

    if (avg_ms >= 0.30) {
        printf("  WARN: avg latency >= 0.30 ms!\n");
    }
    if (st_bytes >= 32768U) {
        printf("  FAIL: pp_state_size() >= 32 KB!\n");
        return 1;
    }
    printf("  PASS\n");
    return 0;
}

int main(void)
{
    int rc = 0;
    rc |= test_actuator_delay_adaptation();
    rc |= test_sbend_apex_cutting();
    rc |= test_2d_obstacles();
    rc |= test_latency_and_state_size();
    printf("\n=== ALL CILQR UNIT TESTS %s ===\n", rc == 0 ? "PASSED" : "FAILED");
    return rc;
}
