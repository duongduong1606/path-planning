#ifndef TCN_V2_INFERENCE_H
#define TCN_V2_INFERENCE_H

#include <stdbool.h>
#include <stdint.h>

#include "tcn_v2_weights.h"

/* Output indices (20 floats total, matching nn_v2/model.py):
 *   0..2  : d_center_true [m], v_lat_true [m/s], psi_lane_true [rad]
 *   3..5  : log_sigma[3]
 *   6..10 : clean_center_y [m] at x = [0, 10, 20, 35, 50] m
 *   11    : clean_lane_width [m]
 *   12..13: safe_d_min [m], safe_d_max [m]
 *   14    : yaw_bias_est [rad/s]
 *   15..19: fault_logits[5]: outward_edge_jump, width_anomaly, lane_loss, ghost_snap, ramp_split_or_toll
 */

typedef struct {
    float ring[TCN_V2_HISTORY_STEPS][TCN_V2_NUM_FEATURES]; /* 80 * 31 * 4 = 9,920 bytes */
    uint32_t head;
    uint32_t count;
    uint32_t step_counter;
    bool has_pred;
    float last_pred[TCN_V2_NUM_OUTPUTS];
    float last_fault_probs[5];
    double last_lane_update_s;
    bool has_last_lane_update;
} tcn_v2_state_t;

void tcn_v2_reset(tcn_v2_state_t *st);

/* Pure zero-malloc forward pass on unnormalized [80][31] window (oldest->newest) + [12][9] objects. */
void tcn_v2_predict_raw(const float raw_window[TCN_V2_HISTORY_STEPS][TCN_V2_NUM_FEATURES],
                        const float objects[TCN_V2_MAX_OBJECTS][TCN_V2_OBJ_FEATURES],
                        float out[TCN_V2_NUM_OUTPUTS]);

/* Push one 40 Hz observation vector into ring buffer and run inference every `infer_every_n` ticks. */
void tcn_v2_step(tcn_v2_state_t *st,
                 const float feat[TCN_V2_NUM_FEATURES],
                 const float objects[TCN_V2_MAX_OBJECTS][TCN_V2_OBJ_FEATURES],
                 uint32_t infer_every_n,
                 float out[TCN_V2_NUM_OUTPUTS]);

#endif /* TCN_V2_INFERENCE_H */
