#ifndef TCN_INFERENCE_H
#define TCN_INFERENCE_H

#include <stdbool.h>
#include <stdint.h>

#include "tcn_weights.h"

#define TCN_RING_CAP 160U

typedef struct {
    double stamps_s[TCN_RING_CAP];
    float frames[TCN_RING_CAP][TCN_NUM_FEATURES];
    uint32_t count;
    uint32_t head;
    uint32_t step_counter;
    bool has_pred;
    float last_pred[TCN_NUM_OUTPUTS];
    bool has_last_left;
    bool has_last_right;
    float last_left[4];
    float last_right[4];
    bool has_both_missing_since;
    double both_missing_since_s;
    bool has_prev_swa;
    float prev_swa_rad;
    double prev_stamp_s;
    bool has_filt_term;
    double filt_d_T;
    double filt_d_dot_T;
    double filt_d_wp[5];
} tcn_state_t;

void tcn_reset(tcn_state_t *st);

/* Run raw forward pass on [40][F] unnormalized features (+ optional [4][7] objects) -> out[4]. */
void tcn_predict_raw(const float raw_window[TCN_HISTORY_STEPS][TCN_NUM_FEATURES],
                     float out[TCN_NUM_OUTPUTS]);

void tcn_predict_raw_with_objects(const float raw_window[TCN_HISTORY_STEPS][TCN_NUM_FEATURES],
                                  const float objects[4][7],
                                  float out[TCN_NUM_OUTPUTS]);

/* Push one 40 Hz feature vector, resample 40 Hz -> 20 Hz, and infer every N steps. */
void tcn_step(tcn_state_t *st, double stamp_s,
              const float feat[TCN_NUM_FEATURES],
              uint32_t infer_every_n,
              float out[TCN_NUM_OUTPUTS]);

void tcn_step_with_objects(tcn_state_t *st, double stamp_s,
                           const float feat[TCN_NUM_FEATURES],
                           const float objects[4][7],
                           uint32_t infer_every_n,
                           float out[TCN_NUM_OUTPUTS]);

#endif /* TCN_INFERENCE_H */
