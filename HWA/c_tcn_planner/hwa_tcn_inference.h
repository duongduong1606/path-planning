#ifndef HWA_TCN_INFERENCE_H
#define HWA_TCN_INFERENCE_H

#include <stdbool.h>
#include <stdint.h>

#include "hwa_tcn_weights.h"

#define HWA_SURR_RING_CAP 8U /* >= 7 to index t, t-2, t-4, t-6 @ 40 Hz */

typedef struct {
    float wp5[5];            /* y(0.5), y(1.0), y(1.5), y(2.0), y(2.5) [m] */
    float y_dot_T;           /* [m/s] */
    float y_ddot_T;          /* [m/s^2] */
    float log_sigma_y;       /* clamped [-4.5, 2.0] */
    float clean_center_y[5]; /* x = [0, 10, 20, 35, 50] m */
    float clean_lane_width;  /* [m] */
    float mode_logits[6];
    int mode_id;
    float desired_offset_m;
    float opp_lane_blocked_prob;
    float lf_entry_ok_prob;
    float lf_maintain_ok_prob;
    float anom_probs[6];
} hwa_tcn_output_t;

typedef struct {
    float obs_ring[HWA_HISTORY_STEPS][HWA_NUM_OBS];
    float acc_ring[HWA_HISTORY_STEPS][HWA_OBJ_FEATURES];
    float surr_ring[HWA_SURR_RING_CAP][HWA_MAX_OBJECTS][HWA_OBJ_FEATURES];
    uint32_t count;
    uint32_t head;
    uint32_t surr_head;
    uint32_t step_counter;
    bool has_pred;
    hwa_tcn_output_t last_out;

    /* Temporal filter state matching pp_planner_hfsm_tcn.c */
    bool has_filt_term;
    double filt_d_T;
    double filt_d_wp[5];

    /* Previous lane/chassis memory for 40 Hz feature packing */
    bool has_prev_lane_w;
    float prev_lane_w;
    uint64_t prev_lane_rx_us;
    bool has_prev_swa;
    float prev_swa_rad;
    uint64_t prev_stamp_us;
} hwa_tcn_state_t;

void hwa_tcn_reset(hwa_tcn_state_t *st);

/* Raw forward pass matching PyTorch HolisticHwaTCN.forward() (all 30 raw outputs). */
void hwa_tcn_predict_raw(
    const float raw_obs[HWA_HISTORY_STEPS][HWA_NUM_OBS],
    const float acc_hist[HWA_HISTORY_STEPS][HWA_OBJ_FEATURES],
    const float recent_objs[4][HWA_MAX_OBJECTS][HWA_OBJ_FEATURES],
    float out_flat[HWA_OUT_TOTAL]);

/* Unpack flat 30-float vector into structured hwa_tcn_output_t. */
void hwa_tcn_unpack_output(const float out_flat[HWA_OUT_TOTAL], hwa_tcn_output_t *out);

/* Push one 40 Hz observation + 12 role-tagged objects, run inference every N steps. */
void hwa_tcn_step(
    hwa_tcn_state_t *st,
    const float obs[HWA_NUM_OBS],
    const float objs12[HWA_MAX_OBJECTS][HWA_OBJ_FEATURES],
    uint32_t infer_every_n,
    hwa_tcn_output_t *out);

#endif /* HWA_TCN_INFERENCE_H */
