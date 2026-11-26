#include "tcn_inference.h"

#include <math.h>
#include <string.h>

static float act_fn(float x)
{
#if TCN_ACT_SILU
    float c = x;
    if (c < -60.0F) c = -60.0F;
    if (c > 60.0F) c = 60.0F;
    return x / (1.0F + expf(-c));
#else
    return (x > 0.0F) ? x : 0.0F;
#endif
}

static float sigmoid_fn(float x)
{
    float c = x;
    if (c < -60.0F) c = -60.0F;
    if (c > 60.0F) c = 60.0F;
    return 1.0F / (1.0F + expf(-c));
}

static void causal_conv1d_strided(
    const float *x, int in_ch, int t_len,
    const float *w, const float *b, int out_ch, int dilation,
    int t_min, int t_step,
    float *y)
{
    /* L1-cache-friendly exact causal k=3 conv1d evaluated ONLY at required output timesteps.
       Mathematically bit-for-bit equivalent to full-sequence conv1d on the active receptive field. */
    float x0[TCN_MAX_CH], x1[TCN_MAX_CH], x2[TCN_MAX_CH];
    for (int t = t_min; t < t_len; t += t_step) {
        const int s0 = t - 2 * dilation;
        const int s1 = t - dilation;
        const int s2 = t;
        for (int ic = 0; ic < in_ch; ++ic) {
            const float *xc = &x[ic * t_len];
            x0[ic] = (s0 >= 0) ? xc[s0] : 0.0F;
            x1[ic] = (s1 >= 0) ? xc[s1] : 0.0F;
            x2[ic] = xc[s2];
        }
        for (int oc = 0; oc < out_ch; ++oc) {
            const float *w_oc = &w[oc * in_ch * 3];
            float acc = b[oc];
            for (int ic = 0; ic < in_ch; ++ic) {
                const float *wk = &w_oc[ic * 3];
                acc += wk[0] * x0[ic] + wk[1] * x1[ic] + wk[2] * x2[ic];
            }
            y[oc * t_len + t] = acc;
        }
    }
}

static void layer_norm_channels_strided(
    float *x, int ch, int t_len,
    const float *w, const float *b,
    int t_min, int t_step)
{
    const float eps = 1e-5F;
    const float inv_ch = 1.0F / (float)ch;
    for (int t = t_min; t < t_len; t += t_step) {
        float mean = 0.0F;
        for (int c = 0; c < ch; ++c) {
            mean += x[c * t_len + t];
        }
        mean *= inv_ch;
        float var = 0.0F;
        for (int c = 0; c < ch; ++c) {
            float d = x[c * t_len + t] - mean;
            var += d * d;
        }
        var *= inv_ch;
        const float inv_std = 1.0F / sqrtf(var + eps);
        for (int c = 0; c < ch; ++c) {
            float norm = (x[c * t_len + t] - mean) * inv_std;
            x[c * t_len + t] = norm * w[c] + b[c];
        }
    }
}

#ifndef TCN_CH0
#define TCN_CH0 32
#define TCN_CH1 48
#define TCN_CH2 64
#define TCN_CH3 64
#define TCN_MAX_CH 64
#define TCN_CURRENT_SKIP 0
#define TCN_HEAD_IN 64
#endif

#ifndef TCN_GATED
#define TCN_GATED 0
#endif
#ifndef TCN_USE_OBJ_ENC
#define TCN_USE_OBJ_ENC 0
#define TCN_MAX_OBJECTS 4
#define TCN_OBJ_FEATURES 7
#define TCN_OBJ_EMBED_DIM 0
#endif

static void tcn_block_strided(
    const float *in_buf, int in_ch, int out_ch, int dilation,
    int c1_min, int c1_step, int c2_min, int c2_step,
    const float *w1, const float *b1, const float *nw1, const float *nb1,
    const float *w2, const float *b2, const float *nw2, const float *nb2,
    const float *rw, const float *rb,
    float *out_buf)
{
    const int T = TCN_HISTORY_STEPS;
    float tmp[TCN_MAX_CH * TCN_HISTORY_STEPS];
    float res[TCN_MAX_CH * TCN_HISTORY_STEPS];

    if (rw != NULL && rb != NULL) {
        float xin[TCN_MAX_CH];
        for (int t = c2_min; t < T; t += c2_step) {
            for (int ic = 0; ic < in_ch; ++ic) {
                xin[ic] = in_buf[ic * T + t];
            }
            for (int oc = 0; oc < out_ch; ++oc) {
                const float *row = &rw[oc * in_ch];
                float acc = rb[oc];
                for (int ic = 0; ic < in_ch; ++ic) {
                    acc += row[ic] * xin[ic];
                }
                res[oc * T + t] = acc;
            }
        }
    } else {
        for (int t = c2_min; t < T; t += c2_step) {
            for (int c = 0; c < out_ch; ++c) {
                res[c * T + t] = in_buf[c * T + t];
            }
        }
    }

    causal_conv1d_strided(in_buf, in_ch, T, w1, b1, out_ch, dilation, c1_min, c1_step, tmp);
    layer_norm_channels_strided(tmp, out_ch, T, nw1, nb1, c1_min, c1_step);
    for (int t = c1_min; t < T; t += c1_step) {
        for (int c = 0; c < out_ch; ++c) {
            tmp[c * T + t] = act_fn(tmp[c * T + t]);
        }
    }

#if TCN_GATED
    float gate_buf[2 * TCN_MAX_CH * TCN_HISTORY_STEPS];
    causal_conv1d_strided(tmp, out_ch, T, w2, b2, 2 * out_ch, dilation, c2_min, c2_step, gate_buf);
    layer_norm_channels_strided(gate_buf, 2 * out_ch, T, nw2, nb2, c2_min, c2_step);
    const int n_elem = out_ch * T;
    for (int t = c2_min; t < T; t += c2_step) {
        for (int c = 0; c < out_ch; ++c) {
            const int idx = c * T + t;
            float y_f = act_fn(gate_buf[idx]);
            float y_g = sigmoid_fn(gate_buf[n_elem + idx]);
            out_buf[idx] = act_fn(y_f * y_g + res[idx]);
        }
    }
#else
    causal_conv1d_strided(tmp, out_ch, T, w2, b2, out_ch, dilation, c2_min, c2_step, out_buf);
    layer_norm_channels_strided(out_buf, out_ch, T, nw2, nb2, c2_min, c2_step);
    for (int t = c2_min; t < T; t += c2_step) {
        for (int c = 0; c < out_ch; ++c) {
            const int idx = c * T + t;
            out_buf[idx] = act_fn(act_fn(out_buf[idx]) + res[idx]);
        }
    }
#endif
}

static void linear_act(const float *x, int in_dim, const float *w, const float *b, int out_dim, bool apply_act, float *y)
{
    for (int o = 0; o < out_dim; ++o) {
        float acc = b[o];
        const float *row = &w[o * in_dim];
        for (int i = 0; i < in_dim; ++i) {
            acc += row[i] * x[i];
        }
        y[o] = apply_act ? act_fn(acc) : acc;
    }
}

void tcn_reset(tcn_state_t *st)
{
    memset(st, 0, sizeof(*st));
}

void tcn_predict_raw_with_objects(const float raw_window[TCN_HISTORY_STEPS][TCN_NUM_FEATURES],
                                  const float objects[4][7],
                                  float out[TCN_NUM_OUTPUTS])
{
    const int T = TCN_HISTORY_STEPS;
    float buf_a[TCN_MAX_CH * TCN_HISTORY_STEPS];
    float buf_b[TCN_MAX_CH * TCN_HISTORY_STEPS];
    float curr_norm[TCN_NUM_FEATURES];

    /* Clip, normalize, and transpose [40][F] -> [F][40] */
    for (int c = 0; c < TCN_NUM_FEATURES; ++c) {
        const float lo = tcn_clip_low[c];
        const float hi = tcn_clip_high[c];
        const float mu = tcn_mean[c];
        const float sd = tcn_std[c];
        for (int t = 0; t < T; ++t) {
            float v = raw_window[t][c];
            if (v < lo) v = lo;
            if (v > hi) v = hi;
            float nv = (v - mu) / sd;
            buf_a[c * T + t] = nv;
            if (t == T - 1) {
                curr_norm[c] = nv;
            }
        }
    }

    /* Exact receptive-field-pruned forward pass for t = T - 1 = 39 (~7.5x fewer FLOPs, bit-exact):
       Block 0 (d=1): conv1 on {0..39} (40), conv2 on {1,3,..,39} (20)
       Block 1 (d=2): conv1 on {1,3,..,39} (20), conv2 on {3,7,..,39} (10)
       Block 2 (d=4): conv1 on {3,7,..,39} (10), conv2 on {7,15,23,31,39} (5)
       Block 3 (d=8): conv1 on {23,31,39} (3),   conv2 on {39} (1) */
    tcn_block_strided(buf_a, TCN_NUM_FEATURES, TCN_CH0, 1,
                      0, 1, 1, 2,
                      tcn_tcn_0_conv1_weight, tcn_tcn_0_conv1_bias, tcn_tcn_0_norm1_norm_weight, tcn_tcn_0_norm1_norm_bias,
                      tcn_tcn_0_conv2_weight, tcn_tcn_0_conv2_bias, tcn_tcn_0_norm2_norm_weight, tcn_tcn_0_norm2_norm_bias,
                      tcn_tcn_0_residual_weight, tcn_tcn_0_residual_bias, buf_b);

    tcn_block_strided(buf_b, TCN_CH0, TCN_CH1, 2,
                      1, 2, 3, 4,
                      tcn_tcn_1_conv1_weight, tcn_tcn_1_conv1_bias, tcn_tcn_1_norm1_norm_weight, tcn_tcn_1_norm1_norm_bias,
                      tcn_tcn_1_conv2_weight, tcn_tcn_1_conv2_bias, tcn_tcn_1_norm2_norm_weight, tcn_tcn_1_norm2_norm_bias,
                      tcn_tcn_1_residual_weight, tcn_tcn_1_residual_bias, buf_a);

    tcn_block_strided(buf_a, TCN_CH1, TCN_CH2, 4,
                      3, 4, 7, 8,
                      tcn_tcn_2_conv1_weight, tcn_tcn_2_conv1_bias, tcn_tcn_2_norm1_norm_weight, tcn_tcn_2_norm1_norm_bias,
                      tcn_tcn_2_conv2_weight, tcn_tcn_2_conv2_bias, tcn_tcn_2_norm2_norm_weight, tcn_tcn_2_norm2_norm_bias,
                      tcn_tcn_2_residual_weight, tcn_tcn_2_residual_bias, buf_b);

    tcn_block_strided(buf_b, TCN_CH2, TCN_CH3, 8,
                      23, 8, 39, 8,
                      tcn_tcn_3_conv1_weight, tcn_tcn_3_conv1_bias, tcn_tcn_3_norm1_norm_weight, tcn_tcn_3_norm1_norm_bias,
                      tcn_tcn_3_conv2_weight, tcn_tcn_3_conv2_bias, tcn_tcn_3_norm2_norm_weight, tcn_tcn_3_norm2_norm_bias,
                      NULL, NULL, buf_a);

    float h0[TCN_HEAD_IN], h1[128], h2[64], h3[32];
    int offset = 0;
    for (int c = 0; c < TCN_CH3; ++c) {
        h0[offset++] = buf_a[c * T + (T - 1)];
    }
#if TCN_CURRENT_SKIP
    for (int c = 0; c < TCN_NUM_FEATURES; ++c) {
        h0[offset++] = curr_norm[c];
    }
#endif
#if TCN_USE_OBJ_ENC
    float obj_pool[TCN_OBJ_EMBED_DIM];
    bool any_obj = false;
    for (int d = 0; d < TCN_OBJ_EMBED_DIM; ++d) obj_pool[d] = -1.0e9F;
    if (objects != NULL) {
        for (int k = 0; k < TCN_MAX_OBJECTS; ++k) {
            if (objects[k][6] > 0.5F) {
                float oe1[TCN_OBJ_EMBED_DIM];
                float oe2[TCN_OBJ_EMBED_DIM];
                linear_act(objects[k], TCN_OBJ_FEATURES, tcn_obj_encoder_0_weight, tcn_obj_encoder_0_bias, TCN_OBJ_EMBED_DIM, true, oe1);
                linear_act(oe1, TCN_OBJ_EMBED_DIM, tcn_obj_encoder_2_weight, tcn_obj_encoder_2_bias, TCN_OBJ_EMBED_DIM, true, oe2);
                for (int d = 0; d < TCN_OBJ_EMBED_DIM; ++d) {
                    if (!any_obj || oe2[d] > obj_pool[d]) obj_pool[d] = oe2[d];
                }
                any_obj = true;
            }
        }
    }
    for (int d = 0; d < TCN_OBJ_EMBED_DIM; ++d) {
        h0[offset++] = any_obj ? obj_pool[d] : 0.0F;
    }
#else
    (void)objects;
#endif
    linear_act(h0, TCN_HEAD_IN, tcn_head_0_weight, tcn_head_0_bias, 128, true, h1);
    linear_act(h1, 128, tcn_head_3_weight, tcn_head_3_bias, 64, true, h2);
    linear_act(h2, 64, tcn_head_6_weight, tcn_head_6_bias, 32, true, h3);
    linear_act(h3, 32, tcn_head_9_weight, tcn_head_9_bias, TCN_NUM_OUTPUTS, false, out);
}

void tcn_predict_raw(const float raw_window[TCN_HISTORY_STEPS][TCN_NUM_FEATURES],
                     float out[TCN_NUM_OUTPUTS])
{
    tcn_predict_raw_with_objects(raw_window, NULL, out);
}

void tcn_step_with_objects(tcn_state_t *st, double stamp_s,
                           const float feat[TCN_NUM_FEATURES],
                           const float objects[4][7],
                           uint32_t infer_every_n,
                           float out[TCN_NUM_OUTPUTS])
{
    uint32_t last_idx = (st->head + TCN_RING_CAP - 1U) % TCN_RING_CAP;
    if (st->count > 0U && fabs(stamp_s - st->stamps_s[last_idx]) < 1e-9) {
        memcpy(st->frames[last_idx], feat, sizeof(float) * TCN_NUM_FEATURES);
    } else {
        if (st->count > 0U && stamp_s < st->stamps_s[last_idx]) {
            tcn_reset(st);
        }
        st->stamps_s[st->head] = stamp_s;
        memcpy(st->frames[st->head], feat, sizeof(float) * TCN_NUM_FEATURES);
        st->head = (st->head + 1U) % TCN_RING_CAP;
        if (st->count < TCN_RING_CAP) {
            st->count += 1U;
        }
    }

    st->step_counter += 1U;
    if (st->has_pred && infer_every_n > 1U && ((st->step_counter - 1U) % infer_every_n) != 0U) {
        memcpy(out, st->last_pred, sizeof(float) * TCN_NUM_OUTPUTS);
        return;
    }

    /* Resample ring buffer to 40 steps at 20 Hz (dt = 0.05 s) */
    const uint32_t n = st->count;
    const uint32_t start = (st->head + TCN_RING_CAP - n) % TCN_RING_CAP;
    const double t_end = st->stamps_s[(start + n - 1U) % TCN_RING_CAP];
    float window[TCN_HISTORY_STEPS][TCN_NUM_FEATURES];

    for (int k = 0; k < TCN_HISTORY_STEPS; ++k) {
        const double qt = t_end - (double)(TCN_HISTORY_STEPS - 1 - k) * 0.05;
        const double t0 = st->stamps_s[start];
        if (n == 1U || qt <= t0) {
            memcpy(window[k], st->frames[start], sizeof(float) * TCN_NUM_FEATURES);
        } else if (qt >= t_end) {
            uint32_t end_idx = (start + n - 1U) % TCN_RING_CAP;
            memcpy(window[k], st->frames[end_idx], sizeof(float) * TCN_NUM_FEATURES);
        } else {
            uint32_t lo = 0U, hi = n - 1U;
            while (lo + 1U < hi) {
                uint32_t mid = (lo + hi) / 2U;
                if (st->stamps_s[(start + mid) % TCN_RING_CAP] <= qt) {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            uint32_t i0 = (start + lo) % TCN_RING_CAP;
            uint32_t i1 = (start + hi) % TCN_RING_CAP;
            double ta = st->stamps_s[i0];
            double tb = st->stamps_s[i1];
            float alpha = (tb > ta) ? (float)((qt - ta) / (tb - ta)) : 0.0F;
            for (int c = 0; c < TCN_NUM_FEATURES; ++c) {
                float va = st->frames[i0][c];
                float vb = st->frames[i1][c];
                window[k][c] = va + alpha * (vb - va);
            }
        }
    }

    tcn_predict_raw_with_objects(window, objects, st->last_pred);
    st->has_pred = true;
    memcpy(out, st->last_pred, sizeof(float) * TCN_NUM_OUTPUTS);
}

void tcn_step(tcn_state_t *st, double stamp_s,
              const float feat[TCN_NUM_FEATURES],
              uint32_t infer_every_n,
              float out[TCN_NUM_OUTPUTS])
{
    tcn_step_with_objects(st, stamp_s, feat, NULL, infer_every_n, out);
}
