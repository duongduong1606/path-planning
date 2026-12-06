/* Pure C11 zero-malloc inference engine for ELKLKANetV2 (40 Hz, T=80, F=31, K=12).
 * PP-ADR-013 compliant: zero heap allocation, zero mutable globals, deterministic.
 */

#include "tcn_v2_inference.h"

#include <math.h>
#include <string.h>

static inline float clampf_v2(float x, float lo, float hi)
{
    return x < lo ? lo : (x > hi ? hi : x);
}

static inline float sigmoidf_v2(float x)
{
    if (x >= 0.0F) {
        float z = expf(-x);
        return 1.0F / (1.0F + z);
    } else {
        float z = expf(x);
        return z / (1.0F + z);
    }
}

static inline float siluf_v2(float x)
{
    return x * sigmoidf_v2(x);
}

/* GroupNorm over [C, T] stored as x[c * T + t], G = 8 groups. */
static void groupnorm_1d(float *x, uint32_t C, uint32_t T, uint32_t G,
                         const float *w, const float *b)
{
    const uint32_t cpg = C / G;
    const float inv_n = 1.0F / (float)(cpg * T);
    for (uint32_t g = 0U; g < G; ++g) {
        const uint32_t c0 = g * cpg;
        float sum = 0.0F;
        for (uint32_t c = c0; c < c0 + cpg; ++c) {
            const float *row = x + c * T;
            for (uint32_t t = 0U; t < T; ++t) sum += row[t];
        }
        const float mean = sum * inv_n;
        float var_sum = 0.0F;
        for (uint32_t c = c0; c < c0 + cpg; ++c) {
            const float *row = x + c * T;
            for (uint32_t t = 0U; t < T; ++t) {
                float d = row[t] - mean;
                var_sum += d * d;
            }
        }
        const float inv_std = 1.0F / sqrtf(var_sum * inv_n + 1.0e-5F);
        for (uint32_t c = c0; c < c0 + cpg; ++c) {
            float *row = x + c * T;
            const float wc = w[c] * inv_std;
            const float bc = b[c] - mean * wc;
            for (uint32_t t = 0U; t < T; ++t) {
                row[t] = row[t] * wc + bc;
            }
        }
    }
}

static void layernorm_1d(float *x, uint32_t D, const float *w, const float *b)
{
    const float inv_d = 1.0F / (float)D;
    float sum = 0.0F;
    for (uint32_t i = 0U; i < D; ++i) sum += x[i];
    const float mean = sum * inv_d;
    float var_sum = 0.0F;
    for (uint32_t i = 0U; i < D; ++i) {
        float d = x[i] - mean;
        var_sum += d * d;
    }
    const float inv_std = 1.0F / sqrtf(var_sum * inv_d + 1.0e-5F);
    for (uint32_t i = 0U; i < D; ++i) {
        x[i] = (x[i] - mean) * inv_std * w[i] + b[i];
    }
}

static void linear_layer(const float *in, uint32_t in_d,
                         const float *w, const float *b,
                         float *out, uint32_t out_d)
{
    for (uint32_t o = 0U; o < out_d; ++o) {
        const float *wo = w + o * in_d;
        float acc = b[o];
        for (uint32_t i = 0U; i < in_d; ++i) {
            acc += wo[i] * in[i];
        }
        out[o] = acc;
    }
}

/* Causal Conv1d(in_ch -> out_ch, k=3, stride=S, dilation=1):
 * Input x[in_ch * T_in], output y[out_ch * T_out], left pad = 2.
 */
static void causal_conv1d_k3(const float *x, uint32_t in_ch, uint32_t T_in,
                             const float *w, const float *b,
                             float *y, uint32_t out_ch, uint32_t stride)
{
    const uint32_t T_out = (T_in + stride - 1U) / stride;
    for (uint32_t o = 0U; o < out_ch; ++o) {
        float *yo = y + o * T_out;
        const float bo = b[o];
        for (uint32_t t = 0U; t < T_out; ++t) yo[t] = bo;

        for (uint32_t ic = 0U; ic < in_ch; ++ic) {
            const float *xi = x + ic * T_in;
            const float *wk = w + (o * in_ch + ic) * 3U;
            const float w0 = wk[0];
            const float w1 = wk[1];
            const float w2 = wk[2];
            for (uint32_t t = 0U; t < T_out; ++t) {
                const int32_t t_base = (int32_t)(t * stride) - 2;
                float acc = 0.0F;
                if (t_base >= 0) acc += w0 * xi[t_base];
                if (t_base + 1 >= 0) acc += w1 * xi[t_base + 1];
                acc += w2 * xi[t_base + 2];
                yo[t] += acc;
            }
        }
    }
}

/* Causal Depthwise Conv1d(C, k=3, dilation=D): pad_left = 2*D */
static void causal_dwconv1d_k3(const float *x, uint32_t C, uint32_t T, uint32_t dil,
                               const float *w, const float *b, float *y)
{
    const int32_t d = (int32_t)dil;
    for (uint32_t c = 0U; c < C; ++c) {
        const float *xc = x + c * T;
        float *yc = y + c * T;
        const float w0 = w[c * 3U + 0U];
        const float w1 = w[c * 3U + 1U];
        const float w2 = w[c * 3U + 2U];
        const float bc = b[c];
        for (uint32_t t = 0U; t < T; ++t) {
            const int32_t ti = (int32_t)t;
            float acc = bc + w2 * xc[ti];
            if (ti - d >= 0) acc += w1 * xc[ti - d];
            if (ti - 2 * d >= 0) acc += w0 * xc[ti - 2 * d];
            yc[t] = acc;
        }
    }
}

/* Pointwise 1x1 Conv1d(in_ch -> out_ch) over T steps */
static void pw_conv1d(const float *x, uint32_t in_ch, uint32_t T,
                      const float *w, const float *b,
                      float *y, uint32_t out_ch)
{
    for (uint32_t o = 0U; o < out_ch; ++o) {
        float *yo = y + o * T;
        const float bo = b[o];
        for (uint32_t t = 0U; t < T; ++t) yo[t] = bo;
        const float *wo = w + o * in_ch;
        for (uint32_t ic = 0U; ic < in_ch; ++ic) {
            const float wval = wo[ic];
            const float *xi = x + ic * T;
            for (uint32_t t = 0U; t < T; ++t) {
                yo[t] += wval * xi[t];
            }
        }
    }
}

static void gated_ds_tcn_block(float *x, uint32_t dil,
                               const float *dw_w, const float *dw_b,
                               const float *gn_w, const float *gn_b,
                               const float *pwg_w, const float *pwg_b,
                               const float *pwo_w, const float *pwo_b)
{
    enum { C = TCN_V2_TCN_CH, T = TCN_V2_SLOW_STEPS };
    float h_dw[C * T];
    float h_gate[2 * C * T];
    float h_act[C * T];
    float h_out[C * T];

    causal_dwconv1d_k3(x, C, T, dil, dw_w, dw_b, h_dw);
    groupnorm_1d(h_dw, C, T, 8U, gn_w, gn_b);
    pw_conv1d(h_dw, C, T, pwg_w, pwg_b, h_gate, 2U * C);

    for (uint32_t c = 0U; c < C; ++c) {
        const float *a = h_gate + c * T;
        const float *g = h_gate + (c + C) * T;
        float *dst = h_act + c * T;
        for (uint32_t t = 0U; t < T; ++t) {
            dst[t] = tanhf(a[t]) * sigmoidf_v2(g[t]);
        }
    }
    pw_conv1d(h_act, C, T, pwo_w, pwo_b, h_out, C);
    for (uint32_t i = 0U; i < C * T; ++i) {
        x[i] += h_out[i];
    }
}

void tcn_v2_reset(tcn_v2_state_t *st)
{
    if (!st) return;
    memset(st, 0, sizeof(*st));
    st->last_pred[11] = 3.5F;
    st->last_pred[12] = -0.8F;
    st->last_pred[13] = 0.8F;
}

void tcn_v2_predict_raw(const float raw_window[TCN_V2_HISTORY_STEPS][TCN_V2_NUM_FEATURES],
                        const float objects[TCN_V2_MAX_OBJECTS][TCN_V2_OBJ_FEATURES],
                        float out[TCN_V2_NUM_OUTPUTS])
{
    /* 1. Transpose + normalize input -> x_in[F][T=80] */
    float x_in[TCN_V2_NUM_FEATURES * TCN_V2_HISTORY_STEPS];
    for (uint32_t f = 0U; f < TCN_V2_NUM_FEATURES; ++f) {
        const float lo = TCN_V2_CLIP_LOW[f];
        const float hi = TCN_V2_CLIP_HIGH[f];
        const float mu = TCN_V2_NORM_MEAN[f];
        const float inv_s = 1.0F / TCN_V2_NORM_STD[f];
        float *dst = x_in + f * TCN_V2_HISTORY_STEPS;
        for (uint32_t t = 0U; t < TCN_V2_HISTORY_STEPS; ++t) {
            float v = raw_window[t][f];
            if (!isfinite(v)) v = mu;
            dst[t] = (clampf_v2(v, lo, hi) - mu) * inv_s;
        }
    }

    /* 2. Slow Full-History Branch (stride=2 -> T=40, C=80) */
    float h_slow[TCN_V2_TCN_CH * TCN_V2_SLOW_STEPS];
    causal_conv1d_k3(x_in, TCN_V2_NUM_FEATURES, TCN_V2_HISTORY_STEPS,
                     TCN_V2_SLOW_STEM_W, TCN_V2_SLOW_STEM_B,
                     h_slow, TCN_V2_TCN_CH, 2U);
    groupnorm_1d(h_slow, TCN_V2_TCN_CH, TCN_V2_SLOW_STEPS, 8U,
                 TCN_V2_SLOW_STEM_GN_W, TCN_V2_SLOW_STEM_GN_B);
    for (uint32_t i = 0U; i < TCN_V2_TCN_CH * TCN_V2_SLOW_STEPS; ++i) {
        h_slow[i] = siluf_v2(h_slow[i]);
    }

    gated_ds_tcn_block(h_slow, 1U, TCN_V2_BLK0_DW_W, TCN_V2_BLK0_DW_B,
                       TCN_V2_BLK0_GN_W, TCN_V2_BLK0_GN_B,
                       TCN_V2_BLK0_PWG_W, TCN_V2_BLK0_PWG_B,
                       TCN_V2_BLK0_PWO_W, TCN_V2_BLK0_PWO_B);
    gated_ds_tcn_block(h_slow, 2U, TCN_V2_BLK1_DW_W, TCN_V2_BLK1_DW_B,
                       TCN_V2_BLK1_GN_W, TCN_V2_BLK1_GN_B,
                       TCN_V2_BLK1_PWG_W, TCN_V2_BLK1_PWG_B,
                       TCN_V2_BLK1_PWO_W, TCN_V2_BLK1_PWO_B);
    gated_ds_tcn_block(h_slow, 4U, TCN_V2_BLK2_DW_W, TCN_V2_BLK2_DW_B,
                       TCN_V2_BLK2_GN_W, TCN_V2_BLK2_GN_B,
                       TCN_V2_BLK2_PWG_W, TCN_V2_BLK2_PWG_B,
                       TCN_V2_BLK2_PWO_W, TCN_V2_BLK2_PWO_B);
    gated_ds_tcn_block(h_slow, 8U, TCN_V2_BLK3_DW_W, TCN_V2_BLK3_DW_B,
                       TCN_V2_BLK3_GN_W, TCN_V2_BLK3_GN_B,
                       TCN_V2_BLK3_PWG_W, TCN_V2_BLK3_PWG_B,
                       TCN_V2_BLK3_PWO_W, TCN_V2_BLK3_PWO_B);
    gated_ds_tcn_block(h_slow, 16U, TCN_V2_BLK4_DW_W, TCN_V2_BLK4_DW_B,
                       TCN_V2_BLK4_GN_W, TCN_V2_BLK4_GN_B,
                       TCN_V2_BLK4_PWG_W, TCN_V2_BLK4_PWG_B,
                       TCN_V2_BLK4_PWO_W, TCN_V2_BLK4_PWO_B);

    /* 3. Fast 40 Hz Local Transient Branch (last 16 ticks, stride=1, C=48) */
    float x_fast[TCN_V2_NUM_FEATURES * TCN_V2_FAST_STEPS];
    const uint32_t fast_off = TCN_V2_HISTORY_STEPS - TCN_V2_FAST_STEPS;
    for (uint32_t f = 0U; f < TCN_V2_NUM_FEATURES; ++f) {
        memcpy(x_fast + f * TCN_V2_FAST_STEPS,
               x_in + f * TCN_V2_HISTORY_STEPS + fast_off,
               TCN_V2_FAST_STEPS * sizeof(float));
    }
    float hf0[TCN_V2_FAST_CH * TCN_V2_FAST_STEPS];
    float hf1[TCN_V2_FAST_CH * TCN_V2_FAST_STEPS];
    float hf2[TCN_V2_FAST_CH * TCN_V2_FAST_STEPS];
    causal_conv1d_k3(x_fast, TCN_V2_NUM_FEATURES, TCN_V2_FAST_STEPS,
                     TCN_V2_FAST0_W, TCN_V2_FAST0_B, hf0, TCN_V2_FAST_CH, 1U);
    groupnorm_1d(hf0, TCN_V2_FAST_CH, TCN_V2_FAST_STEPS, 8U,
                 TCN_V2_FAST0_GN_W, TCN_V2_FAST0_GN_B);
    for (uint32_t i = 0U; i < TCN_V2_FAST_CH * TCN_V2_FAST_STEPS; ++i) hf0[i] = siluf_v2(hf0[i]);

    causal_dwconv1d_k3(hf0, TCN_V2_FAST_CH, TCN_V2_FAST_STEPS, 2U,
                       TCN_V2_FAST1_DW_W, TCN_V2_FAST1_DW_B, hf1);
    pw_conv1d(hf1, TCN_V2_FAST_CH, TCN_V2_FAST_STEPS,
              TCN_V2_FAST1_PW_W, TCN_V2_FAST1_PW_B, hf2, TCN_V2_FAST_CH);
    groupnorm_1d(hf2, TCN_V2_FAST_CH, TCN_V2_FAST_STEPS, 8U,
                 TCN_V2_FAST1_GN_W, TCN_V2_FAST1_GN_B);
    for (uint32_t i = 0U; i < TCN_V2_FAST_CH * TCN_V2_FAST_STEPS; ++i) hf2[i] = siluf_v2(hf2[i]);

    /* 4. Grouped Mixed-Traffic Object Encoder (4 Left / 4 Right / 4 Front) */
    float obj_cat[3U * TCN_V2_OBJ_HIDDEN];
    for (uint32_t g = 0U; g < 3U; ++g) {
        float g_max[TCN_V2_OBJ_HIDDEN];
        for (uint32_t h = 0U; h < TCN_V2_OBJ_HIDDEN; ++h) g_max[h] = -1.0e4F;
        bool any_valid = false;
        for (uint32_t k = 0U; k < 4U; ++k) {
            const float *ok = objects[g * 4U + k];
            if (ok[8] <= 0.5F) continue;
            any_valid = true;
            float ox[TCN_V2_OBJ_FEATURES];
            for (uint32_t f = 0U; f < TCN_V2_OBJ_FEATURES; ++f) {
                float v = isfinite(ok[f]) ? ok[f] : 0.0F;
                ox[f] = clampf_v2(v / TCN_V2_OBJ_SCALE[f], -4.0F, 4.0F);
            }
            float h0[TCN_V2_OBJ_HIDDEN];
            float h1[TCN_V2_OBJ_HIDDEN];
            linear_layer(ox, TCN_V2_OBJ_FEATURES, TCN_V2_OBJ_MLP0_W, TCN_V2_OBJ_MLP0_B, h0, TCN_V2_OBJ_HIDDEN);
            for (uint32_t h = 0U; h < TCN_V2_OBJ_HIDDEN; ++h) h0[h] = siluf_v2(h0[h]);
            linear_layer(h0, TCN_V2_OBJ_HIDDEN, TCN_V2_OBJ_MLP1_W, TCN_V2_OBJ_MLP1_B, h1, TCN_V2_OBJ_HIDDEN);
            for (uint32_t h = 0U; h < TCN_V2_OBJ_HIDDEN; ++h) {
                float v = siluf_v2(h1[h]);
                if (v > g_max[h]) g_max[h] = v;
            }
        }
        float *dst = obj_cat + g * TCN_V2_OBJ_HIDDEN;
        for (uint32_t h = 0U; h < TCN_V2_OBJ_HIDDEN; ++h) {
            dst[h] = any_valid ? g_max[h] : 0.0F;
        }
    }
    float h_obj[TCN_V2_OBJ_OUT];
    linear_layer(obj_cat, 3U * TCN_V2_OBJ_HIDDEN, TCN_V2_OBJ_PROJ_W, TCN_V2_OBJ_PROJ_B, h_obj, TCN_V2_OBJ_OUT);
    layernorm_1d(h_obj, TCN_V2_OBJ_OUT, TCN_V2_OBJ_LN_W, TCN_V2_OBJ_LN_B);
    for (uint32_t i = 0U; i < TCN_V2_OBJ_OUT; ++i) h_obj[i] = siluf_v2(h_obj[i]);

    /* 5. Concatenate fused[272] = [slow_last(80), slow_mean(80), h_fast(48), h_obj(64)] */
    enum { FUSED_DIM = TCN_V2_TCN_CH * 2U + TCN_V2_FAST_CH + TCN_V2_OBJ_OUT };
    float fused[FUSED_DIM];
    for (uint32_t c = 0U; c < TCN_V2_TCN_CH; ++c) {
        const float *row = h_slow + c * TCN_V2_SLOW_STEPS;
        fused[c] = row[TCN_V2_SLOW_STEPS - 1U];
        float msum = 0.0F;
        for (uint32_t t = TCN_V2_SLOW_STEPS - 10U; t < TCN_V2_SLOW_STEPS; ++t) msum += row[t];
        fused[TCN_V2_TCN_CH + c] = msum * 0.1F;
    }
    for (uint32_t c = 0U; c < TCN_V2_FAST_CH; ++c) {
        fused[TCN_V2_TCN_CH * 2U + c] = hf2[c * TCN_V2_FAST_STEPS + (TCN_V2_FAST_STEPS - 1U)];
    }
    memcpy(fused + TCN_V2_TCN_CH * 2U + TCN_V2_FAST_CH, h_obj, TCN_V2_OBJ_OUT * sizeof(float));

    /* 6. Shared Knowledge Neck (272 -> 160 -> 128) */
    float n0[TCN_V2_NECK_H1];
    float z[TCN_V2_NECK_H2];
    linear_layer(fused, FUSED_DIM, TCN_V2_NECK0_W, TCN_V2_NECK0_B, n0, TCN_V2_NECK_H1);
    layernorm_1d(n0, TCN_V2_NECK_H1, TCN_V2_NECK0_LN_W, TCN_V2_NECK0_LN_B);
    for (uint32_t i = 0U; i < TCN_V2_NECK_H1; ++i) n0[i] = siluf_v2(n0[i]);

    linear_layer(n0, TCN_V2_NECK_H1, TCN_V2_NECK1_W, TCN_V2_NECK1_B, z, TCN_V2_NECK_H2);
    layernorm_1d(z, TCN_V2_NECK_H2, TCN_V2_NECK1_LN_W, TCN_V2_NECK1_LN_B);
    for (uint32_t i = 0U; i < TCN_V2_NECK_H2; ++i) z[i] = siluf_v2(z[i]);

    /* 7. Multi-task Heads -> out[20] */
    float h_st[6], h_gm[6], h_co[2], h_yb[1], h_fl[5];
    linear_layer(z, TCN_V2_NECK_H2, TCN_V2_HEAD_STATE_W, TCN_V2_HEAD_STATE_B, h_st, 6U);
    linear_layer(z, TCN_V2_NECK_H2, TCN_V2_HEAD_GEOM_W, TCN_V2_HEAD_GEOM_B, h_gm, 6U);
    linear_layer(z, TCN_V2_NECK_H2, TCN_V2_HEAD_CORR_W, TCN_V2_HEAD_CORR_B, h_co, 2U);
    linear_layer(z, TCN_V2_NECK_H2, TCN_V2_HEAD_YB_W, TCN_V2_HEAD_YB_B, h_yb, 1U);
    linear_layer(z, TCN_V2_NECK_H2, TCN_V2_HEAD_FAULT_W, TCN_V2_HEAD_FAULT_B, h_fl, 5U);

    out[0] = h_st[0];
    out[1] = h_st[1];
    out[2] = h_st[2];
    out[3] = clampf_v2(h_st[3], -4.0F, 2.0F);
    out[4] = clampf_v2(h_st[4], -4.0F, 2.0F);
    out[5] = clampf_v2(h_st[5], -4.0F, 2.0F);
    for (uint32_t i = 0U; i < 5U; ++i) out[6U + i] = h_gm[i];
    out[11] = clampf_v2(h_gm[5], 1.8F, 9.5F);
    out[12] = h_co[0];
    out[13] = h_co[1];
    out[14] = h_yb[0];
    for (uint32_t i = 0U; i < 5U; ++i) out[15U + i] = h_fl[i];
}

void tcn_v2_step(tcn_v2_state_t *st,
                 const float feat[TCN_V2_NUM_FEATURES],
                 const float objects[TCN_V2_MAX_OBJECTS][TCN_V2_OBJ_FEATURES],
                 uint32_t infer_every_n,
                 float out[TCN_V2_NUM_OUTPUTS])
{
    if (!st) return;
    if (st->count == 0U) {
        /* Cold-start backfill: fill all 80 ring slots with initial observation */
        for (uint32_t t = 0U; t < TCN_V2_HISTORY_STEPS; ++t) {
            memcpy(st->ring[t], feat, TCN_V2_NUM_FEATURES * sizeof(float));
        }
        st->head = 0U;
        st->count = TCN_V2_HISTORY_STEPS;
    } else {
        memcpy(st->ring[st->head], feat, TCN_V2_NUM_FEATURES * sizeof(float));
        st->head = (st->head + 1U) % TCN_V2_HISTORY_STEPS;
        if (st->count < TCN_V2_HISTORY_STEPS) st->count++;
    }

    const uint32_t stride = infer_every_n == 0U ? 1U : infer_every_n;
    const bool do_infer = (!st->has_pred) || ((st->step_counter % stride) == 0U);
    st->step_counter++;

    if (do_infer) {
        float win[TCN_V2_HISTORY_STEPS][TCN_V2_NUM_FEATURES];
        for (uint32_t i = 0U; i < TCN_V2_HISTORY_STEPS; ++i) {
            uint32_t idx = (st->head + i) % TCN_V2_HISTORY_STEPS;
            memcpy(win[i], st->ring[idx], TCN_V2_NUM_FEATURES * sizeof(float));
        }
        tcn_v2_predict_raw(win, objects, st->last_pred);
        for (uint32_t i = 0U; i < 5U; ++i) {
            st->last_fault_probs[i] = sigmoidf_v2(st->last_pred[15U + i]);
        }
        st->has_pred = true;
    }

    if (out) {
        memcpy(out, st->last_pred, TCN_V2_NUM_OUTPUTS * sizeof(float));
    }
}
