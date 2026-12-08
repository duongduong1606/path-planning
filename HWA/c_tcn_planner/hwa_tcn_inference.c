#include "hwa_tcn_inference.h"

#include <math.h>
#include <string.h>

#if defined(HWA_WEIGHTS_INT8) && (HWA_WEIGHTS_INT8 != 0)
#include "hwa_tcn_weights_int8.h"
typedef int8_t hwa_w_t;
#define HWA_W(name)      name##_q8
#define HWA_S(name)      name##_scale
#define HWA_W_VAL(p, i)  ((float)((p)[(i)]))
#define HWA_S_VAL(s, oc) ((s)[(oc)])
#else
typedef float hwa_w_t;
#define HWA_W(name)      name
#define HWA_S(name)      ((const float *)NULL)
#define HWA_W_VAL(p, i)  ((p)[(i)])
#define HWA_S_VAL(s, oc) (1.0F)
#endif

static inline float hwa_clampf(float x, float lo, float hi)
{
    return x < lo ? lo : (x > hi ? hi : x);
}

static inline float hwa_sigmoidf(float x)
{
    if (x >= 0.0F) {
        const float z = expf(-x);
        return 1.0F / (1.0F + z);
    } else {
        const float z = expf(x);
        return z / (1.0F + z);
    }
}

static inline float hwa_siluf(float x)
{
    return x * hwa_sigmoidf(x);
}

/* Channel-first [C][T] LayerNorm across C for active timesteps t = t_start, t_start+t_step, ... */
static void channel_layernorm_strided(float * restrict buf, int C, int T,
                                      int t_start, int t_step,
                                      const float * restrict gamma,
                                      const float * restrict beta,
                                      bool apply_silu)
{
    const float inv_c = 1.0F / (float)C;
    for (int t = t_start; t < T; t += t_step) {
        float mean = 0.0F;
        for (int c = 0; c < C; ++c) {
            mean += buf[c * T + t];
        }
        mean *= inv_c;
        float var = 0.0F;
        for (int c = 0; c < C; ++c) {
            const float d = buf[c * T + t] - mean;
            var += d * d;
        }
        const float inv_std = 1.0F / sqrtf(var * inv_c + 1e-5F);
        if (apply_silu) {
            for (int c = 0; c < C; ++c) {
                const float x = (buf[c * T + t] - mean) * inv_std;
                buf[c * T + t] = hwa_siluf(x * gamma[c] + beta[c]);
            }
        } else {
            for (int c = 0; c < C; ++c) {
                const float x = (buf[c * T + t] - mean) * inv_std;
                buf[c * T + t] = x * gamma[c] + beta[c];
            }
        }
    }
}

/* 1D LayerNorm over [D] */
static void vec_layernorm(float * restrict v, int D,
                          const float * restrict gamma,
                          const float * restrict beta)
{
    const float inv_d = 1.0F / (float)D;
    float mean = 0.0F;
    for (int i = 0; i < D; ++i) mean += v[i];
    mean *= inv_d;
    float var = 0.0F;
    for (int i = 0; i < D; ++i) {
        const float d = v[i] - mean;
        var += d * d;
    }
    const float inv_std = 1.0F / sqrtf(var * inv_d + 1e-5F);
    for (int i = 0; i < D; ++i) {
        v[i] = (v[i] - mean) * inv_std * gamma[i] + beta[i];
    }
}

/* Streaming obs_stem: normalizes one channel at a time (320 B stack instead of 10,880 B obs_cf). */
static void obs_stem_conv1d_s2_streaming(
    const float (*obs_ring)[HWA_NUM_OBS],
    uint32_t oldest,
    float * restrict out, int Cout,
    float curr_obs[HWA_NUM_OBS],
    const hwa_w_t * restrict weight,
    const float * restrict w_scale,
    const float * restrict bias)
{
    const int T_out = HWA_HALF_STEPS;
    for (int oc = 0; oc < Cout; ++oc) {
        float * restrict out_oc = out + oc * T_out;
        for (int i = 0; i < T_out; ++i) out_oc[i] = 0.0F;
    }

    float ch_buf[HWA_HISTORY_STEPS]; /* 320 bytes */
    for (int ic = 0; ic < HWA_NUM_OBS; ++ic) {
        const float mu = hwa_mean[ic];
        const float inv_sd = 1.0F / hwa_std[ic];
        const float lo = hwa_clip_low[ic];
        const float hi = hwa_clip_high[ic];
        for (int t = 0; t < HWA_HISTORY_STEPS; ++t) {
            const uint32_t idx = (oldest + (uint32_t)t) % HWA_HISTORY_STEPS;
            float v = obs_ring[idx][ic];
            if (!isfinite(v)) v = mu;
            v = hwa_clampf(v, lo, hi);
            ch_buf[t] = (v - mu) * inv_sd;
        }
        curr_obs[ic] = ch_buf[HWA_HISTORY_STEPS - 1];

        for (int oc = 0; oc < Cout; ++oc) {
            float * restrict out_oc = out + oc * T_out;
            const hwa_w_t * restrict w_ic = weight + (oc * HWA_NUM_OBS + ic) * 3;
            const float w0 = HWA_W_VAL(w_ic, 0);
            const float w1 = HWA_W_VAL(w_ic, 1);
            const float w2 = HWA_W_VAL(w_ic, 2);
            out_oc[0] += w1 * ch_buf[0] + w2 * ch_buf[1];
            for (int i = 1; i < T_out; ++i) {
                const int base = 2 * i - 1;
                out_oc[i] += w0 * ch_buf[base] + w1 * ch_buf[base + 1] + w2 * ch_buf[base + 2];
            }
        }
    }

    for (int oc = 0; oc < Cout; ++oc) {
        const float b = bias[oc];
        const float sc = HWA_S_VAL(w_scale, oc);
        float * restrict out_oc = out + oc * T_out;
        (void)w_scale;
        for (int i = 0; i < T_out; ++i) {
            out_oc[i] = b + sc * out_oc[i];
        }
    }
}

/* Streaming acc_stem: normalizes one channel at a time (320 B stack instead of 3,200 B acc_cf). */
static void acc_stem_conv1d_s2_streaming(
    const float (*acc_ring)[HWA_OBJ_FEATURES],
    uint32_t oldest,
    float * restrict out, int Cout,
    int i_start, int i_step,
    const hwa_w_t * restrict weight,
    const float * restrict w_scale,
    const float * restrict bias)
{
    const int T_out = HWA_HALF_STEPS;
    for (int oc = 0; oc < Cout; ++oc) {
        float * restrict out_oc = out + oc * T_out;
        for (int i = i_start; i < T_out; i += i_step) out_oc[i] = 0.0F;
    }

    float ch_buf[HWA_HISTORY_STEPS]; /* 320 bytes */
    for (int ic = 0; ic < HWA_OBJ_FEATURES; ++ic) {
        const float inv_sc = 1.0F / hwa_obj_scale[ic];
        for (int t = 0; t < HWA_HISTORY_STEPS; ++t) {
            const uint32_t idx = (oldest + (uint32_t)t) % HWA_HISTORY_STEPS;
            const float *arow = acc_ring[idx];
            if (arow[9] > 0.5F) {
                const float v = isfinite(arow[ic]) ? arow[ic] : 0.0F;
                ch_buf[t] = v * inv_sc;
            } else {
                ch_buf[t] = 0.0F;
            }
        }

        for (int oc = 0; oc < Cout; ++oc) {
            float * restrict out_oc = out + oc * T_out;
            const hwa_w_t * restrict w_ic = weight + (oc * HWA_OBJ_FEATURES + ic) * 3;
            const float w0 = HWA_W_VAL(w_ic, 0);
            const float w1 = HWA_W_VAL(w_ic, 1);
            const float w2 = HWA_W_VAL(w_ic, 2);
            int i = i_start;
            if (i == 0) {
                out_oc[0] += w1 * ch_buf[0] + w2 * ch_buf[1];
                i += i_step;
            }
            for (; i < T_out; i += i_step) {
                const int base = 2 * i - 1;
                out_oc[i] += w0 * ch_buf[base] + w1 * ch_buf[base + 1] + w2 * ch_buf[base + 2];
            }
        }
    }

    for (int oc = 0; oc < Cout; ++oc) {
        const float b = bias[oc];
        const float sc = HWA_S_VAL(w_scale, oc);
        float * restrict out_oc = out + oc * T_out;
        (void)w_scale;
        for (int i = i_start; i < T_out; i += i_step) {
            out_oc[i] = b + sc * out_oc[i];
        }
    }
}

/* CausalConv1d stride=1, k=3, dilation=d, left_pad=2*d for active timesteps t = t_start..T-1 step t_step. */
static void causal_conv1d_s1_strided(const float * restrict in, int Cin, int T,
                                     float * restrict out, int Cout, int dilation,
                                     int t_start, int t_step,
                                     const hwa_w_t * restrict weight,
                                     const float * restrict w_scale,
                                     const float * restrict bias)
{
    const int d1 = dilation;
    const int d2 = 2 * dilation;
    (void)w_scale;
    for (int oc = 0; oc < Cout; ++oc) {
        float * restrict out_oc = out + oc * T;
        for (int t = t_start; t < T; t += t_step) {
            out_oc[t] = 0.0F;
        }
        const hwa_w_t * restrict w_oc = weight + oc * (Cin * 3);
        for (int ic = 0; ic < Cin; ++ic) {
            const float * restrict in_ic = in + ic * T;
            const float w0 = HWA_W_VAL(w_oc, ic * 3 + 0);
            const float w1 = HWA_W_VAL(w_oc, ic * 3 + 1);
            const float w2 = HWA_W_VAL(w_oc, ic * 3 + 2);
            int t = t_start;
            while (t < T && t < d2) {
                float acc = w2 * in_ic[t];
                if (t >= d1) acc += w1 * in_ic[t - d1];
                out_oc[t] += acc;
                t += t_step;
            }
            for (; t < T; t += t_step) {
                out_oc[t] += w0 * in_ic[t - d2] + w1 * in_ic[t - d1] + w2 * in_ic[t];
            }
        }
        const float b = bias[oc];
        const float sc = HWA_S_VAL(w_scale, oc);
        for (int t = t_start; t < T; t += t_step) {
            out_oc[t] = b + sc * out_oc[t];
        }
    }
}

/*
 * Memory-optimal & Receptive-Field-Pruned Gated TCN Block (in-place on buf_io).
 */
static void gated_tcn_block_inplace(
    float * restrict buf_io,
    float * restrict buf_mid,
    int C, int T, int dilation,
    int c1_start, int c1_step,
    int c2_start, int c2_step,
    const hwa_w_t * restrict w1, const float * restrict s1, const float * restrict b1,
    const float * restrict g1, const float * restrict be1,
    const hwa_w_t * restrict w2, const float * restrict s2, const float * restrict b2,
    const float * restrict g2, const float * restrict be2)
{
    causal_conv1d_s1_strided(buf_io, C, T, buf_mid, C, dilation, c1_start, c1_step, w1, s1, b1);
    channel_layernorm_strided(buf_mid, C, T, c1_start, c1_step, g1, be1, true);

    const int d1 = dilation;
    const int d2 = 2 * dilation;
    const int C2 = 2 * C;
    float h2_t[2 * HWA_TCN_CH0]; /* 416 bytes */
    (void)s2;

    for (int t = c2_start; t < T; t += c2_step) {
        const bool has_d1 = (t >= d1);
        const bool has_d2 = (t >= d2);
        for (int oc = 0; oc < C2; ++oc) {
            float acc = 0.0F;
            const hwa_w_t * restrict w_oc = w2 + oc * (C * 3);
            for (int ic = 0; ic < C; ++ic) {
                const float * restrict in_ic = buf_mid + ic * T;
                acc += HWA_W_VAL(w_oc, ic * 3 + 2) * in_ic[t];
                if (has_d1) acc += HWA_W_VAL(w_oc, ic * 3 + 1) * in_ic[t - d1];
                if (has_d2) acc += HWA_W_VAL(w_oc, ic * 3 + 0) * in_ic[t - d2];
            }
            h2_t[oc] = b2[oc] + HWA_S_VAL(s2, oc) * acc;
        }
        vec_layernorm(h2_t, C2, g2, be2);
        for (int c = 0; c < C; ++c) {
            const float gated = hwa_siluf(h2_t[c]) * hwa_sigmoidf(h2_t[C + c]);
            buf_io[c * T + t] = hwa_siluf(gated + buf_io[c * T + t]);
        }
    }
}

static void linear_layer(const float * restrict in, int Din,
                         float * restrict out, int Dout,
                         const hwa_w_t * restrict weight,
                         const float * restrict w_scale,
                         const float * restrict bias)
{
    (void)w_scale;
    for (int o = 0; o < Dout; ++o) {
        float acc = 0.0F;
        const hwa_w_t * restrict w_o = weight + o * Din;
        for (int i = 0; i < Din; ++i) {
            acc += HWA_W_VAL(w_o, i) * in[i];
        }
        out[o] = bias[o] + HWA_S_VAL(w_scale, o) * acc;
    }
}

/* Encode one zone (4 slots) across 4 recent frames via pointer table (zero copy from ring). */
static void encode_zone_temporal_ptrs(
    const float (*frames[4])[HWA_OBJ_FEATURES],
    int slot_start,
    float out_curr_max[HWA_OBJ_EMB],
    float out_temp_mean[HWA_OBJ_EMB])
{
    bool has_curr = false;
    float curr_max[HWA_OBJ_EMB];
    float temp_sum[HWA_OBJ_EMB];
    int valid_cnt = 0;

    for (int d = 0; d < HWA_OBJ_EMB; ++d) {
        curr_max[d] = -1e9F;
        temp_sum[d] = 0.0F;
    }

    for (int t = 0; t < 4; ++t) {
        for (int k = 0; k < 4; ++k) {
            const float *obj = frames[t][slot_start + k];
            if (obj[9] <= 0.5F) continue;
            float x[HWA_OBJ_FEATURES];
            for (int f = 0; f < HWA_OBJ_FEATURES; ++f) {
                x[f] = obj[f] / hwa_obj_scale[f];
            }
            float h1[HWA_OBJ_EMB];
            float h2[HWA_OBJ_EMB];
            linear_layer(x, HWA_OBJ_FEATURES, h1, HWA_OBJ_EMB,
                         HWA_W(hwa_obj_fc1_weight), HWA_S(hwa_obj_fc1_weight), hwa_obj_fc1_bias);
            for (int d = 0; d < HWA_OBJ_EMB; ++d) h1[d] = hwa_siluf(h1[d]);
            linear_layer(h1, HWA_OBJ_EMB, h2, HWA_OBJ_EMB,
                         HWA_W(hwa_obj_fc2_weight), HWA_S(hwa_obj_fc2_weight), hwa_obj_fc2_bias);
            for (int d = 0; d < HWA_OBJ_EMB; ++d) h2[d] = hwa_siluf(h2[d]);

            valid_cnt += 1;
            for (int d = 0; d < HWA_OBJ_EMB; ++d) {
                temp_sum[d] += h2[d];
            }
            if (t == 3) {
                has_curr = true;
                for (int d = 0; d < HWA_OBJ_EMB; ++d) {
                    if (h2[d] > curr_max[d]) curr_max[d] = h2[d];
                }
            }
        }
    }

    const float denom = (valid_cnt > 0) ? (float)valid_cnt : 1.0F;
    for (int d = 0; d < HWA_OBJ_EMB; ++d) {
        out_curr_max[d] = has_curr ? curr_max[d] : 0.0F;
        out_temp_mean[d] = temp_sum[d] / denom;
    }
}

void hwa_tcn_reset(hwa_tcn_state_t *st)
{
    if (st == NULL) return;
    memset(st, 0, sizeof(*st));
}

/*
 * Core unified forward pass:
 *   - Streaming obs_stem & acc_stem (no obs_cf 10.9 KB or acc_cf 3.2 KB arrays)
 *   - Shared workspace: buf_a (8,320 B) + union(buf_b 8,320 B | abuf_a+abuf_b 6,400 B) = 16,640 B!
 */
static void hwa_tcn_predict_core(
    const float (*obs_ring)[HWA_NUM_OBS],
    const float (*acc_ring)[HWA_OBJ_FEATURES],
    uint32_t oldest,
    const float (*surr_frames[4])[HWA_OBJ_FEATURES],
    float out_flat[HWA_OUT_TOTAL])
{
    float buf_a[HWA_TCN_CH0 * HWA_HALF_STEPS];
    union {
        float buf_b[HWA_TCN_CH0 * HWA_HALF_STEPS];
        struct {
            float abuf_a[HWA_ACC_CH * HWA_HALF_STEPS];
            float abuf_b[HWA_ACC_CH * HWA_HALF_STEPS];
        } acc;
    } ws;

    float curr_obs[HWA_NUM_OBS];

    /* 1. Streaming 40 Hz -> 20 Hz obs stem */
    obs_stem_conv1d_s2_streaming(obs_ring, oldest, buf_a, HWA_TCN_CH0, curr_obs,
                                 HWA_W(hwa_obs_stem_conv_conv_weight),
                                 HWA_S(hwa_obs_stem_conv_conv_weight),
                                 hwa_obs_stem_conv_conv_bias);
    channel_layernorm_strided(buf_a, HWA_TCN_CH0, HWA_HALF_STEPS, 0, 1,
                              hwa_obs_stem_norm_norm_weight, hwa_obs_stem_norm_norm_bias, true);

    /* 4 Gated Causal Dilated TCN blocks with Exact Receptive-Field Pruning */
    gated_tcn_block_inplace(buf_a, ws.buf_b, HWA_TCN_CH0, HWA_HALF_STEPS, 1,
                            0, 1, 1, 2,
                            HWA_W(hwa_tcn_0_conv1_conv_weight), HWA_S(hwa_tcn_0_conv1_conv_weight),
                            hwa_tcn_0_conv1_conv_bias, hwa_tcn_0_norm1_norm_weight, hwa_tcn_0_norm1_norm_bias,
                            HWA_W(hwa_tcn_0_conv2_conv_weight), HWA_S(hwa_tcn_0_conv2_conv_weight),
                            hwa_tcn_0_conv2_conv_bias, hwa_tcn_0_norm2_norm_weight, hwa_tcn_0_norm2_norm_bias);
    gated_tcn_block_inplace(buf_a, ws.buf_b, HWA_TCN_CH1, HWA_HALF_STEPS, 2,
                            1, 2, 3, 4,
                            HWA_W(hwa_tcn_1_conv1_conv_weight), HWA_S(hwa_tcn_1_conv1_conv_weight),
                            hwa_tcn_1_conv1_conv_bias, hwa_tcn_1_norm1_norm_weight, hwa_tcn_1_norm1_norm_bias,
                            HWA_W(hwa_tcn_1_conv2_conv_weight), HWA_S(hwa_tcn_1_conv2_conv_weight),
                            hwa_tcn_1_conv2_conv_bias, hwa_tcn_1_norm2_norm_weight, hwa_tcn_1_norm2_norm_bias);
    gated_tcn_block_inplace(buf_a, ws.buf_b, HWA_TCN_CH2, HWA_HALF_STEPS, 4,
                            3, 4, 7, 8,
                            HWA_W(hwa_tcn_2_conv1_conv_weight), HWA_S(hwa_tcn_2_conv1_conv_weight),
                            hwa_tcn_2_conv1_conv_bias, hwa_tcn_2_norm1_norm_weight, hwa_tcn_2_norm1_norm_bias,
                            HWA_W(hwa_tcn_2_conv2_conv_weight), HWA_S(hwa_tcn_2_conv2_conv_weight),
                            hwa_tcn_2_conv2_conv_bias, hwa_tcn_2_norm2_norm_weight, hwa_tcn_2_norm2_norm_bias);
    gated_tcn_block_inplace(buf_a, ws.buf_b, HWA_TCN_CH3, HWA_HALF_STEPS, 8,
                            23, 8, 39, 8,
                            HWA_W(hwa_tcn_3_conv1_conv_weight), HWA_S(hwa_tcn_3_conv1_conv_weight),
                            hwa_tcn_3_conv1_conv_bias, hwa_tcn_3_norm1_norm_weight, hwa_tcn_3_norm1_norm_bias,
                            HWA_W(hwa_tcn_3_conv2_conv_weight), HWA_S(hwa_tcn_3_conv2_conv_weight),
                            hwa_tcn_3_conv2_conv_bias, hwa_tcn_3_norm2_norm_weight, hwa_tcn_3_norm2_norm_bias);

    /* Save final TCN embedding [52] before reusing ws for ACC branch */
    float fusion[HWA_FUSION_IN];
    int pos = 0;
    for (int c = 0; c < HWA_TCN_CH3; ++c) {
        fusion[pos++] = buf_a[c * HWA_HALF_STEPS + (HWA_HALF_STEPS - 1)];
    }
    for (int f = 0; f < HWA_NUM_OBS; ++f) {
        fusion[pos++] = curr_obs[f];
    }

    /* 2. ACC Target 2.0 s Breadcrumb Encoder (Slot 8) — Streaming + Receptive-Field Pruned */
    float acc_emb[HWA_ACC_CH];
    bool acc_has_any = false;
    for (int t = 0; t < HWA_HISTORY_STEPS; ++t) {
        const uint32_t idx = (oldest + (uint32_t)t) % HWA_HISTORY_STEPS;
        if (acc_ring[idx][9] > 0.5F) {
            acc_has_any = true;
            break;
        }
    }
    if (!acc_has_any) {
        memset(acc_emb, 0, sizeof(acc_emb));
    } else {
        acc_stem_conv1d_s2_streaming(acc_ring, oldest, ws.acc.abuf_a, HWA_ACC_CH, 11, 2,
                                     HWA_W(hwa_acc_stem_conv_weight),
                                     HWA_S(hwa_acc_stem_conv_weight),
                                     hwa_acc_stem_conv_bias);
        channel_layernorm_strided(ws.acc.abuf_a, HWA_ACC_CH, HWA_HALF_STEPS, 11, 2,
                                  hwa_acc_norm0_norm_weight, hwa_acc_norm0_norm_bias, true);

        causal_conv1d_s1_strided(ws.acc.abuf_a, HWA_ACC_CH, HWA_HALF_STEPS,
                                 ws.acc.abuf_b, HWA_ACC_CH, 2, 15, 4,
                                 HWA_W(hwa_acc_conv1_conv_weight), HWA_S(hwa_acc_conv1_conv_weight),
                                 hwa_acc_conv1_conv_bias);
        channel_layernorm_strided(ws.acc.abuf_b, HWA_ACC_CH, HWA_HALF_STEPS, 15, 4,
                                  hwa_acc_norm1_norm_weight, hwa_acc_norm1_norm_bias, true);

        causal_conv1d_s1_strided(ws.acc.abuf_b, HWA_ACC_CH, HWA_HALF_STEPS,
                                 ws.acc.abuf_a, HWA_ACC_CH, 4, 23, 8,
                                 HWA_W(hwa_acc_conv2_conv_weight), HWA_S(hwa_acc_conv2_conv_weight),
                                 hwa_acc_conv2_conv_bias);
        channel_layernorm_strided(ws.acc.abuf_a, HWA_ACC_CH, HWA_HALF_STEPS, 23, 8,
                                  hwa_acc_norm2_norm_weight, hwa_acc_norm2_norm_bias, true);

        causal_conv1d_s1_strided(ws.acc.abuf_a, HWA_ACC_CH, HWA_HALF_STEPS,
                                 ws.acc.abuf_b, HWA_ACC_CH, 8, 39, 8,
                                 HWA_W(hwa_acc_conv3_conv_weight), HWA_S(hwa_acc_conv3_conv_weight),
                                 hwa_acc_conv3_conv_bias);
        channel_layernorm_strided(ws.acc.abuf_b, HWA_ACC_CH, HWA_HALF_STEPS, 39, 8,
                                  hwa_acc_norm3_norm_weight, hwa_acc_norm3_norm_bias, true);

        for (int c = 0; c < HWA_ACC_CH; ++c) {
            acc_emb[c] = ws.acc.abuf_b[c * HWA_HALF_STEPS + (HWA_HALF_STEPS - 1)];
        }
    }

    /* 3. Role-Tagged Surround Zones (Left 0..3, Right 4..7, Front 8..11) */
    float l_max[HWA_OBJ_EMB], l_mean[HWA_OBJ_EMB];
    float r_max[HWA_OBJ_EMB], r_mean[HWA_OBJ_EMB];
    float f_max[HWA_OBJ_EMB], f_mean[HWA_OBJ_EMB];
    encode_zone_temporal_ptrs(surr_frames, 0, l_max, l_mean);
    encode_zone_temporal_ptrs(surr_frames, 4, r_max, r_mean);
    encode_zone_temporal_ptrs(surr_frames, 8, f_max, f_mean);

    /* 4. Complete Fusion Vector [226] */
    for (int c = 0; c < HWA_ACC_CH; ++c) fusion[pos++] = acc_emb[c];
    for (int d = 0; d < HWA_OBJ_EMB; ++d) fusion[pos++] = l_max[d];
    for (int d = 0; d < HWA_OBJ_EMB; ++d) fusion[pos++] = l_mean[d];
    for (int d = 0; d < HWA_OBJ_EMB; ++d) fusion[pos++] = r_max[d];
    for (int d = 0; d < HWA_OBJ_EMB; ++d) fusion[pos++] = r_mean[d];
    for (int d = 0; d < HWA_OBJ_EMB; ++d) fusion[pos++] = f_max[d];
    for (int d = 0; d < HWA_OBJ_EMB; ++d) fusion[pos++] = f_mean[d];

    /* Trunk FC1 -> LayerNorm -> SiLU -> FC2 -> LayerNorm -> SiLU */
    float h1[HWA_TRUNK_DIM];
    float h2[HWA_TRUNK_DIM];
    linear_layer(fusion, HWA_FUSION_IN, h1, HWA_TRUNK_DIM,
                 HWA_W(hwa_trunk_fc1_weight), HWA_S(hwa_trunk_fc1_weight), hwa_trunk_fc1_bias);
    vec_layernorm(h1, HWA_TRUNK_DIM, hwa_trunk_norm1_weight, hwa_trunk_norm1_bias);
    for (int i = 0; i < HWA_TRUNK_DIM; ++i) h1[i] = hwa_siluf(h1[i]);

    linear_layer(h1, HWA_TRUNK_DIM, h2, HWA_TRUNK_DIM,
                 HWA_W(hwa_trunk_fc2_weight), HWA_S(hwa_trunk_fc2_weight), hwa_trunk_fc2_bias);
    vec_layernorm(h2, HWA_TRUNK_DIM, hwa_trunk_norm2_weight, hwa_trunk_norm2_bias);
    for (int i = 0; i < HWA_TRUNK_DIM; ++i) h2[i] = hwa_siluf(h2[i]);

    /* 5. Multi-Task Heads -> out_flat[30] */
    linear_layer(h2, HWA_TRUNK_DIM, out_flat + 0,  HWA_OUT_TRAJ,
                 HWA_W(hwa_traj_head_weight), HWA_S(hwa_traj_head_weight), hwa_traj_head_bias);
#if HWA_USE_POLY_RESIDUAL
    {
        const uint32_t last_idx = (oldest + (uint32_t)(HWA_HISTORY_STEPS - 1)) % (uint32_t)HWA_HISTORY_STEPS;
        float raw[HWA_NUM_OBS];
        for (int c = 0; c < HWA_NUM_OBS; ++c) {
            raw[c] = hwa_clampf(obs_ring[last_idx][c], hwa_clip_low[c], hwa_clip_high[c]);
        }
        const bool l_ok = (raw[8] >= 0.20F) && (raw[10] < 1.5F);
        const bool r_ok = (raw[9] >= 0.20F) && (raw[11] < 1.5F);
        const bool both_ok = l_ok && r_ok;
        const float lw = hwa_clampf(raw[22], 2.2F, 5.5F);
        const float c0 = both_ok ? (0.5F * (raw[0] + raw[4]))
                       : (l_ok ? (raw[0] - 0.5F * lw) : (r_ok ? (raw[4] + 0.5F * lw) : 0.0F));
        const float c1 = both_ok ? (0.5F * (raw[1] + raw[5]))
                       : (l_ok ? raw[1] : (r_ok ? raw[5] : 0.0F));
        const float c2 = both_ok ? (0.5F * (raw[2] + raw[6]))
                       : (l_ok ? raw[2] : (r_ok ? raw[6] : 0.0F));
        const float v = hwa_clampf(raw[28], 0.0F, 45.0F);
        static const float wp_times[5] = { 0.5F, 1.0F, 1.5F, 2.0F, 2.5F };
        for (int m = 0; m < 5; ++m) {
            const float x = v * wp_times[m];
            const float y_base = hwa_clampf(c0 + c1 * x + c2 * x * x, -12.0F, 12.0F);
            out_flat[m] += y_base;
        }
    }
#endif
    out_flat[7] = hwa_clampf(out_flat[7], -4.5F, 2.0F);
    linear_layer(h2, HWA_TRUNK_DIM, out_flat + 8,  HWA_OUT_CENTER,
                 HWA_W(hwa_center_head_weight), HWA_S(hwa_center_head_weight), hwa_center_head_bias);
    linear_layer(h2, HWA_TRUNK_DIM, out_flat + 14, HWA_OUT_MODE,
                 HWA_W(hwa_mode_head_weight), HWA_S(hwa_mode_head_weight), hwa_mode_head_bias);
    linear_layer(h2, HWA_TRUNK_DIM, out_flat + 20, HWA_OUT_AUX,
                 HWA_W(hwa_lcc_aux_head_weight), HWA_S(hwa_lcc_aux_head_weight), hwa_lcc_aux_head_bias);
    linear_layer(h2, HWA_TRUNK_DIM, out_flat + 24, HWA_OUT_ANOM,
                 HWA_W(hwa_anom_head_weight), HWA_S(hwa_anom_head_weight), hwa_anom_head_bias);
}

void hwa_tcn_predict_raw(
    const float raw_obs[HWA_HISTORY_STEPS][HWA_NUM_OBS],
    const float acc_hist[HWA_HISTORY_STEPS][HWA_OBJ_FEATURES],
    const float recent_objs[4][HWA_MAX_OBJECTS][HWA_OBJ_FEATURES],
    float out_flat[HWA_OUT_TOTAL])
{
    const float (*surr_ptrs[4])[HWA_OBJ_FEATURES] = {
        recent_objs[0], recent_objs[1], recent_objs[2], recent_objs[3]
    };
    hwa_tcn_predict_core(raw_obs, acc_hist, 0U, surr_ptrs, out_flat);
}

void hwa_tcn_unpack_output(const float out_flat[HWA_OUT_TOTAL], hwa_tcn_output_t *out)
{
    for (int i = 0; i < 5; ++i) out->wp5[i] = out_flat[i];
    out->y_dot_T = out_flat[5];
    out->y_ddot_T = out_flat[6];
    out->log_sigma_y = out_flat[7];

    for (int i = 0; i < 5; ++i) out->clean_center_y[i] = out_flat[8 + i];
    out->clean_lane_width = out_flat[13];

    int best_m = 0;
    float best_v = out_flat[14];
    for (int m = 0; m < 6; ++m) {
        out->mode_logits[m] = out_flat[14 + m];
        if (out->mode_logits[m] > best_v) {
            best_v = out->mode_logits[m];
            best_m = m;
        }
    }
    out->mode_id = best_m;

    out->desired_offset_m = out_flat[20];
    out->opp_lane_blocked_prob = hwa_sigmoidf(out_flat[21]);
    out->lf_entry_ok_prob = hwa_sigmoidf(out_flat[22]);
    out->lf_maintain_ok_prob = hwa_sigmoidf(out_flat[23]);

    for (int a = 0; a < 6; ++a) {
        out->anom_probs[a] = hwa_sigmoidf(out_flat[24 + a]);
    }
}

void hwa_tcn_step(
    hwa_tcn_state_t *st,
    const float obs[HWA_NUM_OBS],
    const float objs12[HWA_MAX_OBJECTS][HWA_OBJ_FEATURES],
    uint32_t infer_every_n,
    hwa_tcn_output_t *out)
{
    if (st->count == 0U) {
        for (int t = 0; t < HWA_HISTORY_STEPS; ++t) {
            memcpy(st->obs_ring[t], obs, sizeof(float) * HWA_NUM_OBS);
            memcpy(st->acc_ring[t], objs12[HWA_ACC_SLOT], sizeof(float) * HWA_OBJ_FEATURES);
        }
        for (uint32_t s = 0U; s < HWA_SURR_RING_CAP; ++s) {
            memcpy(st->surr_ring[s], objs12, sizeof(float) * HWA_MAX_OBJECTS * HWA_OBJ_FEATURES);
        }
        st->head = HWA_HISTORY_STEPS - 1U;
        st->surr_head = HWA_SURR_RING_CAP - 1U;
        st->count = HWA_HISTORY_STEPS;
    } else {
        st->head = (st->head + 1U) % HWA_HISTORY_STEPS;
        memcpy(st->obs_ring[st->head], obs, sizeof(float) * HWA_NUM_OBS);
        memcpy(st->acc_ring[st->head], objs12[HWA_ACC_SLOT], sizeof(float) * HWA_OBJ_FEATURES);

        st->surr_head = (st->surr_head + 1U) & (HWA_SURR_RING_CAP - 1U);
        memcpy(st->surr_ring[st->surr_head], objs12, sizeof(float) * HWA_MAX_OBJECTS * HWA_OBJ_FEATURES);
        if (st->count < HWA_HISTORY_STEPS) st->count++;
    }

    const uint32_t step_id = st->step_counter++;
    const uint32_t period = (infer_every_n == 0U) ? 1U : infer_every_n;
    if (st->has_pred && (step_id % period != 0U)) {
        *out = st->last_out;
        return;
    }

    const uint32_t oldest = (st->head + 1U) % HWA_HISTORY_STEPS;
    const float (*surr_ptrs[4])[HWA_OBJ_FEATURES];
    for (int k = 0; k < 4; ++k) {
        const uint32_t back = (uint32_t)((3 - k) * 2);
        const uint32_t sidx = (st->surr_head + HWA_SURR_RING_CAP - back) & (HWA_SURR_RING_CAP - 1U);
        surr_ptrs[k] = st->surr_ring[sidx];
    }

    float out_flat[HWA_OUT_TOTAL];
    hwa_tcn_predict_core(st->obs_ring, st->acc_ring, oldest, surr_ptrs, out_flat);
    hwa_tcn_unpack_output(out_flat, out);
    st->last_out = *out;
    st->has_pred = true;
}
