#include "hwa_tcn_inference.h"

#include <math.h>
#include <string.h>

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

/* Channel-first [C][T] LayerNorm across C for each time step t */
static void channel_layernorm(float *buf, int C, int T,
                              const float *gamma, const float *beta)
{
    const float inv_c = 1.0F / (float)C;
    for (int t = 0; t < T; ++t) {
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
        for (int c = 0; c < C; ++c) {
            const float x = (buf[c * T + t] - mean) * inv_std;
            buf[c * T + t] = x * gamma[c] + beta[c];
        }
    }
}

/* 1D LayerNorm over [D] */
static void vec_layernorm(float *v, int D, const float *gamma, const float *beta)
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

/* CausalConv1d stride=2, k=3, dilation=1, left_pad=1:
 * out[oc][i] uses in[ic][2*i - 1 + k] for k=0,1,2 (zero if idx < 0).
 * Input: [Cin][T_in], Output: [Cout][T_in/2]. */
static void causal_conv1d_s2(const float *in, int Cin, int T_in,
                             float *out, int Cout,
                             const float *weight, const float *bias)
{
    const int T_out = T_in / 2;
    for (int oc = 0; oc < Cout; ++oc) {
        const float b = bias[oc];
        float *out_oc = out + oc * T_out;
        for (int i = 0; i < T_out; ++i) {
            out_oc[i] = b;
        }
        const float *w_oc = weight + oc * (Cin * 3);
        for (int ic = 0; ic < Cin; ++ic) {
            const float *in_ic = in + ic * T_in;
            const float w0 = w_oc[ic * 3 + 0];
            const float w1 = w_oc[ic * 3 + 1];
            const float w2 = w_oc[ic * 3 + 2];
            /* i = 0: idx = -1 (pad 0), 0, 1 */
            out_oc[0] += w1 * in_ic[0] + w2 * in_ic[1];
            for (int i = 1; i < T_out; ++i) {
                const int base = 2 * i - 1;
                out_oc[i] += w0 * in_ic[base] + w1 * in_ic[base + 1] + w2 * in_ic[base + 2];
            }
        }
    }
}

/* CausalConv1d stride=1, k=3, dilation=d, left_pad=2*d:
 * out[oc][t] uses in[ic][t - 2*d], in[ic][t - d], in[ic][t] (zero if idx < 0). */
static void causal_conv1d_s1(const float *in, int Cin, int T,
                             float *out, int Cout, int dilation,
                             const float *weight, const float *bias)
{
    const int d1 = dilation;
    const int d2 = 2 * dilation;
    for (int oc = 0; oc < Cout; ++oc) {
        const float b = bias[oc];
        float *out_oc = out + oc * T;
        for (int t = 0; t < T; ++t) {
            out_oc[t] = b;
        }
        const float *w_oc = weight + oc * (Cin * 3);
        for (int ic = 0; ic < Cin; ++ic) {
            const float *in_ic = in + ic * T;
            const float w0 = w_oc[ic * 3 + 0];
            const float w1 = w_oc[ic * 3 + 1];
            const float w2 = w_oc[ic * 3 + 2];
            for (int t = 0; t < T; ++t) {
                float acc = w2 * in_ic[t];
                if (t >= d1) acc += w1 * in_ic[t - d1];
                if (t >= d2) acc += w0 * in_ic[t - d2];
                out_oc[t] += acc;
            }
        }
    }
}

static void gated_tcn_block(const float *in, float *out, int C, int T, int dilation,
                            const float *w1, const float *b1, const float *g1, const float *be1,
                            const float *w2, const float *b2, const float *g2, const float *be2)
{
    float h1[HWA_TCN_CH0 * HWA_HALF_STEPS];
    float h2[2 * HWA_TCN_CH0 * HWA_HALF_STEPS];

    causal_conv1d_s1(in, C, T, h1, C, dilation, w1, b1);
    channel_layernorm(h1, C, T, g1, be1);
    for (int i = 0; i < C * T; ++i) {
        h1[i] = hwa_siluf(h1[i]);
    }

    causal_conv1d_s1(h1, C, T, h2, 2 * C, dilation, w2, b2);
    channel_layernorm(h2, 2 * C, T, g2, be2);

    const int CT = C * T;
    for (int i = 0; i < CT; ++i) {
        const float a = h2[i];
        const float b = h2[CT + i];
        const float gated = hwa_siluf(a) * hwa_sigmoidf(b);
        out[i] = hwa_siluf(gated + in[i]);
    }
}

static void linear_layer(const float *in, int Din, float *out, int Dout,
                         const float *weight, const float *bias)
{
    for (int o = 0; o < Dout; ++o) {
        float acc = bias[o];
        const float *w_o = weight + o * Din;
        for (int i = 0; i < Din; ++i) {
            acc += w_o[i] * in[i];
        }
        out[o] = acc;
    }
}

/* Encode one zone (4 slots) across 4 recent frames -> (curr_max[D], temp_mean[D]) */
static void encode_zone_temporal(
    const float recent_objs[4][HWA_MAX_OBJECTS][HWA_OBJ_FEATURES],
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
            const float *obj = recent_objs[t][slot_start + k];
            if (obj[9] <= 0.5F) continue;
            float x[HWA_OBJ_FEATURES];
            for (int f = 0; f < HWA_OBJ_FEATURES; ++f) {
                x[f] = obj[f] / hwa_obj_scale[f];
            }
            float h1[HWA_OBJ_EMB];
            float h2[HWA_OBJ_EMB];
            linear_layer(x, HWA_OBJ_FEATURES, h1, HWA_OBJ_EMB, hwa_obj_fc1_weight, hwa_obj_fc1_bias);
            for (int d = 0; d < HWA_OBJ_EMB; ++d) h1[d] = hwa_siluf(h1[d]);
            linear_layer(h1, HWA_OBJ_EMB, h2, HWA_OBJ_EMB, hwa_obj_fc2_weight, hwa_obj_fc2_bias);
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

void hwa_tcn_predict_raw(
    const float raw_obs[HWA_HISTORY_STEPS][HWA_NUM_OBS],
    const float acc_hist[HWA_HISTORY_STEPS][HWA_OBJ_FEATURES],
    const float recent_objs[4][HWA_MAX_OBJECTS][HWA_OBJ_FEATURES],
    float out_flat[HWA_OUT_TOTAL])
{
    /* 1. Normalize obs into channel-first [34][80] and keep curr_obs[34] */
    float obs_cf[HWA_NUM_OBS * HWA_HISTORY_STEPS];
    float curr_obs[HWA_NUM_OBS];
    for (int t = 0; t < HWA_HISTORY_STEPS; ++t) {
        for (int f = 0; f < HWA_NUM_OBS; ++f) {
            float v = raw_obs[t][f];
            if (!isfinite(v)) v = hwa_mean[f];
            v = hwa_clampf(v, hwa_clip_low[f], hwa_clip_high[f]);
            const float vn = (v - hwa_mean[f]) / hwa_std[f];
            obs_cf[f * HWA_HISTORY_STEPS + t] = vn;
            if (t == HWA_HISTORY_STEPS - 1) {
                curr_obs[f] = vn;
            }
        }
    }

    /* Main 40 Hz -> 20 Hz stem + 4 Gated Causal Dilated TCN blocks */
    float buf_a[HWA_TCN_CH0 * HWA_HALF_STEPS];
    float buf_b[HWA_TCN_CH0 * HWA_HALF_STEPS];

    causal_conv1d_s2(obs_cf, HWA_NUM_OBS, HWA_HISTORY_STEPS, buf_a, HWA_TCN_CH0,
                     hwa_obs_stem_conv_conv_weight, hwa_obs_stem_conv_conv_bias);
    channel_layernorm(buf_a, HWA_TCN_CH0, HWA_HALF_STEPS,
                      hwa_obs_stem_norm_norm_weight, hwa_obs_stem_norm_norm_bias);
    for (int i = 0; i < HWA_TCN_CH0 * HWA_HALF_STEPS; ++i) {
        buf_a[i] = hwa_siluf(buf_a[i]);
    }

    gated_tcn_block(buf_a, buf_b, HWA_TCN_CH0, HWA_HALF_STEPS, 1,
                    hwa_tcn_0_conv1_conv_weight, hwa_tcn_0_conv1_conv_bias,
                    hwa_tcn_0_norm1_norm_weight, hwa_tcn_0_norm1_norm_bias,
                    hwa_tcn_0_conv2_conv_weight, hwa_tcn_0_conv2_conv_bias,
                    hwa_tcn_0_norm2_norm_weight, hwa_tcn_0_norm2_norm_bias);
    gated_tcn_block(buf_b, buf_a, HWA_TCN_CH1, HWA_HALF_STEPS, 2,
                    hwa_tcn_1_conv1_conv_weight, hwa_tcn_1_conv1_conv_bias,
                    hwa_tcn_1_norm1_norm_weight, hwa_tcn_1_norm1_norm_bias,
                    hwa_tcn_1_conv2_conv_weight, hwa_tcn_1_conv2_conv_bias,
                    hwa_tcn_1_norm2_norm_weight, hwa_tcn_1_norm2_norm_bias);
    gated_tcn_block(buf_a, buf_b, HWA_TCN_CH2, HWA_HALF_STEPS, 4,
                    hwa_tcn_2_conv1_conv_weight, hwa_tcn_2_conv1_conv_bias,
                    hwa_tcn_2_norm1_norm_weight, hwa_tcn_2_norm1_norm_bias,
                    hwa_tcn_2_conv2_conv_weight, hwa_tcn_2_conv2_conv_bias,
                    hwa_tcn_2_norm2_norm_weight, hwa_tcn_2_norm2_norm_bias);
    gated_tcn_block(buf_b, buf_a, HWA_TCN_CH3, HWA_HALF_STEPS, 8,
                    hwa_tcn_3_conv1_conv_weight, hwa_tcn_3_conv1_conv_bias,
                    hwa_tcn_3_norm1_norm_weight, hwa_tcn_3_norm1_norm_bias,
                    hwa_tcn_3_conv2_conv_weight, hwa_tcn_3_conv2_conv_bias,
                    hwa_tcn_3_norm2_norm_weight, hwa_tcn_3_norm2_norm_bias);

    /* 2. ACC Target 2.0 s Breadcrumb Encoder (Slot 8) */
    float acc_emb[HWA_ACC_CH];
    bool acc_has_any = false;
    for (int t = 0; t < HWA_HISTORY_STEPS; ++t) {
        if (acc_hist[t][9] > 0.5F) {
            acc_has_any = true;
            break;
        }
    }
    if (!acc_has_any) {
        memset(acc_emb, 0, sizeof(acc_emb));
    } else {
        float acc_cf[HWA_OBJ_FEATURES * HWA_HISTORY_STEPS];
        for (int t = 0; t < HWA_HISTORY_STEPS; ++t) {
            const float valid = (acc_hist[t][9] > 0.5F) ? 1.0F : 0.0F;
            for (int f = 0; f < HWA_OBJ_FEATURES; ++f) {
                float v = acc_hist[t][f];
                if (!isfinite(v)) v = 0.0F;
                acc_cf[f * HWA_HISTORY_STEPS + t] = (v / hwa_obj_scale[f]) * valid;
            }
        }
        float abuf_a[HWA_ACC_CH * HWA_HALF_STEPS];
        float abuf_b[HWA_ACC_CH * HWA_HALF_STEPS];
        causal_conv1d_s2(acc_cf, HWA_OBJ_FEATURES, HWA_HISTORY_STEPS, abuf_a, HWA_ACC_CH,
                         hwa_acc_stem_conv_weight, hwa_acc_stem_conv_bias);
        channel_layernorm(abuf_a, HWA_ACC_CH, HWA_HALF_STEPS,
                          hwa_acc_norm0_norm_weight, hwa_acc_norm0_norm_bias);
        for (int i = 0; i < HWA_ACC_CH * HWA_HALF_STEPS; ++i) abuf_a[i] = hwa_siluf(abuf_a[i]);

        causal_conv1d_s1(abuf_a, HWA_ACC_CH, HWA_HALF_STEPS, abuf_b, HWA_ACC_CH, 2,
                         hwa_acc_conv1_conv_weight, hwa_acc_conv1_conv_bias);
        channel_layernorm(abuf_b, HWA_ACC_CH, HWA_HALF_STEPS,
                          hwa_acc_norm1_norm_weight, hwa_acc_norm1_norm_bias);
        for (int i = 0; i < HWA_ACC_CH * HWA_HALF_STEPS; ++i) abuf_b[i] = hwa_siluf(abuf_b[i]);

        causal_conv1d_s1(abuf_b, HWA_ACC_CH, HWA_HALF_STEPS, abuf_a, HWA_ACC_CH, 4,
                         hwa_acc_conv2_conv_weight, hwa_acc_conv2_conv_bias);
        channel_layernorm(abuf_a, HWA_ACC_CH, HWA_HALF_STEPS,
                          hwa_acc_norm2_norm_weight, hwa_acc_norm2_norm_bias);
        for (int i = 0; i < HWA_ACC_CH * HWA_HALF_STEPS; ++i) abuf_a[i] = hwa_siluf(abuf_a[i]);

        causal_conv1d_s1(abuf_a, HWA_ACC_CH, HWA_HALF_STEPS, abuf_b, HWA_ACC_CH, 8,
                         hwa_acc_conv3_conv_weight, hwa_acc_conv3_conv_bias);
        channel_layernorm(abuf_b, HWA_ACC_CH, HWA_HALF_STEPS,
                          hwa_acc_norm3_norm_weight, hwa_acc_norm3_norm_bias);
        for (int c = 0; c < HWA_ACC_CH; ++c) {
            acc_emb[c] = hwa_siluf(abuf_b[c * HWA_HALF_STEPS + (HWA_HALF_STEPS - 1)]);
        }
    }

    /* 3. Role-Tagged Surround Zones (Left 0..3, Right 4..7, Front 8..11) */
    float l_max[HWA_OBJ_EMB], l_mean[HWA_OBJ_EMB];
    float r_max[HWA_OBJ_EMB], r_mean[HWA_OBJ_EMB];
    float f_max[HWA_OBJ_EMB], f_mean[HWA_OBJ_EMB];
    encode_zone_temporal(recent_objs, 0, l_max, l_mean);
    encode_zone_temporal(recent_objs, 4, r_max, r_mean);
    encode_zone_temporal(recent_objs, 8, f_max, f_mean);

    /* 4. Concatenate Fusion Vector [266] */
    float fusion[HWA_FUSION_IN];
    int pos = 0;
    for (int c = 0; c < HWA_TCN_CH3; ++c) {
        fusion[pos++] = buf_a[c * HWA_HALF_STEPS + (HWA_HALF_STEPS - 1)];
    }
    for (int f = 0; f < HWA_NUM_OBS; ++f) fusion[pos++] = curr_obs[f];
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
    linear_layer(fusion, HWA_FUSION_IN, h1, HWA_TRUNK_DIM, hwa_trunk_fc1_weight, hwa_trunk_fc1_bias);
    vec_layernorm(h1, HWA_TRUNK_DIM, hwa_trunk_norm1_weight, hwa_trunk_norm1_bias);
    for (int i = 0; i < HWA_TRUNK_DIM; ++i) h1[i] = hwa_siluf(h1[i]);

    linear_layer(h1, HWA_TRUNK_DIM, h2, HWA_TRUNK_DIM, hwa_trunk_fc2_weight, hwa_trunk_fc2_bias);
    vec_layernorm(h2, HWA_TRUNK_DIM, hwa_trunk_norm2_weight, hwa_trunk_norm2_bias);
    for (int i = 0; i < HWA_TRUNK_DIM; ++i) h2[i] = hwa_siluf(h2[i]);

    /* 5. Multi-Task Heads -> out_flat[30] */
    linear_layer(h2, HWA_TRUNK_DIM, out_flat + 0,  HWA_OUT_TRAJ,   hwa_traj_head_weight,    hwa_traj_head_bias);
#if defined(HWA_USE_POLY_RESIDUAL) && (HWA_USE_POLY_RESIDUAL != 0)
    {
        const float *last = raw_obs[HWA_HISTORY_STEPS - 1];
        float r[HWA_NUM_OBS];
        for (int f = 0; f < HWA_NUM_OBS; ++f) {
            float vf = isfinite(last[f]) ? last[f] : hwa_mean[f];
            r[f] = hwa_clampf(vf, hwa_clip_low[f], hwa_clip_high[f]);
        }
        const bool l_ok = (r[8] >= 0.20F) && (r[10] < 1.5F);
        const bool r_ok = (r[9] >= 0.20F) && (r[11] < 1.5F);
        const bool both_ok = l_ok && r_ok;
        const float lw = hwa_clampf(r[22], 2.2F, 5.5F);
        float c0 = 0.0F, c1 = 0.0F, c2 = 0.0F;
        if (both_ok) {
            c0 = 0.5F * (r[0] + r[4]);
            c1 = 0.5F * (r[1] + r[5]);
            c2 = 0.5F * (r[2] + r[6]);
        } else if (l_ok) {
            c0 = r[0] - 0.5F * lw; c1 = r[1]; c2 = r[2];
        } else if (r_ok) {
            c0 = r[4] + 0.5F * lw; c1 = r[5]; c2 = r[6];
        }
        const float v = hwa_clampf(r[28], 0.0F, 45.0F);
        static const float wp_t[5] = {0.5F, 1.0F, 1.5F, 2.0F, 2.5F};
        for (int m = 0; m < 5; ++m) {
            const float xm = v * wp_t[m];
            const float y_base = hwa_clampf(c0 + c1 * xm + c2 * xm * xm, -12.0F, 12.0F);
            out_flat[m] += y_base;
        }
    }
#endif
    out_flat[7] = hwa_clampf(out_flat[7], -4.5F, 2.0F);
    linear_layer(h2, HWA_TRUNK_DIM, out_flat + 8,  HWA_OUT_CENTER, hwa_center_head_weight,  hwa_center_head_bias);
    linear_layer(h2, HWA_TRUNK_DIM, out_flat + 14, HWA_OUT_MODE,   hwa_mode_head_weight,    hwa_mode_head_bias);
    linear_layer(h2, HWA_TRUNK_DIM, out_flat + 20, HWA_OUT_AUX,    hwa_lcc_aux_head_weight, hwa_lcc_aux_head_bias);
    linear_layer(h2, HWA_TRUNK_DIM, out_flat + 24, HWA_OUT_ANOM,   hwa_anom_head_weight,    hwa_anom_head_bias);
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
        /* Cold-start pad entire 2.0 s ring with first frame so causal history is valid immediately */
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

    /* Linearize chronological window [0..79] where 79 == st->head */
    float raw_obs[HWA_HISTORY_STEPS][HWA_NUM_OBS];
    float acc_hist[HWA_HISTORY_STEPS][HWA_OBJ_FEATURES];
    const uint32_t oldest = (st->head + 1U) % HWA_HISTORY_STEPS;
    for (uint32_t i = 0U; i < HWA_HISTORY_STEPS; ++i) {
        const uint32_t idx = (oldest + i) % HWA_HISTORY_STEPS;
        memcpy(raw_obs[i], st->obs_ring[idx], sizeof(float) * HWA_NUM_OBS);
        memcpy(acc_hist[i], st->acc_ring[idx], sizeof(float) * HWA_OBJ_FEATURES);
    }

    /* Extract 4 recent 20 Hz frames: t-6, t-4, t-2, t */
    float recent_objs[4][HWA_MAX_OBJECTS][HWA_OBJ_FEATURES];
    for (int k = 0; k < 4; ++k) {
        const uint32_t back = (uint32_t)((3 - k) * 2);
        const uint32_t sidx = (st->surr_head + HWA_SURR_RING_CAP - back) & (HWA_SURR_RING_CAP - 1U);
        memcpy(recent_objs[k], st->surr_ring[sidx], sizeof(float) * HWA_MAX_OBJECTS * HWA_OBJ_FEATURES);
    }

    float out_flat[HWA_OUT_TOTAL];
    hwa_tcn_predict_raw(raw_obs, acc_hist, recent_objs, out_flat);
    hwa_tcn_unpack_output(out_flat, out);
    st->last_out = *out;
    st->has_pred = true;
}
