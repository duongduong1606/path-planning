#ifndef TCN_WEIGHTS_H
#define TCN_WEIGHTS_H

#define TCN_HISTORY_STEPS 40
#define TCN_NUM_FEATURES 20
#define TCN_NUM_OUTPUTS 8
#define TCN_ACT_SILU 1
#define TCN_CH0 48
#define TCN_CH1 64
#define TCN_CH2 96
#define TCN_CH3 96
#define TCN_MAX_CH 96
#define TCN_CURRENT_SKIP 1
#define TCN_GATED 1
#define TCN_USE_OBJ_ENC 1
#define TCN_MAX_OBJECTS 4
#define TCN_OBJ_FEATURES 7
#define TCN_OBJ_EMBED_DIM 32
#define TCN_HEAD_IN 148

extern const float tcn_clip_low[20];
extern const float tcn_clip_high[20];
extern const float tcn_mean[20];
extern const float tcn_std[20];
extern const float tcn_aux_head_0_bias[32];
extern const float tcn_aux_head_0_weight[3072];
extern const float tcn_aux_head_2_bias[2];
extern const float tcn_aux_head_2_weight[64];
extern const float tcn_head_0_bias[128];
extern const float tcn_head_0_weight[18944];
extern const float tcn_head_3_bias[64];
extern const float tcn_head_3_weight[8192];
extern const float tcn_head_6_bias[32];
extern const float tcn_head_6_weight[2048];
extern const float tcn_head_9_bias[8];
extern const float tcn_head_9_weight[256];
extern const float tcn_obj_encoder_0_bias[32];
extern const float tcn_obj_encoder_0_weight[224];
extern const float tcn_obj_encoder_2_bias[32];
extern const float tcn_obj_encoder_2_weight[1024];
extern const float tcn_tcn_0_conv1_bias[48];
extern const float tcn_tcn_0_conv1_weight[2880];
extern const float tcn_tcn_0_conv2_bias[96];
extern const float tcn_tcn_0_conv2_weight[13824];
extern const float tcn_tcn_0_norm1_norm_bias[48];
extern const float tcn_tcn_0_norm1_norm_weight[48];
extern const float tcn_tcn_0_norm2_norm_bias[96];
extern const float tcn_tcn_0_norm2_norm_weight[96];
extern const float tcn_tcn_0_residual_bias[48];
extern const float tcn_tcn_0_residual_weight[960];
extern const float tcn_tcn_1_conv1_bias[64];
extern const float tcn_tcn_1_conv1_weight[9216];
extern const float tcn_tcn_1_conv2_bias[128];
extern const float tcn_tcn_1_conv2_weight[24576];
extern const float tcn_tcn_1_norm1_norm_bias[64];
extern const float tcn_tcn_1_norm1_norm_weight[64];
extern const float tcn_tcn_1_norm2_norm_bias[128];
extern const float tcn_tcn_1_norm2_norm_weight[128];
extern const float tcn_tcn_1_residual_bias[64];
extern const float tcn_tcn_1_residual_weight[3072];
extern const float tcn_tcn_2_conv1_bias[96];
extern const float tcn_tcn_2_conv1_weight[18432];
extern const float tcn_tcn_2_conv2_bias[192];
extern const float tcn_tcn_2_conv2_weight[55296];
extern const float tcn_tcn_2_norm1_norm_bias[96];
extern const float tcn_tcn_2_norm1_norm_weight[96];
extern const float tcn_tcn_2_norm2_norm_bias[192];
extern const float tcn_tcn_2_norm2_norm_weight[192];
extern const float tcn_tcn_2_residual_bias[96];
extern const float tcn_tcn_2_residual_weight[6144];
extern const float tcn_tcn_3_conv1_bias[96];
extern const float tcn_tcn_3_conv1_weight[27648];
extern const float tcn_tcn_3_conv2_bias[192];
extern const float tcn_tcn_3_conv2_weight[55296];
extern const float tcn_tcn_3_norm1_norm_bias[96];
extern const float tcn_tcn_3_norm1_norm_weight[96];
extern const float tcn_tcn_3_norm2_norm_bias[192];
extern const float tcn_tcn_3_norm2_norm_weight[192];

#endif /* TCN_WEIGHTS_H */
