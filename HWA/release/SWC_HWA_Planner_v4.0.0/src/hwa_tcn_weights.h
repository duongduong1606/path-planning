#ifndef HWA_TCN_WEIGHTS_H
#define HWA_TCN_WEIGHTS_H

#define HWA_HISTORY_STEPS 80
#define HWA_HALF_STEPS (80 / 2)
#define HWA_NUM_OBS 34
#define HWA_MAX_OBJECTS 12
#define HWA_OBJ_FEATURES 10
#define HWA_ACC_SLOT 8
#define HWA_TCN_CH0 52
#define HWA_TCN_CH1 52
#define HWA_TCN_CH2 52
#define HWA_TCN_CH3 52
#define HWA_ACC_CH 20
#define HWA_OBJ_EMB 20
#define HWA_TRUNK_DIM 112
#define HWA_USE_TEMPORAL_SURROUND 1
#define HWA_USE_POLY_RESIDUAL 0
#define HWA_FUSION_IN 226
#define HWA_OUT_TRAJ 8
#define HWA_OUT_CENTER 6
#define HWA_OUT_MODE 6
#define HWA_OUT_AUX 4
#define HWA_OUT_ANOM 6
#define HWA_OUT_TOTAL 30

extern const float hwa_clip_low[34];
extern const float hwa_clip_high[34];
extern const float hwa_mean[34];
extern const float hwa_std[34];
extern const float hwa_acc_conv1_conv_bias[20];
extern const float hwa_acc_conv1_conv_weight[1200];
extern const float hwa_acc_conv2_conv_bias[20];
extern const float hwa_acc_conv2_conv_weight[1200];
extern const float hwa_acc_conv3_conv_bias[20];
extern const float hwa_acc_conv3_conv_weight[1200];
extern const float hwa_acc_norm0_norm_bias[20];
extern const float hwa_acc_norm0_norm_weight[20];
extern const float hwa_acc_norm1_norm_bias[20];
extern const float hwa_acc_norm1_norm_weight[20];
extern const float hwa_acc_norm2_norm_bias[20];
extern const float hwa_acc_norm2_norm_weight[20];
extern const float hwa_acc_norm3_norm_bias[20];
extern const float hwa_acc_norm3_norm_weight[20];
extern const float hwa_acc_stem_conv_bias[20];
extern const float hwa_acc_stem_conv_weight[600];
extern const float hwa_anom_head_bias[6];
extern const float hwa_anom_head_weight[672];
extern const float hwa_center_head_bias[6];
extern const float hwa_center_head_weight[672];
extern const float hwa_lcc_aux_head_bias[4];
extern const float hwa_lcc_aux_head_weight[448];
extern const float hwa_mode_head_bias[6];
extern const float hwa_mode_head_weight[672];
extern const float hwa_obj_fc1_bias[20];
extern const float hwa_obj_fc1_weight[200];
extern const float hwa_obj_fc2_bias[20];
extern const float hwa_obj_fc2_weight[400];
extern const float hwa_obj_scale[10];
extern const float hwa_obs_stem_conv_conv_bias[52];
extern const float hwa_obs_stem_conv_conv_weight[5304];
extern const float hwa_obs_stem_norm_norm_bias[52];
extern const float hwa_obs_stem_norm_norm_weight[52];
extern const float hwa_tcn_0_conv1_conv_bias[52];
extern const float hwa_tcn_0_conv1_conv_weight[8112];
extern const float hwa_tcn_0_conv2_conv_bias[104];
extern const float hwa_tcn_0_conv2_conv_weight[16224];
extern const float hwa_tcn_0_norm1_norm_bias[52];
extern const float hwa_tcn_0_norm1_norm_weight[52];
extern const float hwa_tcn_0_norm2_norm_bias[104];
extern const float hwa_tcn_0_norm2_norm_weight[104];
extern const float hwa_tcn_1_conv1_conv_bias[52];
extern const float hwa_tcn_1_conv1_conv_weight[8112];
extern const float hwa_tcn_1_conv2_conv_bias[104];
extern const float hwa_tcn_1_conv2_conv_weight[16224];
extern const float hwa_tcn_1_norm1_norm_bias[52];
extern const float hwa_tcn_1_norm1_norm_weight[52];
extern const float hwa_tcn_1_norm2_norm_bias[104];
extern const float hwa_tcn_1_norm2_norm_weight[104];
extern const float hwa_tcn_2_conv1_conv_bias[52];
extern const float hwa_tcn_2_conv1_conv_weight[8112];
extern const float hwa_tcn_2_conv2_conv_bias[104];
extern const float hwa_tcn_2_conv2_conv_weight[16224];
extern const float hwa_tcn_2_norm1_norm_bias[52];
extern const float hwa_tcn_2_norm1_norm_weight[52];
extern const float hwa_tcn_2_norm2_norm_bias[104];
extern const float hwa_tcn_2_norm2_norm_weight[104];
extern const float hwa_tcn_3_conv1_conv_bias[52];
extern const float hwa_tcn_3_conv1_conv_weight[8112];
extern const float hwa_tcn_3_conv2_conv_bias[104];
extern const float hwa_tcn_3_conv2_conv_weight[16224];
extern const float hwa_tcn_3_norm1_norm_bias[52];
extern const float hwa_tcn_3_norm1_norm_weight[52];
extern const float hwa_tcn_3_norm2_norm_bias[104];
extern const float hwa_tcn_3_norm2_norm_weight[104];
extern const float hwa_traj_head_bias[8];
extern const float hwa_traj_head_weight[896];
extern const float hwa_trunk_fc1_bias[112];
extern const float hwa_trunk_fc1_weight[25312];
extern const float hwa_trunk_fc2_bias[112];
extern const float hwa_trunk_fc2_weight[12544];
extern const float hwa_trunk_norm1_bias[112];
extern const float hwa_trunk_norm1_weight[112];
extern const float hwa_trunk_norm2_bias[112];
extern const float hwa_trunk_norm2_weight[112];

#endif /* HWA_TCN_WEIGHTS_H */
