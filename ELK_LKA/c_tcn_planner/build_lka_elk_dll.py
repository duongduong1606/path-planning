"""Generate c_tcn_planner/pp_planner_lka_elk.c (integrating ELKLKANetV2) and build libpp_lka_elk.dll."""

from __future__ import annotations

import ctypes
from pathlib import Path
import subprocess


TCN_V2_HELPER_CODE = r'''
/* ---- ELKLKANetV2 (40 Hz, T=80, F=31, K=12) Feature & Object Extractor ---- */
static void extract_grouped_objects_v2(const pp_planner_inputs_t *in, float v_ego,
                                       float ego_center_y,
                                       float objs_out[TCN_V2_MAX_OBJECTS][TCN_V2_OBJ_FEATURES])
{
    memset(objs_out, 0, sizeof(float) * TCN_V2_MAX_OBJECTS * TCN_V2_OBJ_FEATURES);
    if (in == NULL || !in->object_list.present || !in->object_list.message.header.valid) {
        return;
    }
    const pp_object_list_t *ol = &in->object_list.message;
    const uint8_t n = (ol->num_objects <= PP_MAX_OBJECTS) ? ol->num_objects : PP_MAX_OBJECTS;

    float best_score[3][4];
    for (int g = 0; g < 3; ++g)
        for (int k = 0; k < 4; ++k)
            best_score[g][k] = 1.0e9F;

    for (uint8_t i = 0U; i < n; ++i) {
        const pp_object_t *o = &ol->objects[i];
        if (o->existence_probability < 0.35F) continue;
        if (!isfinite(o->x) || !isfinite(o->y) || !isfinite(o->width) || !isfinite(o->length)) continue;
        if (o->x < -30.0F || o->x > 85.0F || fabsf(o->y) > 12.0F) continue;

        const float dy = o->y - ego_center_y;
        int grp = 2; /* Front / in-lane / oncoming */
        if (dy > 0.6F) grp = 0;       /* Left */
        else if (dy < -0.6F) grp = 1; /* Right */

        const float vx_rel = isfinite(o->vx) ? (o->vx - v_ego) : 0.0F;
        const float vy_rel = isfinite(o->vy) ? o->vy : 0.0F;
        const float len = fmaxf(o->length, 0.5F);
        const float wid = fmaxf(o->width, 0.4F);
        float cls = 1.0F; /* CAR */
        if (len >= 6.5F || wid >= 2.35F) cls = 2.0F; /* TRUCK_BUS */
        else if (len <= 2.4F && wid <= 1.05F) cls = 3.0F; /* MOTO_BIKE */

        const float score = fabsf(o->x) + 3.0F * fabsf(dy);
        int worst = 0;
        for (int k = 1; k < 4; ++k) {
            if (best_score[grp][k] > best_score[grp][worst]) worst = k;
        }
        if (score < best_score[grp][worst]) {
            best_score[grp][worst] = score;
            float *dst = objs_out[grp * 4 + worst];
            dst[0] = o->x;
            dst[1] = o->y;
            dst[2] = vx_rel;
            dst[3] = vy_rel;
            dst[4] = len;
            dst[5] = wid;
            dst[6] = isfinite(o->heading) ? o->heading : 0.0F;
            dst[7] = cls;
            dst[8] = 1.0F;
        }
    }
}

static void tcn_v2_update_from_inputs(planner_state_t *s,
                                      const pp_planner_inputs_t *in,
                                      const lane_reference_t *lane,
                                      pp_ego_motion_fn fn,
                                      void *context,
                                      float tcn_v2_out[TCN_V2_NUM_OUTPUTS])
{
    float feat[TCN_V2_NUM_FEATURES];
    memset(feat, 0, sizeof(feat));

    const double t0_s = (double)in->t0_us * 1.0e-6;
    const float v_mps = current_speed(in);

    /* 0..13: Ego-lane L1 (index 1) & R1 (index 2) from lane_model */
    float lane_w = (lane != NULL && lane->valid && isfinite(lane->width)) ? lane->width : 3.5F;
    float lane_age_s = 0.0F;
    if (in->lane_model.present && in->lane_model.message.header.valid) {
        const pp_lane_model_t *lm = &in->lane_model.message;
        const pp_lane_line_t *ll = &lm->lines[1];
        const pp_lane_line_t *rl = &lm->lines[2];
        feat[0] = isfinite(ll->c0) ? ll->c0 : 0.0F;
        feat[1] = isfinite(ll->c1) ? ll->c1 : 0.0F;
        feat[2] = isfinite(ll->c2) ? ll->c2 : 0.0F;
        feat[3] = isfinite(ll->c3) ? ll->c3 : 0.0F;
        feat[4] = isfinite(rl->c0) ? rl->c0 : 0.0F;
        feat[5] = isfinite(rl->c1) ? rl->c1 : 0.0F;
        feat[6] = isfinite(rl->c2) ? rl->c2 : 0.0F;
        feat[7] = isfinite(rl->c3) ? rl->c3 : 0.0F;
        feat[8]  = isfinite(ll->confidence) ? ll->confidence : 0.0F;
        feat[9]  = isfinite(rl->confidence) ? rl->confidence : 0.0F;
        feat[10] = (float)ll->status;
        feat[11] = (float)rl->status;
        feat[12] = (float)ll->type;
        feat[13] = (float)rl->type;

        /* 14..21: Road edges [0=left, 1=right] */
        for (int e = 0; e < 2; ++e) {
            const pp_road_edge_t *re = &lm->road_edges[e];
            const int base = 14 + e * 4;
            feat[base + 0] = isfinite(re->c0) ? re->c0 : (e == 0 ? 2.2F : -2.2F);
            feat[base + 1] = isfinite(re->c1) ? re->c1 : 0.0F;
            feat[base + 2] = isfinite(re->c2) ? re->c2 : 0.0F;
            feat[base + 3] = isfinite(re->confidence) ? re->confidence : 0.0F;
        }
        if (isfinite(lm->lane_width) && lm->lane_width > 1.5F && lm->lane_width < 10.0F) {
            lane_w = lm->lane_width;
        }
        if (in->t0_us >= lm->header.stamp_us) {
            lane_age_s = (float)(in->t0_us - lm->header.stamp_us) * 1.0e-6F;
        }
    } else if (lane != NULL && lane->valid) {
        feat[0] = lane->left.c[0]; feat[1] = lane->left.c[1]; feat[2] = lane->left.c[2]; feat[3] = lane->left.c[3];
        feat[4] = lane->right.c[0]; feat[5] = lane->right.c[1]; feat[6] = lane->right.c[2]; feat[7] = lane->right.c[3];
        feat[8] = lane->left_measured ? 0.85F : 0.0F;
        feat[9] = lane->right_measured ? 0.85F : 0.0F;
        feat[10] = lane->left_measured ? 0.0F : 2.0F;
        feat[11] = lane->right_measured ? 0.0F : 2.0F;
        feat[14] = lane->edge[0].valid ? lane->edge[0].c[0] : (feat[0] + 0.5F);
        feat[18] = lane->edge[1].valid ? lane->edge[1].c[0] : (feat[4] - 0.5F);
        lane_age_s = 0.05F;
    }
    feat[22] = lane_w;
    feat[23] = clampf(lane_age_s, 0.0F, 0.5F);

    /* 24..26: Ego-motion delta over previous 25 ms tick */
    float ego_dx = v_mps * 0.025F;
    float ego_dy = 0.0F;
    float ego_dyaw = 0.0F;
    if (fn != NULL && in->t0_us >= PP_PLANNER_PERIOD_US) {
        pp_ego_motion_request_t req;
        pp_ego_motion_response_t resp;
        memset(&req, 0, sizeof(req));
        memset(&resp, 0, sizeof(resp));
        req.t1_us = in->t0_us - PP_PLANNER_PERIOD_US;
        req.t2_us = in->t0_us;
        fn(context, &req, &resp);
        if (resp.valid && isfinite(resp.dx) && isfinite(resp.dy) && isfinite(resp.dyaw)) {
            ego_dx = resp.dx;
            ego_dy = resp.dy;
            ego_dyaw = resp.dyaw;
        }
    }
    feat[24] = ego_dx;
    feat[25] = ego_dy;
    feat[26] = ego_dyaw;

    /* 27..30: 40 Hz Chassis signals */
    feat[27] = v_mps;
    feat[28] = (in->imu.present && in->imu.message.header.valid && isfinite(in->imu.message.yaw_rate_rps))
             ? in->imu.message.yaw_rate_rps : 0.0F;
    feat[29] = (in->imu.present && in->imu.message.header.valid && isfinite(in->imu.message.accel_y_mps2))
             ? in->imu.message.accel_y_mps2 : 0.0F;
    feat[30] = (in->steering.present && in->steering.message.header.valid
                && isfinite(in->steering.message.steering_wheel_angle_rad))
             ? in->steering.message.steering_wheel_angle_rad : 0.0F;

    float objs12[TCN_V2_MAX_OBJECTS][TCN_V2_OBJ_FEATURES];
    const float ego_cy = (lane != NULL && lane->valid) ? lane->center.c[0] : 0.0F;
    extract_grouped_objects_v2(in, v_mps, ego_cy, objs12);

    /* Always-on 40 Hz observer: full 40 Hz when LKA/ELK active, 20 Hz stride when IDLE/HWA */
    const uint32_t stride = (s->active == PP_ACTIVE_FUNCTION_LKA || s->active == PP_ACTIVE_FUNCTION_ELK) ? 1U : 2U;
    (void)t0_s;
    tcn_v2_step(&s->tcn_v2, feat, objs12, stride, tcn_v2_out);
}
'''


def main() -> None:
    root = Path(r"c:\Users\PC\Path_planning\ELK_LKA")
    c_dir = root / "c_tcn_planner"
    src_path = c_dir / "pp_planner_hfsm_tcn.c"
    dst_path = c_dir / "pp_planner_lka_elk.c"

    code = src_path.read_text(encoding="utf-8")

    # 1. Include tcn_v2_inference.h alongside tcn_inference.h
    code = code.replace(
        '#include "tcn_inference.h"',
        '#include "tcn_inference.h"\n#include "tcn_v2_inference.h"',
        1,
    )

    # 2. Add tcn_v2_state_t into planner_state_t
    code = code.replace(
        "    tcn_state_t tcn;",
        "    tcn_state_t tcn;\n    tcn_v2_state_t tcn_v2;\n    float tcn_v2_out[TCN_V2_NUM_OUTPUTS];",
        1,
    )

    # 3. Reset tcn_v2 in pp_init
    code = code.replace(
        "    tcn_reset(&state->tcn);",
        "    tcn_reset(&state->tcn);\n    tcn_v2_reset(&state->tcn_v2);",
        1,
    )

    # 4. Inject ELKLKANetV2 helper functions right before tcn_update_from_hfsm_lane
    code = code.replace(
        "static void tcn_update_from_hfsm_lane(",
        TCN_V2_HELPER_CODE + "\nstatic void tcn_update_from_hfsm_lane(",
        1,
    )

    # 5. Call always-on tcn_v2_update_from_inputs in pp_step (every 40 Hz tick!)
    code = code.replace(
        "    tcn_update_from_hfsm_lane(state, in, &lane, raw_truck_off, &tcn_left_clear, &tcn_right_clear, tcn_pred);",
        "    tcn_v2_update_from_inputs(state, in, &lane, fn, context, state->tcn_v2_out);\n"
        "    tcn_update_from_hfsm_lane(state, in, &lane, raw_truck_off, &tcn_left_clear, &tcn_right_clear, tcn_pred);",
        1,
    )

    # 6. Fault-aware ELKLKANetV2 denoising in completion() when camera is noisy or faulting
    old_comp = "        heading_error = state->comp_heading_lpf;\n        vy_front = state->comp_vy_lpf;"
    new_comp = (
        "        heading_error = state->comp_heading_lpf;\n"
        "        vy_front = state->comp_vy_lpf;\n"
        "        if (state->tcn_v2.has_pred && isfinite(state->tcn_v2_out[1]) && isfinite(state->tcn_v2_out[2])) {\n"
        "            const float fault_prob = fmaxf(state->tcn_v2.last_fault_probs[2],\n"
        "                                           fmaxf(state->tcn_v2.last_fault_probs[3], state->tcn_v2.last_fault_probs[0]));\n"
        "            const float w_nn = fault_prob > 0.65F ? 0.55F : 0.25F;\n"
        "            vy_front = (1.0F - w_nn) * vy_front + w_nn * state->tcn_v2_out[1];\n"
        "            heading_error = (1.0F - w_nn) * heading_error + w_nn * (-state->tcn_v2_out[2]);\n"
        "        }"
    )
    assert old_comp in code, "Could not locate completion() hook"
    code = code.replace(old_comp, new_comp, 1)

    # 7. Distinct version string for libpp_lka_elk.dll
    code = code.replace(
        'return "pp_planner 0.12.67 commit hfsm-tcn-v4-pure calibration baseline-v9";',
        'return "pp_planner 1.0.0 commit elk-lka-v2-40hz-t80 calibration v2";',
        1,
    )

    dst_path.write_text(code, encoding="utf-8")
    print(f"[Build] Generated {dst_path}")

    # Compile libpp_lka_elk.dll
    build_dir = root / "build" / "planner_win"
    build_dir.mkdir(parents=True, exist_ok=True)
    dll_path = build_dir / "libpp_lka_elk.dll"

    cmd = [
        "gcc", "-O3", "-march=native", "-ffast-math", "-std=c11", "-shared",
        "-DTCN_USE_CILQR",
        f"-I{root / 'interfaces'}",
        f"-I{c_dir}",
        str(dst_path),
        str(c_dir / "tcn_v2_inference.c"),
        str(c_dir / "tcn_v2_weights.c"),
        str(c_dir / "tcn_inference.c"),
        str(c_dir / "tcn_weights.c"),
        str(c_dir / "neural_cilqr_opt.c"),
        "-lm",
        "-o", str(dll_path),
    ]
    print("[Build] Compiling libpp_lka_elk.dll...")
    subprocess.run(cmd, check=True)

    # Verify ABI symbols & state size
    lib = ctypes.CDLL(str(dll_path))
    lib.pp_state_size.restype = ctypes.c_size_t
    lib.pp_version.restype = ctypes.c_char_p
    sz = lib.pp_state_size()
    ver = lib.pp_version().decode("ascii")
    print(f"[Build] SUCCESS -> {dll_path}")
    print(f"[Build] pp_version() = '{ver}' | pp_state_size() = {sz:,} bytes ({sz / 1024:.2f} KB)")


if __name__ == "__main__":
    main()
