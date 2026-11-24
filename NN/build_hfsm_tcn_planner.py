"""Generate pp_planner_hfsm_tcn.c from HFSM v27 pp_planner.c and compile C11 TCN DLLs."""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess

NN_C_DIR = Path(__file__).resolve().parent / "c_tcn_planner"
HFSM_C = Path(r"C:\Users\PC\Path_planning\HFSM_ Frenet_quintic_ LTV-MPC\c_planner\pp_planner.c")
BENCH_ROOT = Path(r"C:\Users\PC\Path_planning\Path-planning-for-the-L2-lateral-feature")
BUILD_WIN = BENCH_ROOT / "build" / "planner_win"

TCN_HELPERS = r'''
#include "tcn_inference.h"

static void compute_actor_clearances_hfsm(const pp_planner_inputs_t *in, float vehicle_width,
                                          float *left_clear, float *right_clear)
{
    float min_l = 5.0F;
    float min_r = 5.0F;
    if (in != NULL && in->object_list.present && in->object_list.message.header.valid) {
        const pp_object_list_t *objs = &in->object_list.message;
        const uint8_t n = (objs->num_objects <= PP_MAX_OBJECTS) ? objs->num_objects : PP_MAX_OBJECTS;
        const float half_ego = 0.5F * vehicle_width;
        for (uint8_t i = 0U; i < n; ++i) {
            const pp_object_t *o = &objs->objects[i];
            if (o->existence_probability < 0.5F) continue;
            if (!isfinite(o->x) || !isfinite(o->y) || !isfinite(o->width)) continue;
            if (o->x < -25.0F || o->x > 60.0F) continue;
            const float half_o = 0.5F * fmaxf(o->width, 0.5F);
            if (o->y > 0.0F) {
                float gap = o->y - half_o - half_ego;
                if (gap < 0.0F) gap = 0.0F;
                if (gap < min_l) min_l = gap;
            } else if (o->y < 0.0F) {
                float gap = -o->y - half_o - half_ego;
                if (gap < 0.0F) gap = 0.0F;
                if (gap < min_r) min_r = gap;
            }
        }
    }
    *left_clear = min_l;
    *right_clear = min_r;
}

static void tcn_update_from_hfsm_lane(planner_state_t *s, const pp_planner_inputs_t *in,
                                      const lane_reference_t *lane, float truck_off,
                                      float *out_left_clear, float *out_right_clear,
                                      float tcn_out[TCN_NUM_OUTPUTS])
{
    const double stamp_s = (double)in->t0_us * 1.0e-6;
    const float lane_w = (lane != NULL && lane->valid && isfinite(lane->width)
                          && lane->width > 2.0F && lane->width < 6.0F)
                       ? lane->width : 3.5F;

    float lp[4], rp[4];
    float lconf = 0.0F, rconf = 0.0F, validity = 0.0F;
    if (lane != NULL && lane->valid) {
        const float c0 = lane->center.c[0];
        const float c1 = lane->center.c[1];
        const float c2 = lane->center.c[2];
        const float c3 = lane->center.c[3];
        lp[0] = c0 + 0.5F * lane_w; lp[1] = c1; lp[2] = c2; lp[3] = c3;
        rp[0] = c0 - 0.5F * lane_w; rp[1] = c1; rp[2] = c2; rp[3] = c3;
        lconf = lane->left_measured ? 1.0F : 0.6F;
        rconf = lane->right_measured ? 1.0F : 0.6F;
        validity = lane->inferred ? 0.7F : 1.0F;
        memcpy(s->tcn.last_left, lp, sizeof(lp));
        memcpy(s->tcn.last_right, rp, sizeof(rp));
        s->tcn.has_last_left = true;
        s->tcn.has_last_right = true;
        s->tcn.has_both_missing_since = false;
    } else {
        if (!s->tcn.has_both_missing_since) {
            s->tcn.has_both_missing_since = true;
            s->tcn.both_missing_since_s = stamp_s;
        }
        double elapsed = stamp_s - s->tcn.both_missing_since_s;
        if (elapsed < 0.0) elapsed = 0.0;
        float decay = (float)(1.0 - elapsed / 0.5);
        if (decay < 0.0F) decay = 0.0F;
        validity = decay;
        if (s->tcn.has_last_left) {
            memcpy(lp, s->tcn.last_left, sizeof(lp));
        } else {
            lp[0] = 0.5F * lane_w; lp[1] = 0.0F; lp[2] = 0.0F; lp[3] = 0.0F;
        }
        if (s->tcn.has_last_right) {
            memcpy(rp, s->tcn.last_right, sizeof(rp));
        } else {
            rp[0] = -0.5F * lane_w; rp[1] = 0.0F; rp[2] = 0.0F; rp[3] = 0.0F;
        }
        lconf = 0.25F * decay;
        rconf = 0.25F * decay;
    }

    const float v_mps = current_speed(in);
    const float yaw_rate = (in->imu.present && in->imu.message.header.valid
                            && isfinite(in->imu.message.yaw_rate_rps))
                         ? in->imu.message.yaw_rate_rps : 0.0F;
    const float ay = (in->imu.present && in->imu.message.header.valid
                      && isfinite(in->imu.message.accel_y_mps2))
                   ? in->imu.message.accel_y_mps2 : 0.0F;
    const float swa = (in->steering.present && in->steering.message.header.valid
                       && isfinite(in->steering.message.steering_wheel_angle_rad))
                    ? in->steering.message.steering_wheel_angle_rad : 0.0F;
    float sw_rate = 0.0F;
    if (in->steering.present && in->steering.message.header.valid
        && isfinite(in->steering.message.steering_wheel_rate_rps)) {
        sw_rate = in->steering.message.steering_wheel_rate_rps;
    } else if (s->tcn.has_prev_swa && stamp_s > s->tcn.prev_stamp_s) {
        sw_rate = (swa - s->tcn.prev_swa_rad) / (float)(stamp_s - s->tcn.prev_stamp_s);
    }
    s->tcn.has_prev_swa = true;
    s->tcn.prev_swa_rad = swa;
    s->tcn.prev_stamp_s = stamp_s;

    float left_clear = 5.0F, right_clear = 5.0F;
    compute_actor_clearances_hfsm(in, s->vehicle.vehicle_width, &left_clear, &right_clear);
    *out_left_clear = left_clear;
    *out_right_clear = right_clear;

    float feat[TCN_NUM_FEATURES];
    feat[0] = lp[0]; feat[1] = lp[1]; feat[2] = lp[2]; feat[3] = lp[3];
    feat[4] = rp[0]; feat[5] = rp[1]; feat[6] = rp[2]; feat[7] = rp[3];
    feat[8] = lconf; feat[9] = rconf;
    feat[10] = v_mps; feat[11] = yaw_rate; feat[12] = ay;
    feat[13] = swa; feat[14] = sw_rate; feat[15] = validity;
#if TCN_NUM_FEATURES >= 20
    feat[16] = 0.0F;
    feat[17] = truck_off;
    feat[18] = left_clear;
    feat[19] = right_clear;
#endif
    tcn_step(&s->tcn, stamp_s, feat, 1U, tcn_out);
}

static float tcn_hwa_target(planner_state_t *s, const pp_planner_inputs_t *in,
                            const lane_reference_t *lane, float truck_off,
                            float left_clear, float right_clear,
                            const float tcn_out[TCN_NUM_OUTPUTS])
{
    const float speed0 = current_speed(in);
    float x_T = 0.0F;
    float prev_v = speed0;
    for (unsigned k = 0U; k <= 25U; ++k) {
        float v = speed0, long_a = 0.0F;
        longitudinal_point(in, k, speed0, &v, &long_a);
        if (k > 0U) {
            const float ds = 0.5F * (prev_v + v) * PP_TRAJECTORY_STEP_S;
            const float sk = curve_slope(&lane->center, x_T);
            x_T += ds / sqrtf(1.0F + sk * sk);
        }
        prev_v = v;
    }
    const float y_ref_T = curve_y(&lane->center, x_T);
    const float slope_T = curve_slope(&lane->center, x_T);
    const float cos_theta = 1.0F / sqrtf(1.0F + slope_T * slope_T);
    float d_T = (tcn_out[0] - y_ref_T) * cos_theta;

    /* Pure geometric vehicle-footprint corridor (only keeps vehicle body inside lane; no policy rules). */
    const float half_free = fmaxf(0.0F, 0.5F * (lane->width - s->vehicle.vehicle_width));
    const float half_clear = fmaxf(0.0F, half_free - 0.10F);
    (void)truck_off;
    (void)left_clear;
    (void)right_clear;
    d_T = clampf(d_T, -half_clear, half_clear);

    /* Mild 40 Hz low-pass filter on terminal target (stitch handles strict continuity). */
    if ((s->previous_active != PP_ACTIVE_FUNCTION_HWA) || !s->tcn.has_filt_term) {
        s->tcn.filt_d_T = (double)d_T;
        s->tcn.has_filt_term = true;
    } else {
        s->tcn.filt_d_T += 0.35 * ((double)d_T - s->tcn.filt_d_T);
    }
    return (float)s->tcn.filt_d_T;
}
'''


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prefix", default="libpp_hfsm_tcn_v3", help="Output DLL base prefix")
    parser.add_argument("--version-tag", default="hfsm-tcn-v3", help="Commit/tag token in pp_version")
    args = parser.parse_args()

    src = HFSM_C.read_text(encoding="utf-8")

    # 1. Include tcn_inference.h and add tcn_state_t into planner_state_t
    assert "} planner_state_t;" in src
    src = src.replace(
        "#include <string.h>",
        '#include <string.h>\n#include "tcn_inference.h"',
        1,
    )
    src = src.replace(
        "} planner_state_t;",
        "    tcn_state_t tcn;\n} planner_state_t;",
        1,
    )

    # 2. Insert TCN helpers right before pp_state_size
    assert "size_t pp_state_size(void)" in src
    helpers_no_inc = TCN_HELPERS.replace('#include "tcn_inference.h"\n', "", 1)
    src = src.replace(
        "size_t pp_state_size(void)",
        helpers_no_inc + "\nsize_t pp_state_size(void)",
        1,
    )

    # 3. Reset TCN inside pp_init
    init_anchor = "state->magic=PP_MAGIC;state->vehicle=*vehicle;state->remembered_width=3.5F;"
    assert init_anchor in src
    src = src.replace(
        init_anchor,
        init_anchor + "\n    tcn_reset(&state->tcn);",
        1,
    )

    # 4. Update TCN every cycle and use TCN target for HWA (replacing rule-based HWA target)
    target_anchor = "float target=state->active==PP_ACTIVE_FUNCTION_HWA&&path_valid?truck_offset(state,in):0.0F;"
    assert target_anchor in src
    src = src.replace(
        target_anchor,
        "const float raw_truck_off = (state->active==PP_ACTIVE_FUNCTION_HWA&&path_valid)?truck_offset(state,in):0.0F;\n"
        "    float tcn_pred[TCN_NUM_OUTPUTS];\n"
        "    float tcn_left_clear = 5.0F, tcn_right_clear = 5.0F;\n"
        "    tcn_update_from_hfsm_lane(state, in, &lane, raw_truck_off, &tcn_left_clear, &tcn_right_clear, tcn_pred);\n"
        "    float target = raw_truck_off;",
        1,
    )

    # Replace final HWA target with TCN prediction right after the HWA rule block
    hwa_end_anchor = "            target = clampf(target,-recovery_cap,recovery_cap);\n        }\n    }"
    assert hwa_end_anchor in src
    src = src.replace(
        hwa_end_anchor,
        "            target = clampf(target,-recovery_cap,recovery_cap);\n"
        "        }\n"
        "        if (!driver_override) {\n"
        "            target = tcn_hwa_target(state, in, &lane, raw_truck_off,\n"
        "                                    tcn_left_clear, tcn_right_clear, tcn_pred);\n"
        "        }\n"
        "    }",
        1,
    )

    # 5. Set valid C2.version format string
    ver_anchor = 'return "pp_planner 0.12.67 commit yaw-observer-straight-arrest calibration baseline-v9";'
    assert ver_anchor in src
    src = src.replace(
        ver_anchor,
        f'return "pp_planner 0.12.67 commit {args.version_tag} calibration baseline-v9";',
        1,
    )

    out_c = NN_C_DIR / "pp_planner_hfsm_tcn.c"
    out_c.write_text(src, encoding="utf-8")
    print(f"Generated {out_c}")

    BUILD_WIN.mkdir(parents=True, exist_ok=True)
    sources = [
        str(out_c),
        str(NN_C_DIR / "tcn_inference.c"),
        str(NN_C_DIR / "tcn_weights.c"),
    ]
    includes = [
        f"-I{NN_C_DIR}",
        f"-I{BENCH_ROOT / 'interfaces' / 'c'}",
    ]

    dll_path = BUILD_WIN / f"{args.prefix}_raw.dll"
    cmd = [
        "gcc", "-std=c11", "-O2", "-shared",
        *includes,
        *sources,
        "-o", str(dll_path),
        "-lm",
    ]
    print("Compiling:", " ".join(cmd))
    subprocess.run(cmd, check=True)
    print(f"Built {dll_path}")


if __name__ == "__main__":
    main()
