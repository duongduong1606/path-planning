"""Export trained ELKLKANetV2 checkpoint + normalization_v2.json to zero-malloc C11 weight files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from data_pipeline.schema_v2 import DEFAULT_DATA_ROOT, HISTORY_STEPS, MAX_OBJECTS, NUM_OBS_FEATURES, OBJ_FEATURES
from nn_v2.model import ELKLKANetV2, ModelConfig, NUM_MODEL_OUTPUTS


def _fmt_array(name: str, arr: np.ndarray) -> str:
    flat = np.ascontiguousarray(arr, dtype=np.float32).ravel()
    lines = [f"const float {name}[{len(flat)}] = {{"]
    for i in range(0, len(flat), 8):
        chunk = ", ".join(f"{float(v):.8e}F" for v in flat[i : i + 8])
        lines.append(f"    {chunk},")
    lines.append("};\n")
    return "\n".join(lines)


def _decl_array(name: str, arr: np.ndarray) -> str:
    flat = np.ascontiguousarray(arr, dtype=np.float32).ravel()
    return f"extern const float {name}[{len(flat)}];"


def export_c11(ckpt_path: Path, norm_path: Path, out_dir: Path) -> None:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ModelConfig(**ckpt.get("config", {}))
    model = ELKLKANetV2(cfg)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    norm = json.loads(norm_path.read_text(encoding="utf-8"))
    sd = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in model.state_dict().items()}

    arrays: list[tuple[str, np.ndarray]] = [
        ("TCN_V2_NORM_MEAN", np.asarray(norm["mean"], dtype=np.float32)),
        ("TCN_V2_NORM_STD", np.asarray(norm["std"], dtype=np.float32)),
        ("TCN_V2_CLIP_LOW", np.asarray(norm["clip_low"], dtype=np.float32)),
        ("TCN_V2_CLIP_HIGH", np.asarray(norm["clip_high"], dtype=np.float32)),
        ("TCN_V2_OBJ_SCALE", sd["obj_encoder.obj_scale"]),
        # Slow stem
        ("TCN_V2_SLOW_STEM_W", sd["slow_stem.0.conv.weight"]),
        ("TCN_V2_SLOW_STEM_B", sd["slow_stem.0.conv.bias"]),
        ("TCN_V2_SLOW_STEM_GN_W", sd["slow_stem.1.weight"]),
        ("TCN_V2_SLOW_STEM_GN_B", sd["slow_stem.1.bias"]),
    ]

    for i in range(len(cfg.tcn_dilations)):
        p = f"tcn_blocks.{i}"
        arrays.extend([
            (f"TCN_V2_BLK{i}_DW_W", sd[f"{p}.dw.conv.weight"]),
            (f"TCN_V2_BLK{i}_DW_B", sd[f"{p}.dw.conv.bias"]),
            (f"TCN_V2_BLK{i}_GN_W", sd[f"{p}.norm.weight"]),
            (f"TCN_V2_BLK{i}_GN_B", sd[f"{p}.norm.bias"]),
            (f"TCN_V2_BLK{i}_PWG_W", sd[f"{p}.pw_gate.weight"]),
            (f"TCN_V2_BLK{i}_PWG_B", sd[f"{p}.pw_gate.bias"]),
            (f"TCN_V2_BLK{i}_PWO_W", sd[f"{p}.pw_out.weight"]),
            (f"TCN_V2_BLK{i}_PWO_B", sd[f"{p}.pw_out.bias"]),
        ])

    # Fast 40 Hz branch
    arrays.extend([
        ("TCN_V2_FAST0_W", sd["fast_branch.0.conv.weight"]),
        ("TCN_V2_FAST0_B", sd["fast_branch.0.conv.bias"]),
        ("TCN_V2_FAST0_GN_W", sd["fast_branch.1.weight"]),
        ("TCN_V2_FAST0_GN_B", sd["fast_branch.1.bias"]),
        ("TCN_V2_FAST1_DW_W", sd["fast_branch.3.conv.weight"]),
        ("TCN_V2_FAST1_DW_B", sd["fast_branch.3.conv.bias"]),
        ("TCN_V2_FAST1_PW_W", sd["fast_branch.4.weight"]),
        ("TCN_V2_FAST1_PW_B", sd["fast_branch.4.bias"]),
        ("TCN_V2_FAST1_GN_W", sd["fast_branch.5.weight"]),
        ("TCN_V2_FAST1_GN_B", sd["fast_branch.5.bias"]),
    ])

    # Grouped Object Encoder
    arrays.extend([
        ("TCN_V2_OBJ_MLP0_W", sd["obj_encoder.mlp.0.weight"]),
        ("TCN_V2_OBJ_MLP0_B", sd["obj_encoder.mlp.0.bias"]),
        ("TCN_V2_OBJ_MLP1_W", sd["obj_encoder.mlp.2.weight"]),
        ("TCN_V2_OBJ_MLP1_B", sd["obj_encoder.mlp.2.bias"]),
        ("TCN_V2_OBJ_PROJ_W", sd["obj_encoder.proj.0.weight"]),
        ("TCN_V2_OBJ_PROJ_B", sd["obj_encoder.proj.0.bias"]),
        ("TCN_V2_OBJ_LN_W", sd["obj_encoder.proj.1.weight"]),
        ("TCN_V2_OBJ_LN_B", sd["obj_encoder.proj.1.bias"]),
    ])

    # Fusion Neck
    arrays.extend([
        ("TCN_V2_NECK0_W", sd["neck.0.weight"]),
        ("TCN_V2_NECK0_B", sd["neck.0.bias"]),
        ("TCN_V2_NECK0_LN_W", sd["neck.1.weight"]),
        ("TCN_V2_NECK0_LN_B", sd["neck.1.bias"]),
        ("TCN_V2_NECK1_W", sd["neck.4.weight"]),
        ("TCN_V2_NECK1_B", sd["neck.4.bias"]),
        ("TCN_V2_NECK1_LN_W", sd["neck.5.weight"]),
        ("TCN_V2_NECK1_LN_B", sd["neck.5.bias"]),
    ])

    # Multi-task Heads
    arrays.extend([
        ("TCN_V2_HEAD_STATE_W", sd["head_state.weight"]),
        ("TCN_V2_HEAD_STATE_B", sd["head_state.bias"]),
        ("TCN_V2_HEAD_GEOM_W", sd["head_geom.weight"]),
        ("TCN_V2_HEAD_GEOM_B", sd["head_geom.bias"]),
        ("TCN_V2_HEAD_CORR_W", sd["head_corridor.weight"]),
        ("TCN_V2_HEAD_CORR_B", sd["head_corridor.bias"]),
        ("TCN_V2_HEAD_YB_W", sd["head_yaw_bias.weight"]),
        ("TCN_V2_HEAD_YB_B", sd["head_yaw_bias.bias"]),
        ("TCN_V2_HEAD_FAULT_W", sd["head_faults.weight"]),
        ("TCN_V2_HEAD_FAULT_B", sd["head_faults.bias"]),
    ])

    out_dir.mkdir(parents=True, exist_ok=True)
    h_path = out_dir / "tcn_v2_weights.h"
    c_path = out_dir / "tcn_v2_weights.c"

    h_lines = [
        "/* Auto-generated by nn_v2/export_c11.py — DO NOT EDIT MANUALLY. */",
        "#ifndef TCN_V2_WEIGHTS_H",
        "#define TCN_V2_WEIGHTS_H",
        "",
        f"#define TCN_V2_HISTORY_STEPS ({HISTORY_STEPS}U)",
        f"#define TCN_V2_SLOW_STEPS ({HISTORY_STEPS // 2}U)",
        f"#define TCN_V2_FAST_STEPS ({cfg.fast_steps}U)",
        f"#define TCN_V2_NUM_FEATURES ({NUM_OBS_FEATURES}U)",
        f"#define TCN_V2_MAX_OBJECTS ({MAX_OBJECTS}U)",
        f"#define TCN_V2_OBJ_FEATURES ({OBJ_FEATURES}U)",
        f"#define TCN_V2_TCN_CH ({cfg.tcn_channels}U)",
        f"#define TCN_V2_FAST_CH ({cfg.fast_channels}U)",
        f"#define TCN_V2_OBJ_HIDDEN ({cfg.obj_hidden}U)",
        f"#define TCN_V2_OBJ_OUT ({cfg.obj_out}U)",
        f"#define TCN_V2_NECK_H1 ({cfg.neck_hidden1}U)",
        f"#define TCN_V2_NECK_H2 ({cfg.neck_hidden2}U)",
        f"#define TCN_V2_NUM_OUTPUTS ({NUM_MODEL_OUTPUTS}U)",
        "",
    ]
    for name, arr in arrays:
        h_lines.append(_decl_array(name, arr))
    h_lines.append("\n#endif /* TCN_V2_WEIGHTS_H */\n")
    h_path.write_text("\n".join(h_lines), encoding="utf-8")

    c_lines = [
        "/* Auto-generated by nn_v2/export_c11.py — DO NOT EDIT MANUALLY. */",
        '#include "tcn_v2_weights.h"',
        "",
    ]
    for name, arr in arrays:
        c_lines.append(_fmt_array(name, arr))
    c_path.write_text("\n".join(c_lines), encoding="utf-8")

    total_floats = sum(a.size for _, a in arrays)
    print(f"[Export C11] Exported {total_floats:,} floats ({total_floats * 4 / 1024:.1f} KB) -> {h_path}, {c_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export ELKLKANetV2 to C11 const weight arrays.")
    parser.add_argument("--ckpt", type=Path, default=DEFAULT_DATA_ROOT / "checkpoints" / "elk_lka_v2" / "best_elk_lka_v2.pt")
    parser.add_argument("--norm", type=Path, default=DEFAULT_DATA_ROOT / "unified_v2" / "normalization_v2.json")
    parser.add_argument("--out-dir", type=Path, default=Path(r"c:\Users\PC\Path_planning\ELK_LKA\c_tcn_planner"))
    args = parser.parse_args()
    export_c11(args.ckpt, args.norm, args.out_dir)


if __name__ == "__main__":
    main()
