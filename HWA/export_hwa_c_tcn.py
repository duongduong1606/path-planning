"""Export Holistic HWA TCN v2 runtime bundle (.npz) to pure C11 static const arrays."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def _format_c_array(name: str, arr: np.ndarray) -> str:
    flat = np.asarray(arr, dtype=np.float32).ravel()
    lines = [f"const float {name}[{len(flat)}] = {{"]
    for i in range(0, len(flat), 8):
        parts = []
        for v in flat[i : i + 8]:
            s = f"{float(v):.9g}"
            if "." not in s and "e" not in s and "E" not in s:
                s += ".0"
            parts.append(s + "F")
        lines.append(f"    {', '.join(parts)},")
    lines.append("};")
    return "\n".join(lines)


def _sanitized(key: str) -> str:
    return "hwa_" + key.replace(".", "_")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--bundle",
        type=Path,
        default=Path("artifacts/hwa_tcn_v2_full/hwa_tcn_runtime.npz"),
    )
    parser.add_argument("--out-dir", type=Path, default=Path("c_tcn_planner"))
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    with np.load(args.bundle, allow_pickle=False) as data:
        cfg = json.loads(str(data["config_json"].item()))
        num_obs = int(cfg["num_obs_features"])
        history_steps = int(cfg["history_steps"])
        max_objects = int(cfg["max_objects"])
        obj_features = int(cfg["obj_features"])
        tcn_ch = [int(c) for c in cfg["tcn_channels"]]
        acc_ch = int(cfg["acc_channels"])
        obj_emb = int(cfg["obj_embed_dim"])
        trunk_dim = int(cfg["trunk_dim"])
        use_temp_surr = 1 if bool(cfg.get("use_temporal_surround", True)) else 0
        use_poly_res = 1 if bool(cfg.get("use_poly_residual", False)) else 0
        zone_dim = (6 * obj_emb) if use_temp_surr else (3 * obj_emb)
        fusion_in = tcn_ch[-1] + num_obs + acc_ch + zone_dim

        arrays: list[tuple[str, np.ndarray]] = [
            ("hwa_clip_low", data["clip_low"]),
            ("hwa_clip_high", data["clip_high"]),
            ("hwa_mean", data["mean"]),
            ("hwa_std", np.maximum(data["std"], 1e-6)),
        ]
        for k in sorted(data.files):
            if k.startswith("w__") and k not in ("w__obs_mean", "w__obs_std"):
                arrays.append((_sanitized(k[3:]), data[k]))

    header_lines = [
        "#ifndef HWA_TCN_WEIGHTS_H",
        "#define HWA_TCN_WEIGHTS_H",
        "",
        f"#define HWA_HISTORY_STEPS {history_steps}",
        f"#define HWA_HALF_STEPS ({history_steps} / 2)",
        f"#define HWA_NUM_OBS {num_obs}",
        f"#define HWA_MAX_OBJECTS {max_objects}",
        f"#define HWA_OBJ_FEATURES {obj_features}",
        "#define HWA_ACC_SLOT 8",
        f"#define HWA_TCN_CH0 {tcn_ch[0]}",
        f"#define HWA_TCN_CH1 {tcn_ch[1]}",
        f"#define HWA_TCN_CH2 {tcn_ch[2]}",
        f"#define HWA_TCN_CH3 {tcn_ch[3]}",
        f"#define HWA_ACC_CH {acc_ch}",
        f"#define HWA_OBJ_EMB {obj_emb}",
        f"#define HWA_TRUNK_DIM {trunk_dim}",
        f"#define HWA_USE_TEMPORAL_SURROUND {use_temp_surr}",
        f"#define HWA_USE_POLY_RESIDUAL {use_poly_res}",
        f"#define HWA_FUSION_IN {fusion_in}",
        "#define HWA_OUT_TRAJ 8",
        "#define HWA_OUT_CENTER 6",
        "#define HWA_OUT_MODE 6",
        "#define HWA_OUT_AUX 4",
        "#define HWA_OUT_ANOM 6",
        "#define HWA_OUT_TOTAL 30",
        "",
    ]
    source_lines = [
        '#include "hwa_tcn_weights.h"',
        "",
    ]
    total_floats = 0
    for name, arr in arrays:
        size = int(np.asarray(arr).size)
        total_floats += size
        header_lines.append(f"extern const float {name}[{size}];")
        source_lines.append(_format_c_array(name, arr))
        source_lines.append("")

    header_lines.extend(["", "#endif /* HWA_TCN_WEIGHTS_H */", ""])
    (args.out_dir / "hwa_tcn_weights.h").write_text("\n".join(header_lines), encoding="utf-8")
    (args.out_dir / "hwa_tcn_weights.c").write_text("\n".join(source_lines), encoding="utf-8")
    print(
        f"Exported {len(arrays)} arrays ({total_floats:,} floats = {total_floats * 4 / 1024:.1f} KB) "
        f"to {args.out_dir}"
    )


if __name__ == "__main__":
    main()
