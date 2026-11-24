"""Export lateral_tcn_runtime.npz to pure C11 static const arrays (no file I/O at runtime)."""

from __future__ import annotations

import argparse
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
    return "tcn_" + key.replace(".", "_")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--bundle",
        type=Path,
        default=Path("artifacts/tcn_10chunks_hfsm10/lateral_tcn_runtime.npz"),
    )
    parser.add_argument("--out-dir", type=Path, default=Path("c_tcn_planner"))
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    with np.load(args.bundle, allow_pickle=False) as data:
        activation = str(data["activation"].item()) if "activation" in data else "relu"
        act_id = 1 if activation in {"silu", "swish"} else 0
        num_features = int(len(data["mean"]))
        if "channels" in data:
            channels = [int(c) for c in np.asarray(data["channels"]).ravel()]
        else:
            channels = [int(data[f"w__tcn.{i}.conv1.weight"].shape[0]) for i in range(4)]
        skip_id = int(data["current_state_skip"].item()) if "current_state_skip" in data else (
            1 if int(data["w__head.0.weight"].shape[1]) == channels[-1] + num_features else 0
        )
        gated_id = int(data["gated"].item()) if "gated" in data else (
            1 if int(data["w__tcn.0.conv2.weight"].shape[0]) == 2 * channels[0] else 0
        )
        obj_enc_id = int(data["use_object_encoder"].item()) if "use_object_encoder" in data else (
            1 if "w__obj_encoder.0.weight" in data else 0
        )
        obj_feat_dim = int(data["w__obj_encoder.0.weight"].shape[1]) if obj_enc_id else 7
        obj_embed_dim = int(data["w__obj_encoder.2.weight"].shape[0]) if obj_enc_id else 0
        head_in = channels[-1] + (num_features if skip_id else 0) + obj_embed_dim
        num_outputs = int(data["w__head.9.weight"].shape[0]) if "w__head.9.weight" in data else 4
        max_ch = max(max(channels), num_features)
        arrays: list[tuple[str, np.ndarray]] = [
            ("tcn_clip_low", data["clip_low"]),
            ("tcn_clip_high", data["clip_high"]),
            ("tcn_mean", data["mean"]),
            ("tcn_std", np.maximum(data["std"], 1e-6)),
        ]
        for k in sorted(data.files):
            if k.startswith("w__"):
                arrays.append((_sanitized(k[3:]), data[k]))

    header_lines = [
        "#ifndef TCN_WEIGHTS_H",
        "#define TCN_WEIGHTS_H",
        "",
        "#define TCN_HISTORY_STEPS 40",
        f"#define TCN_NUM_FEATURES {num_features}",
        f"#define TCN_NUM_OUTPUTS {num_outputs}",
        f"#define TCN_ACT_SILU {act_id}",
        f"#define TCN_CH0 {channels[0]}",
        f"#define TCN_CH1 {channels[1]}",
        f"#define TCN_CH2 {channels[2]}",
        f"#define TCN_CH3 {channels[3]}",
        f"#define TCN_MAX_CH {max_ch}",
        f"#define TCN_CURRENT_SKIP {skip_id}",
        f"#define TCN_GATED {gated_id}",
        f"#define TCN_USE_OBJ_ENC {obj_enc_id}",
        "#define TCN_MAX_OBJECTS 4",
        f"#define TCN_OBJ_FEATURES {obj_feat_dim}",
        f"#define TCN_OBJ_EMBED_DIM {obj_embed_dim}",
        f"#define TCN_HEAD_IN {head_in}",
        "",
    ]
    source_lines = [
        '#include "tcn_weights.h"',
        "",
    ]
    for name, arr in arrays:
        size = int(np.asarray(arr).size)
        header_lines.append(f"extern const float {name}[{size}];")
        source_lines.append(_format_c_array(name, arr))
        source_lines.append("")

    header_lines.extend(["", "#endif /* TCN_WEIGHTS_H */", ""])
    (args.out_dir / "tcn_weights.h").write_text("\n".join(header_lines), encoding="utf-8")
    (args.out_dir / "tcn_weights.c").write_text("\n".join(source_lines), encoding="utf-8")
    print(f"Exported {len(arrays)} arrays (act_silu={act_id}) to {args.out_dir}")


if __name__ == "__main__":
    main()
