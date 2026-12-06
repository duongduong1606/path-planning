#!/usr/bin/env python3
"""
SWC_HWA_Planner v4.1.0-opt — Per-Output-Channel Symmetric INT8 Weight Quantizer.

Reads the verified FP32 weight arrays directly from `src/hwa_tcn_weights.c`
(no retraining required) and generates:
  - src/hwa_tcn_weights_int8.h
  - src/hwa_tcn_weights_int8.c

Quantization scheme (all 18 Conv1d + Linear weight matrices):
  For each output channel oc in [0, Cout):
    scale[oc] = max(|W[oc, :]|) / 127.0
    Q[oc, i]  = round(clip(W[oc, i] / scale[oc], -127, 127))  (int8_t)

Biases, LayerNorm (gamma/beta), and input normalization tables stay FP32
(referenced from hwa_tcn_weights.c or emitted compactly in weights_int8.c).
Reduces .rodata from ~597 KB -> ~165 KB (3.6x compression, fits inside Orin 256 KB L2).
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

TOOLS_DIR = Path(__file__).resolve().parent
RELEASE_DIR = TOOLS_DIR.parent
SRC_DIR = RELEASE_DIR / "src"

# All 18 Conv1d & Linear weight tensors with their exact output-channel count (Cout)
QUANT_SPECS: List[Tuple[str, int]] = [
    ("hwa_obs_stem_conv_conv_weight", 52),
    ("hwa_tcn_0_conv1_conv_weight", 52),
    ("hwa_tcn_0_conv2_conv_weight", 104),
    ("hwa_tcn_1_conv1_conv_weight", 52),
    ("hwa_tcn_1_conv2_conv_weight", 104),
    ("hwa_tcn_2_conv1_conv_weight", 52),
    ("hwa_tcn_2_conv2_conv_weight", 104),
    ("hwa_tcn_3_conv1_conv_weight", 52),
    ("hwa_tcn_3_conv2_conv_weight", 104),
    ("hwa_acc_stem_conv_weight", 20),
    ("hwa_acc_conv1_conv_weight", 20),
    ("hwa_acc_conv2_conv_weight", 20),
    ("hwa_acc_conv3_conv_weight", 20),
    ("hwa_obj_fc1_weight", 20),
    ("hwa_obj_fc2_weight", 20),
    ("hwa_trunk_fc1_weight", 112),
    ("hwa_trunk_fc2_weight", 112),
    ("hwa_traj_head_weight", 8),
    ("hwa_center_head_weight", 6),
    ("hwa_mode_head_weight", 6),
    ("hwa_lcc_aux_head_weight", 4),
    ("hwa_anom_head_weight", 6),
]


def parse_c_float_arrays(c_path: Path) -> Dict[str, np.ndarray]:
    text = c_path.read_text(encoding="utf-8")
    pattern = re.compile(
        r"const\s+float\s+(\w+)\s*\[\s*(\d+)\s*\]\s*=\s*\{([^}]*)\}\s*;",
        re.MULTILINE | re.DOTALL,
    )
    arrays: Dict[str, np.ndarray] = {}
    for m in pattern.finditer(text):
        name = m.group(1)
        expected_len = int(m.group(2))
        body = m.group(3)
        vals = [float(tok.strip().rstrip("fF")) for tok in body.split(",") if tok.strip()]
        if len(vals) != expected_len:
            raise ValueError(f"{name}: expected {expected_len}, parsed {len(vals)}")
        arrays[name] = np.array(vals, dtype=np.float32)
    return arrays


def format_int8_array(name: str, arr: np.ndarray) -> str:
    lines = [f"const int8_t {name}[{arr.size}] = {{"]
    flat = arr.reshape(-1)
    for i in range(0, flat.size, 20):
        chunk = ", ".join(f"{int(v):4d}" for v in flat[i : i + 20])
        comma = "," if (i + 20) < flat.size else ""
        lines.append(f"    {chunk}{comma}")
    lines.append("};")
    return "\n".join(lines)


def format_float_array(name: str, arr: np.ndarray) -> str:
    lines = [f"const float {name}[{arr.size}] = {{"]
    flat = arr.reshape(-1)
    for i in range(0, flat.size, 8):
        chunk = ", ".join(f"{float(v):.8e}F" for v in flat[i : i + 8])
        comma = "," if (i + 8) < flat.size else ""
        lines.append(f"    {chunk}{comma}")
    lines.append("};")
    return "\n".join(lines)


def main() -> int:
    src_c = SRC_DIR / "hwa_tcn_weights.c"
    arrays = parse_c_float_arrays(src_c)
    quant_names = {name for name, _ in QUANT_SPECS}

    h_lines = [
        "#ifndef HWA_TCN_WEIGHTS_INT8_H",
        "#define HWA_TCN_WEIGHTS_INT8_H",
        "",
        "#include <stdint.h>",
        "#include \"hwa_tcn_weights.h\"",
        "",
        "/* Auto-generated Per-Output-Channel Symmetric INT8 Weights for HWA v4-Nano */",
        "",
    ]
    c_lines = [
        "#include \"hwa_tcn_weights_int8.h\"",
        "",
        "/* Auto-generated Per-Output-Channel Symmetric INT8 Weights for HWA v4-Nano */",
        "",
    ]

    orig_bytes = 0
    comp_bytes = 0
    max_q_err = 0.0

    # 1. Emit FP32 non-quantized tensors (biases, LayerNorm, obs mean/std/clip, obj_scale)
    for name in sorted(arrays.keys()):
        if name in quant_names:
            continue
        arr = arrays[name]
        orig_bytes += arr.size * 4
        comp_bytes += arr.size * 4
        c_lines.append(format_float_array(name, arr))
        c_lines.append("")

    # 2. Emit INT8 quantized weights + FP32 per-channel scales
    for name, cout in QUANT_SPECS:
        w = arrays[name]
        if w.size % cout != 0:
            raise ValueError(f"{name}: size {w.size} not divisible by cout={cout}")
        w2d = w.reshape(cout, -1)
        max_abs = np.max(np.abs(w2d), axis=1)
        scales = np.where(max_abs > 1e-12, max_abs / 127.0, 1.0).astype(np.float32)
        q = np.clip(np.rint(w2d / scales[:, None]), -127, 127).astype(np.int8)

        recon = q.astype(np.float32) * scales[:, None]
        err = float(np.max(np.abs(w2d - recon)))
        max_q_err = max(max_q_err, err)

        q_name = f"{name}_q8"
        s_name = f"{name}_scale"

        h_lines.append(f"extern const int8_t {q_name}[{q.size}];")
        h_lines.append(f"extern const float {s_name}[{cout}];")

        c_lines.append(format_int8_array(q_name, q))
        c_lines.append("")
        c_lines.append(format_float_array(s_name, scales))
        c_lines.append("")

        orig_bytes += w.size * 4
        comp_bytes += q.size * 1 + scales.size * 4

    h_lines.append("")
    h_lines.append("#endif /* HWA_TCN_WEIGHTS_INT8_H */")

    out_h = SRC_DIR / "hwa_tcn_weights_int8.h"
    out_c = SRC_DIR / "hwa_tcn_weights_int8.c"
    out_h.write_text("\n".join(h_lines) + "\n", encoding="utf-8")
    out_c.write_text("\n".join(c_lines) + "\n", encoding="utf-8")

    print(f"Generated {out_h.name} and {out_c.name}")
    print(f"  Original FP32 .rodata : {orig_bytes:,} B ({orig_bytes/1024:.2f} KB)")
    print(f"  Quantized INT8 .rodata: {comp_bytes:,} B ({comp_bytes/1024:.2f} KB)")
    print(f"  Compression Ratio     : {orig_bytes/comp_bytes:.2f}x (-{(1 - comp_bytes/orig_bytes)*100:.1f}%)")
    print(f"  Max Weight Quant Err  : {max_q_err:.3e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
