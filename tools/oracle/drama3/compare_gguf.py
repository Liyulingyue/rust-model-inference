"""Create same-weight projection references for the Rust Drama 3 GGUF test.

Run from the repository root after exporting target/drama3/tiny-{type}.
    .venv/bin/python -B -m tools.oracle.drama3.compare_gguf
Only three small matrices are read per file. No model or codec is run.
"""

import json
from pathlib import Path
import sys

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from tools.converter.utils import gguf as g
from tools.converter.utils.kquants import _get_scale_min_k4
from tools.converter.utils.quantize_gguf import BLOCK_FORMATS

ROOT = Path("target/drama3")
NAMES = {
    "model.language_model.layers.0.mlp.experts.1.down_proj.weight": (256, 128),
    "audio_decoder_mtp.layers.0.transformer_layer.feed_forward.w2.weight": (256, 128),
    # Width 128 must stay BF16 for the K formats.
    "audio_decoder_mtp.layers.0.transformer_layer.feed_forward.w1.weight": (128, 256),
}
# Separate from kernel error: bounds for the quantizer on the tiny seed-42 fixture.
LOSS = {"f32": 0, "f16": 0.001, "bf16": 0.006, "q8_0": 0.015, "q4_0": 0.14,
        "q4_1": 0.14, "q4_k": 0.14, "q5_k": 0.075, "q6_k": 0.04}


def decode(raw, fmt):
    """Unpack the GGML block layout independently of the runtime dot kernels."""
    if fmt == "f32":
        return np.frombuffer(raw, dtype="<f4")
    if fmt == "f16":
        return np.frombuffer(raw, dtype="<f2").astype(np.float32)
    if fmt == "bf16":
        return np.frombuffer(g.bf16_to_f32(raw), dtype="<f4")
    block, kind = BLOCK_FORMATS[fmt]
    b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, g._tensor_nbytes(kind, (block,)))

    def half(offset):
        return b[:, offset:offset + 2].copy().view("<f2").astype(np.float32)

    if fmt == "q8_0":
        return b[:, 2:].view(np.int8) * half(0)
    if fmt in ("q4_0", "q4_1"):
        packed = b[:, -16:]
        codes = np.concatenate((packed & 15, packed >> 4), axis=1).astype(np.float32)
        return (codes - 8) * half(0) if fmt == "q4_0" else codes * half(0) + half(2)
    if fmt == "q6_k":
        # Two 128-element halves. Each high-byte plane carries four 2-bit fields.
        lo = b[:, :128].reshape(-1, 2, 2, 32)
        hi = b[:, 128:192].reshape(-1, 2, 32)
        codes = np.concatenate((lo & 15, lo >> 4), axis=2)
        for j in range(4):
            codes[:, :, j] |= ((hi >> (2 * j)) & 3) << 4
        scales = b[:, 192:208].view(np.int8) * half(208)
        return (codes.reshape(-1, 16, 16).astype(np.float32) - 32) * scales[:, :, None]

    # Q4_K / Q5_K share the same scale-min packing. Q5_K adds a fifth bit.
    out = np.empty((len(b), 8, 32), dtype=np.float32)
    for j in range(8):
        scale, bias = np.array([_get_scale_min_k4(j, row[4:16]) for row in b]).T
        packed = b[:, -128:].reshape(-1, 4, 32)[:, j // 2]
        codes = (packed >> (4 * (j % 2))) & 15
        if fmt == "q5_k":
            codes |= ((b[:, 16:48] >> j) & 1) << 4
        out[:, j] = half(0) * scale[:, None] * codes - half(2) * bias[:, None]
    return out


def main():
    # One shared input, independent of converter order and truncation.
    x = np.random.default_rng(42).uniform(-1, 1, 256).astype(np.float32)
    reference, probes = {}, []
    for mode in LOSS:
        path = ROOT / f"tiny-{mode}" / "model.gguf"
        meta, table = g.read_gguf_directory(path)
        if meta["general.architecture"] != "drama3":
            raise ValueError(f"unexpected architecture in {path}")
        worst = 0
        for name, dims in NAMES.items():
            width, rows = dims
            fmt = "bf16" if mode.endswith("_k") and width % 256 else mode
            kind = g.GGML_F32 if fmt == "f32" else BLOCK_FORMATS[fmt][1]
            if table[name][:2] != (kind, dims):
                raise ValueError(f"{path}: {name} expected {fmt} {dims}, got {table[name]}")
            data = decode(g.read_gguf_tensor_bytes(path, name), fmt).reshape(rows, width)
            original = reference.setdefault(name, data)
            loss = float(np.sqrt(np.sum((data - original)**2) / np.sum(original**2)))
            if not np.isfinite(loss) or loss > LOSS[fmt]:
                raise ValueError(f"{path}: {name} relative weight loss {loss} > {LOSS[fmt]}")
            worst = max(worst, loss)
            # F64 reference reduction, with F32 inputs before any activation
            # quantization. Q8 activation rounding is included in the budget.
            expected = np.sum(data.astype(np.float64) * x[:width], axis=1).astype(np.float32)
            quantized = fmt.startswith("q")
            probes.append({
                "mode": mode, "name": name, "input": x[:width].tolist(),
                "expected": expected.tolist(),
                "rel_l2_limit": 0.015 if quantized else 2e-5,
                "max_abs_limit": 0.025 if quantized else 2e-5,
            })
        print(f"{mode}: worst relative weight loss vs F32 = {worst:.7g}")
    dest = ROOT / "gguf-probes.json"
    dest.write_text(json.dumps(probes, allow_nan=False) + "\n", encoding="utf-8")
    print(f"{dest}: {len(probes)} projections")


if __name__ == "__main__":
    main()
