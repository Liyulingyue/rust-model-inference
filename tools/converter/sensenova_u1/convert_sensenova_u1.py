"""Convert SenseNova/SenseNova-U1.6-8B-MoT safetensors to an F16 GGUF.

The `SenseNova-U1.6-8B-MoT-GGUF` repository only publishes quantized
checkpoints (Q4_0/Q6_K/Q8_0) and its conversion pipeline is not independently
reproducible, so this converter rebuilds the file from the primary BF16
safetensors source. Every tensor the runtime feeds through the quantized
kernel path (the 589 linear projections plus `lm_head`) is re-encoded
BF16 -> F16, which that path accepts natively; every F32 slot (norms, the two
vision towers, both embedders, the ConvDecoder head and `embed_tokens`) is
upcast to F32, which is exact from BF16. No value is quantized. The only
possible loss is the F16 exponent range, which is checked loudly: overflow
aborts the export, and values below the smallest subnormal (~6e-8) flush to
zero with a stderr report (an absolute loss of under 6e-8 per value, far
below F16's own rounding).

The output keeps the published GGUF tensor contract exactly: 1116 tensors,
identical names and GGUF dims, so the Rust loader and the oracle tooling see
the same file with F16 where the official Q8_0 has Q8_0.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from converter.utils.gguf import (
    GGML_F16,
    GGML_F32,
    GgufWriter,
    Safetensors,
    gguf_dims,
    open_safetensors,
    read_gguf_directory,
    validated_dir,
)

ARCH = "sensenova_u1.6"
SOURCE_CONFIG_SHA256 = "b5c28b643a4cfc771d1303acd12c94126b7a725a6c9796b3d5ecca07e9a582ef"
ORACLE_COMMIT = "d2d9bd1"

# `f16` is the default: the 589 linear slots are re-encoded BF16 -> F16
# (lossless within f16's range) and run through the F16 kernel. `f32` keeps
# them as F32 so the default threaded kernel path runs f32 activations by
# f32 weights — the reference arithmetic at full speed, at 2x the file size.
QUANTS = ("f16", "f32")

HIDDEN = 4096
FFN = 12288
LAYERS = 42
VOCAB = 151936
QUERY_HEADS = 32
KV_HEADS = 8
HEAD_DIM = 128
Q_DIM = QUERY_HEADS * HEAD_DIM
KV_DIM = KV_HEADS * HEAD_DIM
ROPE_T = HEAD_DIM // 2
VISION_HIDDEN = 1024
PATCH = 16
MERGE = 2
CONV_MID = 192
TIMESTEP_FREQ = 256

# F16 storage: largest finite f16.
F16_MAX = 65504.0


def _expected_tensors(quant: str = "f16") -> dict[str, tuple[tuple[int, ...], int]]:
    """The published 1116-tensor contract: name -> (torch shape, GGML type).

    The F32 slots mirror the official GGUF exactly (the runtime reads them
    through `load_f32_tensor`, which only accepts F32/BF16 storage); the
    linear slots replace the official Q8_0 with `quant` — F16 re-encoded
    losslessly from BF16, or F32 for the reference-arithmetic export.
    """
    if quant not in QUANTS:
        raise ValueError(f"unknown quant {quant!r}; choose from {QUANTS}")
    linear = GGML_F16 if quant == "f16" else GGML_F32
    tensors: dict[str, tuple[tuple[int, ...], int]] = {}

    def add(name: str, shape: tuple[int, ...], ggml_type: int) -> None:
        tensors[name] = (shape, ggml_type)

    add("language_model.model.embed_tokens.weight", (VOCAB, HIDDEN), GGML_F32)
    add("language_model.lm_head.weight", (VOCAB, HIDDEN), linear)
    add("language_model.model.norm.weight", (HIDDEN,), GGML_F32)
    add("language_model.model.norm_mot_gen.weight", (HIDDEN,), GGML_F32)
    for layer in range(LAYERS):
        for suffix in ("", "_mot_gen"):
            base = f"language_model.model.layers.{layer}"
            add(f"{base}.input_layernorm{suffix}.weight", (HIDDEN,), GGML_F32)
            add(f"{base}.post_attention_layernorm{suffix}.weight", (HIDDEN,), GGML_F32)
            for proj, out in (("q", Q_DIM), ("k", KV_DIM), ("v", KV_DIM), ("o", Q_DIM)):
                add(f"{base}.self_attn.{proj}_proj{suffix}.weight", (out, HIDDEN), linear)
            for norm in ("q_norm", "k_norm", "q_norm_hw", "k_norm_hw"):
                add(f"{base}.self_attn.{norm}{suffix}.weight", (ROPE_T,), GGML_F32)
            for proj in ("gate", "up"):
                add(f"{base}.mlp{suffix}.{proj}_proj.weight", (FFN, HIDDEN), linear)
            add(f"{base}.mlp{suffix}.down_proj.weight", (HIDDEN, FFN), linear)
    for tower in ("vision_model", "fm_modules.vision_model_mot_gen"):
        add(f"{tower}.embeddings.patch_embedding.weight", (VISION_HIDDEN, 3, PATCH, PATCH), GGML_F32)
        add(f"{tower}.embeddings.patch_embedding.bias", (VISION_HIDDEN,), GGML_F32)
        add(f"{tower}.embeddings.dense_embedding.weight", (HIDDEN, VISION_HIDDEN, MERGE, MERGE), GGML_F32)
        add(f"{tower}.embeddings.dense_embedding.bias", (HIDDEN,), GGML_F32)
    for embedder in ("fm_modules.timestep_embedder", "fm_modules.noise_scale_embedder"):
        add(f"{embedder}.mlp.0.weight", (HIDDEN, TIMESTEP_FREQ), GGML_F32)
        add(f"{embedder}.mlp.0.bias", (HIDDEN,), GGML_F32)
        add(f"{embedder}.mlp.2.weight", (HIDDEN, HIDDEN), GGML_F32)
        add(f"{embedder}.mlp.2.bias", (HIDDEN,), GGML_F32)
    add("fm_modules.fm_head.conv1.weight", (VISION_HIDDEN, VISION_HIDDEN, 3, 3), GGML_F32)
    add("fm_modules.fm_head.conv1.bias", (VISION_HIDDEN,), GGML_F32)
    add("fm_modules.fm_head.conv2.weight", (CONV_MID, VISION_HIDDEN // 4, 3, 3), GGML_F32)
    add("fm_modules.fm_head.conv2.bias", (CONV_MID,), GGML_F32)
    return tensors


def _validate_config(root: Path) -> None:
    path = root / "config.json"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != SOURCE_CONFIG_SHA256:
        raise ValueError(
            f"config.json sha256 {digest} != pinned {SOURCE_CONFIG_SHA256}; "
            "the source revision does not match the published tensor contract"
        )


def _shard_map(root: Path) -> dict[str, str]:
    path = root / "model.safetensors.index.json"
    index = json.loads(path.read_text(encoding="utf-8"))
    weight_map = index.get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map:
        raise ValueError(f"{path}: weight_map is missing or empty")
    if any(not isinstance(name, str) or not name for name in weight_map):
        raise ValueError(f"{path}: invalid tensor name in weight_map")
    if any(not isinstance(shard, str) or not shard for shard in weight_map.values()):
        raise ValueError(f"{path}: invalid shard name in weight_map")
    return dict(weight_map)


def _validate_tensors(
    shards: dict[str, Safetensors],
    weight_map: dict[str, str],
    expected: dict[str, tuple[tuple[int, ...], int]] | None = None,
) -> None:
    """Every expected tensor must exist with the exact shape, a BF16 or F32
    dtype and a sane, non-overlapping payload inside its shard; no other
    tensor may exist."""
    expected = _expected_tensors() if expected is None else expected
    names = set(weight_map)
    if names != set(expected):
        missing, extra = sorted(set(expected) - names), sorted(names - set(expected))
        raise ValueError(f"tensor contract mismatch: missing={missing[:3]} extra={extra[:3]}")
    spans: dict[str, list[tuple[int, int]]] = {}
    for name in sorted(expected):
        shape, _ = expected[name]
        shard = shards[weight_map[name]]
        info = shard.header.get(name)
        if info is None:
            raise ValueError(f"{name}: missing from shard {weight_map[name]}")
        if info.get("dtype") not in ("BF16", "F32"):
            raise ValueError(f"{name}: dtype must be BF16 or F32, got {info.get('dtype')!r}")
        if tuple(info.get("shape", ())) != shape:
            raise ValueError(f"{name}: expected shape {shape}, got {info.get('shape')}")
        start, end = info.get("data_offsets", [None, None])
        width = 4 if info.get("dtype") == "F32" else 2
        if not isinstance(start, int) or not isinstance(end, int) or start < 0:
            raise ValueError(f"{name}: invalid data_offsets {info.get('data_offsets')!r}")
        if end - start != width * math.prod(shape):
            raise ValueError(f"{name}: payload is not the declared shape")
        if shard.data_offset + end > shard.file_size:
            raise ValueError(f"{name}: payload is truncated")
        spans.setdefault(weight_map[name], []).append((start, end))
    for shard_name, shard_spans in spans.items():
        position = 0
        for start, end in sorted(shard_spans):
            if start != position:
                raise ValueError(f"{shard_name}: overlapping or gapped payloads")
            position = end


def _to_f16(name: str, raw: bytes, dtype: str) -> bytes:
    """Re-encode a BF16 or F32 payload as F16, lossless within f16's range.

    BF16 mantissas fit F16 exactly, so only the exponent range can bite.
    Magnitudes above 65504 would become inf and non-finite sources are
    corrupt: both abort the export. Nonzero magnitudes below the smallest
    f16 subnormal (~6e-8) flush to zero; the absolute loss per value is
    under 6e-8 — far below F16's own rounding — so it is reported on stderr
    and allowed.
    """
    if len(raw) == 0:
        return b""
    if len(raw) % 2 != 0:
        raise ValueError(f"{name}: payload length {len(raw)} is not a multiple of 2")
    if dtype == "F32":
        f32 = np.frombuffer(raw, dtype="<f4")
    elif dtype == "BF16":
        arr = np.frombuffer(raw, dtype="<u2")
        f32 = (arr.astype(np.uint32) << np.uint32(16)).view(np.float32)
    else:
        raise ValueError(f"{name}: unsupported source dtype {dtype!r}")
    finite = np.isfinite(f32)
    if not finite.all():
        raise ValueError(f"{name}: {int((~finite).sum())} non-finite source values")
    magnitude = np.abs(f32)
    if (magnitude > F16_MAX).any():
        raise ValueError(f"{name}: {int((magnitude > F16_MAX).sum())} values exceed the F16 range")
    out = f32.astype("<f2")
    flushed = (f32 != 0) & (out == 0)
    if flushed.any():
        print(
            f"[f16] {name}: {int(flushed.sum())} values below the smallest "
            "subnormal flushed to zero (|x| < 6e-8)",
            file=sys.stderr,
        )
    return out.tobytes()


def _convert_payload(name: str, raw: bytes, dtype: str, ggml_type: int) -> bytes:
    if ggml_type == GGML_F16:
        return _to_f16(name, raw, dtype)
    if dtype == "F32":
        return bytes(raw)
    arr = np.frombuffer(raw, dtype="<u2")
    return (arr.astype(np.uint32) << np.uint32(16)).view(np.float32).tobytes()


def _shard_digests(root: Path, weight_map: dict[str, str]) -> dict[str, str]:
    digests = {}
    for shard_name in sorted(set(weight_map.values())):
        with (root / shard_name).open("rb") as stream:
            digests[shard_name] = hashlib.file_digest(stream, "sha256").hexdigest()
    return digests


def _check_reference(out: Path, reference: Path, quant: str = "f16") -> None:
    """Diff the export against a published GGUF: identical names and dims, the
    export's `quant` type wherever the reference is quantized, F32 wherever
    it is F32."""
    _, reference_tensors = read_gguf_directory(reference)
    _, tensors = read_gguf_directory(out)
    if set(tensors) != set(reference_tensors):
        missing, extra = sorted(set(reference_tensors) - set(tensors)), sorted(set(tensors) - set(reference_tensors))
        raise ValueError(f"reference mismatch: missing={missing[:3]} extra={extra[:3]}")
    linear = GGML_F16 if quant == "f16" else GGML_F32
    mismatches = []
    for name, (ggml_type, dims, _) in tensors.items():
        ref_type, ref_dims, _ = reference_tensors[name]
        want = GGML_F32 if ref_type == GGML_F32 else linear
        if tuple(dims) != tuple(ref_dims) or ggml_type != want:
            mismatches.append(f"{name}: dims {dims} vs {ref_dims}, type {ggml_type} vs {want}")
    if mismatches:
        raise ValueError("reference mismatch:\n  " + "\n  ".join(mismatches[:8]))


def convert(model_dir: Path, out_file: Path, quant: str = "f16", reference: Path | None = None) -> Path:
    if quant not in QUANTS:
        raise ValueError(f"unknown quant {quant!r}; choose from {QUANTS}")
    root = validated_dir(str(model_dir), must_exist=True)
    _validate_config(root)
    weight_map = _shard_map(root)
    shards = {
        shard_name: open_safetensors(root / shard_name)
        for shard_name in sorted(set(weight_map.values()))
    }
    _validate_tensors(shards, weight_map)
    expected = _expected_tensors(quant)

    out_file.parent.mkdir(parents=True, exist_ok=True)
    if out_file.exists() or out_file.is_symlink():
        raise FileExistsError(out_file)
    fd, temporary = tempfile.mkstemp(prefix=f".{out_file.name}.", dir=out_file.parent)
    os.close(fd)
    temporary = Path(temporary)
    writer = GgufWriter(temporary)
    writer.add_meta("general.architecture", ARCH)
    writer.add_meta("general.name", f"SenseNova-U1.6-8B-MoT-{quant.upper()}")
    writer.add_meta("general.file_type", 1 if quant == "f16" else 0)  # MOSTLY_F16 / ALL_F32.
    writer.add_meta("general.quantization_version", 2)
    writer.add_meta("sensenova_u1.lossless_dtype", quant.upper())
    writer.add_meta("sensenova_u1.source_config_sha256", SOURCE_CONFIG_SHA256)
    writer.add_meta("sensenova_u1.tensor_count", len(expected))
    writer.add_meta("sensenova_u1.oracle_commit", ORACLE_COMMIT)
    writer.add_meta(
        "sensenova_u1.source_sha256_manifest",
        json.dumps(_shard_digests(root, weight_map), sort_keys=True, separators=(",", ":")),
    )
    try:
        for name in sorted(expected):
            shape, ggml_type = expected[name]
            shard = shards[weight_map[name]]
            info = shard.header[name]
            start, end = info["data_offsets"]
            with shard.path.open("rb") as stream:
                stream.seek(shard.data_offset + start)
                raw = stream.read(end - start)
            payload = _convert_payload(name, raw, info["dtype"], ggml_type)
            writer.add_tensor(name, ggml_type, gguf_dims(shape), payload)
        writer.write()
        os.link(temporary, out_file)  # Publish without overwriting an existing export.
    finally:
        temporary.unlink(missing_ok=True)
    if reference is not None:
        _check_reference(out_file, reference, quant)
    return out_file


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path, help="SenseNova/SenseNova-U1.6-8B-MoT directory")
    parser.add_argument("--quant", choices=QUANTS, default="f16", help="linear-slot encoding for the export")
    parser.add_argument("--out", type=Path, default=Path("models/SenseNova-U1.6-8B-MoT-F16.gguf"))
    parser.add_argument(
        "--reference",
        type=Path,
        default=None,
        help="published GGUF to diff names/dims/types against (e.g. the official Q8_0)",
    )
    args = parser.parse_args()
    print(convert(args.model_dir, args.out, args.quant, args.reference))


if __name__ == "__main__":
    main()
