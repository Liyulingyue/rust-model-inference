"""Stream Fish Audio Drama 3 text and MTP safetensors to model.gguf."""

from __future__ import annotations

import argparse
from collections import Counter
from functools import partial
from hashlib import sha256
import json
import math
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from tools.converter.utils import gguf as g
from tools.converter.utils.quantize_gguf import BLOCK_FORMATS, FILE_TYPES, quantize_tensor

FORMATS = {"f32": (1, g.GGML_F32), **BLOCK_FORMATS}
SIZE = {"F8_E4M3": 1, "F16": 2, "BF16": 2, "F32": 4}
SCALE = "_scale_inv"
BLOCK = 128


def expected_shapes(config):
    """Native checkpoint names and shapes. Scale grids are paired separately."""
    t, a = config["text_config"], config["audio_decoder_config"]
    d = t["hidden_size"]
    if (config["model_type"] != "fish_omni" or config["architectures"] != ["FishOmniModel"]
            or a["decoder_type"] != "codebook_mtp_shared" or a["dim"] != d
            or a["num_codebooks"] != 10 or a["vocab_size"] != 4096
            or len(t["layer_types"]) != t["num_hidden_layers"]):
        raise ValueError("expected a Drama 3 FishOmniModel with ten DAC codebooks")
    yield "model.language_model.embed_tokens.weight", (t["vocab_size"], d)
    yield "lm_head.weight", (t["vocab_size"], d)
    yield "model.language_model.norm.weight", (d,)
    for i, kind in enumerate(t["layer_types"]):
        p = f"model.language_model.layers.{i}"
        yield f"{p}.input_layernorm.weight", (d,)
        yield f"{p}.post_attention_layernorm.weight", (d,)
        if kind == "linear_attention":
            heads = t["linear_num_value_heads"]
            v = heads * t["linear_value_head_dim"]
            channels = 2 * t["linear_num_key_heads"] * t["linear_key_head_dim"] + v
            lin = f"{p}.linear_attn"
            yield f"{lin}.in_proj_qkv.weight", (channels, d)
            yield f"{lin}.in_proj_z.weight", (v, d)
            yield f"{lin}.out_proj.weight", (d, v)
            yield f"{lin}.in_proj_a.weight", (heads, d)
            yield f"{lin}.in_proj_b.weight", (heads, d)
            yield f"{lin}.conv1d.weight", (channels, 1, t["linear_conv_kernel_dim"])
            yield f"{lin}.norm.weight", (t["linear_value_head_dim"],)
            yield f"{lin}.A_log", (heads,)
            yield f"{lin}.dt_bias", (heads,)
        elif kind == "full_attention":
            q = t["num_attention_heads"] * t["head_dim"]
            kv = t["num_key_value_heads"] * t["head_dim"]
            attn = f"{p}.self_attn"
            yield f"{attn}.q_proj.weight", (2 * q, d)
            yield f"{attn}.k_proj.weight", (kv, d)
            yield f"{attn}.v_proj.weight", (kv, d)
            yield f"{attn}.o_proj.weight", (d, q)
            for key in ("q", "k"):
                yield f"{attn}.{key}_norm.weight", (t["head_dim"],)
        else:
            raise ValueError(f"invalid layer type {kind}")
        yield f"{p}.mlp.gate.weight", (t["num_experts"], d)
        yield f"{p}.mlp.shared_expert_gate.weight", (1, d)
        for j in range(t["num_experts"] + 1):
            shared = j == t["num_experts"]
            expert = "shared_expert" if shared else f"experts.{j}"
            f = t["shared_expert_intermediate_size" if shared else "moe_intermediate_size"]
            for key in ("gate", "up", "down"):
                shape = (d, f) if key == "down" else (f, d)
                yield f"{p}.mlp.{expert}.{key}_proj.weight", shape

    yield "audio_decoder.codebook_embeddings.weight", (40960, d)
    q = a["n_head"] * a["head_dim"]
    kv = a["n_local_heads"] * a["head_dim"]
    f = a["intermediate_size"]
    for tower, embedding, count in (
        ("audio_decoder_mtp_shared", "semantic_embedding", a["shared_enrichment_layers"]),
        ("audio_decoder_mtp", "codebook_embedding", 9),
    ):
        for i in range(count):
            p = f"{tower}.layers.{i}"
            yield f"{p}.{embedding}.weight", (4096, d)
            yield f"{p}.eh_proj.weight", (d, 2 * d)
            for norm in ("hnorm", "enorm", "final_layernorm", "transformer_layer.attention_norm",
                         "transformer_layer.ffn_norm"):
                yield f"{p}.{norm}.weight", (d,)
            p += ".transformer_layer"
            for key in ("q", "k"):
                yield f"{p}.attention.{key}_norm.weight", (a["head_dim"],)
            yield f"{p}.attention.wqkv.weight", (2 * (q + kv), d)
            yield f"{p}.attention.wo.weight", (d, q)
            for key in ("w1", "w2", "w3"):
                yield f"{p}.feed_forward.{key}.weight", (d, f) if key == "w2" else (f, d)
    for i in range(9):
        yield f"audio_decoder_mtp.heads.{i}.weight", (4096, d)


def inventory(root, config):
    """Validate all tensor geometry and shard ranges before writing any data."""
    index = root / "model.safetensors.index.json"
    info = json.loads(index.read_bytes()) if index.exists() else None
    files = set(info["weight_map"].values()) if info is not None else {"model.safetensors"}
    sources = {}
    total = 0
    for file in sorted(files):
        if (not file.endswith(".safetensors") or file == "codec.safetensors"
                or "/" in file or "\\" in file):
            raise ValueError(f"invalid shard name {file!r}")
        src = g.open_safetensors(root / file)
        cursor = 0
        src.header.pop("__metadata__", None)
        for name, entry in sorted(src.header.items(), key=lambda pair: pair[1]["data_offsets"][0]):
            if name in sources or (info is not None and info["weight_map"].get(name) != file):
                raise ValueError(f"duplicate tensor or index mismatch: {name}")
            lo, hi = entry["data_offsets"]
            size = SIZE.get(entry["dtype"])
            if not size or lo != cursor or hi <= lo or hi - lo != size * math.prod(entry["shape"]):
                raise ValueError(f"invalid tensor range or dtype: {name}")
            sources[name] = src
            cursor = hi
        if cursor + src.data_offset != src.file_size:
            raise ValueError(f"truncated or trailing data in {file}")
        total += cursor
    if info is not None and (sources.keys() != info["weight_map"].keys()
                             or info.get("metadata", {}).get("total_size", total) != total):
        raise ValueError("index tensor list or total_size disagrees with shards")

    fp8 = config.get("quantization_config")
    if fp8 is not None and (fp8.get("quant_method") != "bsgemm-moe"
                            or fp8.get("weight_block_size") != [BLOCK, BLOCK]
                            or fp8.get("activation_scheme") != "dynamic"):
        raise ValueError("expected bsgemm-moe 128x128 dynamic quantization")
    remaining = set(sources)

    def check(name, shape, allowed):
        if name not in remaining:
            raise ValueError(f"missing {name}")
        remaining.remove(name)
        item = sources[name].header[name]
        if tuple(item["shape"]) != shape or item["dtype"] not in allowed:
            raise ValueError(f"{name}: expected {shape} {allowed}, got {item}")

    for name, shape in expected_shapes(config):
        if fp8 is not None and ".mlp.experts." in name:
            if any(n % BLOCK for n in shape):
                raise ValueError(f"{name}: unaligned FP8 matrix")
            check(name, shape, ("F8_E4M3",))
            check(name + SCALE, tuple(n // BLOCK for n in shape), ("F32",))
        else:
            check(name, shape, ("BF16",) if fp8 is not None else ("F16", "F32", "BF16"))
    if remaining:
        raise ValueError(f"unexpected tensor: {min(remaining)}")
    return sources


def target_format(name, shape, dtype, mode):
    block, _ = FORMATS[mode]
    if block == 1 or (len(shape) == 2 and "embed" not in name and shape[-1] % block == 0):
        return mode
    return "bf16" if dtype == "F8_E4M3" else dtype.lower()


def _e4m3fn():
    codes = np.arange(256, dtype=np.int32)
    exponent = (codes >> 3) & 15
    mantissa = (codes & 7) / 8
    values = np.ldexp(mantissa + (exponent != 0), np.maximum(exponent, 1) - 7)
    values[128:] *= -1
    values[[127, 255]] = np.nan
    return values.astype("<f4")


E4M3FN = _e4m3fn()


def tensor_chunks(name, source, scale_source, mode, max_values=1 << 20):
    """Read complete rows, keeping each FP8 window on a 128-row boundary."""
    item = source.header[name]
    *leading, width = item["shape"]
    rows, dtype = math.prod(leading), item["dtype"]
    stride = width * SIZE[dtype]
    batch = max(1, max_values // width)
    if dtype == "F8_E4M3":
        batch = max(BLOCK, batch // BLOCK * BLOCK)
        scales = np.frombuffer(scale_source.get(name + SCALE).raw, dtype="<f4")
        scales = scales.reshape(rows // BLOCK, width // BLOCK)
    with source.path.open("rb") as handle:
        handle.seek(source.data_offset + item["data_offsets"][0])
        for start in range(0, rows, batch):
            count = min(rows - start, batch)
            raw = handle.read(count * stride)
            if len(raw) != count * stride:
                raise ValueError(f"{name}: incomplete read")
            if dtype.lower() == mode:
                yield raw
                continue
            if dtype == "F8_E4M3":
                values = E4M3FN[np.frombuffer(raw, dtype=np.uint8)]
                grid = scales[start // BLOCK:(start + count) // BLOCK]
                blocks = values.reshape(count // BLOCK, BLOCK, width // BLOCK, BLOCK)
                blocks *= grid[:, None, :, None]
            elif dtype == "BF16":
                values = np.frombuffer(g.bf16_to_f32(raw), dtype="<f4")
            else:
                typ = "<f2" if dtype == "F16" else "<f4"
                values = np.frombuffer(raw, dtype=typ).astype("<f4", copy=False)
            if not np.isfinite(values).all():
                raise ValueError(f"{name}: non-finite weight")
            if mode == "f32":
                yield values.tobytes()
            elif mode == "bf16":
                yield g.f32_to_bf16(values.tobytes())
            elif mode == "f16":
                if np.max(np.abs(values)) > 65504:
                    raise ValueError(f"{name}: F16 overflow, select bf16 or f32")
                yield values.astype("<f2").tobytes()
            else:
                kind, payload = quantize_tensor(name, values.tobytes(), g.GGML_F32, (width, count), mode)
                if kind != FORMATS[mode][1]:
                    raise ValueError(f"{name}: quantizer rejected {mode}")
                yield payload


def convert(root: Path, output: Path, mode: str, *, dry_run=False):
    if mode not in FORMATS:
        raise ValueError(f"unknown target format: {mode}")
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"choose a new output directory: {output}")
    cfg = json.loads((root / "config.json").read_bytes())
    tokenizer = (root / "tokenizer.json").read_bytes()
    sources = inventory(root, cfg)
    cfg.pop("quantization_config", None)
    if mode in ("f32", "f16", "bf16"):
        cfg["dtype"] = {"f32": "float32", "f16": "float16", "bf16": "bfloat16"}[mode]
    config = (json.dumps(cfg, indent=2, ensure_ascii=False) + "\n").encode()
    writer = g.GgufWriter(output / "model.gguf")
    writer.add_meta("general.architecture", "drama3")
    writer.add_meta("general.name", "Drama 3")
    writer.add_meta("general.file_type", FILE_TYPES[mode])
    writer.add_meta("drama3.config_sha256", sha256(config).hexdigest())
    writer.add_meta("drama3.tokenizer_sha256", sha256(tokenizer).hexdigest())
    kinds = Counter()
    payload_size = 0
    for name, src in sources.items():
        if name.endswith(SCALE):
            continue
        item = src.header[name]
        dims = g.gguf_dims(item["shape"])
        fmt = target_format(name, item["shape"], item["dtype"], mode)
        kind = FORMATS[fmt][1]
        size = g._tensor_nbytes(kind, dims)
        chunks = partial(tensor_chunks, name, src, sources.get(name + SCALE), fmt)
        writer.add_tensor_chunks(name, kind, dims, size, chunks)
        kinds[fmt] += 1
        payload_size += size
    print(f"{output}: payload={payload_size:,} bytes, tensor counts={dict(kinds)}", flush=True)
    if dry_run:
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(output.parent).free < payload_size + len(tokenizer) + (64 << 20):
        raise OSError("insufficient free space for GGUF export and metadata")
    # Publish the directory only after every streamed byte and sidecar has landed.
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        directory = Path(tmp) / "converted"
        directory.mkdir()
        writer.path = directory / "model.gguf"
        writer.write()
        (directory / "config.json").write_bytes(config)
        (directory / "tokenizer.json").write_bytes(tokenizer)
        if (root / "LICENSE").is_file():
            shutil.copyfile(root / "LICENSE", directory / "LICENSE")
            (directory / "Notice").write_text(
                "These Fish Audio Materials are licensed under the Fish Audio Community License, "
                "Version 1.0. Copyright © 39 AI, INC. All Rights Reserved.\n"
                f"Converted text and codebook weights to GGUF ({mode}) and updated config.json.\n",
                encoding="utf-8",
            )
        directory.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path, help="new directory for model.gguf and its sidecars")
    parser.add_argument("--type", choices=FORMATS, default="bf16")
    parser.add_argument("--dry-run", action="store_true", help="validate headers and print storage plan only")
    args = parser.parse_args()
    convert(args.source, args.output, args.type, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
