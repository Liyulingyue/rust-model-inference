"""Convert the official FLUNG-8B safetensors checkpoint to GGUF.

The released checkpoint has 287 tensors and no GGUF converter upstream. This
writer keeps the official tensor names, embeds ``config.json``,
``tokenizer.json`` and ``tokenizer_config.json`` as metadata, and supports:

* ``bf16``: every tensor is BF16 (the released storage type).
* ``q4_k_mixed``: every 2-D projection is Q4_K when its row width is a
  multiple of 256, Q4_0 when it is only a multiple of 32, and BF16 otherwise.
  ``mlp.2.weight`` is the one 2-D tensor with width 9600, so it takes Q4_0.
* ``q4_0``: every 2-D projection is Q4_0.
* ``q4_k``: Q4_K where the row width allows it; other matrices stay BF16.

The output is streamed tensor by tensor, so the 18 GB BF16 export does not
require a second full copy in RAM.
"""
from __future__ import annotations

import argparse
import functools
import json
import math
import os
import shutil
import sys
from pathlib import Path

import numpy as np

if __package__ in (None, ""):
    # ``python -I tools/converter/flung/convert.py`` puts only this directory
    # on sys.path. Add the repository root explicitly for the shared utilities.
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from tools.converter.utils.gguf import (  # noqa: E402
    GGML_BF16,
    GGML_Q4_0,
    GGML_Q4K,
    GgufWriter,
    _tensor_nbytes,
    f16_to_f32,
    f32_to_bf16,
    gguf_dims,
    open_safetensors,
    quantize_q4_0,
)
from tools.converter.utils.kquants import quantize_k  # noqa: E402

FORMATS = ("bf16", "q4_k_mixed", "q4_k", "q4_0")
FILE_TYPES = {"bf16": 32, "q4_k_mixed": 14, "q4_k": 14, "q4_0": 2}
Q4_K_BLOCK = 256
Q4_0_BLOCK = 32
CHUNK_BYTES = 16 << 20


def source_files(root: Path) -> list[Path]:
    single = root / "model.safetensors"
    if single.is_file():
        return [single]
    index_path = root / "model.safetensors.index.json"
    if not index_path.is_file():
        raise FileNotFoundError(f"{root}: no model.safetensors or index")
    index = json.loads(index_path.read_text())
    names = sorted(set(index["weight_map"].values()))
    return [root / name for name in names]


def tensor_inventory(root: Path) -> dict[str, tuple[object, dict]]:
    inventory: dict[str, tuple[object, dict]] = {}
    for path in source_files(root):
        source = open_safetensors(path)
        for name, info in source.header.items():
            if name == "__metadata__":
                continue
            if name in inventory:
                raise ValueError(f"duplicate tensor {name}")
            inventory[name] = (source, info)
    return inventory


def expected_tensors(config: dict) -> dict[str, tuple[int, ...]]:
    d = int(config["d_model"])
    depth = int(config["depth"])
    vocab = int(config["vocab_size"])
    hidden = int((math.floor(float(config["swiglu_mult"]) * d) + 63) // 64 * 64)
    head_dim = d // int(config["n_heads"])
    expected: dict[str, tuple[int, ...]] = {
        "embed_table.weight": (vocab, d),
        "self_cond_proj.weight": (d, 2 * d),
        "self_cond_proj.bias": (d,),
        "time_embed.mlp.in_layer.weight": (d, int(config["time_embed_dim"])),
        "time_embed.mlp.in_layer.bias": (d,),
        "time_embed.mlp.out_layer.weight": (d, d),
        "time_embed.mlp.out_layer.bias": (d,),
        "ref_time_embed.mlp.in_layer.weight": (d, int(config["time_embed_dim"])),
        "ref_time_embed.mlp.in_layer.bias": (d,),
        "ref_time_embed.mlp.out_layer.weight": (d, d),
        "ref_time_embed.mlp.out_layer.bias": (d,),
        "output_head.proj.weight": (vocab, d),
        "output_head.proj.bias": (vocab,),
        "flow_velocity_head.weight": (d, d),
        "flow_velocity_head.bias": (d,),
    }
    for index in range(depth):
        prefix = f"blocks.{index}"
        expected.update(
            {
                f"{prefix}.attn.qkv.weight": (3 * d, d),
                f"{prefix}.attn.proj.weight": (d, d),
                f"{prefix}.attn.norm.query_norm.scale": (head_dim,),
                f"{prefix}.attn.norm.key_norm.scale": (head_dim,),
                f"{prefix}.mlp.0.weight": (2 * hidden, d),
                f"{prefix}.mlp.2.weight": (d, hidden),
                f"{prefix}.mod1.lin.weight": (3 * d, d),
                f"{prefix}.mod2.lin.weight": (3 * d, d),
            }
        )
    return expected


def target_type(shape: tuple[int, ...], mode: str) -> int:
    if mode == "bf16" or len(shape) != 2:
        return GGML_BF16
    width = shape[-1]
    if mode == "q4_0":
        return GGML_Q4_0 if width % Q4_0_BLOCK == 0 else GGML_BF16
    if width % Q4_K_BLOCK == 0:
        return GGML_Q4K
    if mode == "q4_k_mixed" and width % Q4_0_BLOCK == 0:
        return GGML_Q4_0
    return GGML_BF16


def bytes_per_row(width: int, ggml_type: int) -> int:
    if ggml_type == GGML_BF16:
        return width * 2
    if ggml_type == GGML_Q4K:
        return (width // Q4_K_BLOCK) * 144
    if ggml_type == GGML_Q4_0:
        return (width // Q4_0_BLOCK) * 18
    raise ValueError(f"unsupported target type {ggml_type}")


def decode_rows(raw: bytes, dtype: str, count: int, width: int) -> np.ndarray:
    elements = count * width
    if dtype == "BF16":
        widened = np.frombuffer(raw, dtype="<u2").astype(np.uint32) << np.uint32(16)
        return widened.view(np.float32).reshape(count, width)
    if dtype == "F16":
        return np.frombuffer(f16_to_f32(raw), dtype="<f4").reshape(count, width)
    if dtype == "F32":
        return np.frombuffer(raw, dtype="<f4").reshape(count, width)
    raise ValueError(f"unsupported source dtype {dtype}")


def encode_rows(values: np.ndarray, ggml_type: int) -> bytes:
    if ggml_type == GGML_BF16:
        return f32_to_bf16(np.ascontiguousarray(values, dtype=np.float32).tobytes())
    if ggml_type == GGML_Q4K:
        return quantize_k("q4_k", np.ascontiguousarray(values, dtype=np.float32).reshape(-1))
    if ggml_type == GGML_Q4_0:
        return quantize_q4_0(np.ascontiguousarray(values, dtype=np.float32).reshape(-1))
    raise ValueError(f"unsupported target type {ggml_type}")


def tensor_chunks(source, info: dict, shape: tuple[int, ...], ggml_type: int):
    width = shape[-1]
    rows = math.prod(shape[:-1]) if len(shape) > 1 else 1
    row_bytes_in = width * {"BF16": 2, "F16": 2, "F32": 4}[info["dtype"]]
    row_bytes_out = bytes_per_row(width, ggml_type)
    rows_per_chunk = max(1, CHUNK_BYTES // max(row_bytes_in, row_bytes_out))
    start, end = info["data_offsets"]
    expected_in = rows * row_bytes_in
    if end - start != expected_in:
        raise ValueError(f"{info.get('name', 'tensor')}: byte count mismatch")
    with source.path.open("rb") as stream:
        stream.seek(source.data_offset + start)
        for first in range(0, rows, rows_per_chunk):
            count = min(rows_per_chunk, rows - first)
            raw = stream.read(count * row_bytes_in)
            if len(raw) != count * row_bytes_in:
                raise ValueError("truncated source tensor")
            if ggml_type == GGML_BF16 and info["dtype"] == "BF16":
                yield raw
            else:
                values = decode_rows(raw, info["dtype"], count, width)
                yield encode_rows(values, ggml_type)


def convert(root: Path, output: Path, mode: str) -> None:
    if mode not in FORMATS:
        raise ValueError(f"unsupported format {mode!r}; choose from {FORMATS}")
    config_bytes = (root / "config.json").read_bytes()
    tokenizer_bytes = (root / "tokenizer.json").read_bytes()
    tokenizer_config_bytes = (root / "tokenizer_config.json").read_bytes()
    config = json.loads(config_bytes)
    if config.get("model_type") != "flung" or "FlungModel" not in config.get("architectures", []):
        raise ValueError("expected the official FLUNG config")
    if config.get("linear_bias"):
        raise ValueError("this converter expects linear_bias=false")
    expected = expected_tensors(config)
    inventory = tensor_inventory(root)
    if set(inventory) != set(expected):
        missing = sorted(set(expected) - set(inventory))
        extra = sorted(set(inventory) - set(expected))
        raise ValueError(f"tensor inventory mismatch; missing={missing[:8]} extra={extra[:8]}")
    for name, shape in expected.items():
        _source, info = inventory[name]
        if tuple(info["shape"]) != shape:
            raise ValueError(f"{name}: shape {info['shape']} != {shape}")
        if info["dtype"] not in ("BF16", "F16", "F32"):
            raise ValueError(f"{name}: unsupported source dtype {info['dtype']}")

    partial = output.with_name(output.name + ".partial")
    if output.exists() or partial.exists():
        raise FileExistsError(f"refusing to overwrite {output} or {partial}")
    output.parent.mkdir(parents=True, exist_ok=True)
    writer = GgufWriter(partial)
    writer.add_meta("general.architecture", "flung")
    writer.add_meta("general.name", "FLUNG-8B")
    writer.add_meta("general.file_type", FILE_TYPES[mode])
    writer.add_meta("flung.config.json", config_bytes.decode())
    writer.add_meta("flung.tokenizer.json", tokenizer_bytes.decode())
    writer.add_meta("flung.tokenizer_config.json", tokenizer_config_bytes.decode())
    flow_source, flow_info = inventory["flow_velocity_head.weight"]
    flow_bias_source, flow_bias_info = inventory["flow_velocity_head.bias"]
    flow_weight = flow_source.get("flow_velocity_head.weight").raw
    flow_bias = flow_bias_source.get("flow_velocity_head.bias").raw
    flow_zero = all(byte == 0 for byte in flow_weight) and all(
        byte == 0 for byte in flow_bias
    )
    writer.add_meta("flung.quantization", mode)
    writer.add_meta("flung.flow_velocity_zero", flow_zero)
    writer.add_meta("flung.converter", "tools/converter/flung/convert.py")

    total = 0
    kinds: dict[int, int] = {}
    for name, shape in expected.items():
        source, info = inventory[name]
        ggml_type = target_type(shape, mode)
        dims = gguf_dims(shape)
        nbytes = _tensor_nbytes(ggml_type, dims)
        writer.add_tensor_chunks(
            name,
            ggml_type,
            dims,
            nbytes,
            functools.partial(
                tensor_chunks,
                source,
                {**info, "name": name},
                shape,
                ggml_type,
            ),
        )
        total += nbytes
        kinds[ggml_type] = kinds.get(ggml_type, 0) + 1
    free = shutil.disk_usage(output.parent).free
    if free < total + (64 << 20):
        raise OSError(f"not enough free space: need {total:,} bytes, have {free:,}")
    print(
        f"writing {output} ({mode}); payload={total:,} bytes; "
        f"types={{{', '.join(f'{k}:{v}' for k, v in sorted(kinds.items()))}}}",
        flush=True,
    )
    try:
        writer.write()
        os.replace(partial, output)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise
    print(output, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--type", choices=FORMATS, default="bf16")
    args = parser.parse_args()
    convert(args.model, args.output, args.type)


if __name__ == "__main__":
    main()
