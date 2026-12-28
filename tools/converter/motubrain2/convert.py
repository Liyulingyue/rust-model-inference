"""Convert the pinned Motubrain2.0-Base backbone to GGUF in bounded row chunks."""

import argparse
import hashlib
import json
import math
import tempfile
from pathlib import Path

import numpy as np

from tools.converter.utils.gguf import (
    GGML_BF16, GGML_F16, GGML_F32, GgufWriter, _tensor_nbytes, bf16_to_f32,
    gguf_dims, model_metadata_value, open_safetensors,
)
from tools.converter.utils.quantize_gguf import BLOCK_FORMATS, FILE_TYPES, quantize_tensor

ARCH = "motubrain2"
REVISION = "1ba260c7f8cf68327731e12194e19a5566320668"
SOURCE_SIZE = 39048431550
DIGESTS = {
    "config.json": "d829a4bb9f17dc2b625943fd58d59c703fb62b3758aa36917df89d063eef7c84",
    "sampling.json": "ec92607f87d3cb40ca26a7a9b4a835ec6f72cc96e1a3a489da27bbea9a136234",
    "model.safetensors": "822b455ee6d9341fad7a5bc04bf81c7624d1e106fda72a3bfbe5d68459d8cc21",
}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def shapes(cfg):
    """Torch dimensions, in agreement with the released WorldActionModel state dict."""
    width, depth = cfg["width"], cfg["depth"]
    head, ffn = width // cfg["heads"], cfg["ffn_dim"]
    result = {}

    def linear(name, cols, rows, bias=False):
        result[name + ".weight"] = (rows, cols)
        if bias:
            result[name + ".bias"] = (rows,)

    linear("video_input.0", cfg["video_dim"], width, True)
    linear("action_input.0", cfg["action_dim"] * (1 + cfg["mask_embedding"]), width, True)
    linear("text_input", cfg["text_dim"], width, True)
    linear("time_mlp.0", cfg["time_dim"], width, True)
    linear("time_mlp.2", width, width, True)
    result.update({"video_input.1.weight": (width,), "action_input.1.weight": (width,)})
    if cfg["null_text_length"]:
        result["null_text"] = (cfg["null_text_length"], cfg["text_dim"])
    if cfg["view_count"]:
        result["views.weight"] = (cfg["view_count"], width)
    for index in range(depth):
        for stream in range(3):
            prefix = f"blocks.{index}.streams.{stream}"
            linear(prefix + ".modulation.1", width, 4 * width, True)
            linear(prefix + ".qkv", width, 3 * width)
            result[prefix + ".query_norm.weight"] = (head,)
            result[prefix + ".key_norm.weight"] = (head,)
            if stream != 2 or index + 1 < depth:
                linear(prefix + ".projection", width, width)
                linear(prefix + ".up", width, 2 * ffn)
                linear(prefix + ".down", ffn, width)
        if index in cfg["feature_layers"]:
            prefix = f"blocks.{index}.features"
            linear(prefix + ".input", cfg["feature_dim"], width)
            linear(prefix + ".kv", width, 2 * width)
            result[prefix + ".key_norm.weight"] = (head,)
    for name in ("video", "action"):
        linear(name + "_output.scale.1", width, width, True)
        linear(name + "_output.output", width, cfg[name + "_dim"], True)
    return result


def target_type(name, dims, fmt):
    if fmt == "f32":
        return GGML_F32
    if fmt == "f16":
        return GGML_F16
    block, kind = BLOCK_FORMATS[fmt]
    if len(dims) == 2 and name not in ("null_text", "views.weight") and dims[0] % block == 0:
        return kind
    return GGML_BF16


def tensor_chunks(source, name, shape, start, fmt, target):
    row_bytes = math.prod(shape[1:]) * 2
    rows = max(1, 4 * 1024 * 1024 // row_bytes)
    with source.path.open("rb") as data:
        data.seek(source.data_offset + start)
        for offset in range(0, shape[0], rows):
            n = min(rows, shape[0] - offset)
            raw = data.read(n * row_bytes)
            if len(raw) != n * row_bytes:
                raise ValueError(f"{name}: truncated tensor payload")
            if target == GGML_BF16:
                yield raw
            elif target == GGML_F32:
                yield bf16_to_f32(raw)
            elif target == GGML_F16:
                values = np.frombuffer(bf16_to_f32(raw), dtype="<f4")
                with np.errstate(over="raise", invalid="raise"):
                    yield values.astype("<f2").tobytes()
            else:
                kind, encoded = quantize_tensor(name, raw, GGML_BF16, (shape[1], n), fmt)
                if kind != target:
                    raise ValueError(f"{name}: unexpected storage type {kind}")
                yield encoded


def write_bundle(model, output, fmt, config, sampling, source_hash):
    source = open_safetensors(model)
    expected = shapes(json.loads(config))
    names = set(source.header) - {"__metadata__"}
    if names != set(expected):
        raise ValueError(f"Tensor set mismatch. Missing {sorted(expected.keys() - names)}. Extra {sorted(names - expected.keys())}.")
    writer = GgufWriter(output)
    writer.add_meta("general.architecture", ARCH)
    writer.add_meta("general.name", "Motubrain2.0-Base")
    writer.add_meta("general.file_type", model_metadata_value(FILE_TYPES[fmt]))
    writer.add_meta(f"{ARCH}.config", config)
    writer.add_meta(f"{ARCH}.sampling", sampling)
    writer.add_meta(f"{ARCH}.source_revision", REVISION)
    writer.add_meta(f"{ARCH}.source_sha256", source_hash)
    cursor = 0
    order = sorted(expected, key=lambda name: source.header[name]["data_offsets"][0])
    for name in order:
        info = source.header[name]
        shape = expected[name]
        start, end = info["data_offsets"]
        if (info["dtype"] != "BF16" or tuple(info["shape"]) != shape
            or start != cursor or end - start != 2 * math.prod(shape)
            or source.data_offset + end > source.file_size):
            raise ValueError(f"{name}: invalid shape, dtype or range")
        cursor = end
        dims = gguf_dims(shape)
        kind = target_type(name, dims, fmt)
        writer.add_tensor_chunks(
            name, kind, dims, _tensor_nbytes(kind, dims),
            lambda name=name, shape=shape, start=start, kind=kind:
                tensor_chunks(source, name, shape, start, fmt, kind),
        )
    if source.data_offset + cursor != source.file_size:
        raise ValueError("Unexpected safetensors data after the final tensor")
    writer.write()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_directory", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--format", choices=FILE_TYPES, default="bf16")
    args = parser.parse_args()
    model = args.model_directory / "model.safetensors"
    if args.output.exists() or args.output.is_symlink():
        raise FileExistsError(args.output)
    if model.stat().st_size != SOURCE_SIZE:
        raise ValueError(f"{model}: expected {SOURCE_SIZE} bytes")
    for name, expected in DIGESTS.items():
        if sha256(args.model_directory / name) != expected:
            raise ValueError(f"{name}: SHA256 differs from ModelScope {REVISION}")
    with tempfile.TemporaryDirectory(prefix=".motubrain2-", dir=args.output.parent) as work:
        temp = Path(work) / "output.gguf"
        write_bundle(model, temp, args.format,
                     (args.model_directory / "config.json").read_text(encoding="utf-8"),
                     (args.model_directory / "sampling.json").read_text(encoding="utf-8"),
                     DIGESTS[model.name])
        if args.output.exists() or args.output.is_symlink():
            raise FileExistsError(args.output)
        temp.rename(args.output)
    print(json.dumps({"file": str(args.output), "bytes": args.output.stat().st_size,
                      "sha256": sha256(args.output)}))


if __name__ == "__main__":
    main()
