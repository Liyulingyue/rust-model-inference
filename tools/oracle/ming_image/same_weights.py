#!/usr/bin/env python3
"""Prepare a safetensors checkpoint for the official pipeline from a Ming GGUF."""

import argparse
import json
import shutil
import struct
from collections import defaultdict
from itertools import groupby
from operator import attrgetter
from pathlib import Path
from tempfile import TemporaryDirectory

import gguf
import numpy as np

from tools.converter.ming_image import convert_ming_image as ming
from tools.converter.utils.gguf import open_safetensors


CHUNK_BYTES = ming.CHUNK_BYTES
FLOAT_DTYPES = {kind: dtype for dtype, kind in ming.SOURCE_TYPES.items()}
BLOCK_TYPES = {kind for _, kind in ming.BLOCK_FORMATS.values()} - FLOAT_DTYPES.keys()


def tensor_chunks(source, tensor):
    if tensor is None:
        yield from source.chunks(source.kind, "native")
    elif int(tensor.tensor_type) in FLOAT_DTYPES:
        raw = memoryview(tensor.data).cast("B")
        for start in range(0, len(raw), CHUNK_BYTES):
            yield raw[start:start + CHUNK_BYTES]
    else:
        packed = tensor.data.reshape(-1, tensor.data.shape[-1])
        rows = max(1, CHUNK_BYTES // (4 * int(tensor.shape[0])))
        for start in range(0, len(packed), rows):
            values = gguf.quants.dequantize(packed[start:start + rows], tensor.tensor_type)
            if not np.isfinite(values).all():
                raise ValueError(f"{source.name}: non-finite dequantized weights")
            yield values.astype("<f4", copy=False).tobytes()


def write_shard(path, sources, weights, output):
    metadata = {"format": "pt", **open_safetensors(path).header.get("__metadata__", {})}
    header = {"__metadata__": metadata}
    entries = []
    offset = 0
    for source in sources:
        tensor = weights.get(source.name)
        kind = source.kind if tensor is None else int(tensor.tensor_type)
        dtype = FLOAT_DTYPES.get(kind, "F32")
        size = source.nbytes if tensor is None else (
            tensor.n_bytes if kind in FLOAT_DTYPES else tensor.n_elements * 4
        )
        header[source.name.split(".", 1)[1]] = {
            "dtype": dtype, "shape": source.dims[::-1], "data_offsets": [offset, offset + size],
        }
        entries.append((source, tensor, size))
        offset += size

    encoded = json.dumps(header, separators=(",", ":")).encode("utf-8")
    encoded += b" " * (-len(encoded) % 8)
    with output.open("xb") as stream:
        stream.write(struct.pack("<Q", len(encoded)))
        stream.write(encoded)
        for source, tensor, size in entries:
            if sum(stream.write(chunk) for chunk in tensor_chunks(source, tensor)) != size:
                raise ValueError(f"{source.name}: incorrect safetensors payload size")
    return offset


def read_pack(model_dir: Path, gguf_path: Path):
    reader = gguf.GGUFReader(gguf_path)
    if reader.endianess != gguf.GGUFEndian.LITTLE:
        raise ValueError("Expected a little-endian Ming GGUF")
    tokenizer = (model_dir / "mllm/tokenizer.json").read_bytes().decode("utf-8")
    for key, value in (("general.architecture", "ming_image"), ("ming_image.contract", 1),
                       ("ming_image.tokenizer_json", tokenizer)):
        field = reader.get_field(key)
        if field is None or field.contents() != value:
            raise ValueError(f"{gguf_path}: incompatible {key}")
    weights = {tensor.name: tensor for tensor in reader.tensors}
    if len(weights) != len(reader.tensors):
        raise ValueError(f"{gguf_path}: duplicate tensors")
    return weights


def materialize(model_dir: Path, gguf_path: Path, output: Path) -> Path:
    model_dir = model_dir.resolve()
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    if output.resolve().is_relative_to(model_dir):
        raise ValueError("Write the reference checkpoint outside the original directory")

    weights = read_pack(model_dir, gguf_path)
    sources = list(ming.read_source_tensors(model_dir))
    expected = {source.name: source.dims for source in sources if not ming.is_unused(source.name)}
    if weights.keys() != expected.keys():
        raise ValueError(f"{gguf_path}: missing {sorted(expected.keys() - weights.keys())[:4]}, "
                         f"unexpected {sorted(weights.keys() - expected.keys())[:4]}")
    for name, tensor in weights.items():
        if tuple(tensor.shape) != expected[name]:
            raise ValueError(f"{name}: GGUF shape {tuple(tensor.shape)} differs from {expected[name]}")
        kind = int(tensor.tensor_type)
        if kind not in FLOAT_DTYPES and kind not in BLOCK_TYPES:
            raise ValueError(f"{name}: unsupported GGUF type {kind}")

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{output.name}.", dir=output.parent) as temporary:
        staged = Path(temporary) / "checkpoint"
        shutil.copytree(model_dir, staged, ignore=shutil.ignore_patterns("*.safetensors", "*.gguf", ".git"))
        sizes = defaultdict(int)
        for path, shard in groupby(sources, key=attrgetter("path")):
            relative = path.relative_to(model_dir)
            sizes[relative.parent.name] += write_shard(path, shard, weights, staged / relative)
        for component, stem, _, sharded in ming.COMPONENTS:
            if sharded:
                path = staged / component / f"{stem}.safetensors.index.json"
                index = json.loads(path.read_text(encoding="utf-8"))
                index.setdefault("metadata", {})["total_size"] = sizes[component]
                path.write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")
        if output.exists() or output.is_symlink():
            raise FileExistsError(output)
        staged.rename(output)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path, help="Original ModelScope checkpoint directory")
    parser.add_argument("gguf", type=Path, help="Exact GGUF file used by Rust")
    parser.add_argument("output", type=Path, help="New checkpoint directory on the inference host")
    args = parser.parse_args()
    print(materialize(args.model_dir, args.gguf, args.output))
