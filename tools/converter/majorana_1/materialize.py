#!/usr/bin/env python3
"""Decode the pinned Majorana 1 text release to bounded safetensors shards."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import struct
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file


SOURCE = Path(__file__).with_name("source.json")
SHARD_BYTES = 1024**3
_DTYPE_BYTES = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E4M3": 1,
    "I16": 2,
    "F16": 2,
    "BF16": 2,
    "U16": 2,
    "I32": 4,
    "F32": 4,
    "U32": 4,
    "I64": 8,
    "U64": 8,
}


def verify_source(source: Path) -> None:
    manifest = json.loads(SOURCE.read_text(encoding="utf-8"))
    for name, entry in manifest["files"].items():
        path = source / name
        if not path.is_file() or path.stat().st_size != entry["size"]:
            raise ValueError(f"Missing or wrong-sized Majorana 1 input: {path}")
        with path.open("rb") as f:
            actual = hashlib.file_digest(f, "sha256").hexdigest()
        if actual != entry["sha256"]:
            raise ValueError(f"SHA-256 mismatch for {path}")


def _shard_header(path: Path) -> tuple[dict[str, int], int]:
    """Read a safetensors header without mapping or materializing tensor data."""
    with path.open("rb") as stream:
        raw_size = stream.read(8)
        if len(raw_size) != 8:
            raise ValueError(f"Truncated safetensors shard: {path}")
        header_size = struct.unpack("<Q", raw_size)[0]
        header = json.loads(stream.read(header_size))
    data_start = 8 + header_size
    locations: dict[str, int] = {}
    total_size = 0
    file_size = path.stat().st_size
    for name, item in header.items():
        if name == "__metadata__":
            continue
        offsets = item.get("data_offsets")
        dtype = item.get("dtype")
        shape = item.get("shape")
        if not isinstance(offsets, list) or len(offsets) != 2 or dtype not in _DTYPE_BYTES:
            raise ValueError(f"Invalid safetensors descriptor for {name} in {path}")
        start, end = offsets
        expected = _DTYPE_BYTES[dtype]
        for dimension in shape:
            expected *= int(dimension)
        if end - start != expected or data_start + end > file_size:
            raise ValueError(f"Invalid data range for {name} in {path}")
        locations[name] = expected
        total_size += expected
    return locations, total_size


def _existing_shards(output: Path) -> tuple[dict[str, int], int, int]:
    partials = sorted(output.glob("shard-*.partial"))
    locations: dict[str, int] = {}
    total_size = 0
    for expected_index, path in enumerate(partials, 1):
        match = re.fullmatch(r"shard-(\d{5})\.partial", path.name)
        if match is None or int(match.group(1)) != expected_index:
            raise ValueError(f"Non-contiguous materialization shard: {path}")
        names, shard_size = _shard_header(path)
        for name in names:
            if name in locations:
                raise ValueError(f"Duplicate materialized tensor in resumed shards: {name}")
            locations[name] = expected_index
        total_size += shard_size
    return locations, total_size, len(partials)


class ShardWriter:
    """Retain at most one shard of tensors saved by the publisher's decoder."""

    def __init__(self, output: Path, max_shard_bytes: int = SHARD_BYTES, *, resume: bool = False):
        if max_shard_bytes < 1:
            raise ValueError("Shard size must be positive")
        self.output = output
        self.limit = max_shard_bytes
        self.pending: dict[str, torch.Tensor] = {}
        self.locations: dict[str, int] = {}
        self.pending_bytes = 0
        self.total_bytes = 0
        self.shard = 0
        if resume:
            self.locations, self.total_bytes, self.shard = _existing_shards(output)

    def __setitem__(self, name: str, tensor: torch.Tensor) -> None:
        if name in self.locations:
            raise ValueError(f"Duplicate materialized tensor: {name}")
        nbytes = tensor.numel() * tensor.element_size()
        if nbytes > self.limit:
            raise ValueError(f"{name} needs {nbytes} bytes, exceeding the shard size {self.limit}")
        if self.pending_bytes + nbytes > self.limit:
            self.flush()
        self.pending[name] = tensor
        self.locations[name] = self.shard + 1
        self.pending_bytes += nbytes
        self.total_bytes += nbytes

    def update(self, tensors: dict[str, torch.Tensor]) -> None:
        for name, tensor in tensors.items():
            self[name] = tensor

    def flush(self) -> None:
        if self.pending:
            self.shard += 1
            destination = self.partial(self.shard)
            temporary = destination.with_name(f".{destination.name}.{os.getpid()}.tmp")
            if destination.exists():
                raise ValueError(f"Refusing to overwrite existing materialization shard: {destination}")
            save_file(self.pending, temporary, metadata={"format": "pt"})
            os.replace(temporary, destination)
            self.pending.clear()
            self.pending_bytes = 0

    def partial(self, index: int) -> Path:
        return self.output / f"shard-{index:05d}.partial"

    def finish(self) -> None:
        if not self.locations:
            raise ValueError("Publisher decoder produced no tensors")
        self.flush()
        names = {
            i: f"model-{i:05d}-of-{self.shard:05d}.safetensors"
            for i in range(1, self.shard + 1)
        }
        for i, name in names.items():
            destination = self.output / name
            if destination.exists():
                raise ValueError(f"Refusing to overwrite existing materialized shard: {destination}")
            self.partial(i).rename(destination)
        index = {
            "metadata": {"total_size": self.total_bytes},
            "weight_map": {k: names[i] for k, i in sorted(self.locations.items())},
        }
        (self.output / "model.safetensors.index.json").write_text(
            json.dumps(index, indent=2) + "\n", encoding="utf-8"
        )


def stream_decoder(source: str, resume_layers: int = 0) -> str:
    """Adapt just the storage boundary and expert batch size of the pinned script."""
    before = "    tensors: dict[str, torch.Tensor] = {}\n"
    chunk = "                chunk = 32\n"
    epilogue = '    out_st = out_dir / "model-00001-of-00001.safetensors"\n'
    loop = "        for L in range(NLAYERS):\n"
    main = "\n\ndef main() -> None:\n"
    if any(source.count(marker) != 1 for marker in (before, chunk, epilogue, loop, main)):
        raise ValueError("Unexpected publisher decoder layout")
    source = source.replace(before, "    tensors = ShardWriter(out_dir, resume=True)\n")
    # Cap the temporary state expansion in the decoder's CPU expert batches.
    source = source.replace(chunk, "                chunk = 4\n")
    if not 0 <= resume_layers <= 24:
        raise ValueError(f"Invalid resume layer count: {resume_layers}")
    source = source.replace(loop, f"        for L in range({resume_layers}, NLAYERS):\n")
    start = source.index(epilogue)
    end = source.index(main)
    if end < start:
        raise ValueError("Unexpected publisher decoder layout")
    return source[:start] + "    tensors.finish()\n" + source[end:]


def _resume_layers(output: Path) -> int:
    locations, _, _ = _existing_shards(output)
    layers = set()
    for name in locations:
        match = re.fullmatch(r"model\.llm\.layers\.(\d+)\.mlp\.experts\.w(?:13|2)_weight(?:_scale)?", name)
        if match:
            layers.add(int(match.group(1)))
    if not layers:
        return 0
    expected = set(range(max(layers) + 1))
    if layers != expected:
        raise ValueError(f"Materialization shards stop at a non-contiguous layer set: {sorted(layers)}")
    return max(layers) + 1


def _write_receipt(output: Path, source: Path, decoder_sha256: str) -> None:
    manifest = json.loads(SOURCE.read_text(encoding="utf-8"))
    index = output / "model.safetensors.index.json"
    shards = []
    for name in sorted({*json.loads(index.read_text(encoding="utf-8"))["weight_map"].values()}):
        path = output / name
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        shards.append({"name": name, "size": path.stat().st_size, "sha256": digest})
    receipt = {
        "format": "majorana_1_materialized_v1",
        "source_model": manifest["model"],
        "source_revision": manifest["revision"],
        "source_manifest_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        "decoder_sha256": decoder_sha256,
        "shards": shards,
    }
    contract = {}
    with safe_open(str(source / "extras.safetensors"), framework="pt", device="cpu") as extras:
        for name in extras.keys():
            tensor = extras.get_slice(name)
            contract[name] = {"shape": list(tensor.get_shape()), "dtype": tensor.get_dtype()}
    with safe_open(str(source / "packed/ne/attn.safetensors"), framework="pt", device="cpu") as attn:
        for spec in json.loads(dict(attn.metadata() or {})["entries"]):
            contract[spec["key"]] = {"shape": [int(spec["m"]), int(spec["n"])], "dtype": "BF16"}
    with safe_open(str(source / "packed/ne/spine.safetensors"), framework="pt", device="cpu") as spine:
        metadata = dict(spine.metadata() or {})
        for spec in json.loads(metadata["mxfp8"]):
            tensor = spine.get_slice(f"{spec['pfx']}.v")
            contract[spec["key"]] = {"shape": list(tensor.get_shape()), "dtype": "BF16"}
        for spec in json.loads(metadata["trellis"]):
            contract[spec["key"]] = {"shape": [int(spec["m"]), int(spec["n"])], "dtype": "BF16"}
    contract["model.llm.embed.weight"] = {"shape": [201024, 2304], "dtype": "BF16"}
    contract["model.llm.unembed.weight"] = {"shape": [201024, 2304], "dtype": "BF16"}
    for layer in range(24):
        prefix = f"model.llm.layers.{layer}.mlp.experts"
        contract[f"{prefix}.w13_weight"] = {"shape": [128, 2304, 2304], "dtype": "F8_E4M3"}
        contract[f"{prefix}.w13_weight_scale"] = {"shape": [128, 2304, 72], "dtype": "U8"}
        contract[f"{prefix}.w2_weight"] = {"shape": [128, 2304, 1152], "dtype": "F8_E4M3"}
        contract[f"{prefix}.w2_weight_scale"] = {"shape": [128, 2304, 36], "dtype": "U8"}
    receipt["tensor_contract"] = contract
    (output / "materialized.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")


def materialize(source: Path, output: Path, threads: int, *, resume: bool = False) -> None:
    if threads < 1:
        raise ValueError("Thread count must be positive")
    if output.exists() or output.is_symlink():
        if not resume or not output.is_dir():
            raise ValueError(f"Output already exists: {output}")
    else:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.mkdir()
    lock = output / ".materialize.lock"
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as exc:
        raise ValueError(f"Materialization is already running in {output}") from exc
    os.write(fd, str(os.getpid()).encode())
    os.close(fd)
    try:
        verify_source(source)
        decoder_path = source / "decode.py"
        publisher = decoder_path.read_bytes()
        expected = json.loads(SOURCE.read_text(encoding="utf-8"))["files"]["decode.py"]["sha256"]
        if hashlib.sha256(publisher).hexdigest() != expected:
            raise ValueError(f"SHA-256 mismatch for {decoder_path}")
        decoder_sha256 = hashlib.sha256(publisher).hexdigest()
        decoder = compile(
            stream_decoder(publisher.decode("utf-8"), _resume_layers(output)),
            str(decoder_path),
            "exec",
        )
        namespace = {"__name__": "majorana_1_publisher", "ShardWriter": ShardWriter}
        exec(decoder, namespace)
        torch.set_num_threads(threads)
        namespace["materialize"](source, output, device_str="cpu", no_base=True)
        _write_receipt(output, source, decoder_sha256)
    finally:
        lock.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Pinned unpacked ModelScope repository directory")
    parser.add_argument("output", type=Path, help="New directory for the materialized text checkpoint")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--resume", action="store_true", help="Resume an output directory containing partial shards")
    args = parser.parse_args()
    try:
        materialize(args.source, args.output, args.threads, resume=args.resume)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
