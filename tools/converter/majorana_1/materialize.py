#!/usr/bin/env python3
"""Decode the pinned Majorana 1 text release to bounded safetensors shards."""

from __future__ import annotations

import argparse
import fcntl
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


def _shard_header(path: Path) -> tuple[dict[str, int], int, dict[str, str]]:
    """Read a safetensors header without mapping or materializing tensor data."""
    with path.open("rb") as stream:
        raw_size = stream.read(8)
        if len(raw_size) != 8:
            raise ValueError(f"Truncated safetensors shard: {path}")
        header_size = struct.unpack("<Q", raw_size)[0]
        header = json.loads(stream.read(header_size))
    metadata = header.get("__metadata__", {})
    if not isinstance(metadata, dict) or not all(
        isinstance(key, str) and isinstance(value, str) for key, value in metadata.items()
    ):
        raise ValueError(f"Invalid safetensors metadata in {path}")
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
    if not locations:
        raise ValueError(f"Empty safetensors shard: {path}")
    return locations, total_size, metadata


def _check_provenance(path: Path, metadata: dict[str, str], provenance: dict[str, str]) -> None:
    for key, expected in provenance.items():
        if metadata.get(key) != expected:
            raise ValueError(
                f"Materialization shard {path} was not written by the current source/decoder provenance"
            )


def _existing_shards(
    output: Path, provenance: dict[str, str] | None = None
) -> tuple[dict[str, int], int, int]:
    partials = sorted(output.glob("shard-*.partial"))
    locations: dict[str, int] = {}
    total_size = 0
    for expected_index, path in enumerate(partials, 1):
        match = re.fullmatch(r"shard-(\d{5})\.partial", path.name)
        if match is None or int(match.group(1)) != expected_index:
            raise ValueError(f"Non-contiguous materialization shard: {path}")
        names, shard_size, metadata = _shard_header(path)
        if provenance is not None:
            _check_provenance(path, metadata, provenance)
        for name in names:
            if name in locations:
                raise ValueError(f"Duplicate materialized tensor in resumed shards: {name}")
            locations[name] = expected_index
        total_size += shard_size
    return locations, total_size, len(partials)


class ShardWriter:
    """Retain at most one shard of tensors saved by the publisher's decoder."""

    def __init__(
        self,
        output: Path,
        max_shard_bytes: int = SHARD_BYTES,
        *,
        resume: bool = False,
        provenance: dict[str, str] | None = None,
    ):
        if max_shard_bytes < 1:
            raise ValueError("Shard size must be positive")
        self.output = output
        self.limit = max_shard_bytes
        self.provenance = dict(provenance or {})
        self.pending: dict[str, torch.Tensor] = {}
        self.locations: dict[str, int] = {}
        self.pending_bytes = 0
        self.total_bytes = 0
        self.shard = 0
        if resume:
            self.locations, self.total_bytes, self.shard = _existing_shards(output, self.provenance)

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
            save_file(self.pending, temporary, metadata={"format": "pt", **self.provenance})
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
        temporary_index = self.output / ".model.safetensors.index.json.tmp"
        temporary_index.write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")
        os.replace(temporary_index, self.output / "model.safetensors.index.json")


def stream_decoder(
    source: str, resume_layers: int = 0, provenance: dict[str, str] | None = None
) -> str:
    """Adapt just the storage boundary and expert batch size of the pinned script."""
    before = "    tensors: dict[str, torch.Tensor] = {}\n"
    chunk = "                chunk = 32\n"
    epilogue = '    out_st = out_dir / "model-00001-of-00001.safetensors"\n'
    loop = "        for L in range(NLAYERS):\n"
    main = "\n\ndef main() -> None:\n"
    if any(source.count(marker) != 1 for marker in (before, chunk, epilogue, loop, main)):
        raise ValueError("Unexpected publisher decoder layout")
    writer = f"    tensors = ShardWriter(out_dir, resume=True, provenance={dict(provenance or {})!r})\n"
    source = source.replace(before, writer)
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


_EXPERT_TENSOR = re.compile(
    r"model\.llm\.layers\.(\d+)\.mlp\.experts\.(w13_weight|w13_weight_scale|w2_weight|w2_weight_scale)"
)
_EXPERT_SUFFIXES = ("w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale")


def _expert_layer(name: str) -> int | None:
    match = _EXPERT_TENSOR.fullmatch(name)
    return int(match.group(1)) if match else None


def _complete_expert_layers(shards: list[dict[str, int]]) -> int:
    per_layer: dict[int, set[str]] = {}
    for names in shards:
        for name in names:
            match = _EXPERT_TENSOR.fullmatch(name)
            if match:
                per_layer.setdefault(int(match.group(1)), set()).add(match.group(2))
    layer = 0
    while layer < 24 and per_layer.get(layer, set()) == set(_EXPERT_SUFFIXES):
        layer += 1
    return layer


def _is_incomplete_tensor(name: str, complete_layers: int) -> bool:
    layer = _expert_layer(name)
    return layer is None or layer >= complete_layers


def _restore_finalized_partials(output: Path) -> None:
    """Undo the partial-to-final rename phase if a previous run stopped midway."""
    finals = sorted(output.glob("model-*-of-*.safetensors"))
    if not finals:
        return
    if (output / "model.safetensors.index.json").exists():
        raise ValueError(f"Materialization already has a checkpoint index in {output}")
    partials = {
        int(match.group(1)): path
        for path in output.glob("shard-*.partial")
        if (match := re.fullmatch(r"shard-(\d{5})\.partial", path.name))
    }
    totals = set()
    finalized: dict[int, Path] = {}
    for path in finals:
        match = re.fullmatch(r"model-(\d{5})-of-(\d{5})\.safetensors", path.name)
        if match is None:
            raise ValueError(f"Unexpected safetensors shard in resume directory: {path}")
        index, total = int(match.group(1)), int(match.group(2))
        totals.add(total)
        if index in finalized or index in partials:
            raise ValueError(f"Duplicate materialization shard index in resume directory: {index}")
        finalized[index] = path
    if len(totals) != 1:
        raise ValueError(f"Finalized materialization shards disagree on shard count in {output}")
    total = totals.pop()
    if set(finalized) | set(partials) != set(range(1, total + 1)):
        raise ValueError(f"Non-contiguous materialization shard set in {output}")
    for index, path in finalized.items():
        path.rename(output / f"shard-{index:05d}.partial")


def _prepare_resume(output: Path, provenance: dict[str, str]) -> int:
    """Validate provenance and drop incomplete trailing work before resuming."""
    if (output / "materialized.json").exists():
        raise ValueError(f"Materialization is already complete in {output}")
    _restore_finalized_partials(output)
    for temporary in output.glob(".*.partial.*.tmp"):
        temporary.unlink(missing_ok=True)
    partials = sorted(output.glob("shard-*.partial"))
    shards: list[tuple[Path, dict[str, int]]] = []
    for expected_index, path in enumerate(partials, 1):
        match = re.fullmatch(r"shard-(\d{5})\.partial", path.name)
        if match is None or int(match.group(1)) != expected_index:
            raise ValueError(f"Non-contiguous materialization shard: {path}")
        names, _, metadata = _shard_header(path)
        _check_provenance(path, metadata, provenance)
        shards.append((path, names))
    while True:
        complete = _complete_expert_layers([names for _, names in shards])
        cut = None
        for index, (_, names) in enumerate(shards):
            if any(_is_incomplete_tensor(name, complete) for name in names):
                cut = index
                break
        if cut is None:
            return complete
        for path, _ in shards[cut:]:
            path.unlink()
        shards = shards[:cut]


def _acquire_lock(output: Path) -> int:
    """Take an advisory lock that the kernel releases even after SIGKILL."""
    lock = output / ".materialize.lock"
    fd = os.open(lock, os.O_CREAT | os.O_RDWR, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        os.close(fd)
        raise ValueError(f"Materialization is already running in {output}") from exc
    os.ftruncate(fd, 0)
    os.write(fd, str(os.getpid()).encode())
    return fd


def _provenance(decoder_sha256: str) -> dict[str, str]:
    return {
        "majorana.source_manifest_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        "majorana.decoder_sha256": decoder_sha256,
    }


def _verify_final_provenance(
    output: Path, index_path: Path, provenance: dict[str, str]
) -> None:
    index = json.loads(index_path.read_text(encoding="utf-8"))
    weight_map = index.get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map:
        raise ValueError(f"Invalid materialized weight map in {index_path}")
    for name in sorted(set(weight_map.values())):
        path = output / name
        if not path.is_file():
            raise ValueError(f"Missing materialized shard: {path}")
        _, _, metadata = _shard_header(path)
        _check_provenance(path, metadata, provenance)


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
    temporary = output / ".materialized.json.tmp"
    temporary.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, output / "materialized.json")


def materialize(source: Path, output: Path, threads: int, *, resume: bool = False) -> None:
    if threads < 1:
        raise ValueError("Thread count must be positive")
    if output.exists() or output.is_symlink():
        if not resume or not output.is_dir():
            raise ValueError(f"Output already exists: {output}")
    else:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.mkdir()
    lock_fd = _acquire_lock(output)
    try:
        verify_source(source)
        decoder_path = source / "decode.py"
        publisher = decoder_path.read_bytes()
        expected = json.loads(SOURCE.read_text(encoding="utf-8"))["files"]["decode.py"]["sha256"]
        if hashlib.sha256(publisher).hexdigest() != expected:
            raise ValueError(f"SHA-256 mismatch for {decoder_path}")
        decoder_sha256 = expected
        provenance = _provenance(decoder_sha256)
        if resume:
            index_path = output / "model.safetensors.index.json"
            if index_path.is_file():
                if (output / "materialized.json").exists():
                    raise ValueError(f"Materialization is already complete in {output}")
                _verify_final_provenance(output, index_path, provenance)
                _write_receipt(output, source, decoder_sha256)
                return
            resume_layers = _prepare_resume(output, provenance)
        else:
            resume_layers = 0
        decoder = compile(
            stream_decoder(publisher.decode("utf-8"), resume_layers, provenance),
            str(decoder_path),
            "exec",
        )
        namespace = {"__name__": "majorana_1_publisher", "ShardWriter": ShardWriter}
        exec(decoder, namespace)
        torch.set_num_threads(threads)
        namespace["materialize"](source, output, device_str="cpu", no_base=True)
        _write_receipt(output, source, decoder_sha256)
    finally:
        os.close(lock_fd)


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
