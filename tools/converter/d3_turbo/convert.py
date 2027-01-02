"""Stream standalone D3 weights to GGUF, keeping at most a few matrix rows in RAM.

python -m tools.converter.d3_turbo.convert models/d3-turbo models/d3-turbo-q8_0.gguf --type q8_0
python -m tools.converter.d3_nano.convert models/d3.1-nano models/d3.1-nano-q8_0.gguf --type q8_0
"""
import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
import errno
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np

from tools.converter.utils.gguf import (
    GGML_F32, GGML_F16, GGML_BF16, GgufWriter, bf16_to_f32, f32_to_bf16,
    gguf_dims, open_safetensors, quantize_q4_0, quantize_q4_1, quantize_q8_0,
)
from tools.converter.utils.kquants import quantize_k
from tools.converter.utils.quantize_gguf import BLOCK_FORMATS, FILE_TYPES

FORMATS = ("f32", "f16", "bf16", "q8_0", "q4_0", "q4_1", "q4_k", "q5_k", "q6_k")
CONFIG_FILES = ("config.json", "decision_config.json", "tokenizer.json", "tokenizer_config.json",
                "chat_template.jinja", "preprocessor_config.json", "video_preprocessor_config.json")
ARCHITECTURES = {"d3_turbo": "vllm-sr/d3-turbo", "d3_nano": "vllm-sr/d3.1-nano"}


def _verify_manifest_file(root, name, size, sha256, label, size_cache, hash_cache):
    if name not in size_cache:
        size_cache[name] = (root / name).stat().st_size
    if size_cache[name] != size:
        raise ValueError(f"source size differs from {label}: {name}")
    if name not in hash_cache:
        with (root / name).open("rb") as stream:
            hash_cache[name] = hashlib.file_digest(stream, "sha256").hexdigest()
    if hash_cache[name] != sha256:
        raise ValueError(f"source SHA256 differs from {label}: {name}")


def _verify_manifest_files(root, label, files, names, size_cache, hash_cache):
    if not isinstance(files, list):
        raise ValueError(f"{label} has an invalid files list")
    entries = {}
    for item in files:
        if not isinstance(item, dict) or not isinstance(item.get("Path"), str):
            raise ValueError(f"{label} has an invalid files entry")
        entries[item["Path"]] = item
    for name in names:
        if name not in entries:
            raise ValueError(f"source is absent from {label}: {name}")
        entry = entries[name]
        if not isinstance(entry.get("Size"), int) or not isinstance(entry.get("Sha256"), str):
            raise ValueError(f"{label} has an invalid entry for {name}")
        _verify_manifest_file(
            root,
            name,
            entry["Size"],
            entry["Sha256"],
            label,
            size_cache,
            hash_cache,
        )


def _verify_manifest_hashes(root, label, manifest, names, size_cache, hash_cache):
    expected_hashes = manifest.get("files_sha256")
    expected_sizes = manifest.get("files_bytes")
    if expected_hashes is None and expected_sizes is None:
        return False
    if (
        not isinstance(expected_hashes, dict)
        or not expected_hashes
        or not isinstance(expected_sizes, dict)
        or not expected_sizes
    ):
        raise ValueError(f"{label} has an invalid file hash table")
    for name in names:
        if name not in expected_hashes or name not in expected_sizes:
            raise ValueError(f"source is absent from {label}: {name}")
        if not isinstance(expected_sizes[name], int) or not isinstance(
            expected_hashes[name], str
        ):
            raise ValueError(f"{label} has an invalid entry for {name}")
        _verify_manifest_file(
            root,
            name,
            expected_sizes[name],
            expected_hashes[name],
            label,
            size_cache,
            hash_cache,
        )
    return True


def verify_manifest(root, names):
    first = None
    size_cache = {}
    hash_cache = {}
    for label in ("modelscope-files.json", "MODEL_MANIFEST.json"):
        path = root / label
        if not path.is_file():
            continue
        manifest = json.loads(path.read_text())
        if not isinstance(manifest, dict):
            raise ValueError(f"{label} must contain a JSON object")
        if first is None:
            first = manifest
        verified = False
        files = manifest.get("files")
        if files is not None:
            _verify_manifest_files(
                root, label, files, names, size_cache, hash_cache
            )
            verified = True
        if _verify_manifest_hashes(
            root, label, manifest, names, size_cache, hash_cache
        ):
            verified = True
        if not verified:
            raise ValueError(f"{label} has no files or files_sha256/files_bytes table")
    return first


def encode_matrix(values, kind):
    if kind not in FORMATS:
        raise ValueError(f"unsupported d3 weight format: {kind}")
    values = np.asarray(values, dtype="<f4")
    if not np.isfinite(values).all():
        raise ValueError("nonfinite d3 weights")
    if kind == "f32":
        return GGML_F32, values.tobytes()
    block, dtype = BLOCK_FORMATS[kind]
    if values.shape[-1] % block:
        return GGML_F32, values.tobytes()
    flat = values.ravel()
    if kind == "f16":
        converted = flat.astype("<f2")
        if not np.isfinite(converted).all():
            raise ValueError("d3 F16 export overflow")
        return dtype, converted.tobytes()
    if kind == "bf16":
        return dtype, f32_to_bf16(flat.tobytes())
    quantizer = {"q8_0": quantize_q8_0, "q4_0": quantize_q4_0, "q4_1": quantize_q4_1}.get(kind)
    return dtype, quantizer(flat) if quantizer else quantize_k(kind, flat)


def detect_architecture(root, config, decision, manifest):
    if manifest and manifest.get("model_name") in ("d3-turbo", "d3.1-nano"):
        return "d3_nano" if manifest["model_name"] == "d3.1-nano" else "d3_turbo"
    text = config.get("text_config") or {}
    if (
        decision.get("systemone") is None
        and decision.get("base_model") == "Qwen/Qwen3.5-2B"
        and text.get("hidden_size") == 2048
        and text.get("num_hidden_layers") == 24
    ):
        return "d3_nano"
    return "d3_turbo"


def validate_architecture(root, config, decision, architecture):
    if architecture not in ARCHITECTURES:
        raise ValueError(f"unsupported D3 architecture: {architecture}")
    if config.get("model_type") != "qwen3_5" or decision.get("format_id") != "d3-code-readout-v1" \
            or decision.get("attention_mode") != "prefix_bidir":
        raise ValueError("expected an explicit prefix_bidir d3 Qwen3.5 checkpoint")
    if architecture == "d3_nano":
        text = config.get("text_config") or {}
        if decision.get("systemone") is not None \
                or decision.get("base_model") != "Qwen/Qwen3.5-2B" \
                or text.get("hidden_size") != 2048 \
                or text.get("num_hidden_layers") != 24:
            raise ValueError("d3_nano requires the d3.1-nano Qwen3.5-2B contract without systemone")
        manifest = root / "MODEL_MANIFEST.json"
        if manifest.is_file():
            info = json.loads(manifest.read_text())
            if info.get("model_name") != "d3.1-nano" or info.get("repo_id") != "vllm-sr/d3.1-nano":
                raise ValueError("d3_nano requires the vllm-sr/d3.1-nano MODEL_MANIFEST.json")
            if (
                not isinstance(info.get("files_sha256"), dict)
                or not info["files_sha256"]
                or not isinstance(info.get("files_bytes"), dict)
                or not info["files_bytes"]
            ):
                raise ValueError("d3_nano MODEL_MANIFEST.json requires files_sha256 and files_bytes")


def convert(root, output, kind, workers=1, architecture=None):
    root, output = Path(root), Path(output)
    config = json.loads((root / "config.json").read_text())
    decision = json.loads((root / "decision_config.json").read_text())
    manifest_path = root / "MODEL_MANIFEST.json"
    manifest_info = json.loads(manifest_path.read_text()) if manifest_path.is_file() else None
    detected = detect_architecture(root, config, decision, manifest_info)
    if architecture is None:
        architecture = detected
    elif detected != architecture:
        raise ValueError(f"checkpoint contract selects {detected}, not {architecture}")
    validate_architecture(root, config, decision, architecture)
    if kind not in FORMATS:
        raise ValueError(f"unsupported d3 weight format: {kind}")
    if not isinstance(workers, int) or workers < 1:
        raise ValueError("workers must be a positive integer")
    partial = output.with_name(output.name + ".partial")
    if output.exists() or partial.exists():
        raise FileExistsError(f"refusing to overwrite {output} or {partial}")
    index_path = root / "model.safetensors.index.json"
    if index_path.is_file():
        index = json.loads(index_path.read_text())["weight_map"]
        shards = sorted(set(index.values()))
        if any(Path(name).name != name for name in shards):
            raise ValueError("d3 shards must be local filenames")
        manifest = verify_manifest(
            root, [*shards, "readout.safetensors", "model.safetensors.index.json", *CONFIG_FILES])
        model_files = shards
        expected_owners = set(index) | {"weight"}
    else:
        if not (root / "model.safetensors").is_file():
            raise ValueError("d3 requires model.safetensors or model.safetensors.index.json")
        manifest = verify_manifest(
            root, ["model.safetensors", "readout.safetensors", *CONFIG_FILES])
        model_files = ["model.safetensors"]
        expected_owners = None
    sources = [open_safetensors(root / name) for name in model_files + ["readout.safetensors"]]
    owners = {}
    for source in sources:
        for name in source.header:
            if name == "__metadata__":
                continue
            if name in owners:
                raise ValueError(f"duplicate d3 tensor {name}")
            owners[name] = source
    if expected_owners is not None and set(owners) != expected_owners:
        raise ValueError("d3 shard inventory differs from index/readout")
    if owners.get("weight") is None or Path(owners["weight"].path).name != "readout.safetensors":
        raise ValueError("d3 readout tensor must come from readout.safetensors")
    hidden = config["text_config"]["hidden_size"]
    if owners["weight"].header["weight"]["shape"] != [255, hidden] or owners["weight"].header["weight"]["dtype"] != "F32":
        raise ValueError("d3 readout must use F32 storage with shape [255, hidden_size]")
    writer = GgufWriter(partial)
    writer.add_meta("general.architecture", architecture)
    writer.add_meta("general.name", ARCHITECTURES[architecture])
    writer.add_meta("general.file_type", FILE_TYPES[kind])
    writer.add_meta(f"{architecture}.compute_dtype", "float32")
    for name in CONFIG_FILES:
        data = (root / name).read_bytes()
        writer.add_meta(architecture + "." + name, data.decode())
        writer.add_meta(architecture + "." + name + ".sha256", hashlib.sha256(data).hexdigest())
    if manifest is not None:
        revision = manifest.get("revision") or manifest.get("built_utc")
        if revision:
            writer.add_meta(f"{architecture}.source_revision", revision)
        writer.add_meta(f"{architecture}.source_manifest", json.dumps(manifest))
    source_types = {"F32": (GGML_F32, 4), "F16": (GGML_F16, 2), "BF16": (GGML_BF16, 2)}
    for name, source in owners.items():
        info = source.header[name]
        shape = tuple(info["shape"])
        if info["dtype"] not in source_types or not shape or not all(d > 0 for d in shape):
            raise ValueError(f"invalid d3 tensor {name}: {info}")
        source_type, element = source_types[info["dtype"]]
        matrix = name.startswith("language_model.") and len(shape) == 2
        rows = math.prod(shape[:-1])
        width = shape[-1]
        row_batch = max(1, (1 << 20) // (width * element))
        dtype, sample = encode_matrix(np.zeros((1, width), np.float32), kind if matrix else "f32")
        size = rows * len(sample)

        def chunks(name=name, source=source, shape=shape, width=width, rows=rows, element=element,
                   row_batch=row_batch, source_type=source_type, matrix=matrix):
            start, stop = source.header[name]["data_offsets"]
            if stop - start != math.prod(shape) * element:
                raise ValueError(f"invalid d3 tensor byte count: {name}")
            with source.path.open("rb") as stream:
                stream.seek(source.data_offset + start)
                pending = deque()
                for row in range(0, rows, row_batch):
                    count = min(row_batch, rows - row)
                    data = stream.read(count * width * element)
                    if len(data) != count * width * element:
                        raise ValueError(f"truncated d3 tensor: {name}")
                    values = (np.frombuffer(bf16_to_f32(data), dtype="<f4") if source_type == GGML_BF16 else
                              np.frombuffer(data, dtype="<f2" if source_type == GGML_F16 else "<f4").astype(np.float32))
                    target = kind if matrix else "f32"
                    if pool is not None and target in ("q4_k", "q5_k", "q6_k"):
                        pending.append(pool.submit(encode_matrix, values.reshape(count, width), target))
                        if len(pending) >= 2 * workers:
                            yield pending.popleft().result()[1]
                    else:
                        yield encode_matrix(values.reshape(count, width), target)[1]
                while pending:
                    yield pending.popleft().result()[1]

        writer.add_tensor_chunks(name, dtype, gguf_dims(shape), size, chunks)
    partial.touch(exist_ok=False)
    try:
        with (ProcessPoolExecutor(max_workers=workers) if workers > 1 and kind in ("q4_k", "q5_k", "q6_k") else nullcontext(None)) as pool:
            writer.write()
        # Publishing with a hard link atomically refuses a destination created during
        # conversion. ExFAT and some network filesystems have no hard links: reserve the
        # destination exclusively and atomically replace that reservation with the file.
        try:
            output.hardlink_to(partial)
        except OSError as error:
            unsupported = {
                errno.EPERM,
                errno.EXDEV,
                errno.ENOSYS,
                getattr(errno, "EOPNOTSUPP", -1),
                getattr(errno, "ENOTSUP", -1),
            }
            if error.errno not in unsupported:
                raise
            with output.open("xb") as reservation:
                reserved = os.fstat(reservation.fileno())
            try:
                os.replace(partial, output)
            except BaseException:
                try:
                    current = output.stat()
                except FileNotFoundError:
                    pass
                else:
                    if current.st_size == 0 and os.path.samestat(reserved, current):
                        output.unlink(missing_ok=True)
                raise
    finally:
        partial.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--type", choices=FORMATS, default="bf16")
    parser.add_argument("--workers", type=int, default=1, help="bounded parallel K-quant conversion")
    args = parser.parse_args()
    convert(args.model, args.output, args.type, args.workers, architecture="d3_turbo")
