"""Convert the OpenBMB VoxCPM2 release to a self-contained native GGUF."""
from __future__ import annotations

import argparse
from collections.abc import Iterator, Mapping
import json
import math
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

import numpy as np
import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from tools.converter.utils.gguf import (  # noqa: E402
    GGML_BF16,
    GGML_F32,
    GgufWriter,
    MetaScalar,
    Safetensors,
    _T_UINT32,
    _tensor_nbytes,
    gguf_dims,
    open_safetensors,
)
from tools.converter.utils.quantize_gguf import (  # noqa: E402
    BLOCK_FORMATS,
    FILE_TYPES,
    quantize_tensor,
)
from tools.converter.voxcpm2.contract import (  # noqa: E402
    SR_BINS,
    Shape,
    check_config,
    check_tokenizer,
    expected_codec_tensors,
    expected_network_tensors,
)

FORMATS = ("f32", "f16", "bf16", "q8_0", "q4_0", "q4_1", "q4_k", "q5_k", "q6_k")
CHUNK_BYTES = 16 * 1024 * 1024
ARCHITECTURE = "voxcpm2"
CONVERTER_VERSION = 1
BOUNDARIES = "decoder.sr_bin_boundaries"


def check_inventory(actual: Mapping[str, object], expected: Mapping[str, Shape], component: str) -> None:
    missing = sorted(set(expected) - set(actual))
    extra = sorted(set(actual) - set(expected))
    if missing or extra:
        raise ValueError(f"{component}: missing tensors {missing}, unexpected tensors {extra}")


def check_safetensors(source: Safetensors, expected: Mapping[str, Shape]) -> None:
    actual = {name: info for name, info in source.header.items() if name != "__metadata__"}
    check_inventory(actual, expected, "model.safetensors")
    spans = []
    for name, shape in expected.items():
        entry = actual[name]
        if not isinstance(entry, dict) or entry.get("shape") != list(shape):
            raise ValueError(f"{name}: invalid shape, expected {shape}")
        if entry.get("dtype") != "BF16":
            raise ValueError(f"{name}: expected BF16 source weights")
        offsets = entry.get("data_offsets")
        if not isinstance(offsets, list) or len(offsets) != 2 or any(type(x) is not int for x in offsets):
            raise ValueError(f"{name}: invalid data offsets")
        start, end = offsets
        if start < 0 or end - start != math.prod(shape) * 2:
            raise ValueError(f"{name}: data offsets do not match its shape")
        spans.append((start, end, name))
    last = 0
    for start, end, name in sorted(spans):
        if start != last:
            raise ValueError(f"{name}: discontinuous or overlapping data offsets")
        last = end
    if source.data_offset + last != source.file_size:
        raise ValueError("model.safetensors: data offsets do not cover the file payload")


def target_type(name: str, shape: Shape, storage: str) -> int:
    if storage == "f32":
        return GGML_F32
    block, target = BLOCK_FORMATS[storage]
    is_projection = len(shape) == 2 and (".self_attn." in name or ".mlp." in name)
    if is_projection and shape[-1] % block == 0:
        return target
    return GGML_BF16


def add_network_tensor(writer: GgufWriter, source: Safetensors, name: str, storage: str) -> None:
    entry = source.header[name]
    shape = tuple(entry["shape"])
    dims = gguf_dims(shape)
    target = target_type(name, shape, storage)
    start, end = entry["data_offsets"]
    # Convert whole rows in bounded chunks. When a format stores blocks,
    # ending at a row boundary also ends at a block boundary.
    rows_per_chunk = max(1, CHUNK_BYTES // (2 * dims[0]))
    chunk_bytes = rows_per_chunk * 2 * dims[0]

    def chunks() -> Iterator[bytes]:
        with source.path.open("rb") as stream:
            stream.seek(source.data_offset + start)
            for offset in range(start, end, chunk_bytes):
                size = min(chunk_bytes, end - offset)
                data = stream.read(size)
                if len(data) != size:
                    raise ValueError(f"{name}: truncated source tensor")
                if target == GGML_BF16:
                    yield data
                elif target == GGML_F32:
                    # BF16 is the upper half of the IEEE754 F32 bit pattern.
                    widened = np.frombuffer(data, dtype="<u2").astype("<u4") << np.uint32(16)
                    yield widened.tobytes()
                else:
                    chunk_dims = (dims[0], size // (dims[0] * 2))
                    actual, payload = quantize_tensor(name, data, GGML_BF16, chunk_dims, storage)
                    if actual != target:
                        raise AssertionError(f"{name}: inconsistent target quantization")
                    yield payload

    writer.add_tensor_chunks(name, target, dims, _tensor_nbytes(target, dims), chunks)


def fold_weight_norm(g: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    if v.ndim != 3 or tuple(g.shape) != (v.shape[0], 1, 1):
        raise ValueError("invalid weight norm shape")
    # Match upstream torch.nn.utils.weight_norm(..., dim=0). For transposed
    # convolutions this dimension indexes input channels.
    weight = torch._weight_norm(v, g, 0)
    if not torch.isfinite(weight).all():
        raise ValueError("weight norm must produce finite values")
    return weight


def load_codec(path: Path) -> Mapping[str, torch.Tensor]:
    data = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    if not isinstance(data, Mapping):
        raise ValueError("audiovae.pth must contain a state dict")
    state = data.get("state_dict", data)
    if not isinstance(state, Mapping):
        raise ValueError("audiovae.pth: invalid state_dict")
    expected = expected_codec_tensors()
    check_inventory(state, expected, "audiovae.pth")
    for name, shape in expected.items():
        value = state[name]
        dtype = torch.int32 if name == BOUNDARIES else torch.float32
        if not isinstance(value, torch.Tensor) or tuple(value.shape) != shape or value.dtype != dtype:
            raise ValueError(f"audiovae.pth {name}: expected {dtype} tensor with shape {shape}")
    if state[BOUNDARIES].tolist() != list(SR_BINS):
        raise ValueError("audiovae.pth: sample rate boundaries differ from the released config")
    return state


def add_codec_tensors(writer: GgufWriter, state: Mapping[str, torch.Tensor]) -> None:
    def chunks(name: str) -> Iterator[bytes]:
        value = state[name]
        if name.endswith(".weight_v"):
            g = state[name.removesuffix(".weight_v") + ".weight_g"]
            try:
                value = fold_weight_norm(g, value)
            except ValueError as exc:
                raise ValueError(f"{name}: {exc}") from exc
        elif not torch.isfinite(value).all():
            raise ValueError(f"{name}: expected finite values")
        yield value.detach().contiguous().numpy().astype("<f4", copy=False).tobytes()

    for name, value in sorted(state.items()):
        if name == BOUNDARIES or name.startswith("encoder.fc_logvar.") or name.endswith(".weight_g"):
            continue
        basename = name.removesuffix(".weight_v") + ".weight" if name.endswith(".weight_v") else name
        target = f"audio_vae.{basename}"
        dims = gguf_dims(tuple(value.shape))
        writer.add_tensor_chunks(
            target, GGML_F32, dims, _tensor_nbytes(GGML_F32, dims), lambda name=name: chunks(name)
        )


def convert(root: Path, output: Path, storage: str = "bf16") -> None:
    if storage not in FORMATS:
        raise ValueError(f"invalid projection storage: {storage}")
    if output.exists():
        raise FileExistsError(output)
    config = (root / "config.json").read_text(encoding="utf-8")
    check_config(json.loads(config))
    tokenizer = (root / "tokenizer.json").read_text(encoding="utf-8")
    check_tokenizer(json.loads(tokenizer))
    tokenizer_config = (root / "tokenizer_config.json").read_text(encoding="utf-8")
    if not isinstance(json.loads(tokenizer_config), dict):
        raise ValueError("tokenizer_config.json must contain an object")
    source = open_safetensors(root / "model.safetensors")
    expected = expected_network_tensors()
    check_safetensors(source, expected)
    codec = load_codec(root / "audiovae.pth")

    # Create a unique temporary file on the destination filesystem so the
    # completed GGUF can be published atomically, including on external media.
    with NamedTemporaryFile(dir=output.parent, prefix=f".{output.name}.", delete=False) as staging:
        temporary = Path(staging.name)
    try:
        writer = GgufWriter(temporary)
        writer.add_meta("general.architecture", ARCHITECTURE)
        writer.add_meta("general.name", "VoxCPM2")
        writer.add_meta("general.file_type", MetaScalar(_T_UINT32, FILE_TYPES[storage]))
        writer.add_meta("voxcpm2.format", storage)
        writer.add_meta("voxcpm2.converter_version", MetaScalar(_T_UINT32, CONVERTER_VERSION))
        writer.add_meta("voxcpm2.config.json", config)
        writer.add_meta("voxcpm2.tokenizer.json", tokenizer)
        writer.add_meta("voxcpm2.tokenizer_config.json", tokenizer_config)
        for name in sorted(expected):
            add_network_tensor(writer, source, name, storage)
        add_codec_tensors(writer, codec)
        writer.write()
        if output.exists():
            raise FileExistsError(output)
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--type", choices=FORMATS, default="bf16", help="projection storage (default: bf16)")
    args = parser.parse_args()
    # Offline normalization is per convolution, so a small intra-op pool
    # avoids spawning work for each tiny bias and depthwise tensor.
    torch.set_num_threads(2)
    convert(args.model_dir, args.output, args.type)
    print(args.output)


if __name__ == "__main__":
    main()
