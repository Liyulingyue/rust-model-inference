"""Convert the original MiniMax-H3 release to the engine's split GGUF format.

A shard maps to one input file. Even on a machine smaller than the checkpoint,
--shard lets the caller verify, convert and offload one source at a time.
"""

import argparse
import hashlib
import json
import os
import re
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from tools.converter.utils import gguf
from tools.converter.utils.quantize_gguf import BLOCK_FORMATS, FILE_TYPES, quantize_tensor

PINS = json.loads(Path(__file__).with_name("pins.json").read_text())
SHARDS = [
    *(f"transformer/model-{i:05}-of-00013.safetensors" for i in range(1, 14)),
    *(f"text_encoder/model-{i:05}-of-00014.safetensors" for i in (*range(1, 12), 14)),
    "video_vae/source/model.safetensors",
    "audio_vae/model.safetensors",
]


def verify(path, expected):
    if not path.is_file():
        raise ValueError(f"missing {path}")
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if digest != expected:
        raise ValueError(f"{path}: SHA256 {digest} != {expected}")


def source(root, variant, rel):
    # Both releases ship byte-identical encoders and VAEs.
    unique = rel.startswith("transformer/") or rel == "model_index.json"
    partition = {"ref2va": "Ref2VA", "fl2va": "FL2VA"}[variant]
    key = (partition if unique else "FL2VA") + "/" + rel
    path = root / partition / rel
    if not path.is_file() and not unique:
        path = root / "FL2VA" / rel
    verify(path, PINS[key])
    return path


def tensor_name(component, key, variant):
    if component == "text_encoder":
        if key.startswith("model.visual."):
            return "vision." + key.removeprefix("model.visual.")
        match = re.match(r"model\.language_model\.layers\.(\d+)\.", key)
        if key == "model.language_model.embed_tokens.weight" or (match and int(match[1]) < 50):
            return "text." + key.removeprefix("model.language_model.")
        # H3 consumes hidden_states[50], before the final norm and LM head.
        return None
    if key.endswith(".weight_g") or key == "decoder.mask_token":
        return None
    # Prefix the two DiTs differently so a mixed split fails at load time.
    prefix = variant if component == "transformer" else component.removesuffix("_vae")
    return f"{prefix}.{key.removesuffix('_v')}" if key.endswith(".weight_v") else f"{prefix}.{key}"


def fold_kernel(v, g, transpose):
    norm = np.linalg.norm(v, axis=(1, 2), keepdims=True)
    if not np.all(norm > 0):
        raise ValueError("invalid weight-normalized audio convolution")
    w = v * (g / norm)
    if transpose:
        # One linear per input frame produces k output vectors for overlap-add.
        return w.transpose(2, 1, 0).reshape(-1, w.shape[0])
    return w.reshape(w.shape[0], -1)


def storage(name, shape, fmt):
    if len(shape) == 1 or name.startswith("audio.") or name == "vision.pos_embed.weight":
        return "f32"
    # Same small F32 islands as the released mixed-precision DiT. In
    # particular, timestep projection errors enter all 50 blocks.
    part, _, suffix = name.partition(".")
    if part in ("fl2va", "ref2va") and suffix.startswith(
        (
            "video_patch_proj.",
            "audio_patch_proj.",
            "time_embedder.",
            "final_layer.video_out.",
            "final_layer.audio_out.",
        )
    ):
        return "f32"
    # DeepStack feeds these visual features into three more residual paths.
    # Preserve the released BF16 matrices in quantized bundles. All variants
    # can share this one small shard (precision study in validation.md).
    if name.startswith("vision.") and fmt.startswith("q"):
        return "bf16"
    if fmt != "f32" and shape[-1] % BLOCK_FORMATS[fmt][0]:
        # The 50 modulation matrices alone contain over 13B parameters.
        # Their 2688-wide rows fit Q8_0 but do not fit K blocks.
        return "q8_0" if shape[-1] % BLOCK_FORMATS["q8_0"][0] == 0 else "f32"
    return fmt


def encode(name, values, fmt):
    values = np.ascontiguousarray(values, dtype="<f4")
    if not np.isfinite(values).all():
        raise ValueError(f"nonfinite source tensor: {name}")
    fmt = storage(name, values.shape, fmt)
    raw = values.tobytes()
    if fmt == "f32":
        return gguf.GGML_F32, raw
    return quantize_tensor(name, raw, gguf.GGML_F32, values.shape[::-1], fmt)


def projected_shape(key, shape):
    if key.startswith("decoder.ups.") and key.endswith(".weight_v"):
        return (shape[1] * shape[2], shape[0])
    if key.endswith((".weight", ".weight_v")) and len(shape) > 1:
        return (shape[0], int(np.prod(shape[1:])))
    return (int(np.prod(shape)),)


def add_tensor(writer, src, key, name, fmt):
    header = src.header[key]
    shape = projected_shape(key, header["shape"])
    dims = shape[::-1]
    fmt = storage(name, shape, fmt)
    kind = 0 if fmt == "f32" else BLOCK_FORMATS[fmt][1]

    def array(k):
        entry = src.header[k]
        dtype = {"F32": "<f4", "BF16": "<u2"}[entry["dtype"]]
        return np.memmap(
            src.path,
            mode="r",
            dtype=dtype,
            shape=tuple(entry["shape"]),
            offset=src.data_offset + entry["data_offsets"][0],
        )

    def chunks():
        data = array(key)
        if key.endswith(".weight_v"):
            data = fold_kernel(data, array(key[:-1] + "g"), key.startswith("decoder.ups."))
        data = data.reshape(shape)
        rows = max(1, 2**21 // shape[-1])
        for first in range(0, shape[0], rows):
            values = data[first : first + rows]
            if header["dtype"] == "BF16":
                values = (values.astype("<u4") << 16).view("<f4")
            actual, payload = encode(name, values, fmt)
            if actual != kind:
                raise ValueError(f"{name}: unexpected storage {actual}")
            yield payload

    writer.add_tensor_chunks(name, kind, dims, gguf._tensor_nbytes(kind, dims), chunks)


def convert(root, output, variant, fmt, index):
    part = SHARDS[index]
    component = part.split("/")[0]
    manifest = json.loads(source(root, variant, "model_index.json").read_text())["_minimax_h3"]
    if manifest["partition"] != variant:
        raise ValueError("incorrect MiniMax-H3 partition")
    src = gguf.open_safetensors(source(root, variant, part))
    if component in ("transformer", "text_encoder"):
        idx = source(root, variant, f"{component}/model.safetensors.index.json")
        expected = {k for k, v in json.loads(idx.read_text())["weight_map"].items() if v == Path(part).name}
        if set(src.header) - {"__metadata__"} != expected:
            raise ValueError(f"{part}: tensor inventory differs from index")

    output.mkdir(parents=True, exist_ok=True)
    dest = output / f"minimax-h3-{variant}-{fmt}-{index + 1:05}-of-{len(SHARDS):05}.gguf"
    with NamedTemporaryFile(dir=output, delete=False) as temp:
        tmp = Path(temp.name)
    try:
        writer = gguf.GgufWriter(tmp)
        writer.add_meta("split.no", gguf.MetaScalar(2, index))
        writer.add_meta("split.count", gguf.MetaScalar(2, len(SHARDS)))
        if index == 0:
            for config in (
                "transformer/config.json",
                "text_encoder/config.json",
                "video_vae/source/config.json",
                "tokenizer/tokenizer_config.json",
            ):
                source(root, variant, config)
            writer.add_meta("general.architecture", "minimax_h3")
            writer.add_meta("general.name", f"MiniMax-H3-{variant}")
            writer.add_meta("general.file_type", gguf.model_metadata_value(FILE_TYPES[fmt]))
            writer.add_meta("minimax_h3.revision", PINS["revision"])
            writer.add_meta("minimax_h3.partition", variant)
            writer.add_meta("minimax_h3.format", fmt)
            writer.add_meta("minimax_h3.text_layer", 50)
            writer.add_meta("minimax_h3.block_count", 50)
            writer.add_meta("minimax_h3.embedding_length", 5376)
            writer.add_meta(
                "minimax_h3.tokenizer", source(root, variant, "tokenizer/tokenizer.json").read_text()
            )
        for key in sorted(set(src.header) - {"__metadata__"}):
            name = tensor_name(component, key, variant)
            if name:
                add_tensor(writer, src, key, name, fmt)
        if component.endswith("_vae"):
            config = json.loads(source(root, variant, component + "/config.json").read_text())
            for key in ("latents_mean", "latents_std"):
                v = np.array(config[key], dtype="<f4")
                writer.add_tensor(f"{component[:-4]}.{key}", 0, v.shape, v.tobytes())
        writer.write()
        os.replace(tmp, dest)
    finally:
        tmp.unlink(missing_ok=True)
    print(f"{dest} ({len(writer.tensors)} tensors, {dest.stat().st_size} bytes)", flush=True)
    return dest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True, help="parent of FL2VA/ or Ref2VA/")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--variant", choices=["fl2va", "ref2va"], default="fl2va")
    parser.add_argument("--format", choices=FILE_TYPES, default="q8_0")
    parser.add_argument("--shard", type=int, choices=range(1, len(SHARDS) + 1))
    args = parser.parse_args()
    indices = [args.shard - 1] if args.shard else range(len(SHARDS))
    for index in indices:
        convert(args.model_dir, args.output_dir, args.variant, args.format, index)


if __name__ == "__main__":
    main()
