"""Export the pinned Wall-Brain 9B release as a Qwen3.5 GGUF and a vision sidecar."""

import argparse
import json
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

from tools.converter.thx02.convert_thx02 import (
    TensorSpec,
    add_tensor,
    checked_sha256,
    tensor_chunks,
    tensor_specs,
    tensor_type,
    validate_source,
)
from tools.converter.utils.gguf import (
    GGML_F32,
    GgufWriter,
    _tensor_nbytes,
    gguf_dims,
    model_metadata_value,
    open_safetensors,
)
from tools.converter.utils.kquants import quantize_k
from tools.converter.utils.quantize_gguf import FILE_TYPES

REVISION = "a43ed80d4ca82e06f4c5109aa5e6630b2e52991b"
PINS = {
    "config.json": "84d4c8d5f43f5e4d2e64e3c066af4e348a6e3cffa7afd193affdb685066ff97f",
    "processor_config.json": "ab0277e1ac67941c63e673e4dfb80cbab5f5b5f1f839a3dabbd6375f88d1f945",
    "tokenizer_config.json": "ac1404c396ec4bc237d36cc3dd0e6ddc7717ad2c36975a14c5603231e1a7a6f6",
    "generation_config.json": "6a391fdcafb170d69b8c5f7f2b131f8210c2fd7f6fa241862f664166bdc32d92",
    "chat_template.jinja": "167b4335fc46bc517a2f5a29df04d3b48505c55c3e07834a6ae40adb7093e5f1",
    "tokenizer.json": "06b9509352d2af50381ab2247e083b80d32d5c0aba91c272ca9ff729b6a0e523",
    "model.safetensors": "1c80ea26d7b01ec8db28da2b01343cf7452a84c08a6cadf32747cc0a1ef66dc2",
}
FORMATS = {**FILE_TYPES, "q4_k_m": 15}
VISION_FORMATS = ("f32", "f16", "bf16", "q8_0")


def specs(config):
    # Same 16:32 Gated DeltaNet head order and two-frame patch split as THX-02.
    for spec in tensor_specs(config, include_readout=False):
        yield replace(spec, source="model." + spec.source)
    text = config["text_config"]
    yield TensorSpec(
        "lm_head.weight", "output.weight", (text["vocab_size"], text["hidden_size"])
    )


def storage(spec, fmt):
    if fmt == "q4_k_m":
        if spec.name == "output.weight" or spec.name.endswith(
            (".attn_v.weight", ".ffn_down.weight")
        ):
            return "q6_k"
        return "q4_k"
    return fmt


def k_chunks(chunks, fmt):
    # K-quant scale search dominates export. Bound outstanding chunks and keep row order.
    pending = deque()
    with ThreadPoolExecutor(max_workers=4) as pool:
        for chunk in chunks:
            pending.append(
                pool.submit(quantize_k, fmt, np.frombuffer(chunk, dtype="<f4"))
            )
            if len(pending) == 4:
                yield pending.popleft().result()
        for future in pending:
            yield future.result()


def write_tensor(writer, source, spec, fmt):
    kind = tensor_type(spec, fmt)
    if fmt not in ("q4_k", "q5_k", "q6_k") or kind == GGML_F32:
        return add_tensor(writer, source, spec, fmt)
    dims = gguf_dims(spec.output_shape)
    writer.add_tensor_chunks(
        spec.name,
        kind,
        dims,
        _tensor_nbytes(kind, dims),
        lambda: k_chunks(tensor_chunks(source, spec, GGML_F32), fmt),
    )


def text_metadata(root, config):
    text = config["text_config"]
    rope = text["rope_parameters"]
    vocab = json.loads((root / "tokenizer.json").read_bytes())
    tokens = [f"[PAD{i}]" for i in range(text["vocab_size"])]
    types = [5] * len(tokens)
    for token, index in vocab["model"]["vocab"].items():
        tokens[index], types[index] = token, 1
    for entry in vocab["added_tokens"]:
        i = entry["id"]
        tokens[i], types[i] = entry["content"], 3 if entry["special"] else 4
    return {
        "general.architecture": "qwen35",
        "tokenizer.ggml.model": "gpt2",
        "tokenizer.ggml.pre": "qwen2",
        "tokenizer.ggml.tokens": tokens,
        "tokenizer.ggml.token_type": types,
        "tokenizer.ggml.merges": [
            " ".join(p) if isinstance(p, list) else p for p in vocab["model"]["merges"]
        ],
        "tokenizer.ggml.normalizer.nfc": True,
        "tokenizer.ggml.add_bos_token": False,
        "tokenizer.ggml.add_eos_token": False,
        "tokenizer.ggml.eos_token_id": config["pad_token_id"],
        "tokenizer.ggml.padding_token_id": config["pad_token_id"],
        "tokenizer.chat_template": (root / "chat_template.jinja").read_text(
            encoding="utf-8"
        ),
        "qwen35.embedding_length": text["hidden_size"],
        "qwen35.vocab_size": text["vocab_size"],
        "qwen35.block_count": text["num_hidden_layers"],
        "qwen35.feed_forward_length": text["intermediate_size"],
        "qwen35.context_length": text["max_position_embeddings"],
        "qwen35.attention.head_count": text["num_attention_heads"],
        "qwen35.attention.head_count_kv": text["num_key_value_heads"],
        "qwen35.attention.key_length": text["head_dim"],
        "qwen35.attention.value_length": text["head_dim"],
        "qwen35.attention.layer_norm_rms_epsilon": text["rms_norm_eps"],
        "qwen35.rope.freq_base": float(rope["rope_theta"]),
        "qwen35.rope.dimension_count": int(
            text["head_dim"] * rope["partial_rotary_factor"]
        ),
        "qwen35.rope.dimension_sections": [*rope["mrope_section"], 0],
        "qwen35.rope.mrope_interleaved": rope["mrope_interleaved"],
        "qwen35.ssm.conv_kernel": text["linear_conv_kernel_dim"],
        "qwen35.ssm.inner_size": text["linear_num_value_heads"]
        * text["linear_value_head_dim"],
        "qwen35.ssm.state_size": text["linear_key_head_dim"],
        "qwen35.ssm.time_step_rank": text["linear_num_value_heads"],
        "qwen35.ssm.group_count": text["linear_num_key_heads"],
        "qwen35.full_attention_interval": text["full_attention_interval"],
        **{
            f"qwen35.{k}_token_id": config[f"{k}_token_id"]
            for k in ("image", "video", "vision_start", "vision_end")
        },
    }


def vision_metadata(root, config):
    vision = config["vision_config"]
    processor = json.loads((root / "processor_config.json").read_bytes())
    image = processor["image_processor"]
    video = processor["video_processor"]["size"]
    return {
        "general.architecture": "clip",
        "clip.has_vision_encoder": True,
        "clip.projector_type": "qwen3vl_merger",
        "clip.use_gelu": True,
        "clip.vision.embedding_length": vision["hidden_size"],
        "clip.vision.feed_forward_length": vision["intermediate_size"],
        "clip.vision.block_count": vision["depth"],
        "clip.vision.attention.head_count": vision["num_heads"],
        "clip.vision.patch_size": vision["patch_size"],
        "clip.vision.image_size": 768,
        "clip.vision.spatial_merge_size": vision["spatial_merge_size"],
        "clip.vision.projection_dim": vision["out_hidden_size"],
        "clip.vision.attention.layer_norm_epsilon": 1e-6,
        "clip.vision.is_deepstack_layers": [False] * vision["depth"],
        "clip.vision.image_mean": image["image_mean"],
        "clip.vision.image_std": image["image_std"],
        # Qwen2VLImageProcessor overrides size with the explicit pixel bounds.
        "clip.vision.image_min_pixels": image["min_pixels"],
        "clip.vision.image_max_pixels": image["max_pixels"],
        "clip.vision.video_min_pixels": video["shortest_edge"],
        "clip.vision.video_max_pixels": video["longest_edge"],
    }


def convert(root, output, formats, projectors):
    for name, digest in PINS.items():
        checked_sha256(root / name, digest)
    config = json.loads((root / "config.json").read_bytes())
    source = open_safetensors(root / "model.safetensors")
    tensors = list(specs(config))
    validate_source(source, {s.source: s.shape for s in tensors})
    output.mkdir(parents=True, exist_ok=True)
    for vision, choices in ((True, projectors), (False, formats)):
        if not choices:
            continue
        meta = (vision_metadata if vision else text_metadata)(root, config)
        name = ("mmproj-" if vision else "") + "Wall-Brain-9B-0930"
        for fmt in choices:
            path = output / f"{name}-{fmt.upper()}.gguf"
            if path.exists() or path.is_symlink():
                raise FileExistsError(path)
            # The target volume may not support hard links. Serialize exports per filename.
            partial = path.with_suffix(".gguf.partial")
            partial.touch(mode=0o600, exist_ok=False)
            try:
                writer = GgufWriter(partial)
                for key, value in {
                    **meta,
                    "general.name": name,
                    "general.file_type": FORMATS[fmt],
                    "general.quantization_version": 2,
                    "wall_brain.source_revision": REVISION,
                }.items():
                    writer.add_meta(key, model_metadata_value(value))
                for spec in tensors:
                    if spec.vision == vision:
                        write_tensor(writer, source, spec, storage(spec, fmt))
                writer.write()
                if path.exists() or path.is_symlink():
                    raise FileExistsError(path)
                partial.rename(path)
                print(path, flush=True)
            finally:
                partial.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--format", nargs="*", choices=FORMATS, default=["bf16"])
    parser.add_argument("--mmproj", nargs="*", choices=VISION_FORMATS, default=["f16"])
    args = parser.parse_args()
    if not args.format and not args.mmproj:
        parser.error("select at least one output format")
    convert(args.model, args.output, args.format, args.mmproj)
