"""Convert the original Ming-Image-0.2-Design checkpoint into one GGUF."""

from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from tools.converter.utils import gguf
from tools.converter.utils.quantize_gguf import BLOCK_FORMATS, FILE_TYPES, quantize_tensor


COMPONENTS = (
    ("mllm", "model", 15283, True),
    ("connector", "model", 338, True),
    ("mlp", "model", 8, False),
    ("transformer", "diffusion_pytorch_model", 519, True),
    ("vae", "diffusion_pytorch_model", 194, False),
)

CONFIGS = {
    "mllm/config.json": {
        "model_type": "bailingmm_moe_v2_lite",
        "architectures": ["BailingMM2NativeForConditionalGeneration"],
        "audio_config": None,
        "mlp_depth": 2,
        "llm_config": {
            "model_type": "bailing_moe_v2", "hidden_size": 2048, "vocab_size": 157184,
            "num_hidden_layers": 20, "num_attention_heads": 16, "num_key_value_heads": 4,
            "head_dim": 128, "hidden_act": "silu", "intermediate_size": 5120,
            "first_k_dense_replace": 1, "moe_intermediate_size": 512,
            "num_experts": 256, "num_experts_per_tok": 8, "num_shared_experts": 1,
            "n_group": 8, "topk_group": 4, "router_type": "MultiRouter",
            "use_expert_bias": True, "norm_topk_prob": True, "routed_scaling_factor": 2.5,
            "rms_norm_eps": 1e-6, "rope_theta": 600000, "partial_rotary_factor": 0.5,
            "rope_scaling": {"type": "video_rope"}, "max_position_embeddings": 32768,
            "use_qkv_bias": False, "use_sliding_window": False,
        },
        "vision_config": {
            "model_type": "qwen2_5_vit", "hidden_size": 1280, "out_hidden_size": 8192,
            "depth": 32, "num_heads": 16, "intermediate_size": 3456, "hidden_act": "silu",
            "in_channels": 3, "patch_size": 14, "temporal_patch_size": 2,
            "spatial_merge_size": 2, "window_size": 112,
            "fullatt_block_indexes": [7, 15, 23, 31],
        },
    },
    "mllm/preprocessor_config.json": {
        "image_processor_type": "BailingMM2ImageProcessor", "min_pixels": 451584,
        "max_pixels": 451584, "patch_size": 14, "temporal_patch_size": 2, "merge_size": 2,
        "image_mean": [0.48145466, 0.4578275, 0.40821073],
        "image_std": [0.26862954, 0.26130258, 0.27577711],
    },
    "connector/config.json": {
        "model_type": "qwen2", "hidden_size": 1536, "intermediate_size": 8960,
        "num_hidden_layers": 28, "num_attention_heads": 12, "num_key_value_heads": 2,
        "layer_types": ["full_attention"] * 28, "hidden_act": "silu", "rms_norm_eps": 1e-6,
        "rope_theta": 1000000.0, "rope_scaling": None, "use_sliding_window": False,
    },
    "mlp/config.json": {
        "use_identity_mlp": True, "use_vlm_directvlm_condition": True,
        "use_learnable_token_condition": True, "text_encoder_norm": False,
        "connector_norm": False, "diffusion_c_input_dim": 2560, "diffusion_inner_dim": 3840,
        "img_gen_scales": [16], "selected_hidden_states_layers": [5, 12, 20],
    },
    "transformer/config.json": {
        "_class_name": "DiffusionTransformer", "dim": 3840, "in_channels": 16,
        "all_patch_size": [2], "all_f_patch_size": [1], "cap_feat_dim": 2560,
        "axes_dims": [32, 48, 48], "axes_lens": [20480, 512, 512], "rope_theta": 256.0,
        "n_heads": 30, "n_kv_heads": 30, "n_layers": 30, "n_refiner_layers": 2,
        "norm_eps": 1e-5, "qk_norm": True, "t_scale": 1000.0,
        "alignment_padding_mode": "zero_masked", "multi_frame_output": False,
        "siglip_feat_dim": None,
    },
    "vae/config.json": {
        "_class_name": "AutoencoderKLQwenImage", "base_dim": 96,
        "dim_mult": [1, 2, 4, 4], "input_channels": 4, "z_dim": 16,
        "num_res_blocks": 2, "temperal_downsample": [False, True, True],
        "attn_scales": [], "latents_mean": None, "latents_std": None,
        "scaling_factor": 8.0064, "shift_factor": 0.0,
    },
    "scheduler/scheduler_config.json": {
        "_class_name": "FlowMatchEulerDiscreteScheduler", "num_train_timesteps": 1000,
        "use_dynamic_shifting": False, "shift": 6.0,
    },
}

SPECIAL_TOKENS = {
    "<|role_end|>": 156895,
    "<role>": 157151,
    "</role>": 157152,
    "<imagePatch>": 157157,
    "<image>": 157158,
    "</image>": 157159,
    "<gen_imagePatch>": 157162,
    "<gen_image>": 157163,
    "</gen_image>": 157164,
    "<framePatch>": 157175,
}

FLOAT_TYPES = {"f32": gguf.GGML_F32, "f16": gguf.GGML_F16, "bf16": gguf.GGML_BF16}
SOURCE_TYPES = {name.upper(): kind for name, kind in FLOAT_TYPES.items()}
FORMATS = ("native", *FILE_TYPES)
# An input chunk ends on a block boundary for every source and destination type.
CHUNK_BYTES = 16 * 1024 * 1024


def validate_config(value, expected, path: str) -> None:
    if isinstance(expected, dict) and isinstance(value, dict):
        for key, item in expected.items():
            if key not in value:
                raise ValueError(f"{path}: missing {key}")
            validate_config(value[key], item, f"{path}.{key}")
    elif type(value) is not type(expected) or value != expected:
        raise ValueError(f"{path}: expected {expected!r}, got {value!r}")


def read_tokenizer(model_dir: Path) -> str:
    path = model_dir / "mllm/tokenizer.json"
    raw = path.read_bytes().decode("utf-8")
    tokenizer = json.loads(raw)
    validate_config(tokenizer, {"model": {"type": "BPE"}}, str(path))
    added = tokenizer.get("added_tokens")
    if not isinstance(added, list):
        raise ValueError(f"{path}: missing tokenizer added_tokens")
    tokens = {token["content"]: token.get("id") for token in added
              if isinstance(token, dict) and isinstance(token.get("content"), str)}
    for token, expected in SPECIAL_TOKENS.items():
        if tokens.get(token) != expected:
            raise ValueError(f"{path}: expected {token} at token ID {expected}")
    return raw


def component_sources(folder: Path, base: str, count: int, sharded: bool):
    if not sharded:
        source = gguf.open_safetensors(folder / f"{base}.safetensors")
        names = source.header.keys() - {"__metadata__"}
        if len(names) != count:
            raise ValueError(f"{source.path}: expected {count} tensors, got {len(names)}")
        yield source, names
        return

    index = folder / f"{base}.safetensors.index.json"
    metadata = json.loads(index.read_text(encoding="utf-8"))
    weight_map = metadata.get("weight_map") if isinstance(metadata, dict) else None
    if not isinstance(weight_map, dict) or len(weight_map) != count:
        raise ValueError(f"{index}: expected a weight_map for {count} tensors")
    shards = defaultdict(set)
    for name, filename in weight_map.items():
        if (not isinstance(filename, str) or Path(filename).name != filename
                or not filename.endswith(".safetensors")):
            raise ValueError(f"{index}: invalid shard {filename!r} for {name}")
        shards[filename].add(name)
    for filename, expected in sorted(shards.items()):
        source = gguf.open_safetensors(folder / filename)
        names = source.header.keys() - {"__metadata__"}
        if names != expected:
            raise ValueError(f"{index}: {filename} missing {sorted(expected - names)[:4]}, "
                             f"unexpected {sorted(names - expected)[:4]}")
        yield source, names


@dataclass(frozen=True)
class SourceTensor:
    path: Path
    name: str
    dims: tuple[int, ...]
    kind: int
    offset: int
    nbytes: int

    def raw_chunks(self):
        with self.path.open("rb") as source:
            source.seek(self.offset)
            for start in range(0, self.nbytes, CHUNK_BYTES):
                size = min(CHUNK_BYTES, self.nbytes - start)
                data = source.read(size)
                if len(data) != size:
                    raise ValueError(f"{self.path}: truncated payload for {self.name}")
                yield data

    def chunks(self, target: int, target_format: str):
        for data in self.raw_chunks():
            yield encode_chunk(self.name, data, self.kind, target, target_format)


def read_source_tensors(model_dir: Path):
    for component, base, count, sharded in COMPONENTS:
        for source, names in component_sources(model_dir / component, base, count, sharded):
            tensors = []
            for name in names:
                info = source.header[name]
                if not isinstance(info, dict) or not isinstance(info.get("dtype"), str):
                    raise ValueError(f"{source.path}: invalid metadata for {name}")
                kind = SOURCE_TYPES.get(info["dtype"])
                shape, offsets = info.get("shape"), info.get("data_offsets")
                if (kind is None or not isinstance(shape, list) or not 1 <= len(shape) <= 5
                        or any(type(dim) is not int or dim <= 0 for dim in shape)):
                    raise ValueError(f"{source.path}: unsupported dtype or shape for {name}")
                dims = gguf.gguf_dims(tuple(shape))
                size = gguf._tensor_nbytes(kind, dims)
                if (not isinstance(offsets, list) or len(offsets) != 2
                        or any(type(offset) is not int for offset in offsets)
                        or offsets[1] - offsets[0] != size):
                    raise ValueError(f"{source.path}: invalid data offsets for {name}")
                tensors.append(SourceTensor(source.path, f"{component}.{name}", dims, kind,
                                            source.data_offset + offsets[0], size))
            tensors.sort(key=lambda item: item.offset)
            cursor = source.data_offset
            for tensor in tensors:
                if cursor != tensor.offset:
                    raise ValueError(f"{source.path}: invalid tensor range for {tensor.name}")
                cursor += tensor.nbytes
            if cursor != source.file_size:
                raise ValueError(f"{source.path}: tensor payload lengths do not match the file size")
            yield from tensors


def is_unused(name: str) -> bool:
    # Image conditioning consumes hidden states and feeds embeddings directly into Qwen2.
    return (name in {"mllm.model.lm_head.weight", "connector.model.embed_tokens.weight"}
            or name.startswith("mllm.model.model.layers.") and ".mlp.audio_gate." in name)


def tensor_type(tensor: SourceTensor, target_format: str) -> int:
    if target_format == "native":
        return tensor.kind
    if target_format in FLOAT_TYPES:
        return FLOAT_TYPES[target_format]
    size, target = BLOCK_FORMATS[target_format]
    name = tensor.name
    if (len(tensor.dims) != 2 or tensor.dims[0] % size
            or name.startswith(("vae.", "mllm.vision.", "mllm.linear_proj.", "mlp.query_tokens_dict."))
            or name.endswith((".mlp.gate.weight", ".mlp.image_gate.weight", ".word_embeddings.weight"))):
        return tensor.kind
    return target


def encode_chunk(name: str, data: bytes, source: int, target: int, target_format: str) -> bytes:
    if source == target:
        return data
    if source == gguf.GGML_F16:
        data = np.frombuffer(data, dtype="<f2").astype("<f4").tobytes()
        source = gguf.GGML_F32
    if target == gguf.GGML_F32:
        return gguf.bf16_to_f32(data) if source == gguf.GGML_BF16 else data
    elements = len(data) // gguf._tensor_nbytes(source, (1,))
    try:
        with np.errstate(over="raise"):
            _, encoded = quantize_tensor(name, data, source, (elements, 1), target_format)
    except FloatingPointError as exc:
        raise ValueError(f"{name}: overflow converting to {target_format}") from exc
    return encoded


def _parallel_k_chunks(tensors, kind, target_format, pool, workers):
    pending = deque()
    for tensor in tensors:
        for data in tensor.raw_chunks():
            pending.append(pool.submit(encode_chunk, tensor.name, data, tensor.kind, kind, target_format))
            if len(pending) == workers:
                yield pending.popleft().result()
    for future in pending:
        yield future.result()


def convert(model_dir: Path, output: Path, *, target_format: str = "native", workers: int = 1) -> Path:
    model_dir, output = Path(model_dir), Path(output)
    if target_format not in FORMATS:
        raise ValueError(f"unsupported format {target_format!r}")
    if type(workers) is not int or workers < 1:
        raise ValueError("workers must be a positive integer")
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    for filename, expected in CONFIGS.items():
        path = model_dir / filename
        validate_config(json.loads(path.read_text(encoding="utf-8")), expected, str(path))

    writer = gguf.GgufWriter(output)
    writer.add_meta("general.architecture", "ming_image")
    writer.add_meta("general.name", "Ming-Image-0.2-Design")
    writer.add_meta("ming_image.contract", gguf.model_metadata_value(1))
    writer.add_meta("ming_image.tokenizer_json", read_tokenizer(model_dir))
    writer.add_meta("ming_image.weight_format", target_format)
    if target_format != "native":
        writer.add_meta("general.file_type", gguf.model_metadata_value(FILE_TYPES[target_format]))
        if target_format not in FLOAT_TYPES:
            writer.add_meta("general.quantization_version", gguf.model_metadata_value(2))

    tensors = [(tensor, tensor_type(tensor, target_format))
               for tensor in read_source_tensors(model_dir) if not is_unused(tensor.name)]
    packed_kind = (
        BLOCK_FORMATS[target_format][1]
        if workers > 1 and target_format in ("q4_k", "q5_k", "q6_k")
        else None
    )

    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(prefix=f".{output.name}.", suffix=".partial",
                            dir=output.parent, delete=False) as temporary:
        writer.path = Path(temporary.name)
    try:
        with (ThreadPoolExecutor(max_workers=workers) if packed_kind is not None else nullcontext()) as pool:
            encoded = None if pool is None else _parallel_k_chunks(
                (tensor for tensor, kind in tensors if kind == packed_kind),
                packed_kind, target_format, pool, workers,
            )
            for tensor, kind in tensors:
                if encoded is not None and kind == packed_kind:
                    # The writer consumes each tensor's chunks once in directory order.
                    chunks = islice(encoded, len(range(0, tensor.nbytes, CHUNK_BYTES)))
                else:
                    chunks = tensor.chunks(kind, target_format)
                writer.add_tensor_chunks(tensor.name, kind, tensor.dims, gguf._tensor_nbytes(kind, tensor.dims),
                                         lambda chunks=chunks: chunks)
            writer.write()
        os.link(writer.path, output)
    finally:
        writer.path.unlink(missing_ok=True)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--format", type=str.lower, choices=FORMATS, default="native")
    parser.add_argument("--workers", type=int, default=1, help="parallel encoders for Q4_K, Q5_K and Q6_K")
    args = parser.parse_args()
    print(convert(args.model_dir, args.output, target_format=args.format, workers=args.workers))


if __name__ == "__main__":
    main()
