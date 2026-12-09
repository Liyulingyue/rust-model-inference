#!/usr/bin/env python3
"""Export FunAudioLLM/Search-ASR to a Qwen3-Omni text model + audio mmproj.

The released checkpoint is a 13-shard BF16 safetensors bundle.  This tool
streams one source tensor at a time and writes:

  Search-ASR-<quant>.gguf
      The ``qwen3vlmoe`` thinker text model (48 layers, 128 routed experts).

  mmproj-Search-ASR-<quant>.gguf
      The ``clip`` / ``qwen3a`` audio tower.  Search-ASR is audio-in,
      text-out, so the vision tower is intentionally omitted.

The tensor names, router precision, convolution precision and tokenizer
metadata are aligned with llama.cpp's Qwen3-Omni export.  Floating-point
rounding, Q8_0 quantization and the sinusoid table are not bit-compared;
they are checked structurally and numerically against the model contract.

Usage:
  python3 tools/converter/search_asr/convert_search_asr.py \
      models/Search-ASR --out-dir models/Search-ASR-GGUF

  # Audio-tower alignment without converting the 30B text model:
  python3 tools/converter/search_asr/convert_search_asr.py \
      models/Search-ASR --out-dir models/Search-ASR-GGUF \
      --only mmproj --quant bf16
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from tools.converter.utils.gguf import (  # noqa: E402
    GGML_BF16,
    GGML_F16,
    GGML_F32,
    GGML_Q8_0,
    GgufWriter,
    Tensor,
    _tensor_nbytes,
    bf16_to_f16,
    bf16_to_f32,
    gguf_dims,
    model_metadata_value,
    open_safetensors,
    quantize_q8_0,
    validated_dir,
)

ARCH = "qwen3vlmoe"
AUDIO_PROJECTOR = "qwen3a"
REVISION = "3e5dacce2b568c67572f8b51d2de889a7d71dcbd"

TOKEN_NORMAL = 1
TOKEN_CONTROL = 3
TOKEN_USER_DEFINED = 4
TOKEN_UNUSED = 5

# These six tokens are emitted as USER_DEFINED by llama.cpp's tokenizer
# metadata even though tokenizer.json marks them non-special.  The FIM tokens
# are also non-special in tokenizer.json but are CONTROL in the official GGUF.
USER_DEFINED_TOKENS = frozenset(
    {
        "<tool_call>",
        "</tool_call>",
        "<tool_response>",
        "</tool_response>",
        "<think>",
        "</think>",
    }
)

_STREAM_BYTES = 16 * 1024 * 1024


@dataclass(frozen=True)
class Quant:
    kind: str
    ggml_type: int
    suffix: str
    file_type: int


QUANTS = {
    "bf16": Quant("bf16", GGML_BF16, "BF16", 32),
    "f16": Quant("f16", GGML_F16, "F16", 1),
    "q8_0": Quant("q8_0", GGML_Q8_0, "Q8_0", 7),
}


@dataclass(frozen=True)
class TextConfig:
    vocab_size: int
    hidden_size: int
    num_layers: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    expert_ffn: int
    num_experts: int
    experts_per_tok: int
    context_length: int
    rms_eps: float
    rope_theta: float
    rope_sections: tuple[int, int, int]

    @property
    def query_dim(self) -> int:
        return self.num_heads * self.head_dim

    @property
    def kv_dim(self) -> int:
        return self.num_kv_heads * self.head_dim


@dataclass(frozen=True)
class AudioConfig:
    hidden_size: int
    ffn_size: int
    num_layers: int
    num_heads: int
    mel_bins: int
    projection_dim: int
    downsample_hidden: int
    max_source_positions: int
    layer_norm_eps: float


@dataclass(frozen=True)
class ModelConfig:
    text: TextConfig
    audio: AudioConfig


@dataclass(frozen=True)
class TokenizerData:
    tokens: tuple[str, ...]
    token_types: tuple[int, ...]
    merges: tuple[str, ...]
    bos_token_id: int
    eos_token_id: int
    chat_template: str


class ShardedSafetensors:
    """Read one tensor at a time from an indexed safetensors checkpoint."""

    def __init__(self, model_dir: Path):
        index_path = model_dir / "model.safetensors.index.json"
        if not index_path.is_file():
            raise FileNotFoundError(f"missing required input path: {index_path}")
        index = json.loads(index_path.read_text(encoding="utf-8"))
        weight_map = index.get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError(f"{index_path}: missing non-empty weight_map")
        self.model_dir = model_dir.resolve()
        self.weight_map = {str(name): str(shard) for name, shard in weight_map.items()}
        self._open_shard: str | None = None
        self._reader = None

    @property
    def source_names(self) -> set[str]:
        return set(self.weight_map)

    def _shard_path(self, shard: str) -> Path:
        path = (self.model_dir / shard).resolve()
        try:
            path.relative_to(self.model_dir)
        except ValueError as exc:
            raise ValueError(f"shard escapes model directory: {shard}") from exc
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"invalid safetensors shard: {path}")
        return path

    def _reader_for(self, shard: str):
        if self._open_shard == shard and self._reader is not None:
            return self._reader
        self._open_shard = shard
        self._reader = open_safetensors(self._shard_path(shard))
        return self._reader

    def info(self, name: str) -> dict:
        shard = self.weight_map.get(name)
        if shard is None:
            raise KeyError(f"tensor not in index: {name}")
        info = self._reader_for(shard).header.get(name)
        if info is None:
            raise KeyError(f"{shard}: missing tensor {name}")
        return info

    def tensor(self, name: str) -> Tensor:
        shard = self.weight_map.get(name)
        if shard is None:
            raise KeyError(f"tensor not in index: {name}")
        return self._reader_for(shard).get(name)

    def raw_chunks(self, name: str, chunk_bytes: int = _STREAM_BYTES) -> Iterator[bytes]:
        shard = self.weight_map.get(name)
        if shard is None:
            raise KeyError(f"tensor not in index: {name}")
        reader = self._reader_for(shard)
        info = reader.header.get(name)
        if info is None:
            raise KeyError(f"{shard}: missing tensor {name}")
        start, end = (int(value) for value in info["data_offsets"])
        if start < 0 or end < start or reader.data_offset + end > reader.file_size:
            raise ValueError(f"{name}: invalid safetensors data range")
        if chunk_bytes <= 0:
            raise ValueError("chunk_bytes must be positive")
        with reader.path.open("rb") as source:
            source.seek(reader.data_offset + start)
            remaining = end - start
            while remaining:
                size = min(chunk_bytes, remaining)
                raw = source.read(size)
                if len(raw) != size:
                    raise ValueError(f"{name}: truncated safetensors payload")
                yield raw
                remaining -= size

    def close(self) -> None:
        self._reader = None
        self._open_shard = None


def _positive_int(config: dict, key: str) -> int:
    value = config.get(key)
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"{key} must be a positive integer, got {value!r}")
    return value


def _positive_float(config: dict, key: str, default: float | None = None) -> float:
    value = config.get(key, default)
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError(f"{key} must be a positive number, got {value!r}")
    value = float(value)
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{key} must be a positive finite number, got {value!r}")
    return value


def _rope_sections(text_config: dict) -> tuple[int, int, int]:
    rope = text_config.get("rope_parameters")
    if not isinstance(rope, dict):
        raise ValueError("text_config.rope_parameters is missing")
    sections = rope.get("mrope_section")
    if not isinstance(sections, list) or len(sections) != 3:
        raise ValueError("text_config.rope_parameters.mrope_section must have three entries")
    if sections != [24, 20, 20]:
        raise ValueError(f"unsupported mRoPE sections {sections}; expected [24, 20, 20]")
    return (24, 20, 20)


def load_config(model_dir: Path) -> ModelConfig:
    path = model_dir / "config.json"
    if not path.is_file():
        raise FileNotFoundError(f"missing required input path: {path}")
    config = json.loads(path.read_text(encoding="utf-8"))
    architectures = config.get("architectures") or []
    if "Qwen3OmniMoeForConditionalGeneration" not in architectures:
        raise ValueError(
            f"{path}: expected Qwen3OmniMoeForConditionalGeneration, got {architectures!r}"
        )
    thinker = config.get("thinker_config")
    if not isinstance(thinker, dict):
        raise ValueError(f"{path}: missing thinker_config")
    text = thinker.get("text_config")
    audio = thinker.get("audio_config")
    if not isinstance(text, dict) or not isinstance(audio, dict):
        raise ValueError(f"{path}: missing thinker_config.text_config/audio_config")
    if text.get("use_qk_norm") is not True:
        raise ValueError(f"{path}: text_config.use_qk_norm must be true")
    if text.get("tie_word_embeddings") is not False:
        raise ValueError(f"{path}: text_config.tie_word_embeddings must be false")
    shared_ffn = text.get("shared_expert_intermediate_size", 0)
    if shared_ffn != 0:
        raise ValueError(
            f"{path}: shared_expert_intermediate_size={shared_ffn!r} is not supported"
        )

    rope_parameters = text.get("rope_parameters")
    if not isinstance(rope_parameters, dict):
        raise ValueError(f"{path}: text_config.rope_parameters is missing")
    text_cfg = TextConfig(
        vocab_size=_positive_int(text, "vocab_size"),
        hidden_size=_positive_int(text, "hidden_size"),
        num_layers=_positive_int(text, "num_hidden_layers"),
        num_heads=_positive_int(text, "num_attention_heads"),
        num_kv_heads=_positive_int(text, "num_key_value_heads"),
        head_dim=_positive_int(text, "head_dim"),
        expert_ffn=_positive_int(text, "moe_intermediate_size"),
        num_experts=_positive_int(text, "num_experts"),
        experts_per_tok=_positive_int(text, "num_experts_per_tok"),
        context_length=_positive_int(text, "max_position_embeddings"),
        rms_eps=_positive_float(text, "rms_norm_eps"),
        rope_theta=_positive_float(rope_parameters, "rope_theta"),
        rope_sections=_rope_sections(text),
    )
    if text_cfg.hidden_size % text_cfg.num_heads:
        raise ValueError("text hidden_size is not divisible by num_attention_heads")
    if text_cfg.num_kv_heads > text_cfg.num_heads:
        raise ValueError("text num_key_value_heads exceeds num_attention_heads")
    if text_cfg.experts_per_tok > text_cfg.num_experts:
        raise ValueError("text num_experts_per_tok exceeds num_experts")
    for name, width in (
        ("hidden_size", text_cfg.hidden_size),
        ("moe_intermediate_size", text_cfg.expert_ffn),
    ):
        if width % 32:
            raise ValueError(f"text {name}={width} must be a multiple of 32 for Q8_0")

    activation = audio.get("activation_function")
    if activation != "gelu":
        raise ValueError(f"audio activation_function must be gelu, got {activation!r}")
    audio_cfg = AudioConfig(
        hidden_size=_positive_int(audio, "d_model"),
        ffn_size=_positive_int(audio, "encoder_ffn_dim"),
        num_layers=_positive_int(audio, "encoder_layers"),
        num_heads=_positive_int(audio, "encoder_attention_heads"),
        mel_bins=_positive_int(audio, "num_mel_bins"),
        projection_dim=_positive_int(audio, "output_dim"),
        downsample_hidden=_positive_int(audio, "downsample_hidden_size"),
        max_source_positions=_positive_int(audio, "max_source_positions"),
        layer_norm_eps=_positive_float(audio, "layer_norm_eps", 1e-5),
    )
    if audio_cfg.hidden_size % audio_cfg.num_heads:
        raise ValueError("audio hidden_size is not divisible by encoder_attention_heads")
    if audio_cfg.mel_bins != 128:
        raise ValueError(f"audio num_mel_bins must be 128, got {audio_cfg.mel_bins}")
    if audio_cfg.mel_bins % 8:
        raise ValueError("audio num_mel_bins must be divisible by 8")
    for name, width in (
        ("d_model", audio_cfg.hidden_size),
        ("encoder_ffn_dim", audio_cfg.ffn_size),
    ):
        if width % 32:
            raise ValueError(f"audio {name}={width} must be a multiple of 32 for Q8_0")

    return ModelConfig(text=text_cfg, audio=audio_cfg)


def _expect(
    shards: ShardedSafetensors,
    name: str,
    shape: tuple[int, ...],
    dtype: str = "BF16",
) -> dict:
    info = shards.info(name)
    actual_shape = tuple(int(value) for value in info["shape"])
    if info.get("dtype") != dtype:
        raise ValueError(f"{name}: expected dtype {dtype}, got {info.get('dtype')!r}")
    if actual_shape != shape:
        raise ValueError(f"{name}: expected shape {shape}, got {actual_shape}")
    return info


def _tokenizer_token_id(value, lookup: dict[str, int]) -> int | None:
    if isinstance(value, dict):
        value = value.get("content")
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"tokenizer token must be a string, got {value!r}")
    token_id = lookup.get(value)
    if token_id is None:
        raise ValueError(f"tokenizer token {value!r} is not in the vocabulary")
    return token_id


def load_tokenizer(model_dir: Path, vocab_size: int) -> TokenizerData:
    tokenizer_path = model_dir / "tokenizer.json"
    config_path = model_dir / "tokenizer_config.json"
    if not tokenizer_path.is_file():
        raise FileNotFoundError(f"missing required input path: {tokenizer_path}")
    tokenizer = json.loads(tokenizer_path.read_text(encoding="utf-8"))
    tokenizer_config = (
        json.loads(config_path.read_text(encoding="utf-8"))
        if config_path.is_file()
        else {}
    )
    model = tokenizer.get("model")
    if not isinstance(model, dict):
        raise ValueError(f"{tokenizer_path}: missing BPE model")
    vocab = model.get("vocab")
    if not isinstance(vocab, dict) or not vocab:
        raise ValueError(f"{tokenizer_path}: missing model.vocab")
    base: dict[int, str] = {}
    lookup: dict[str, int] = {}
    for token, raw_id in vocab.items():
        if not isinstance(raw_id, int) or isinstance(raw_id, bool) or raw_id < 0:
            raise ValueError(f"{tokenizer_path}: invalid token id for {token!r}")
        if raw_id in base:
            raise ValueError(f"{tokenizer_path}: duplicate token id {raw_id}")
        if not isinstance(token, str):
            raise ValueError(f"{tokenizer_path}: vocabulary token is not a string")
        base[raw_id] = token
        lookup[token] = raw_id
    if set(base) != set(range(len(base))):
        raise ValueError(f"{tokenizer_path}: base vocabulary ids are not contiguous")

    added = tokenizer.get("added_tokens") or []
    if not isinstance(added, list):
        raise ValueError(f"{tokenizer_path}: added_tokens must be a list")
    added_entries: dict[int, dict] = {}
    for entry in added:
        if not isinstance(entry, dict):
            raise ValueError(f"{tokenizer_path}: invalid added token entry")
        token_id = entry.get("id")
        content = entry.get("content")
        if not isinstance(token_id, int) or isinstance(token_id, bool) or token_id < 0:
            raise ValueError(f"{tokenizer_path}: invalid added token id {token_id!r}")
        if not isinstance(content, str):
            raise ValueError(f"{tokenizer_path}: invalid added token content {content!r}")
        if token_id < len(base):
            raise ValueError(f"{tokenizer_path}: added token {token_id} overlaps base vocab")
        if token_id >= vocab_size:
            raise ValueError(
                f"{tokenizer_path}: added token {token_id} exceeds vocab_size {vocab_size}"
            )
        if token_id in added_entries:
            raise ValueError(f"{tokenizer_path}: duplicate added token id {token_id}")
        added_entries[token_id] = entry
        lookup.setdefault(content, token_id)

    tokens = [f"[PAD{index}]" for index in range(vocab_size)]
    token_types = [TOKEN_UNUSED] * vocab_size
    for token_id, token in base.items():
        tokens[token_id] = token
        token_types[token_id] = TOKEN_NORMAL
    for token_id, entry in added_entries.items():
        tokens[token_id] = entry["content"]
        token_types[token_id] = (
            TOKEN_USER_DEFINED
            if entry["content"] in USER_DEFINED_TOKENS
            else TOKEN_CONTROL
        )

    merges = model.get("merges")
    if not isinstance(merges, list):
        raise ValueError(f"{tokenizer_path}: missing model.merges")
    merge_strings: list[str] = []
    for merge in merges:
        if isinstance(merge, list) and len(merge) == 2 and all(
            isinstance(item, str) for item in merge
        ):
            merge_strings.append(" ".join(merge))
        elif isinstance(merge, str):
            merge_strings.append(merge)
        else:
            raise ValueError(f"{tokenizer_path}: invalid merge entry {merge!r}")

    eos_id = _tokenizer_token_id(tokenizer_config.get("eos_token"), lookup)
    bos_id = _tokenizer_token_id(tokenizer_config.get("bos_token"), lookup)
    if eos_id is None:
        raw_eos = tokenizer_config.get("eos_token_id")
        eos_id = raw_eos if isinstance(raw_eos, int) else None
    if bos_id is None:
        raw_bos = tokenizer_config.get("bos_token_id")
        bos_id = raw_bos if isinstance(raw_bos, int) else None
    if eos_id is None:
        raise ValueError(f"{config_path}: missing eos_token/eos_token_id")
    if bos_id is None:
        bos_id = eos_id
    if not 0 <= eos_id < vocab_size or not 0 <= bos_id < vocab_size:
        raise ValueError("tokenizer bos/eos id is outside the vocabulary")

    template_path = model_dir / "chat_template.jinja"
    if template_path.is_file():
        chat_template = template_path.read_text(encoding="utf-8")
    else:
        chat_template = tokenizer_config.get("chat_template")
    if not isinstance(chat_template, str) or not chat_template:
        raise ValueError(f"{model_dir}: missing chat_template.jinja/chat_template")

    return TokenizerData(
        tokens=tuple(tokens),
        token_types=tuple(token_types),
        merges=tuple(merge_strings),
        bos_token_id=bos_id,
        eos_token_id=eos_id,
        chat_template=chat_template,
    )


def add_tokenizer_metadata(
    gguf: GgufWriter, tokenizer: TokenizerData
) -> None:
    gguf.add_meta("tokenizer.ggml.model", "gpt2")
    gguf.add_meta("tokenizer.ggml.pre", "qwen2")
    gguf.add_meta("tokenizer.ggml.tokens", list(tokenizer.tokens))
    gguf.add_meta("tokenizer.ggml.token_type", list(tokenizer.token_types))
    gguf.add_meta("tokenizer.ggml.merges", list(tokenizer.merges))
    gguf.add_meta("tokenizer.ggml.add_bos_token", False)
    gguf.add_meta("tokenizer.chat_template", tokenizer.chat_template)
    gguf.add_meta("tokenizer.ggml.bos_token_id", tokenizer.bos_token_id)
    gguf.add_meta("tokenizer.ggml.eos_token_id", tokenizer.eos_token_id)


def _bf16_array(raw: bytes) -> np.ndarray:
    words = np.frombuffer(raw, dtype="<u2")
    return (words.astype(np.uint32) << np.uint32(16)).view(np.float32)


def _convert_bf16_chunk(kind: str, raw: bytes) -> bytes:
    if kind == "bf16":
        return raw
    if kind == "f16":
        return bf16_to_f16(raw)
    if kind == "q8_0":
        return quantize_q8_0(_bf16_array(raw))
    raise ValueError(f"unsupported conversion kind {kind!r}")


def _emit_streamed(
    gguf: GgufWriter,
    shards: ShardedSafetensors,
    source: str,
    destination: str,
    shape: tuple[int, ...],
    quant: Quant,
) -> None:
    _expect(shards, source, shape)
    dims = gguf_dims(shape)
    nbytes = _tensor_nbytes(quant.ggml_type, dims)

    def chunks() -> Iterable[bytes]:
        for raw in shards.raw_chunks(source):
            yield _convert_bf16_chunk(quant.kind, raw)

    gguf.add_tensor_chunks(destination, quant.ggml_type, dims, nbytes, chunks)


def _emit_f32(
    gguf: GgufWriter,
    shards: ShardedSafetensors,
    source: str,
    destination: str,
    shape: tuple[int, ...],
    *,
    destination_shape: tuple[int, ...] | None = None,
) -> None:
    tensor = shards.tensor(source)
    _expect(shards, source, shape)
    gguf.add_tensor(
        destination,
        GGML_F32,
        gguf_dims(destination_shape or shape),
        bf16_to_f32(tensor.raw),
    )


def _emit_f16(
    gguf: GgufWriter,
    shards: ShardedSafetensors,
    source: str,
    destination: str,
    shape: tuple[int, ...],
) -> None:
    tensor = shards.tensor(source)
    _expect(shards, source, shape)
    gguf.add_tensor(
        destination,
        GGML_F16,
        gguf_dims(shape),
        bf16_to_f16(tensor.raw),
    )


def _expected_main_sources(config: TextConfig) -> set[str]:
    names = {
        "thinker.model.embed_tokens.weight",
        "thinker.lm_head.weight",
        "thinker.model.norm.weight",
    }
    for layer in range(config.num_layers):
        prefix = f"thinker.model.layers.{layer}"
        names.update(
            {
                f"{prefix}.input_layernorm.weight",
                f"{prefix}.post_attention_layernorm.weight",
                f"{prefix}.self_attn.q_norm.weight",
                f"{prefix}.self_attn.k_norm.weight",
                f"{prefix}.self_attn.q_proj.weight",
                f"{prefix}.self_attn.k_proj.weight",
                f"{prefix}.self_attn.v_proj.weight",
                f"{prefix}.self_attn.o_proj.weight",
                f"{prefix}.mlp.gate.weight",
            }
        )
        for expert in range(config.num_experts):
            names.update(
                {
                    f"{prefix}.mlp.experts.{expert}.gate_proj.weight",
                    f"{prefix}.mlp.experts.{expert}.up_proj.weight",
                    f"{prefix}.mlp.experts.{expert}.down_proj.weight",
                }
            )
    return names


def _expected_audio_sources(config: AudioConfig) -> set[str]:
    prefix = "thinker.audio_tower"
    names = {
        f"{prefix}.conv2d1.weight",
        f"{prefix}.conv2d1.bias",
        f"{prefix}.conv2d2.weight",
        f"{prefix}.conv2d2.bias",
        f"{prefix}.conv2d3.weight",
        f"{prefix}.conv2d3.bias",
        f"{prefix}.conv_out.weight",
        f"{prefix}.ln_post.weight",
        f"{prefix}.ln_post.bias",
        f"{prefix}.proj1.weight",
        f"{prefix}.proj1.bias",
        f"{prefix}.proj2.weight",
        f"{prefix}.proj2.bias",
    }
    for layer in range(config.num_layers):
        names.update(
            {
                f"{prefix}.layers.{layer}.self_attn_layer_norm.weight",
                f"{prefix}.layers.{layer}.self_attn_layer_norm.bias",
                f"{prefix}.layers.{layer}.self_attn.q_proj.weight",
                f"{prefix}.layers.{layer}.self_attn.q_proj.bias",
                f"{prefix}.layers.{layer}.self_attn.k_proj.weight",
                f"{prefix}.layers.{layer}.self_attn.k_proj.bias",
                f"{prefix}.layers.{layer}.self_attn.v_proj.weight",
                f"{prefix}.layers.{layer}.self_attn.v_proj.bias",
                f"{prefix}.layers.{layer}.self_attn.out_proj.weight",
                f"{prefix}.layers.{layer}.self_attn.out_proj.bias",
                f"{prefix}.layers.{layer}.final_layer_norm.weight",
                f"{prefix}.layers.{layer}.final_layer_norm.bias",
                f"{prefix}.layers.{layer}.fc1.weight",
                f"{prefix}.layers.{layer}.fc1.bias",
                f"{prefix}.layers.{layer}.fc2.weight",
                f"{prefix}.layers.{layer}.fc2.bias",
            }
        )
    return names


def _check_source_coverage(
    shards: ShardedSafetensors,
    expected: set[str],
    *,
    category: str,
    predicate,
) -> None:
    actual = {name for name in shards.source_names if predicate(name)}
    missing = sorted(expected - actual)
    extra = sorted(actual - expected)
    if missing or extra:
        raise ValueError(
            f"{category} source inventory mismatch: missing={missing[:8]}, extra={extra[:8]}"
        )


def _finalize_metadata(gguf: GgufWriter) -> None:
    gguf.metadata = [
        (key, model_metadata_value(value)) for key, value in gguf.metadata
    ]


def export_main(
    model_dir: Path,
    output: Path,
    config: ModelConfig,
    shards: ShardedSafetensors,
    quant: Quant,
    *,
    overwrite: bool = False,
) -> None:
    if output.exists() and not overwrite:
        raise FileExistsError(f"output already exists: {output}")
    _check_source_coverage(
        shards,
        _expected_main_sources(config.text),
        category="text",
        predicate=lambda name: name.startswith("thinker.model.")
        or name == "thinker.lm_head.weight",
    )
    tokenizer = load_tokenizer(model_dir, config.text.vocab_size)
    gguf = GgufWriter(output)
    gguf.add_meta("general.architecture", ARCH)
    gguf.add_meta("general.name", model_dir.name)
    gguf.add_meta("general.type", "model")
    gguf.add_meta("general.file_type", quant.file_type)
    gguf.add_meta("general.quantization_version", 2)
    gguf.add_meta(f"{ARCH}.block_count", config.text.num_layers)
    gguf.add_meta(f"{ARCH}.context_length", config.text.context_length)
    gguf.add_meta(f"{ARCH}.embedding_length", config.text.hidden_size)
    gguf.add_meta(f"{ARCH}.feed_forward_length", config.text.expert_ffn)
    gguf.add_meta(f"{ARCH}.attention.head_count", config.text.num_heads)
    gguf.add_meta(f"{ARCH}.attention.head_count_kv", config.text.num_kv_heads)
    gguf.add_meta(f"{ARCH}.attention.key_length", config.text.head_dim)
    gguf.add_meta(f"{ARCH}.attention.value_length", config.text.head_dim)
    gguf.add_meta(
        f"{ARCH}.attention.layer_norm_rms_epsilon", config.text.rms_eps
    )
    gguf.add_meta(
        f"{ARCH}.rope.dimension_sections",
        [*config.text.rope_sections, 0],
    )
    gguf.add_meta(f"{ARCH}.rope.freq_base", config.text.rope_theta)
    gguf.add_meta(f"{ARCH}.expert_count", config.text.num_experts)
    gguf.add_meta(f"{ARCH}.expert_used_count", config.text.experts_per_tok)
    gguf.add_meta(f"{ARCH}.expert_feed_forward_length", config.text.expert_ffn)
    gguf.add_meta(f"{ARCH}.expert_shared_feed_forward_length", 0)
    gguf.add_meta(f"{ARCH}.n_deepstack_layers", 0)
    add_tokenizer_metadata(gguf, tokenizer)

    hidden = config.text.hidden_size
    query_dim = config.text.query_dim
    kv_dim = config.text.kv_dim
    _emit_streamed(
        gguf,
        shards,
        "thinker.model.embed_tokens.weight",
        "token_embd.weight",
        (config.text.vocab_size, hidden),
        quant,
    )
    _emit_streamed(
        gguf,
        shards,
        "thinker.lm_head.weight",
        "output.weight",
        (config.text.vocab_size, hidden),
        quant,
    )
    _emit_f32(
        gguf,
        shards,
        "thinker.model.norm.weight",
        "output_norm.weight",
        (hidden,),
    )

    for layer in range(config.text.num_layers):
        source = f"thinker.model.layers.{layer}"
        destination = f"blk.{layer}"
        _emit_f32(
            gguf,
            shards,
            f"{source}.input_layernorm.weight",
            f"{destination}.attn_norm.weight",
            (hidden,),
        )
        _emit_f32(
            gguf,
            shards,
            f"{source}.post_attention_layernorm.weight",
            f"{destination}.ffn_norm.weight",
            (hidden,),
        )
        _emit_f32(
            gguf,
            shards,
            f"{source}.self_attn.q_norm.weight",
            f"{destination}.attn_q_norm.weight",
            (config.text.head_dim,),
        )
        _emit_f32(
            gguf,
            shards,
            f"{source}.self_attn.k_norm.weight",
            f"{destination}.attn_k_norm.weight",
            (config.text.head_dim,),
        )
        _emit_streamed(
            gguf,
            shards,
            f"{source}.self_attn.q_proj.weight",
            f"{destination}.attn_q.weight",
            (query_dim, hidden),
            quant,
        )
        _emit_streamed(
            gguf,
            shards,
            f"{source}.self_attn.k_proj.weight",
            f"{destination}.attn_k.weight",
            (kv_dim, hidden),
            quant,
        )
        _emit_streamed(
            gguf,
            shards,
            f"{source}.self_attn.v_proj.weight",
            f"{destination}.attn_v.weight",
            (kv_dim, hidden),
            quant,
        )
        _emit_streamed(
            gguf,
            shards,
            f"{source}.self_attn.o_proj.weight",
            f"{destination}.attn_output.weight",
            (hidden, query_dim),
            quant,
        )
        _emit_f32(
            gguf,
            shards,
            f"{source}.mlp.gate.weight",
            f"{destination}.ffn_gate_inp.weight",
            (config.text.num_experts, hidden),
        )
        _expert_stack(
            gguf,
            shards,
            f"{source}.mlp.experts",
            "gate_proj",
            f"{destination}.ffn_gate_exps.weight",
            (config.text.expert_ffn, hidden),
            config.text.num_experts,
            quant,
        )
        _expert_stack(
            gguf,
            shards,
            f"{source}.mlp.experts",
            "up_proj",
            f"{destination}.ffn_up_exps.weight",
            (config.text.expert_ffn, hidden),
            config.text.num_experts,
            quant,
        )
        _expert_stack(
            gguf,
            shards,
            f"{source}.mlp.experts",
            "down_proj",
            f"{destination}.ffn_down_exps.weight",
            (hidden, config.text.expert_ffn),
            config.text.num_experts,
            quant,
        )
    _finalize_metadata(gguf)
    gguf.write()
    print(f"wrote {output} ({len(gguf.tensors)} tensors, quant={quant.kind})")


def _expert_stack(
    gguf: GgufWriter,
    shards: ShardedSafetensors,
    source_prefix: str,
    projection: str,
    destination: str,
    expert_shape: tuple[int, ...],
    expert_count: int,
    quant: Quant,
) -> None:
    source = f"{source_prefix}.{{expert}}.{projection}.weight"
    for expert in range(expert_count):
        _expect(shards, source.format(expert=expert), expert_shape)
    dims = gguf_dims(expert_shape) + (expert_count,)
    nbytes = _tensor_nbytes(quant.ggml_type, dims)

    def chunks() -> Iterable[bytes]:
        for expert in range(expert_count):
            for raw in shards.raw_chunks(source.format(expert=expert)):
                yield _convert_bf16_chunk(quant.kind, raw)

    gguf.add_tensor_chunks(destination, quant.ggml_type, dims, nbytes, chunks)


def export_mmproj(
    model_dir: Path,
    output: Path,
    config: ModelConfig,
    shards: ShardedSafetensors,
    quant: Quant,
    *,
    overwrite: bool = False,
) -> None:
    if output.exists() and not overwrite:
        raise FileExistsError(f"output already exists: {output}")
    _check_source_coverage(
        shards,
        _expected_audio_sources(config.audio),
        category="audio",
        predicate=lambda name: name.startswith("thinker.audio_tower."),
    )
    audio = config.audio
    hidden = audio.hidden_size
    ffn = audio.ffn_size
    downsample = audio.downsample_hidden
    conv_out_width = downsample * (audio.mel_bins // 8)

    gguf = GgufWriter(output)
    gguf.add_meta("general.architecture", "clip")
    gguf.add_meta("general.type", "mmproj")
    gguf.add_meta("general.name", f"mmproj-{model_dir.name}")
    gguf.add_meta("general.file_type", quant.file_type)
    gguf.add_meta("general.quantization_version", 2)
    gguf.add_meta("clip.has_vision_encoder", False)
    gguf.add_meta("clip.has_audio_encoder", True)
    gguf.add_meta("clip.audio.projector_type", AUDIO_PROJECTOR)
    gguf.add_meta("clip.audio.projection_dim", audio.projection_dim)
    gguf.add_meta("clip.audio.embedding_length", hidden)
    gguf.add_meta("clip.audio.feed_forward_length", ffn)
    gguf.add_meta("clip.audio.block_count", audio.num_layers)
    gguf.add_meta("clip.audio.attention.head_count", audio.num_heads)
    gguf.add_meta("clip.audio.num_mel_bins", audio.mel_bins)
    gguf.add_meta("clip.audio.attention.layer_norm_epsilon", audio.layer_norm_eps)
    gguf.add_meta("clip.use_gelu", True)

    position = sinusoid_position_embedding(
        channels=hidden, length=audio.max_source_positions
    )
    gguf.add_tensor(
        "a.position_embd.weight",
        GGML_F32,
        gguf_dims(position.shape),
        position.astype("<f4", copy=False).tobytes(),
    )

    conv_shape = (downsample, 1, 3, 3)
    _emit_f16(
        gguf,
        shards,
        "thinker.audio_tower.conv2d1.weight",
        "a.conv2d.1.weight",
        conv_shape,
    )
    _emit_f32(
        gguf,
        shards,
        "thinker.audio_tower.conv2d1.bias",
        "a.conv2d.1.bias",
        (downsample,),
        destination_shape=(downsample, 1, 1),
    )
    for index in (2, 3):
        _emit_f16(
            gguf,
            shards,
            f"thinker.audio_tower.conv2d{index}.weight",
            f"a.conv2d.{index}.weight",
            (downsample, downsample, 3, 3),
        )
        _emit_f32(
            gguf,
            shards,
            f"thinker.audio_tower.conv2d{index}.bias",
            f"a.conv2d.{index}.bias",
            (downsample,),
            destination_shape=(downsample, 1, 1),
        )
    _emit_f16(
        gguf,
        shards,
        "thinker.audio_tower.conv_out.weight",
        "a.conv_out.weight",
        (hidden, conv_out_width),
    )
    _emit_f32(
        gguf,
        shards,
        "thinker.audio_tower.ln_post.weight",
        "a.post_ln.weight",
        (hidden,),
    )
    _emit_f32(
        gguf,
        shards,
        "thinker.audio_tower.ln_post.bias",
        "a.post_ln.bias",
        (hidden,),
    )

    for layer in range(audio.num_layers):
        source = f"thinker.audio_tower.layers.{layer}"
        destination = f"a.blk.{layer}"
        for norm in ("self_attn_layer_norm", "final_layer_norm"):
            target = "ln1" if norm == "self_attn_layer_norm" else "ln2"
            _emit_f32(
                gguf,
                shards,
                f"{source}.{norm}.weight",
                f"{destination}.{target}.weight",
                (hidden,),
            )
            _emit_f32(
                gguf,
                shards,
                f"{source}.{norm}.bias",
                f"{destination}.{target}.bias",
                (hidden,),
            )
        for projection, target in (
            ("q_proj", "attn_q"),
            ("k_proj", "attn_k"),
            ("v_proj", "attn_v"),
            ("out_proj", "attn_out"),
        ):
            _emit_streamed(
                gguf,
                shards,
                f"{source}.self_attn.{projection}.weight",
                f"{destination}.{target}.weight",
                (hidden, hidden),
                quant,
            )
            _emit_f32(
                gguf,
                shards,
                f"{source}.self_attn.{projection}.bias",
                f"{destination}.{target}.bias",
                (hidden,),
            )
        _emit_streamed(
            gguf,
            shards,
            f"{source}.fc1.weight",
            f"{destination}.ffn_up.weight",
            (ffn, hidden),
            quant,
        )
        _emit_f32(
            gguf,
            shards,
            f"{source}.fc1.bias",
            f"{destination}.ffn_up.bias",
            (ffn,),
        )
        _emit_streamed(
            gguf,
            shards,
            f"{source}.fc2.weight",
            f"{destination}.ffn_down.weight",
            (hidden, ffn),
            quant,
        )
        _emit_f32(
            gguf,
            shards,
            f"{source}.fc2.bias",
            f"{destination}.ffn_down.bias",
            (hidden,),
        )

    _emit_streamed(
        gguf,
        shards,
        "thinker.audio_tower.proj1.weight",
        "mm.a.mlp.1.weight",
        (hidden, hidden),
        quant,
    )
    _emit_f32(
        gguf,
        shards,
        "thinker.audio_tower.proj1.bias",
        "mm.a.mlp.1.bias",
        (hidden,),
    )
    _emit_streamed(
        gguf,
        shards,
        "thinker.audio_tower.proj2.weight",
        "mm.a.mlp.2.weight",
        (audio.projection_dim, hidden),
        quant,
    )
    _emit_f32(
        gguf,
        shards,
        "thinker.audio_tower.proj2.bias",
        "mm.a.mlp.2.bias",
        (audio.projection_dim,),
    )
    _finalize_metadata(gguf)
    gguf.write()
    print(f"wrote {output} ({len(gguf.tensors)} tensors, quant={quant.kind})")


def sinusoid_position_embedding(
    *, channels: int = 1280, length: int = 1500, max_timescale: float = 10000.0
) -> np.ndarray:
    if channels <= 1 or channels % 2:
        raise ValueError("channels must be even and greater than one")
    if length <= 0:
        raise ValueError("length must be positive")
    half = channels // 2
    increment = math.log(max_timescale) / (half - 1)
    inv_timescales = np.exp(
        np.multiply(
            np.float32(-increment),
            np.arange(half, dtype=np.float32),
            dtype=np.float32,
        )
    ).astype(np.float32, copy=False)
    scaled_time = (
        np.arange(length, dtype=np.float32)[:, None] * inv_timescales[None, :]
    )
    return np.concatenate(
        [np.sin(scaled_time, dtype=np.float32), np.cos(scaled_time, dtype=np.float32)],
        axis=1,
    ).astype(np.float32, copy=False)


def output_paths(model_dir: Path, out_dir: Path, quant: Quant) -> tuple[Path, Path]:
    name = model_dir.resolve().name
    return (
        out_dir / f"{name}-{quant.suffix}.gguf",
        out_dir / f"mmproj-{name}-{quant.suffix}.gguf",
    )


def export_model(
    model_dir: Path,
    out_dir: Path,
    *,
    quant_kind: str = "q8_0",
    only: str = "all",
    overwrite: bool = False,
) -> tuple[Path | None, Path | None]:
    if quant_kind not in QUANTS:
        raise ValueError(f"unknown quant {quant_kind!r}; choices: {sorted(QUANTS)}")
    if only not in {"all", "main", "mmproj"}:
        raise ValueError(f"unknown export selection {only!r}")
    model_dir = model_dir.resolve()
    out_dir = out_dir.resolve()
    required_inputs = ["config.json", "model.safetensors.index.json"]
    if only in {"all", "main"}:
        required_inputs.append("tokenizer.json")
    for required in required_inputs:
        if not (model_dir / required).is_file():
            raise FileNotFoundError(f"missing required input path: {model_dir / required}")
    if only in {"all", "main"} and not (model_dir / "chat_template.jinja").is_file():
        tokenizer_config = model_dir / "tokenizer_config.json"
        if not tokenizer_config.is_file():
            raise FileNotFoundError(f"missing required input path: {tokenizer_config}")
    config = load_config(model_dir)
    quant = QUANTS[quant_kind]
    out_dir.mkdir(parents=True, exist_ok=True)
    main_path, mmproj_path = output_paths(model_dir, out_dir, quant)
    selected = []
    if only in {"all", "main"}:
        selected.append(main_path)
    if only in {"all", "mmproj"}:
        selected.append(mmproj_path)
    if not overwrite:
        existing = next((path for path in selected if path.exists()), None)
        if existing is not None:
            raise FileExistsError(f"output already exists: {existing}")

    shards = ShardedSafetensors(model_dir)
    try:
        if only in {"all", "main"}:
            export_main(
                model_dir, main_path, config, shards, quant, overwrite=overwrite
            )
        if only in {"all", "mmproj"}:
            export_mmproj(
                model_dir, mmproj_path, config, shards, quant, overwrite=overwrite
            )
    finally:
        shards.close()
    return (
        main_path if only in {"all", "main"} else None,
        mmproj_path if only in {"all", "mmproj"} else None,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="export FunAudioLLM/Search-ASR to qwen3vlmoe + qwen3a GGUF"
    )
    parser.add_argument("model_dir", type=str, help="downloaded Search-ASR checkpoint")
    parser.add_argument("--out-dir", default=None, help="output directory")
    parser.add_argument(
        "--quant",
        choices=sorted(QUANTS),
        default="q8_0",
        help="weight precision for the main model and audio projections",
    )
    parser.add_argument(
        "--only",
        choices=("all", "main", "mmproj"),
        default="all",
        help="export only one component (default: all)",
    )
    parser.add_argument(
        "--mmproj-only",
        action="store_true",
        help="alias for --only mmproj",
    )
    parser.add_argument(
        "--audio-only",
        action="store_true",
        help="alias for --only mmproj",
    )
    parser.add_argument(
        "--main-only",
        action="store_true",
        help="alias for --only main",
    )
    parser.add_argument("--overwrite", action="store_true", help="replace existing outputs")
    args = parser.parse_args()

    aliases = [
        flag
        for flag, enabled in (
            ("--mmproj-only", args.mmproj_only),
            ("--audio-only", args.audio_only),
            ("--main-only", args.main_only),
        )
        if enabled
    ]
    if len(aliases) > 1:
        parser.error(f"{' and '.join(aliases)} are mutually exclusive")
    if aliases and args.only != "all":
        parser.error(f"{aliases[0]} cannot be combined with --only {args.only}")
    only = args.only
    if args.mmproj_only or args.audio_only:
        only = "mmproj"
    elif args.main_only:
        only = "main"
    model_dir = validated_dir(args.model_dir, must_exist=True)
    out_dir = validated_dir(args.out_dir or str(model_dir.parent), must_exist=False)
    export_model(
        model_dir,
        out_dir,
        quant_kind=args.quant,
        only=only,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
