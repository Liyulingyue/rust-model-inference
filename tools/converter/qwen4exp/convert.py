"""Convert Qwen4-35B-A3B FP8 safetensors into a qwen4exp GGUF.

The checkpoint is a Qwen4 MoE text tower (hyper-connections, QSA indexer,
gated delta net layers, a PLE n-gram table and one MTP block) plus a Qwen3-VL
vision tower. This converter follows llama.cpp conversion/qwen4exp.py:
it dequantizes the block-scaled FP8 expert weights, merges the matmuls that
share one input, splits the indexer q/k projection, concatenates the MTP
fc_embedding/fc_hidden pair, and streams the 20.5-billion-element PLE table shard by
shard. Only the text model is emitted into the main GGUF; the optional
mmproj output carries the vision tower.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from tools.converter.utils.gguf import (
    GGML_BF16,
    GGML_F16,
    GGML_F32,
    GGML_Q4_0,
    GGML_Q4_1,
    GGML_Q8_0,
    GgufWriter,
    MetaArray,
    _tensor_nbytes,
    f32_to_bf16,
    gguf_dims,
    model_metadata_value,
    open_safetensors,
    quantize_q4_0,
    quantize_q4_1,
    quantize_q8_0,
)
from tools.converter.utils.kquants import quantize_k
from tools.converter.utils.quantize_gguf import BLOCK_FORMATS, FILE_TYPES


FORMATS = ("f32", "f16", "bf16", "q8_0", "q4_0", "q4_1", "q4_k", "q5_k", "q6_k")

# GGUF metadata element ids used by MetaArray.
_GGUF_TYPE_INT32 = 5
_GGUF_TYPE_FLOAT32 = 6
_GGUF_TYPE_UINT64 = 10


def _build_e4m3_lut() -> np.ndarray:
    """FP8 E4M3FN values indexed by their raw byte."""
    values = np.empty(256, dtype=np.float32)
    for bits in range(256):
        sign = -1.0 if bits & 0x80 else 1.0
        exponent = (bits >> 3) & 0x0F
        mantissa = bits & 0x07
        if exponent == 0:
            value = (mantissa / 8.0) * (2.0 ** -6)
        elif exponent == 15:
            value = float("nan") if mantissa == 7 else (1.0 + mantissa / 8.0) * (2.0 ** 8)
        else:
            value = (1.0 + mantissa / 8.0) * (2.0 ** (exponent - 7))
        values[bits] = sign * value
    return values


_E4M3_LUT = _build_e4m3_lut()

_INT_DTYPES = ("I64", "I32")


class ConversionError(ValueError):
    """A checkpoint is not the expected Qwen4 FP8 layout."""


@dataclass(frozen=True)
class TensorSpec:
    name: str
    path: Path
    dtype: str
    shape: tuple[int, ...]
    data_offset: int
    start: int
    end: int

    @property
    def element_bytes(self) -> int:
        return {
            "BF16": 2,
            "F16": 2,
            "F32": 4,
            "F8_E4M3": 1,
            "I64": 8,
            "I32": 4,
        }[self.dtype]


@dataclass(frozen=True)
class TokenizerData:
    tokens: tuple[str, ...]
    token_types: tuple[int, ...]
    merges: tuple[str, ...]
    eos_token_id: int
    padding_token_id: int | None
    chat_template: str | None


def _json(path: Path) -> dict:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise ConversionError(f"missing checkpoint file: {path}") from error
    except json.JSONDecodeError as error:
        raise ConversionError(f"invalid JSON in {path}: {error}") from error
    if not isinstance(value, dict):
        raise ConversionError(f"{path}: expected a JSON object")
    return value


def _ceil_div(a: int, b: int) -> int:
    return -(-a // b)


def _manifest_files(root: Path) -> dict[str, dict] | None:
    path = root / "modelscope-files.json"
    if not path.is_file():
        return None
    manifest = _json(path)
    files = manifest.get("files")
    if not isinstance(files, list):
        raise ConversionError(f"{path}: missing files list")
    result: dict[str, dict] = {}
    for item in files:
        try:
            result[str(item["Path"])] = {"size": int(item["Size"]), "sha256": str(item["Sha256"])}
        except (KeyError, TypeError, ValueError) as error:
            raise ConversionError(f"{path}: malformed file entry {item!r}") from error
    return result


def verify_manifest(root: Path, names: Sequence[str]) -> dict | None:
    """Check source sizes/SHA256 against modelscope-files.json when present.

    The manifest is optional: Hugging Face checkpoints do not carry one and
    hashing 60 GB on every conversion is expensive. When the ModelScope file
    is present every shard and config that the converter reads must match.
    """
    path = root / "modelscope-files.json"
    files = _manifest_files(root)
    if files is None:
        return None
    for name in names:
        entry = files.get(name)
        if entry is None:
            raise ConversionError(f"{path}: no manifest entry for {name}")
        source = root / name
        if not source.is_file():
            raise ConversionError(f"missing source file: {source}")
        if source.stat().st_size != entry["size"]:
            raise ConversionError(f"source size differs from ModelScope manifest: {name}")
        with source.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != entry["sha256"]:
            raise ConversionError(f"source SHA256 differs from ModelScope manifest: {name}")
    return _json(path)


def load_config(root: Path) -> tuple[dict, dict]:
    """Return (global_config, text_config) after validating the family."""
    config = _json(root / "config.json")
    architectures = config.get("architectures") or []
    if not any(str(name).startswith(("Qwen4Exp", "Qwen4Moe", "Qwen4For")) for name in architectures):
        raise ConversionError(
            f"expected a Qwen4 checkpoint, got architectures={architectures!r}")
    text = config.get("text_config")
    if not isinstance(text, dict):
        raise ConversionError("config.json has no text_config")
    if text.get("model_type") not in ("qwen4_moe_text", "qwen4_text"):
        raise ConversionError(f"unexpected text model_type {text.get('model_type')!r}")
    if not isinstance(text.get("layer_types"), list):
        raise ConversionError("text_config.layer_types is missing")
    if len(text["layer_types"]) != int(text["num_hidden_layers"]):
        raise ConversionError("layer_types length differs from num_hidden_layers")
    return config, text


def _index_shards(root: Path, weight_map: dict[str, str]) -> list[str]:
    shards = sorted(set(weight_map.values()))
    if not shards:
        raise ConversionError("model.safetensors.index.json has an empty weight_map")
    for name in shards:
        if Path(name).name != name:
            raise ConversionError(f"shard must be a local filename: {name}")
    return shards


def open_checkpoint(root: Path) -> tuple[dict[str, TensorSpec], list[str], dict | None]:
    """Read every safetensors header and return a name -> tensor-location map."""
    index_path = root / "model.safetensors.index.json"
    weight_map: dict[str, str]
    if index_path.is_file():
        index = _json(index_path)
        raw_map = index.get("weight_map")
        if not isinstance(raw_map, dict):
            raise ConversionError(f"{index_path}: weight_map is missing")
        weight_map = {str(k): str(v) for k, v in raw_map.items()}
        shards = _index_shards(root, weight_map)
    else:
        files = sorted(path.name for path in root.glob("model*.safetensors"))
        if not files:
            raise ConversionError(f"no safetensors shards under {root}")
        weight_map = {}
        shards = files

    config_files = ("config.json", "model.safetensors.index.json", "tokenizer.json",
                    "tokenizer_config.json", "chat_template.jinja")
    present_configs = [name for name in config_files if (root / name).is_file()]
    manifest = verify_manifest(root, [*shards, *present_configs])

    tensors: dict[str, TensorSpec] = {}
    for shard in shards:
        source = open_safetensors(root / shard)
        for name, info in source.header.items():
            if name == "__metadata__":
                continue
            if name in tensors:
                raise ConversionError(f"duplicate tensor {name} across shards")
            try:
                dtype = str(info["dtype"])
                shape = tuple(int(dim) for dim in info["shape"])
                start, end = (int(v) for v in info["data_offsets"])
            except (KeyError, TypeError, ValueError) as error:
                raise ConversionError(f"{shard}: invalid header entry for {name}") from error
            if any(dim <= 0 for dim in shape):
                raise ConversionError(f"{shard}: invalid shape for {name}: {shape}")
            element_bytes = {"BF16": 2, "F16": 2, "F32": 4, "F8_E4M3": 1, "I64": 8, "I32": 4}.get(dtype)
            if element_bytes is None:
                raise ConversionError(f"{shard}: unsupported dtype {dtype} for {name}")
            if end - start != math.prod(shape) * element_bytes:
                raise ConversionError(
                    f"{shard}: {name} payload is {end - start} bytes, "
                    f"expected {math.prod(shape) * element_bytes}")
            tensors[name] = TensorSpec(
                name=name, path=root / shard, dtype=dtype, shape=shape,
                data_offset=source.data_offset, start=start, end=end)
    if index_path.is_file() and set(tensors) != set(weight_map):
        missing = sorted(set(weight_map) - set(tensors))[:5]
        extra = sorted(set(tensors) - set(weight_map))[:5]
        raise ConversionError(
            f"shard inventory differs from index (missing={missing}, extra={extra})")
    return tensors, shards, manifest


def _config_ints(text: dict, *names: str) -> tuple[int, ...]:
    values = []
    for name in names:
        if name not in text:
            raise ConversionError(f"text_config.{name} is missing")
        values.append(int(text[name]))
    return tuple(values)


def expected_text_shapes(config: dict) -> dict[str, tuple[int, ...]]:
    """Compute the complete text/MTP tensor contract from config.json."""
    text = config["text_config"]
    hidden = int(text["hidden_size"])
    vocab = int(text["vocab_size"])
    n_layer = int(text["num_hidden_layers"])
    layer_types = list(text["layer_types"])
    n_head = int(text["num_attention_heads"])
    n_kv = int(text["num_key_value_heads"])
    head_dim = int(text["head_dim"])
    n_experts = int(text["num_experts"])
    moe_ff = int(text["moe_intermediate_size"])
    shexp_ff = int(text["shared_expert_intermediate_size"])
    hc = int(text["hc_count"])
    hc_lr = int(text["hc_lowrank"])
    hc_dim = hidden * hc
    n_idx = int(text["indexer_n_heads"])
    idx_dim = int(text["indexer_head_dim"])
    n_gram = int(text["ngram_size"])
    heads_per_gram = int(text["heads_per_ngram"])
    key_heads = int(text["linear_num_key_heads"])
    value_heads = int(text["linear_num_value_heads"])
    key_dim = int(text["linear_key_head_dim"])
    value_dim = int(text["linear_value_head_dim"])
    conv_kernel = int(text["linear_conv_kernel_dim"])
    ple_conv = int(text["ple_conv_kernel_size"])
    split_parts = int(text["split_ngram_parts"])
    mtp_layers = int(text.get("mtp_num_hidden_layers", 0))
    quant = config.get("quantization_config") or text.get("quantization_config") or {}
    weight_block = [int(v) for v in quant.get("weight_block_size", [128, 128])]

    def expert_scale(rows: int, cols: int) -> tuple[int, int]:
        return (_ceil_div(rows, weight_block[0]), _ceil_div(cols, weight_block[1]))

    shapes: dict[str, tuple[int, ...]] = {}
    prefix = "model.language_model."
    shapes[prefix + "embed_tokens.weight"] = (vocab, hidden)
    shapes["lm_head.weight"] = (vocab, hidden)
    shapes[prefix + "hyper_connection_mixer.hc_norm.weight"] = (hc_dim,)
    shapes[prefix + "hyper_connection_mixer.input_mix_weight_down.weight"] = (hc_lr, hc_dim)
    shapes[prefix + "hyper_connection_mixer.input_mix_weight_up.weight"] = (hc_dim, hc_lr)

    conv_dim = 2 * key_heads * key_dim + value_heads * value_dim
    value_rows = value_heads * value_dim
    for i in range(n_layer):
        layer = f"{prefix}layers.{i}."
        for kind in ("attn_hyper_connection", "mlp_hyper_connection"):
            shapes[layer + f"{kind}.hc_norm.weight"] = (hc_dim,)
            shapes[layer + f"{kind}.input_mix_weight_down.weight"] = (hc_lr, hc_dim)
            shapes[layer + f"{kind}.input_mix_weight_up.weight"] = (hc_dim, hc_lr)
            shapes[layer + f"{kind}.block_inject_weight.weight"] = (hc, hc_dim)
        shapes[layer + "mlp.gate.weight"] = (n_experts, hidden)
        shapes[layer + "mlp.shared_expert_gate.weight"] = (1, hidden)
        shapes[layer + "mlp.shared_expert.gate_proj.weight"] = (shexp_ff, hidden)
        shapes[layer + "mlp.shared_expert.up_proj.weight"] = (shexp_ff, hidden)
        shapes[layer + "mlp.shared_expert.down_proj.weight"] = (hidden, shexp_ff)
        for expert in range(n_experts):
            for name, shape in (
                ("gate_proj", (moe_ff, hidden)),
                ("up_proj", (moe_ff, hidden)),
                ("down_proj", (hidden, moe_ff)),
            ):
                base = layer + f"mlp.experts.{expert}.{name}"
                shapes[base + ".weight"] = shape
                shapes[base + ".weight_scale_inv"] = expert_scale(*shape)
        if layer_types[i] == "linear_attention":
            shapes[layer + "linear_attn.A_log"] = (value_heads,)
            shapes[layer + "linear_attn.conv1d.weight"] = (conv_dim, 1, conv_kernel)
            shapes[layer + "linear_attn.dt_bias"] = (value_heads,)
            shapes[layer + "linear_attn.in_proj_a.weight"] = (value_heads, hidden)
            shapes[layer + "linear_attn.in_proj_b.weight"] = (value_heads, hidden)
            shapes[layer + "linear_attn.in_proj_qkv.weight"] = (conv_dim, hidden)
            shapes[layer + "linear_attn.in_proj_z.weight"] = (value_rows, hidden)
            shapes[layer + "linear_attn.norm.weight"] = (value_dim,)
            shapes[layer + "linear_attn.out_proj.weight"] = (hidden, value_rows)
        elif layer_types[i] == "full_attention":
            shapes[layer + "self_attn.q_proj.weight"] = (2 * n_head * head_dim, hidden)
            shapes[layer + "self_attn.k_proj.weight"] = (n_kv * head_dim, hidden)
            shapes[layer + "self_attn.v_proj.weight"] = (n_kv * head_dim, hidden)
            shapes[layer + "self_attn.o_proj.weight"] = (hidden, n_head * head_dim)
            shapes[layer + "self_attn.q_norm.weight"] = (head_dim,)
            shapes[layer + "self_attn.k_norm.weight"] = (head_dim,)
            shapes[layer + "self_attn.indexer.index_qk_proj.weight"] = (n_idx * idx_dim + idx_dim, hidden)
            shapes[layer + "self_attn.indexer.q_layernorm.weight"] = (idx_dim,)
            shapes[layer + "self_attn.indexer.k_layernorm.weight"] = (idx_dim,)
        else:
            raise ConversionError(f"unknown layer type {layer_types[i]!r} at layer {i}")

    ple_layers = [int(v) - 1 for v in (text.get("ple_layer_ids") or [])]
    n_ple_heads = (n_gram - 1) * heads_per_gram
    for i in ple_layers:
        if not 0 <= i < n_layer:
            raise ConversionError(f"ple_layer_ids entry {i} is out of range")
        layer = f"{prefix}layers.{i}.ple."
        shapes[layer + "key_proj.weight"] = (hc_dim, hidden)
        shapes[layer + "value_proj.weight"] = (hidden, hidden)
        shapes[layer + "norm_key.weight"] = (hc_dim,)
        shapes[layer + "norm_query.weight"] = (hc_dim,)
        shapes[layer + "norm_conv.weight"] = (hc_dim,)
        shapes[layer + "conv1d.weight"] = (hc_dim, 1, ple_conv)
        shapes[layer + "ple_embedding.layer_multipliers"] = (n_gram,)
        shapes[layer + "ple_embedding.ngram_heads_offsets"] = (n_ple_heads,)
        shapes[layer + "ple_embedding.ngram_heads_vocab_sizes"] = (n_ple_heads,)
        shapes[layer + "ple_embedding.ngram_embedding.weight_scale"] = (1,)
        for part in range(split_parts):
            # The row count is data-dependent and checked against the row width later.
            shapes[layer + f"ple_embedding.ngram_embedding.shard_{part}.weight"] = (-1, 0)

    if mtp_layers:
        for m in range(mtp_layers):
            layer = f"mtp.layers.{m}."
            for kind in ("attn_hyper_connection", "mlp_hyper_connection"):
                shapes[layer + f"{kind}.hc_norm.weight"] = (hc_dim,)
                shapes[layer + f"{kind}.input_mix_weight_down.weight"] = (hc_lr, hc_dim)
                shapes[layer + f"{kind}.input_mix_weight_up.weight"] = (hc_dim, hc_lr)
                shapes[layer + f"{kind}.block_inject_weight.weight"] = (hc, hc_dim)
            shapes[layer + "mlp.gate.weight"] = (n_experts, hidden)
            shapes[layer + "mlp.shared_expert_gate.weight"] = (1, hidden)
            shapes[layer + "mlp.shared_expert.gate_proj.weight"] = (shexp_ff, hidden)
            shapes[layer + "mlp.shared_expert.up_proj.weight"] = (shexp_ff, hidden)
            shapes[layer + "mlp.shared_expert.down_proj.weight"] = (hidden, shexp_ff)
            for expert in range(n_experts):
                for name, shape in (
                    ("gate_proj", (moe_ff, hidden)),
                    ("up_proj", (moe_ff, hidden)),
                    ("down_proj", (hidden, moe_ff)),
                ):
                    base = layer + f"mlp.experts.{expert}.{name}"
                    shapes[base + ".weight"] = shape
                    shapes[base + ".weight_scale_inv"] = expert_scale(*shape)
            shapes[layer + "self_attn.q_proj.weight"] = (2 * n_head * head_dim, hidden)
            shapes[layer + "self_attn.k_proj.weight"] = (n_kv * head_dim, hidden)
            shapes[layer + "self_attn.v_proj.weight"] = (n_kv * head_dim, hidden)
            shapes[layer + "self_attn.o_proj.weight"] = (hidden, n_head * head_dim)
            shapes[layer + "self_attn.q_norm.weight"] = (head_dim,)
            shapes[layer + "self_attn.k_norm.weight"] = (head_dim,)
            shapes[layer + "self_attn.indexer.index_qk_proj.weight"] = (n_idx * idx_dim + idx_dim, hidden)
            shapes[layer + "self_attn.indexer.q_layernorm.weight"] = (idx_dim,)
            shapes[layer + "self_attn.indexer.k_layernorm.weight"] = (idx_dim,)
        shapes["mtp.fc_embedding.weight"] = (hidden, hidden)
        shapes["mtp.fc_hidden.weight"] = (hidden, hidden)
        shapes["mtp.pre_fc_norm_embedding.weight"] = (hidden,)
        shapes["mtp.pre_fc_norm_hidden.weight"] = (hc_dim,)
        shapes["mtp.hyper_connection_mixer.hc_norm.weight"] = (hc_dim,)
        shapes["mtp.hyper_connection_mixer.input_mix_weight_down.weight"] = (hc_lr, hc_dim)
        shapes["mtp.hyper_connection_mixer.input_mix_weight_up.weight"] = (hc_dim, hc_lr)
    return shapes


def validate_inventory(tensors: dict[str, TensorSpec], config: dict) -> None:
    expected = expected_text_shapes(config)
    actual = set(tensors)
    missing = sorted(name for name in expected if name not in actual)
    if missing:
        raise ConversionError(f"checkpoint is missing {len(missing)} expected tensors, first: {missing[:8]}")
    unknown = []
    for name in actual:
        if name in expected or name.startswith("model.visual."):
            continue
        if ".ple.ple_embedding.ngram_embedding.shard_" in name:
            continue
        unknown.append(name)
    if unknown:
        raise ConversionError(f"checkpoint has {len(unknown)} unknown text tensors, first: {sorted(unknown)[:8]}")
    for name, shape in expected.items():
        spec = tensors[name]
        if shape == (-1, 0):
            if spec.dtype != "F8_E4M3":
                raise ConversionError(f"{name}: expected F8_E4M3, got {spec.dtype}")
            continue
        if spec.shape != shape:
            raise ConversionError(f"{name}: shape {spec.shape}, expected {shape}")
        if spec.dtype == "F8_E4M3" and ".mlp.experts." not in name:
            raise ConversionError(f"{name}: unexpected FP8 payload")
        if spec.dtype in _INT_DTYPES and not name.endswith(
                ("layer_multipliers", "ngram_heads_offsets", "ngram_heads_vocab_sizes")):
            raise ConversionError(f"{name}: unexpected integer payload")


def read_tokenizer(root: Path, config: dict) -> TokenizerData:
    """Build GGUF tokenizer arrays from tokenizer-compat/tokenizer.json."""
    candidates = [root / "tokenizer-compat" / "tokenizer.json", root / "tokenizer.json"]
    path = next((candidate for candidate in candidates if candidate.is_file()), None)
    if path is None:
        raise ConversionError(
            "missing tokenizer.json; for the official checkpoint, download "
            "tokenizer-compat/tokenizer.json and tokenizer-compat/tokenizer_config.json")
    raw = _json(path)
    model = raw.get("model") or {}
    if model.get("type") != "BPE":
        raise ConversionError("expected a BPE tokenizer.json")
    vocab = model.get("vocab")
    merges = model.get("merges")
    if not isinstance(vocab, dict) or not isinstance(merges, list):
        raise ConversionError("tokenizer.json is missing vocab or merges")
    tokenizer_config_path = path.parent / "tokenizer_config.json"
    # The official companion config supplies ChatML EOS/pad IDs and additional CONTROL tokens.
    tokenizer_config = (_json(tokenizer_config_path)
                        if path.parent != root or tokenizer_config_path.is_file() else {})
    special_tokens = set(tokenizer_config.get("additional_special_tokens") or [])
    vocab_size = int(config["text_config"]["vocab_size"])

    by_id: dict[int, tuple[str, bool]] = {}
    for token, token_id in vocab.items():
        by_id[int(token_id)] = (str(token), False)
    added = raw.get("added_tokens") or []
    added_contents = set()
    for entry in added:
        token_id = int(entry["id"])
        content = str(entry["content"])
        # Match llama.cpp's treatment of added <|...|> control markers, including Qwen4 FIM tokens.
        special = (bool(entry.get("special", False)) or content in special_tokens
                   or (content.startswith("<|") and content.endswith("|>")))
        by_id[token_id] = (content, special)
        added_contents.add(content)
    if max(by_id) >= vocab_size:
        raise ConversionError(f"tokenizer id {max(by_id)} is outside vocab_size {vocab_size}")

    tokens: list[str] = []
    types: list[int] = []
    for token_id in range(vocab_size):
        present = token_id in by_id
        token, special = by_id.get(token_id, (f"[PAD{token_id}]", False))
        if not present:
            token_type = 5  # UNUSED
        elif special:
            token_type = 3  # CONTROL
        elif token in added_contents:
            token_type = 4  # USER_DEFINED
        else:
            token_type = 1  # NORMAL
        tokens.append(token)
        types.append(token_type)

    def special_id(key: str) -> int | None:
        value = tokenizer_config.get(key)
        if isinstance(value, dict):
            value = value.get("content")
        if value is None:
            return None
        for token_id, (token, _special) in by_id.items():
            if token == value:
                return token_id
        raise ConversionError(f"tokenizer special token {key}={value!r} is not in the vocabulary")

    eos = special_id("eos_token")
    if eos is None:
        eos = int(config["text_config"].get("eos_token_id"))
    padding = special_id("pad_token")
    chat_template = None
    for candidate in (path.parent / "chat_template.jinja", root / "chat_template.jinja"):
        if candidate.is_file():
            chat_template = candidate.read_text(encoding="utf-8")
            break
    if chat_template is None and isinstance(tokenizer_config.get("chat_template"), str):
        chat_template = tokenizer_config["chat_template"]

    normalized_merges = []
    for merge in merges:
        if isinstance(merge, str):
            normalized_merges.append(merge)
        else:
            normalized_merges.append(" ".join(str(part) for part in merge))
    return TokenizerData(tuple(tokens), tuple(types), tuple(normalized_merges), eos, padding, chat_template)


def _read_raw(spec: TensorSpec, start_row: int = 0, rows: int | None = None) -> bytes:
    width = int(spec.shape[-1])
    if rows is None:
        rows = math.prod(spec.shape[:-1])
    row_bytes = width * spec.element_bytes
    offset = spec.data_offset + spec.start + start_row * row_bytes
    length = rows * row_bytes
    with spec.path.open("rb") as stream:
        stream.seek(offset)
        raw = stream.read(length)
    if len(raw) != length:
        raise ConversionError(f"truncated tensor payload: {spec.name}")
    return raw


def _decode_float(raw: bytes, dtype: str, rows: int, width: int) -> np.ndarray:
    if dtype == "BF16":
        words = np.frombuffer(raw, dtype="<u2").astype(np.uint32)
        return (words << np.uint32(16)).view(np.float32).reshape(rows, width)
    if dtype == "F16":
        return np.frombuffer(raw, dtype="<f2").astype(np.float32).reshape(rows, width)
    if dtype == "F32":
        return np.frombuffer(raw, dtype="<f4").reshape(rows, width)
    if dtype == "F8_E4M3":
        return _E4M3_LUT[np.frombuffer(raw, dtype=np.uint8)].reshape(rows, width)
    raise ConversionError(f"cannot decode dtype {dtype} as float")


def _read_ple_constants(tensors: dict[str, TensorSpec], config: dict) -> dict[str, list[int]] | None:
    text = config["text_config"]
    ple_layers = [int(value) - 1 for value in (text.get("ple_layer_ids") or [])]
    if not ple_layers:
        return None
    layer = f"model.language_model.layers.{ple_layers[0]}.ple.ple_embedding."
    result: dict[str, list[int]] = {}
    for key in ("layer_multipliers", "ngram_heads_offsets", "ngram_heads_vocab_sizes"):
        name = layer + key
        spec = tensors[name]
        if spec.dtype not in _INT_DTYPES:
            raise ConversionError(f"{name}: expected an integer payload, got {spec.dtype}")
        raw = _read_raw(spec)
        dtype = "<i8" if spec.dtype == "I64" else "<i4"
        result[key] = [int(value) for value in np.frombuffer(raw, dtype=dtype)]
    return result


def _target_for(kind: str, width: int, *, force_f32: bool = False, one_dim: bool = False) -> int:
    if force_f32 or one_dim:
        return GGML_F32
    if kind == "f32":
        return GGML_F32
    if kind == "f16":
        return GGML_F16
    if kind == "bf16":
        return GGML_BF16
    block, target = BLOCK_FORMATS[kind]
    if width % block == 0:
        return target
    if kind in ("q4_k", "q5_k", "q6_k") and width % 32 == 0:
        # k-quants need 256 contiguous values; a 128-wide PLE row falls back
        # to Q8_0 rather than exploding to F32.
        return GGML_Q8_0
    if width % 32 == 0:
        return GGML_Q8_0
    return GGML_F16


def _encode(values: np.ndarray, target: int) -> bytes:
    values = np.ascontiguousarray(values, dtype=np.float32)
    if not np.isfinite(values).all():
        raise ConversionError("non-finite weight value")
    if target == GGML_F32:
        return values.astype("<f4").tobytes()
    if target == GGML_F16:
        converted = values.astype("<f2")
        if not np.isfinite(converted).all():
            raise ConversionError("F16 export overflow")
        return converted.tobytes()
    if target == GGML_BF16:
        return f32_to_bf16(values.astype("<f4").tobytes())
    flat = values.reshape(-1)
    if target == GGML_Q8_0:
        return quantize_q8_0(flat)
    if target == GGML_Q4_0:
        return quantize_q4_0(flat)
    if target == GGML_Q4_1:
        return quantize_q4_1(flat)
    from tools.converter.utils.gguf import GGML_Q4K, GGML_Q5K, GGML_Q6K
    kind = {GGML_Q4K: "q4_k", GGML_Q5K: "q5_k", GGML_Q6K: "q6_k"}.get(target)
    if kind is None:
        raise ConversionError(f"unsupported target ggml type {target}")
    return quantize_k(kind, flat)


def _emit_shape(writer: GgufWriter, name: str, shape: tuple[int, ...], target: int,
                chunks: Iterable[bytes]) -> None:
    dims = gguf_dims(shape)
    writer.add_tensor_chunks(name, target, dims, _tensor_nbytes(target, dims), lambda: chunks)


def _row_batch(width: int) -> int:
    return max(1, (8 << 20) // max(width * 4, 1))


def _float_row_chunks(spec: TensorSpec,
                      ranges: Sequence[tuple[int, int]] | None = None) -> Iterable[np.ndarray]:
    """Read contiguous (start, count) row ranges in output order, in bounded batches."""
    width = int(spec.shape[-1])
    batch = _row_batch(width)
    if ranges is None:
        ranges = ((0, math.prod(spec.shape[:-1])),)
    for first_row, rows in ranges:
        for start in range(0, rows, batch):
            count = min(batch, rows - start)
            yield _decode_float(_read_raw(spec, first_row + start, count), spec.dtype, count, width)


def emit_tensor(writer: GgufWriter, name: str, spec: TensorSpec, kind: str, *,
                force_f32: bool = False, adjust: str | None = None,
                row_ranges: Sequence[tuple[int, int]] | None = None,
                column_order: np.ndarray | None = None) -> None:
    """Emit one source tensor, applying any layout and value changes before encoding."""
    if adjust == "squeeze":
        out_shape = tuple(dim for dim in spec.shape if dim != 1)
    else:
        out_shape = spec.shape
    width = int(spec.shape[-1])
    target = _target_for(kind, width, force_f32=force_f32, one_dim=len(out_shape) == 1)

    def chunks() -> Iterable[bytes]:
        for values in _float_row_chunks(spec, row_ranges):
            if column_order is not None:
                values = np.take(values, column_order, axis=1)
            if adjust == "add_one":
                values = values + 1.0
            elif adjust == "neg_exp":
                values = -np.exp(values)
            yield _encode(values, target)

    _emit_shape(writer, name, out_shape, target, chunks())


def emit_row_slice(writer: GgufWriter, name: str, spec: TensorSpec, start_row: int,
                   shape: tuple[int, ...], kind: str, *, force_f32: bool = False) -> None:
    width = int(spec.shape[-1])
    rows = int(shape[0])
    target = _target_for(kind, width, force_f32=force_f32, one_dim=len(shape) == 1)

    def chunks() -> Iterable[bytes]:
        batch = _row_batch(width)
        for start in range(0, rows, batch):
            count = min(batch, rows - start)
            values = _decode_float(
                _read_raw(spec, start_row + start, count), spec.dtype, count, width)
            yield _encode(values, target)

    _emit_shape(writer, name, shape, target, chunks())


def emit_merge_axis0(writer: GgufWriter, name: str, parts: Sequence[TensorSpec],
                     kind: str, *, force_f32: bool = False,
                     row_ranges: Sequence[Sequence[tuple[int, int]]] | None = None) -> None:
    """Concatenate matmuls by rows, optionally permuting rows within each part."""
    width = int(parts[0].shape[-1])
    rows = sum(int(part.shape[0]) for part in parts)
    target = _target_for(kind, width, force_f32=force_f32)

    def chunks() -> Iterable[bytes]:
        for index, part in enumerate(parts):
            ranges = row_ranges[index] if row_ranges is not None else None
            for values in _float_row_chunks(part, ranges):
                yield _encode(values, target)

    _emit_shape(writer, name, (rows, width), target, chunks())


def emit_merge_axis1(writer: GgufWriter, name: str, left: TensorSpec, right: TensorSpec,
                     kind: str, *, force_f32: bool = False) -> None:
    """Concatenate matrices by columns, as MTP's [fc_embedding | fc_hidden]."""
    if left.shape[0] != right.shape[0]:
        raise ConversionError(f"cannot merge {left.name} and {right.name} by columns")
    width = int(left.shape[-1]) + int(right.shape[-1])
    rows = int(left.shape[0])
    target = _target_for(kind, width, force_f32=force_f32)

    def chunks() -> Iterable[bytes]:
        batch = _row_batch(width)
        for start in range(0, rows, batch):
            count = min(batch, rows - start)
            a = _decode_float(_read_raw(left, start, count), left.dtype, count, int(left.shape[-1]))
            b = _decode_float(_read_raw(right, start, count), right.dtype, count, int(right.shape[-1]))
            yield _encode(np.concatenate((a, b), axis=1), target)

    _emit_shape(writer, name, (rows, width), target, chunks())


def _expand_block_scale(scale: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    rows, cols = shape
    scale_rows, scale_cols = scale.shape
    block_rows = _ceil_div(rows, scale_rows)
    block_cols = _ceil_div(cols, scale_cols)
    expanded = np.repeat(np.repeat(scale, block_rows, axis=0), block_cols, axis=1)
    return expanded[:rows, :cols]


def dequantize_fp8_block(weight: TensorSpec, scale: TensorSpec) -> np.ndarray:
    """Decode one block-scaled FP8 tensor into an F32 matrix."""
    rows, cols = (int(dim) for dim in weight.shape)
    values = _E4M3_LUT[np.frombuffer(_read_raw(weight), dtype=np.uint8)].reshape(rows, cols)
    raw = _read_raw(scale)
    if scale.dtype == "BF16":
        words = np.frombuffer(raw, dtype="<u2").astype(np.uint32)
        scale_values = (words << np.uint32(16)).view(np.float32)
    elif scale.dtype == "F32":
        scale_values = np.frombuffer(raw, dtype="<f4")
    else:
        raise ConversionError(f"{scale.name}: unsupported scale dtype {scale.dtype}")
    scale_matrix = scale_values.reshape(scale.shape).astype(np.float32)
    return values * _expand_block_scale(scale_matrix, (rows, cols))


def emit_experts(writer: GgufWriter, name: str, weights: Sequence[TensorSpec],
                 scales: Sequence[TensorSpec], kind: str) -> None:
    """Stack per-expert FP8 matrices into one 3-D GGUF tensor."""
    if not weights or len(weights) != len(scales):
        raise ConversionError(f"{name}: expert weight/scale list is empty or unbalanced")
    first_shape = tuple(int(dim) for dim in weights[0].shape)
    shape = (len(weights), *first_shape)
    width = first_shape[-1]
    target = _target_for(kind, width)

    def chunks() -> Iterable[bytes]:
        for weight, scale in zip(weights, scales):
            values = dequantize_fp8_block(weight, scale)
            yield _encode(values, target)

    _emit_shape(writer, name, shape, target, chunks())


def emit_ple_table(writer: GgufWriter, name: str, shards: Sequence[TensorSpec],
                   row_dim: int, scale: float, kind: str) -> None:
    """Stream the concatenated PLE shards into one [rows, row_dim] table."""
    rows = sum(int(spec.shape[0]) for spec in shards)
    for spec in shards:
        if tuple(spec.shape) != (int(spec.shape[0]), row_dim):
            raise ConversionError(f"{spec.name}: row width {spec.shape[-1]}, expected {row_dim}")
    target = _target_for(kind, row_dim)
    batch = max(1, (8 << 20) // max(row_dim * 4, 1))

    def chunks() -> Iterable[bytes]:
        for spec in shards:
            shard_rows = int(spec.shape[0])
            for start in range(0, shard_rows, batch):
                count = min(batch, shard_rows - start)
                raw = _read_raw(spec, start, count)
                values = _E4M3_LUT[np.frombuffer(raw, dtype=np.uint8)].reshape(count, row_dim)
                values = values * np.float32(scale)
                yield _encode(values, target)

    _emit_shape(writer, name, (rows, row_dim), target, chunks())


def _add_int_array(writer: GgufWriter, key: str, values: Sequence[int]) -> None:
    writer.add_meta(key, MetaArray(_GGUF_TYPE_INT32, tuple(int(v) for v in values)))


def _add_float_array(writer: GgufWriter, key: str, values: Sequence[float]) -> None:
    writer.add_meta(key, MetaArray(_GGUF_TYPE_FLOAT32, tuple(float(v) for v in values)))


def write_text_metadata(writer: GgufWriter, root: Path, config: dict, kind: str,
                        tokenizer: TokenizerData, ple_constants: dict[str, list[int]] | None,
                        ple_row_dim: int | None, mtp_count: int, manifest: dict | None) -> None:
    text = config["text_config"]
    hidden = int(text["hidden_size"])
    n_layer = int(text["num_hidden_layers"])
    n_head = int(text["num_attention_heads"])
    n_kv = int(text["num_key_value_heads"])
    head_dim = int(text["head_dim"])
    layer_types = list(text["layer_types"])
    mtp_layers = int(text.get("mtp_num_hidden_layers", 0))

    writer.add_meta("general.architecture", "qwen4exp")
    writer.add_meta("general.type", "model")
    writer.add_meta("general.name", str(config.get("_name_or_path") or root.name))
    writer.add_meta("general.file_type", FILE_TYPES[kind])
    writer.add_meta("general.quantization_version", 2)

    arch = "qwen4exp"
    writer.add_meta(f"{arch}.block_count", n_layer + mtp_count)
    writer.add_meta(f"{arch}.context_length", int(text["max_position_embeddings"]))
    writer.add_meta(f"{arch}.embedding_length", hidden)
    writer.add_meta(f"{arch}.attention.head_count", n_head)
    writer.add_meta(f"{arch}.attention.head_count_kv", n_kv)
    writer.add_meta(f"{arch}.attention.key_length", head_dim)
    writer.add_meta(f"{arch}.attention.value_length", head_dim)
    writer.add_meta(f"{arch}.attention.layer_norm_rms_epsilon", float(text["rms_norm_eps"]))
    writer.add_meta(f"{arch}.expert_count", int(text["num_experts"]))
    writer.add_meta(f"{arch}.expert_used_count", int(text["num_experts_per_tok"]))
    writer.add_meta(f"{arch}.expert_feed_forward_length", int(text["moe_intermediate_size"]))
    writer.add_meta(f"{arch}.expert_shared_feed_forward_length", int(text["shared_expert_intermediate_size"]))
    if mtp_count:
        writer.add_meta(f"{arch}.nextn_predict_layers", mtp_layers)

    writer.add_meta(f"{arch}.ssm.conv_kernel", int(text["linear_conv_kernel_dim"]))
    writer.add_meta(f"{arch}.ssm.inner_size",
                    int(text["linear_value_head_dim"]) * int(text["linear_num_value_heads"]))
    writer.add_meta(f"{arch}.ssm.state_size", int(text["linear_key_head_dim"]))
    writer.add_meta(f"{arch}.ssm.time_step_rank", int(text["linear_num_value_heads"]))
    writer.add_meta(f"{arch}.ssm.group_count", int(text["linear_num_key_heads"]))
    writer.add_meta(f"{arch}.full_attention_interval", int(text["full_attention_interval"]))
    writer.add_meta(f"{arch}.attention.recurrent_layers",
                    [layer_type != "full_attention" for layer_type in layer_types]
                    + [False] * mtp_count)

    rope = text.get("rope_parameters") or {}
    partial = float(rope.get("partial_rotary_factor", text.get("partial_rotary_factor", 1.0)))
    writer.add_meta(f"{arch}.rope.dimension_count", int(head_dim * partial))
    writer.add_meta(f"{arch}.rope.freq_base",
                    float(rope.get("rope_theta", text.get("rope_theta", 10000.0))))
    section = [int(v) for v in rope.get("mrope_section", [11, 11, 10])]
    while len(section) < 4:
        section.append(0)
    _add_int_array(writer, f"{arch}.rope.dimension_sections", section[:4])

    writer.add_meta(f"{arch}.hyper_connection.count", int(text["hc_count"]))
    writer.add_meta(f"{arch}.hyper_connection.low_rank", int(text["hc_lowrank"]))
    writer.add_meta(f"{arch}.attention.indexer.head_count", int(text["indexer_n_heads"]))
    writer.add_meta(f"{arch}.attention.indexer.key_length", int(text["indexer_head_dim"]))
    writer.add_meta(f"{arch}.attention.indexer.top_k", int(text["indexer_budget"]))
    ratio = int(text["indexer_compress_ratio"])
    _add_int_array(writer, f"{arch}.attention.compress_ratios",
                   [0 if layer_type == "linear_attention" else ratio for layer_type in layer_types]
                   + [ratio] * mtp_count)

    ple_layers = [int(value) - 1 for value in (text.get("ple_layer_ids") or [])]
    if ple_constants is not None and ple_layers:
        writer.add_meta(f"{arch}.ple.layers", MetaArray(_GGUF_TYPE_INT32, tuple(ple_layers)))
        writer.add_meta(f"{arch}.ple.ngram_size", int(text["ngram_size"]))
        writer.add_meta(f"{arch}.ple.heads_per_ngram", int(text["heads_per_ngram"]))
        writer.add_meta(f"{arch}.ple.conv_kernel", int(text["ple_conv_kernel_size"]))
        eos = text.get("eos_token_id")
        if isinstance(eos, list):
            eos = eos[-1]
        writer.add_meta(f"{arch}.ple.eos_token_id", int(eos))
        image_token_id = text.get("image_token_id")
        if image_token_id is None:
            image_token_id = config.get("image_token_id")
        if image_token_id is not None:
            writer.add_meta(f"{arch}.ple.image_token_id", int(image_token_id))
        if ple_row_dim is not None:
            writer.add_meta(f"{arch}.embedding_length_per_layer_input", ple_row_dim)
        writer.add_meta(f"{arch}.ple.layer_multipliers",
                        MetaArray(_GGUF_TYPE_UINT64, tuple(ple_constants["layer_multipliers"])))
        writer.add_meta(f"{arch}.ple.head_offsets",
                        MetaArray(_GGUF_TYPE_UINT64, tuple(ple_constants["ngram_heads_offsets"])))
        writer.add_meta(f"{arch}.ple.head_vocab_sizes",
                        MetaArray(_GGUF_TYPE_UINT64, tuple(ple_constants["ngram_heads_vocab_sizes"])))

    writer.add_meta("tokenizer.ggml.model", "gpt2")
    writer.add_meta("tokenizer.ggml.pre", "qwen4")
    writer.add_meta("tokenizer.ggml.tokens", list(tokenizer.tokens))
    writer.add_meta("tokenizer.ggml.token_type",
                    MetaArray(_GGUF_TYPE_INT32, tokenizer.token_types))
    writer.add_meta("tokenizer.ggml.merges", list(tokenizer.merges))
    writer.add_meta("tokenizer.ggml.eos_token_id", tokenizer.eos_token_id)
    if tokenizer.padding_token_id is not None:
        writer.add_meta("tokenizer.ggml.padding_token_id", tokenizer.padding_token_id)
    writer.add_meta("tokenizer.ggml.add_bos_token", False)
    writer.add_meta("tokenizer.ggml.add_eos_token", False)
    writer.add_meta("tokenizer.ggml.clean_spaces", False)
    if tokenizer.chat_template is not None:
        writer.add_meta("tokenizer.chat_template", tokenizer.chat_template)

    if manifest is not None:
        revision = manifest.get("revision")
        if revision is not None:
            writer.add_meta("qwen4exp.source_revision", str(revision))
        writer.add_meta("qwen4exp.source_manifest", json.dumps(manifest, sort_keys=True))

    writer.metadata = [(key, model_metadata_value(value)) for key, value in writer.metadata]


def _read_scalar(spec: TensorSpec) -> float:
    values = _decode_float(_read_raw(spec), spec.dtype, 1, 1)
    return float(values[0, 0])


def _emit_hyper_connection(writer: GgufWriter, tensors: dict[str, TensorSpec],
                           source: str, bid: int, module: str, kind: str) -> None:
    source_module = "attn" if module == "attn" else "mlp"
    base = source + f"{source_module}_hyper_connection."
    emit_tensor(writer, f"blk.{bid}.hc_{module}_norm.weight",
                tensors[base + "hc_norm.weight"], kind, adjust="add_one")
    emit_tensor(writer, f"blk.{bid}.hc_{module}_up.weight",
                tensors[base + "input_mix_weight_up.weight"], kind)
    emit_merge_axis0(
        writer, f"blk.{bid}.hc_{module}_down_inject.weight",
        [tensors[base + "input_mix_weight_down.weight"],
         tensors[base + "block_inject_weight.weight"]], kind)


def _emit_mlp(writer: GgufWriter, tensors: dict[str, TensorSpec], source: str,
              bid: int, text: dict, kind: str) -> None:
    n_experts = int(text["num_experts"])
    emit_tensor(writer, f"blk.{bid}.ffn_gate_inp.weight",
                tensors[source + "mlp.gate.weight"], kind, force_f32=True)
    emit_tensor(writer, f"blk.{bid}.ffn_gate_inp_shexp.weight",
                tensors[source + "mlp.shared_expert_gate.weight"], kind, adjust="squeeze")
    emit_tensor(writer, f"blk.{bid}.ffn_gate_shexp.weight",
                tensors[source + "mlp.shared_expert.gate_proj.weight"], kind)
    emit_tensor(writer, f"blk.{bid}.ffn_up_shexp.weight",
                tensors[source + "mlp.shared_expert.up_proj.weight"], kind)
    emit_tensor(writer, f"blk.{bid}.ffn_down_shexp.weight",
                tensors[source + "mlp.shared_expert.down_proj.weight"], kind)
    for projection, target in (("gate_proj", "ffn_gate_exps"),
                               ("up_proj", "ffn_up_exps"),
                               ("down_proj", "ffn_down_exps")):
        weights = [tensors[source + f"mlp.experts.{expert}.{projection}.weight"]
                   for expert in range(n_experts)]
        scales = [tensors[source + f"mlp.experts.{expert}.{projection}.weight_scale_inv"]
                  for expert in range(n_experts)]
        emit_experts(writer, f"blk.{bid}.{target}.weight", weights, scales, kind)


def _emit_attention(writer: GgufWriter, tensors: dict[str, TensorSpec], source: str,
                    bid: int, text: dict, kind: str) -> None:
    emit_tensor(writer, f"blk.{bid}.attn_q.weight", tensors[source + "self_attn.q_proj.weight"], kind)
    emit_tensor(writer, f"blk.{bid}.attn_k.weight", tensors[source + "self_attn.k_proj.weight"], kind)
    emit_tensor(writer, f"blk.{bid}.attn_v.weight", tensors[source + "self_attn.v_proj.weight"], kind)
    emit_tensor(writer, f"blk.{bid}.attn_output.weight", tensors[source + "self_attn.o_proj.weight"], kind)
    emit_tensor(writer, f"blk.{bid}.attn_q_norm.weight",
                tensors[source + "self_attn.q_norm.weight"], kind, adjust="add_one")
    emit_tensor(writer, f"blk.{bid}.attn_k_norm.weight",
                tensors[source + "self_attn.k_norm.weight"], kind, adjust="add_one")

    qk = tensors[source + "self_attn.indexer.index_qk_proj.weight"]
    n_q = int(text["indexer_n_heads"]) * int(text["indexer_head_dim"])
    emit_row_slice(writer, f"blk.{bid}.indexer.q_proj.weight", qk, 0, (n_q, qk.shape[1]), kind)
    emit_row_slice(writer, f"blk.{bid}.indexer.k_proj.weight", qk, n_q,
                   (qk.shape[0] - n_q, qk.shape[1]), kind)
    emit_tensor(writer, f"blk.{bid}.indexer.q_norm.weight",
                tensors[source + "self_attn.indexer.q_layernorm.weight"], kind, adjust="add_one")
    emit_tensor(writer, f"blk.{bid}.indexer.k_norm.weight",
                tensors[source + "self_attn.indexer.k_layernorm.weight"], kind, adjust="add_one")


def _emit_linear_attention(writer: GgufWriter, tensors: dict[str, TensorSpec], source: str,
                           bid: int, text: dict, kind: str) -> None:
    k_heads = int(text["linear_num_key_heads"])
    v_heads = int(text["linear_num_value_heads"])
    v_dim = int(text["linear_value_head_dim"])
    if k_heads <= 0 or v_heads <= 0 or v_heads % k_heads:
        raise ConversionError(
            f"GDN value heads ({v_heads}) must be a positive multiple of key heads ({k_heads})")

    head_order = v_columns = None
    qkv_rows = qkv_gate_rows = beta_alpha_rows = None
    if v_heads != k_heads:
        # llama.cpp _LinearAttentionVReorderBase: transpose [K, V/K, D] to
        # [V/K, K, D] so value heads line up with ggml's tiled key broadcast.
        head_order = np.arange(v_heads).reshape(k_heads, -1).T.ravel()
        v_columns = (head_order[:, None] * v_dim + np.arange(v_dim)).ravel()
        qk = 2 * k_heads * int(text["linear_key_head_dim"])
        heads = head_order.tolist()
        v_rows = [(head * v_dim, v_dim) for head in heads]
        qkv_rows = [(0, qk)] + [(qk + start, count) for start, count in v_rows]
        qkv_gate_rows = (qkv_rows, v_rows)
        scalar_rows = [(head, 1) for head in heads]
        beta_alpha_rows = (scalar_rows, scalar_rows)

    emit_tensor(writer, f"blk.{bid}.ssm_a", tensors[source + "linear_attn.A_log"], kind,
                adjust="neg_exp", column_order=head_order)
    emit_tensor(writer, f"blk.{bid}.ssm_conv1d.weight", tensors[source + "linear_attn.conv1d.weight"],
                kind, adjust="squeeze", force_f32=True, row_ranges=qkv_rows)
    emit_tensor(writer, f"blk.{bid}.ssm_dt.bias", tensors[source + "linear_attn.dt_bias"], kind,
                column_order=head_order)
    emit_merge_axis0(
        writer, f"blk.{bid}.ssm_beta_alpha.weight",
        [tensors[source + "linear_attn.in_proj_b.weight"],
         tensors[source + "linear_attn.in_proj_a.weight"]], kind, row_ranges=beta_alpha_rows)
    emit_merge_axis0(
        writer, f"blk.{bid}.attn_qkv_gate.weight",
        [tensors[source + "linear_attn.in_proj_qkv.weight"],
         tensors[source + "linear_attn.in_proj_z.weight"]], kind, row_ranges=qkv_gate_rows)
    emit_tensor(writer, f"blk.{bid}.ssm_norm.weight",
                tensors[source + "linear_attn.norm.weight"], kind)
    emit_tensor(writer, f"blk.{bid}.ssm_out.weight", tensors[source + "linear_attn.out_proj.weight"],
                kind, column_order=v_columns)


def _emit_ple_layer(writer: GgufWriter, tensors: dict[str, TensorSpec], source: str,
                    bid: int, kind: str) -> None:
    emit_tensor(writer, f"blk.{bid}.ple_key.weight", tensors[source + "ple.key_proj.weight"], kind)
    emit_tensor(writer, f"blk.{bid}.ple_value.weight", tensors[source + "ple.value_proj.weight"], kind)
    for name in ("norm_key", "norm_query", "norm_conv"):
        emit_tensor(writer, f"blk.{bid}.ple_{name}.weight",
                    tensors[source + f"ple.{name}.weight"], kind, adjust="add_one")
    emit_tensor(writer, f"blk.{bid}.ple_conv1d.weight",
                tensors[source + "ple.conv1d.weight"], kind, adjust="squeeze", force_f32=True)


def _emit_mtp_extras(writer: GgufWriter, tensors: dict[str, TensorSpec], bid: int, kind: str) -> None:
    emit_merge_axis1(writer, f"blk.{bid}.nextn.eh_proj.weight",
                     tensors["mtp.fc_embedding.weight"], tensors["mtp.fc_hidden.weight"], kind)
    emit_tensor(writer, f"blk.{bid}.nextn.enorm.weight",
                tensors["mtp.pre_fc_norm_embedding.weight"], kind, adjust="add_one")
    emit_tensor(writer, f"blk.{bid}.nextn.hnorm.weight",
                tensors["mtp.pre_fc_norm_hidden.weight"], kind, adjust="add_one")
    emit_tensor(writer, f"blk.{bid}.nextn.hc_head_norm.weight",
                tensors["mtp.hyper_connection_mixer.hc_norm.weight"], kind, adjust="add_one")
    emit_tensor(writer, f"blk.{bid}.nextn.hc_head_down.weight",
                tensors["mtp.hyper_connection_mixer.input_mix_weight_down.weight"], kind)
    emit_tensor(writer, f"blk.{bid}.nextn.hc_head_up.weight",
                tensors["mtp.hyper_connection_mixer.input_mix_weight_up.weight"], kind)


def _ple_shard_specs(tensors: dict[str, TensorSpec], config: dict) -> list[TensorSpec]:
    text = config["text_config"]
    ple_layers = [int(value) - 1 for value in (text.get("ple_layer_ids") or [])]
    if not ple_layers:
        return []
    layer = f"model.language_model.layers.{ple_layers[0]}.ple.ple_embedding."
    by_index: dict[int, TensorSpec] = {}
    for name, spec in tensors.items():
        if not name.startswith(layer + "ngram_embedding.shard_"):
            continue
        suffix = name[len(layer + "ngram_embedding.shard_"):]
        index = int(suffix.split(".", 1)[0])
        by_index[index] = spec
    expected = int(text["split_ngram_parts"])
    if sorted(by_index) != list(range(expected)):
        raise ConversionError(f"PLE embedding shards are {sorted(by_index)}, expected 0..{expected - 1}")
    return [by_index[index] for index in range(expected)]


def write_text_tensors(writer: GgufWriter, tensors: dict[str, TensorSpec], config: dict,
                       kind: str, mtp_count: int) -> None:
    text = config["text_config"]
    n_layer = int(text["num_hidden_layers"])
    layer_types = list(text["layer_types"])
    prefix = "model.language_model."

    emit_tensor(writer, "token_embd.weight", tensors[prefix + "embed_tokens.weight"], kind)
    emit_tensor(writer, "output.weight", tensors["lm_head.weight"], kind)
    emit_tensor(writer, "output_hc_norm.weight",
                tensors[prefix + "hyper_connection_mixer.hc_norm.weight"], kind, adjust="add_one")
    emit_tensor(writer, "output_hc_down.weight",
                tensors[prefix + "hyper_connection_mixer.input_mix_weight_down.weight"], kind)
    emit_tensor(writer, "output_hc_up.weight",
                tensors[prefix + "hyper_connection_mixer.input_mix_weight_up.weight"], kind)

    for bid in range(n_layer):
        source = f"{prefix}layers.{bid}."
        _emit_hyper_connection(writer, tensors, source, bid, "attn", kind)
        if layer_types[bid] == "linear_attention":
            _emit_linear_attention(writer, tensors, source, bid, text, kind)
        else:
            _emit_attention(writer, tensors, source, bid, text, kind)
        _emit_hyper_connection(writer, tensors, source, bid, "ffn", kind)
        _emit_mlp(writer, tensors, source, bid, text, kind)
        if bid in [int(value) - 1 for value in (text.get("ple_layer_ids") or [])]:
            _emit_ple_layer(writer, tensors, source, bid, kind)

    if mtp_count:
        mtp = text.get("mtp") or {}
        mtp_layers = int(mtp.get("num_hidden_layers", text.get("mtp_num_hidden_layers", 1)))
        if mtp_count != mtp_layers:
            raise ConversionError(f"MTP block count {mtp_count} differs from mtp.num_hidden_layers {mtp_layers}")
        for m in range(mtp_layers):
            bid = n_layer + m
            source = f"mtp.layers.{m}."
            _emit_mtp_extras(writer, tensors, bid, kind)
            _emit_hyper_connection(writer, tensors, source, bid, "attn", kind)
            _emit_attention(writer, tensors, source, bid, text, kind)
            _emit_hyper_connection(writer, tensors, source, bid, "ffn", kind)
            _emit_mlp(writer, tensors, source, bid, text, kind)

    shards = _ple_shard_specs(tensors, config)
    if shards:
        ple_layers = [int(value) - 1 for value in (text.get("ple_layer_ids") or [])]
        layer = f"{prefix}layers.{ple_layers[0]}.ple.ple_embedding."
        row_dim = int(shards[0].shape[-1])
        for spec in shards:
            if int(spec.shape[-1]) != row_dim:
                raise ConversionError(f"{spec.name}: row width {spec.shape[-1]}, expected {row_dim}")
        scale = _read_scalar(tensors[layer + "ngram_embedding.weight_scale"])
        emit_ple_table(writer, "per_layer_token_embd.weight", shards, row_dim, scale, kind)


def expected_vision_shapes(config: dict) -> dict[str, tuple[int, ...]]:
    vision = config.get("vision_config")
    if not isinstance(vision, dict):
        raise ConversionError("config.json has no vision_config; cannot export mmproj")
    hidden = int(vision["hidden_size"])
    depth = int(vision["depth"])
    ff = int(vision["intermediate_size"])
    out_hidden = int(vision["out_hidden_size"])
    patch = int(vision["patch_size"])
    temporal = int(vision["temporal_patch_size"])
    channels = int(vision.get("in_channels", 3))
    merge = int(vision["spatial_merge_size"])
    shapes: dict[str, tuple[int, ...]] = {
        "model.visual.patch_embed.proj.weight": (hidden, channels, temporal, patch, patch),
        "model.visual.patch_embed.proj.bias": (hidden,),
        "model.visual.pos_embed.weight": (int(vision.get("num_position_embeddings", 2304)), hidden),
        "model.visual.merger.norm.weight": (hidden,),
        "model.visual.merger.norm.bias": (hidden,),
        "model.visual.merger.linear_fc1.weight": (merge * merge * hidden, merge * merge * hidden),
        "model.visual.merger.linear_fc1.bias": (merge * merge * hidden,),
        "model.visual.merger.linear_fc2.weight": (out_hidden, merge * merge * hidden),
        "model.visual.merger.linear_fc2.bias": (out_hidden,),
    }
    for index in range(depth):
        base = f"model.visual.blocks.{index}."
        shapes[base + "norm1.weight"] = (hidden,)
        shapes[base + "norm1.bias"] = (hidden,)
        shapes[base + "norm2.weight"] = (hidden,)
        shapes[base + "norm2.bias"] = (hidden,)
        shapes[base + "attn.qkv.weight"] = (3 * hidden, hidden)
        shapes[base + "attn.qkv.bias"] = (3 * hidden,)
        shapes[base + "attn.proj.weight"] = (hidden, hidden)
        shapes[base + "attn.proj.bias"] = (hidden,)
        shapes[base + "mlp.linear_fc1.weight"] = (ff, hidden)
        shapes[base + "mlp.linear_fc1.bias"] = (ff,)
        shapes[base + "mlp.linear_fc2.weight"] = (hidden, ff)
        shapes[base + "mlp.linear_fc2.bias"] = (hidden,)
    return shapes


def write_mmproj_metadata(writer: GgufWriter, root: Path, config: dict, kind: str) -> None:
    vision = config["vision_config"]
    hidden = int(vision["hidden_size"])
    depth = int(vision["depth"])
    patch = int(vision["patch_size"])
    merge = int(vision["spatial_merge_size"])
    num_pos = int(vision.get("num_position_embeddings", 2304))
    image_size = int(vision.get("image_size") or (int(num_pos ** 0.5) * patch))
    preprocessor_path = root / "preprocessor_config.json"
    preprocessor = _json(preprocessor_path) if preprocessor_path.is_file() else {}
    image_mean = preprocessor.get("image_mean", [0.5, 0.5, 0.5])
    image_std = preprocessor.get("image_std", [0.5, 0.5, 0.5])

    writer.add_meta("general.architecture", "clip")
    writer.add_meta("general.type", "mmproj")
    writer.add_meta("general.name", str(config.get("_name_or_path") or root.name))
    writer.add_meta("general.file_type", FILE_TYPES[kind])
    writer.add_meta("general.quantization_version", 2)
    writer.add_meta("clip.has_vision_encoder", True)
    writer.add_meta("clip.projector_type", "qwen3vl_merger")
    writer.add_meta("clip.use_gelu", True)
    writer.add_meta("clip.vision.projection_dim", int(vision["out_hidden_size"]))
    writer.add_meta("clip.vision.image_size", image_size)
    writer.add_meta("clip.vision.patch_size", patch)
    writer.add_meta("clip.vision.embedding_length", hidden)
    writer.add_meta("clip.vision.feed_forward_length", int(vision["intermediate_size"]))
    writer.add_meta("clip.vision.block_count", depth)
    writer.add_meta("clip.vision.attention.head_count", int(vision["num_heads"]))
    writer.add_meta("clip.vision.spatial_merge_size", merge)
    writer.add_meta("clip.vision.attention.layer_norm_epsilon",
                    float(config.get("text_config", {}).get("rms_norm_eps", 1e-6)))
    _add_float_array(writer, "clip.vision.image_mean", image_mean)
    _add_float_array(writer, "clip.vision.image_std", image_std)
    writer.add_meta("clip.vision.is_deepstack_layers",
                    [False] * depth)

    writer.metadata = [(key, model_metadata_value(value)) for key, value in writer.metadata]


def _emit_value(writer: GgufWriter, name: str, values: np.ndarray, kind: str,
                *, force_f32: bool = False) -> None:
    shape = tuple(int(dim) for dim in values.shape)
    target = _target_for(kind, shape[-1], force_f32=force_f32 or len(shape) == 1)
    _emit_shape(writer, name, shape, target, (_encode(values.reshape(-1, shape[-1]), target),))


def write_mmproj_tensors(writer: GgufWriter, tensors: dict[str, TensorSpec], config: dict,
                         kind: str) -> None:
    vision = config["vision_config"]
    depth = int(vision["depth"])
    for index in range(depth):
        base = f"model.visual.blocks.{index}."
        target = f"v.blk.{index}."
        mapping = {
            "norm1.weight": "ln1.weight", "norm1.bias": "ln1.bias",
            "norm2.weight": "ln2.weight", "norm2.bias": "ln2.bias",
            "attn.qkv.weight": "attn_qkv.weight", "attn.qkv.bias": "attn_qkv.bias",
            "attn.proj.weight": "attn_out.weight", "attn.proj.bias": "attn_out.bias",
            "mlp.linear_fc1.weight": "ffn_up.weight", "mlp.linear_fc1.bias": "ffn_up.bias",
            "mlp.linear_fc2.weight": "ffn_down.weight", "mlp.linear_fc2.bias": "ffn_down.bias",
        }
        for source_suffix, output_suffix in mapping.items():
            emit_tensor(writer, target + output_suffix, tensors[base + source_suffix], kind)

    emit_tensor(writer, "v.post_ln.weight", tensors["model.visual.merger.norm.weight"], kind)
    emit_tensor(writer, "v.post_ln.bias", tensors["model.visual.merger.norm.bias"], kind)
    emit_tensor(writer, "mm.0.weight", tensors["model.visual.merger.linear_fc1.weight"], kind)
    emit_tensor(writer, "mm.0.bias", tensors["model.visual.merger.linear_fc1.bias"], kind)
    emit_tensor(writer, "mm.2.weight", tensors["model.visual.merger.linear_fc2.weight"], kind)
    emit_tensor(writer, "mm.2.bias", tensors["model.visual.merger.linear_fc2.bias"], kind)
    emit_tensor(writer, "v.position_embd.weight",
                tensors["model.visual.pos_embed.weight"], kind, force_f32=True)
    emit_tensor(writer, "v.patch_embd.bias",
                tensors["model.visual.patch_embed.proj.bias"], kind)

    patch_spec = tensors["model.visual.patch_embed.proj.weight"]
    patch_values = _decode_float(_read_raw(patch_spec), patch_spec.dtype,
                                 math.prod(patch_spec.shape[:-1]), int(patch_spec.shape[-1]))
    patch_values = patch_values.reshape(patch_spec.shape)
    if int(patch_spec.shape[2]) != 2:
        raise ConversionError("current Qwen3-VL patch embedding expects temporal_patch_size 2")
    first = np.ascontiguousarray(patch_values[:, :, 0, :, :])
    second = np.ascontiguousarray(patch_values[:, :, 1, :, :])
    _emit_value(writer, "v.patch_embd.weight", first, kind)
    _emit_value(writer, "v.patch_embd.weight.1", second, kind)


def validate_vision_inventory(tensors: dict[str, TensorSpec], config: dict) -> None:
    expected = expected_vision_shapes(config)
    missing = sorted(name for name in expected if name not in tensors)
    if missing:
        raise ConversionError(f"missing {len(missing)} vision tensors, first: {missing[:8]}")
    unknown = sorted(name for name in tensors if name.startswith("model.visual.") and name not in expected)
    if unknown:
        raise ConversionError(f"unknown vision tensors: {unknown[:8]}")
    for name, shape in expected.items():
        spec = tensors[name]
        if spec.shape != shape:
            raise ConversionError(f"{name}: shape {spec.shape}, expected {shape}")


def convert_mmproj(root: str | Path, output: str | Path, kind: str = "f16") -> None:
    root, output = Path(root), Path(output)
    if kind not in ("f32", "f16", "bf16"):
        raise ConversionError(f"unsupported mmproj format: {kind}")
    config, _text = load_config(root)
    tensors, _shards, _manifest = open_checkpoint(root)
    validate_vision_inventory(tensors, config)
    if output.exists():
        raise FileExistsError(output)
    partial = output.with_name(output.name + ".partial")
    if partial.exists():
        raise FileExistsError(partial)
    writer = GgufWriter(partial)
    write_mmproj_metadata(writer, root, config, kind)
    write_mmproj_tensors(writer, tensors, config, kind)
    partial.touch(exist_ok=False)
    try:
        writer.write()
        output.hardlink_to(partial)
    finally:
        partial.unlink(missing_ok=True)
    print(f"{output}: {len(writer.tensors)} vision tensors ({kind})")


def convert(root: str | Path, output: str | Path, kind: str = "bf16", *,
            no_mtp: bool = False) -> None:
    root, output = Path(root), Path(output)
    if kind not in FORMATS:
        raise ConversionError(f"unsupported qwen4exp weight format: {kind}")
    config, text = load_config(root)
    tokenizer = read_tokenizer(root, config)
    tensors, _shards, manifest = open_checkpoint(root)
    validate_inventory(tensors, config)
    ple_constants = _read_ple_constants(tensors, config)
    shards = _ple_shard_specs(tensors, config)
    ple_row_dim = int(shards[0].shape[-1]) if shards else None
    mtp_layers = int(text.get("mtp_num_hidden_layers", 0))
    mtp_count = 0 if no_mtp else mtp_layers
    if output.exists():
        raise FileExistsError(output)
    partial = output.with_name(output.name + ".partial")
    if partial.exists():
        raise FileExistsError(partial)

    writer = GgufWriter(partial)
    write_text_metadata(writer, root, config, kind, tokenizer, ple_constants,
                        ple_row_dim, mtp_count, manifest)
    write_text_tensors(writer, tensors, config, kind, mtp_count)
    partial.touch(exist_ok=False)
    try:
        writer.write()
        output.hardlink_to(partial)
    finally:
        partial.unlink(missing_ok=True)
    print(f"{output}: {len(writer.tensors)} tensors, block_count={int(text['num_hidden_layers']) + mtp_count}, "
          f"format={kind}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="directory containing config.json and safetensors")
    parser.add_argument("output", type=Path, help="destination text GGUF")
    parser.add_argument("--type", choices=FORMATS, default="bf16")
    parser.add_argument("--mmproj", type=Path, default=None,
                        help="optional destination for the Qwen3-VL mmproj GGUF")
    parser.add_argument("--mmproj-type", choices=("f32", "f16", "bf16"), default="f16")
    parser.add_argument("--no-mtp", action="store_true", help="omit the MTP block")
    args = parser.parse_args()
    convert(args.model, args.output, args.type, no_mtp=args.no_mtp)
    if args.mmproj is not None:
        convert_mmproj(args.model, args.mmproj, args.mmproj_type)


if __name__ == "__main__":
    main()
