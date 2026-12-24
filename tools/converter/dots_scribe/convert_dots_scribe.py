"""Export ``dots.scribe-mini`` (a Qwen3-ASR-1.7B fine-tune) to a GGUF pair.

The checkpoint is a ``Qwen3ASRForConditionalGeneration``: a Qwen3 text tower
(``thinker.model.*`` -- the ``qwen3vl`` GGUF architecture) plus a
Whisper-style audio tower (``thinker.audio_tower.*`` -- the ``clip`` /
``qwen3a`` mmproj).  Upstream ships BF16 weights only, so this converter
writes:

* ``dots.scribe-mini-<quant>.gguf`` -- the text tower;
* ``dots.scribe-mini-mmproj-<quant>.gguf`` -- the audio tower.

The names, the metadata and the byte layouts follow the GGUF that the
0.6B member of the same family ships with (``ggml-org/Qwen3-ASR-0.6B-GGUF``),
because that is the dialect the engine's audio path reads.

Two details are not obvious from the checkpoint and are worth stating:

* The audio tower's **position table is not a parameter**.  Upstream builds
  it with ``SinusoidsPositionEmbedding``, a non-persistent buffer, so it is
  absent from the safetensors.  This converter computes the same table in
  float32 and stores it as ``a.position_embd.weight``.  (llama.cpp computes
  the same table, but rounds it through float16 on the way in; the float32
  values here are the ones the upstream adds to its own activations.)
* The convolutions keep torch's ``[oc, ic, ky, kx]`` **byte order**, which
  is what the engine's audio path reads; only the dims attribute uses the
  ``[kH, kW, ic, oc]`` convention.  See ``docs/develop/QWEN3_ASR.md``.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from tools.converter.utils.gguf import (
    GGML_BF16,
    GGML_F16,
    GGML_F32,
    GGML_Q8_0,
    GgufWriter,
    Tensor,
    bf16_to_f16,
    bf16_to_f32,
    gguf_dims,
    model_metadata_value,
    open_safetensors,
    quantize_q8_0,
)

# --------------------------------------------------------------------------- #
# The contract
# --------------------------------------------------------------------------- #

#: The audio tower's position table length (``max_source_positions``).
POSITION_COUNT = 1500

#: The sinusoid table's maximum timescale (upstream's default).
MAX_TIMESCALE = 10000.0

#: GGUF file type codes.
_FILE_TYPE = {"bf16": 32, "q8_0": 7}

_QUANT_SUFFIX = {"bf16": "BF16", "q8_0": "Q8_0"}

#: ``thinker.model.layers.N.<source>`` -> ``blk.N.<target>``.  The third
#: field says how the tensor is stored: ``weight`` keeps the checkpoint's
#: quantization, ``norm`` is always float32 (the engine reads the norms and
#: the biases as float32).
_TEXT_LAYER_TENSORS = (
    ("self_attn.q_proj.weight", "attn_q.weight", "weight"),
    ("self_attn.k_proj.weight", "attn_k.weight", "weight"),
    ("self_attn.v_proj.weight", "attn_v.weight", "weight"),
    ("self_attn.o_proj.weight", "attn_output.weight", "weight"),
    ("self_attn.q_norm.weight", "attn_q_norm.weight", "norm"),
    ("self_attn.k_norm.weight", "attn_k_norm.weight", "norm"),
    ("mlp.gate_proj.weight", "ffn_gate.weight", "weight"),
    ("mlp.up_proj.weight", "ffn_up.weight", "weight"),
    ("mlp.down_proj.weight", "ffn_down.weight", "weight"),
    ("input_layernorm.weight", "attn_norm.weight", "norm"),
    ("post_attention_layernorm.weight", "ffn_norm.weight", "norm"),
)

#: ``thinker.audio_tower.layers.N.<source>`` -> ``a.blk.N.<target>``.
_AUDIO_LAYER_TENSORS = (
    ("self_attn.q_proj.weight", "attn_q.weight", "weight"),
    ("self_attn.k_proj.weight", "attn_k.weight", "weight"),
    ("self_attn.v_proj.weight", "attn_v.weight", "weight"),
    ("self_attn.out_proj.weight", "attn_out.weight", "weight"),
    ("self_attn.q_proj.bias", "attn_q.bias", "norm"),
    ("self_attn.k_proj.bias", "attn_k.bias", "norm"),
    ("self_attn.v_proj.bias", "attn_v.bias", "norm"),
    ("self_attn.out_proj.bias", "attn_out.bias", "norm"),
    ("self_attn_layer_norm.weight", "ln1.weight", "norm"),
    ("self_attn_layer_norm.bias", "ln1.bias", "norm"),
    ("final_layer_norm.weight", "ln2.weight", "norm"),
    ("final_layer_norm.bias", "ln2.bias", "norm"),
    ("fc1.weight", "ffn_up.weight", "weight"),
    ("fc1.bias", "ffn_up.bias", "norm"),
    ("fc2.weight", "ffn_down.weight", "weight"),
    ("fc2.bias", "ffn_down.bias", "norm"),
)

#: The audio tower's own tensors: ``thinker.audio_tower.<source>`` ->
#: ``<target>``.  The convolutions are handled separately (they need the
#: ``[kH, kW, ic, oc]`` dims and the ``[1, 1, oc]`` bias shape).
_AUDIO_TENSORS = (
    # `conv_out` is a projection, but the engine's audio path reads it with
    # the float16 contract (llama.cpp forces every ".conv" tensor to F16).
    ("conv_out.weight", "a.conv_out.weight", "f16"),
    ("ln_post.weight", "a.post_ln.weight", "norm"),
    ("ln_post.bias", "a.post_ln.bias", "norm"),
    ("proj1.weight", "mm.a.mlp.1.weight", "weight"),
    ("proj1.bias", "mm.a.mlp.1.bias", "norm"),
    ("proj2.weight", "mm.a.mlp.2.weight", "weight"),
    ("proj2.bias", "mm.a.mlp.2.bias", "norm"),
)

#: The convolutions: ``thinker.audio_tower.conv2dN`` -> ``a.conv2d.N``.
_AUDIO_CONVS = ((1, "conv2d1"), (2, "conv2d2"), (3, "conv2d3"))


class ContractError(ValueError):
    """The checkpoint does not match the contract this converter implements."""


# --------------------------------------------------------------------------- #
# The position table
# --------------------------------------------------------------------------- #


def position_table(channels: int, length: int = POSITION_COUNT) -> np.ndarray:
    """Upstream's ``SinusoidsPositionEmbedding`` in float32.

    Upstream computes ``cat([sin(scaled_time), cos(scaled_time)])`` with
    ``inv_timescales = exp(-log(10000) / (channels // 2 - 1) * arange(channels
    // 2))`` and adds the first ``time_steps`` rows to the convolution
    output.  The table is not a parameter, so the converter has to build it.
    """
    if channels % 2 != 0:
        raise ContractError(f"position table needs an even channel count, got {channels}")
    log_increment = np.log(MAX_TIMESCALE) / (channels // 2 - 1)
    inv_timescales = np.exp(
        -log_increment * np.arange(channels // 2, dtype=np.float32)
    ).astype(np.float32)
    scaled_time = (
        np.arange(length, dtype=np.float32)[:, None] * inv_timescales[None, :]
    ).astype(np.float32)
    return np.concatenate(
        [np.sin(scaled_time), np.cos(scaled_time)], axis=1
    ).astype(np.float32)


# --------------------------------------------------------------------------- #
# The tokenizer
# --------------------------------------------------------------------------- #

#: GGUF token types.
_TOKEN_NORMAL = 1
_TOKEN_CONTROL = 3
_TOKEN_USER_DEFINED = 4
_TOKEN_UNUSED = 5


def tokenizer_tables(tokenizer_json: dict, vocab_size: int) -> tuple[list[str], list[int], list[str]]:
    """The GGUF tokenizer tables for a BPE checkpoint.

    The checkpoint's ``tokenizer.json`` carries the vocabulary, the merges
    and the added tokens (with the ``special`` flag that decides between
    ``CONTROL`` and ``USER_DEFINED``).  Ids the vocabulary does not define
    are padded with ``[PAD<id>]`` placeholders, the way llama.cpp does, so
    that the table lines up with the ``lm_head``'s rows.
    """
    model = tokenizer_json["model"]
    if model.get("type") != "BPE":
        raise ContractError(f"unsupported tokenizer model {model.get('type')!r}")
    vocab: dict[str, int] = model["vocab"]
    tokens: list[str] = [""] * vocab_size
    types: list[int] = [_TOKEN_UNUSED] * vocab_size
    for token, token_id in vocab.items():
        tokens[int(token_id)] = token
        types[int(token_id)] = _TOKEN_NORMAL
    for entry in tokenizer_json.get("added_tokens", []):
        token_id = int(entry["id"])
        if token_id >= vocab_size:
            raise ContractError(f"added token {token_id} is outside the vocabulary")
        tokens[token_id] = entry["content"]
        types[token_id] = _TOKEN_CONTROL if entry.get("special") else _TOKEN_USER_DEFINED
    for token_id, token in enumerate(tokens):
        if token == "":
            tokens[token_id] = f"[PAD{token_id}]"
    merges = [" ".join(pair) for pair in model["merges"]]
    return tokens, types, merges


# --------------------------------------------------------------------------- #
# Tensor emission
# --------------------------------------------------------------------------- #


def _bf16_values(tensor: Tensor) -> np.ndarray:
    if tensor.dtype != "BF16":
        raise ContractError(f"{tensor.name}: expected BF16, got {tensor.dtype}")
    return np.frombuffer(bf16_to_f32(tensor.raw), dtype="<f4")


def _emit_weight(
    gguf: GgufWriter, name: str, tensor: Tensor, quant: str, *, force_f16: bool = False
) -> None:
    """Write a weight in the requested quantization.

    ``force_f16`` is for the convolutions: the engine's audio path reads
    those as float16, and a BF16 -> F16 conversion is exact (float16 has the
    wider exponent range and the narrower mantissa, so every BF16 weight
    survives it).
    """
    if force_f16:
        if tensor.dtype != "BF16":
            raise ContractError(f"{name}: expected BF16, got {tensor.dtype}")
        gguf.add_tensor(name, GGML_F16, gguf_dims(tensor.shape), bf16_to_f16(tensor.raw))
        return
    if quant == "bf16":
        gguf.add_tensor(name, GGML_BF16, gguf_dims(tensor.shape), tensor.raw)
        return
    if quant == "q8_0":
        gguf.add_tensor(name, GGML_Q8_0, gguf_dims(tensor.shape), quantize_q8_0(_bf16_values(tensor)))
        return
    raise ContractError(f"unsupported quantization {quant!r}")


def _emit_norm(gguf: GgufWriter, name: str, tensor: Tensor) -> None:
    """Write a norm weight or a bias as float32 (the engine expects F32)."""
    if tensor.dtype == "BF16":
        raw = bf16_to_f32(tensor.raw)
    elif tensor.dtype == "F32":
        raw = tensor.raw
    else:
        raise ContractError(f"{name}: expected BF16 or F32, got {tensor.dtype}")
    gguf.add_tensor(name, GGML_F32, gguf_dims(tensor.shape), raw)


def _emit_conv_bias(gguf: GgufWriter, name: str, tensor: Tensor, channels: int) -> None:
    """Write a convolution bias in the ``[1, 1, oc]`` shape.

    Torch keeps a convolution's bias as a flat ``[oc]`` vector; the GGUF
    dialect stores it with the convolution's dims, so the flat vector gets
    the two leading ones.
    """
    if tensor.dtype == "BF16":
        raw = bf16_to_f32(tensor.raw)
    elif tensor.dtype == "F32":
        raw = tensor.raw
    else:
        raise ContractError(f"{name}: expected BF16 or F32, got {tensor.dtype}")
    gguf.add_tensor(name, GGML_F32, (1, 1, channels), raw)


# --------------------------------------------------------------------------- #
# The text tower
# --------------------------------------------------------------------------- #


def write_text_gguf(
    path: Path,
    model_dir: Path,
    weights,
    text_config: dict,
    quant: str,
) -> None:
    gguf = GgufWriter(path)
    n_layer = int(text_config["num_hidden_layers"])
    n_embd = int(text_config["hidden_size"])
    n_head = int(text_config["num_attention_heads"])
    n_head_kv = int(text_config["num_key_value_heads"])
    n_ff = int(text_config["intermediate_size"])
    head_dim = int(text_config.get("head_dim") or n_embd // n_head)
    n_ctx = int(text_config["max_position_embeddings"])
    rope = text_config.get("rope_parameters") or {}
    sections = list(rope.get("mrope_section") or [24, 20, 20])
    if sections != [24, 20, 20]:
        raise ContractError(f"unsupported mrope sections {sections}")
    vocab_size = int(text_config["vocab_size"])

    gguf.add_meta("general.architecture", model_metadata_value("qwen3vl"))
    gguf.add_meta("general.type", model_metadata_value("model"))
    gguf.add_meta("general.name", model_metadata_value("dots.scribe-mini"))
    gguf.add_meta("general.size_label", model_metadata_value("1.7B"))
    gguf.add_meta("general.license", model_metadata_value("apache-2.0"))
    gguf.add_meta("general.tags", model_metadata_value(["automatic-speech-recognition", "speaker-attribution"]))
    gguf.add_meta("general.file_type", model_metadata_value(_FILE_TYPE[quant]))
    gguf.add_meta("general.quantization_version", model_metadata_value(2))
    # The upstream decodes greedily; the value only records that.
    gguf.add_meta("general.sampling.temp", model_metadata_value(1e-6))
    gguf.add_meta("qwen3vl.block_count", model_metadata_value(n_layer))
    gguf.add_meta("qwen3vl.context_length", model_metadata_value(n_ctx))
    gguf.add_meta("qwen3vl.embedding_length", model_metadata_value(n_embd))
    gguf.add_meta("qwen3vl.feed_forward_length", model_metadata_value(n_ff))
    gguf.add_meta("qwen3vl.attention.head_count", model_metadata_value(n_head))
    gguf.add_meta("qwen3vl.attention.head_count_kv", model_metadata_value(n_head_kv))
    gguf.add_meta("qwen3vl.attention.key_length", model_metadata_value(head_dim))
    gguf.add_meta("qwen3vl.attention.value_length", model_metadata_value(head_dim))
    gguf.add_meta("qwen3vl.attention.layer_norm_rms_epsilon", model_metadata_value(float(text_config["rms_norm_eps"])))
    gguf.add_meta("qwen3vl.rope.freq_base", model_metadata_value(float(rope.get("rope_theta", 1_000_000.0))))
    gguf.add_meta("qwen3vl.rope.dimension_sections", model_metadata_value(sections + [0]))
    gguf.add_meta("qwen3vl.n_deepstack_layers", model_metadata_value(0))
    # The marker the engine's dispatcher looks for: the 0.6B member of the
    # family shares this architecture and the `qwen3a` projector, so the
    # shapes alone cannot tell the two apart.
    gguf.add_meta("dots_scribe.protocol", model_metadata_value("tm2s"))

    tokenizer_json = json.loads((model_dir / "tokenizer.json").read_text(encoding="utf-8"))
    tokens, types, merges = tokenizer_tables(tokenizer_json, vocab_size)
    gguf.add_meta("tokenizer.ggml.model", model_metadata_value("gpt2"))
    gguf.add_meta("tokenizer.ggml.pre", model_metadata_value("qwen2"))
    gguf.add_meta("tokenizer.ggml.tokens", model_metadata_value(tokens))
    gguf.add_meta("tokenizer.ggml.token_type", model_metadata_value(types))
    gguf.add_meta("tokenizer.ggml.merges", model_metadata_value(merges))
    gguf.add_meta("tokenizer.ggml.add_bos_token", model_metadata_value(False))
    gguf.add_meta("tokenizer.ggml.add_eos_token", model_metadata_value(False))
    # The upstream's chat template: the system prompt, the audio span and
    # the assistant turn.  The ASR route builds its own prompt; this is the
    # template the generic text route uses.
    chat_template = json.loads((model_dir / "chat_template.json").read_text(encoding="utf-8"))
    gguf.add_meta("tokenizer.chat_template", model_metadata_value(chat_template["chat_template"]))
    tokenizer_config = json.loads(
        (model_dir / "tokenizer_config.json").read_text(encoding="utf-8")
    )
    added = tokenizer_config.get("added_tokens_decoder") or {}
    eos_id = int(tokenizer_config.get("eos_token_id") or 151645)
    if isinstance(eos_id, str):
        for candidate_id, entry in added.items():
            if entry.get("content") == eos_id:
                eos_id = int(candidate_id)
                break
    gguf.add_meta("tokenizer.ggml.bos_token_id", model_metadata_value(eos_id))
    gguf.add_meta("tokenizer.ggml.eos_token_id", model_metadata_value(eos_id))

    embed = weights.get("thinker.model.embed_tokens.weight")
    if embed is None:
        raise ContractError("missing thinker.model.embed_tokens.weight")
    _emit_weight(gguf, "token_embd.weight", embed, quant)
    lm_head = weights.get("thinker.lm_head.weight")
    if lm_head is None:
        raise ContractError("missing thinker.lm_head.weight")
    _emit_weight(gguf, "output.weight", lm_head, quant)
    _emit_norm(gguf, "output_norm.weight", weights.get("thinker.model.norm.weight"))

    for layer in range(n_layer):
        source = f"thinker.model.layers.{layer}."
        target = f"blk.{layer}."
        for src, dst, kind in _TEXT_LAYER_TENSORS:
            tensor = weights.get(source + src)
            if tensor is None:
                raise ContractError(f"missing {source}{src}")
            if kind == "norm":
                _emit_norm(gguf, target + dst, tensor)
            else:
                _emit_weight(gguf, target + dst, tensor, quant)

    gguf.write()


# --------------------------------------------------------------------------- #
# The audio tower
# --------------------------------------------------------------------------- #


def write_mmproj_gguf(
    path: Path, weights, audio_config: dict, quant: str
) -> None:
    gguf = GgufWriter(path)
    hidden = int(audio_config["d_model"])
    ffn = int(audio_config["encoder_ffn_dim"])
    layers = int(audio_config["encoder_layers"])
    heads = int(audio_config["encoder_attention_heads"])
    mel_bins = int(audio_config["num_mel_bins"])
    projection = int(audio_config["output_dim"])
    downsample = int(audio_config["downsample_hidden_size"])

    gguf.add_meta("general.architecture", model_metadata_value("clip"))
    gguf.add_meta("general.type", model_metadata_value("mmproj"))
    gguf.add_meta("general.name", model_metadata_value("dots.scribe-mini"))
    gguf.add_meta("general.size_label", model_metadata_value("1.7B"))
    gguf.add_meta("general.license", model_metadata_value("apache-2.0"))
    gguf.add_meta("general.tags", model_metadata_value(["automatic-speech-recognition", "speaker-attribution"]))
    gguf.add_meta("general.file_type", model_metadata_value(_FILE_TYPE[quant]))
    gguf.add_meta("general.quantization_version", model_metadata_value(2))
    gguf.add_meta("clip.has_audio_encoder", model_metadata_value(True))
    gguf.add_meta("clip.audio.projector_type", model_metadata_value("qwen3a"))
    gguf.add_meta("clip.audio.projection_dim", model_metadata_value(projection))
    gguf.add_meta("clip.audio.embedding_length", model_metadata_value(hidden))
    gguf.add_meta("clip.audio.feed_forward_length", model_metadata_value(ffn))
    gguf.add_meta("clip.audio.block_count", model_metadata_value(layers))
    gguf.add_meta("clip.audio.attention.head_count", model_metadata_value(heads))
    gguf.add_meta("clip.audio.num_mel_bins", model_metadata_value(mel_bins))
    gguf.add_meta(
        "clip.audio.attention.layer_norm_epsilon",
        model_metadata_value(float(audio_config.get("layer_norm_eps", 1e-5))),
    )

    # The position table: upstream's sinusoid, in float32.
    table = position_table(hidden)
    gguf.add_tensor(
        "a.position_embd.weight",
        GGML_F32,
        (hidden, table.shape[0]),
        table.tobytes(),
    )

    # The convolutions: torch's [oc, ic, ky, kx] bytes, the [kH, kW, ic, oc]
    # dims, and the bias in the [1, 1, oc] shape the engine expects.
    for index, source_name in _AUDIO_CONVS:
        weight = weights.get(f"thinker.audio_tower.{source_name}.weight")
        bias = weights.get(f"thinker.audio_tower.{source_name}.bias")
        if weight is None or bias is None:
            raise ContractError(f"missing thinker.audio_tower.{source_name}")
        _emit_weight(gguf, f"a.conv2d.{index}.weight", weight, quant, force_f16=True)
        _emit_conv_bias(gguf, f"a.conv2d.{index}.bias", bias, downsample)

    for source, target, kind in _AUDIO_TENSORS:
        tensor = weights.get(f"thinker.audio_tower.{source}")
        if tensor is None:
            raise ContractError(f"missing thinker.audio_tower.{source}")
        if kind == "norm":
            _emit_norm(gguf, target, tensor)
        elif kind == "f16":
            _emit_weight(gguf, target, tensor, quant, force_f16=True)
        else:
            _emit_weight(gguf, target, tensor, quant)

    for layer in range(layers):
        source = f"thinker.audio_tower.layers.{layer}."
        target = f"a.blk.{layer}."
        for src, dst, kind in _AUDIO_LAYER_TENSORS:
            tensor = weights.get(source + src)
            if tensor is None:
                raise ContractError(f"missing {source}{src}")
            if kind == "norm":
                _emit_norm(gguf, target + dst, tensor)
            else:
                _emit_weight(gguf, target + dst, tensor, quant)

    gguf.write()


# --------------------------------------------------------------------------- #
# The entry point
# --------------------------------------------------------------------------- #


def output_paths(out_dir: Path, quant: str) -> tuple[Path, Path]:
    suffix = _QUANT_SUFFIX[quant]
    return (
        out_dir / f"dots.scribe-mini-{suffix}.gguf",
        out_dir / f"dots.scribe-mini-mmproj-{suffix}.gguf",
    )


def export_model(
    model_dir: Path, out_dir: Path, quant: str = "bf16", overwrite: bool = False
) -> tuple[Path, Path]:
    model_dir = Path(model_dir).resolve()
    out_dir = Path(out_dir).resolve()
    if quant not in _FILE_TYPE:
        raise ContractError(f"unsupported quantization {quant!r}")
    for required in ("config.json", "model.safetensors", "tokenizer.json"):
        if not (model_dir / required).is_file():
            raise ContractError(f"missing {required} in {model_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    text_path, mmproj_path = output_paths(out_dir, quant)
    if not overwrite and (text_path.exists() or mmproj_path.exists()):
        existing = text_path if text_path.exists() else mmproj_path
        raise FileExistsError(f"output already exists: {existing}")

    config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    thinker = config.get("thinker_config") or config
    audio_config = thinker["audio_config"]
    text_config = thinker["text_config"]

    print(f"exporting dots.scribe-mini quant={quant} from {model_dir}")
    weights = open_safetensors(model_dir / "model.safetensors")
    write_text_gguf(text_path, model_dir, weights, text_config, quant)
    write_mmproj_gguf(mmproj_path, weights, audio_config, quant)
    print(f"wrote {text_path}")
    print(f"wrote {mmproj_path}")
    return text_path, mmproj_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "model_dir",
        type=str,
        help="the checkpoint directory (models/dots.scribe-mini)",
    )
    parser.add_argument(
        "--quant", default="bf16", choices=("bf16", "q8_0"),
        help="bf16 keeps the checkpoint's numbers exactly; q8_0 halves the size",
    )
    parser.add_argument(
        "--out-dir", default=None, help="output directory (default: the model directory)"
    )
    parser.add_argument("--overwrite", action="store_true", help="replace existing output files")
    args = parser.parse_args()
    model_dir = Path(args.model_dir).resolve()
    out_dir = Path(args.out_dir).resolve() if args.out_dir else model_dir / "gguf"
    export_model(model_dir, out_dir, args.quant, args.overwrite)


if __name__ == "__main__":
    main()
