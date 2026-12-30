"""Convert Fermion Research Neutrino-2 FV51MAC1 weights to standard GGUF."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
import time
from pathlib import Path

import numpy as np

from tools.converter.neutrino2 import fv51
from tools.converter.utils.gguf import (
    GGML_BF16,
    GGML_F16,
    GGML_F32,
    GGML_Q4K,
    GGML_Q8_0,
    GgufWriter,
    f32_to_bf16,
    model_metadata_value,
    quantize_q8_0,
)
from tools.converter.utils.kquants import quantize_k


ARCH = "inkling2_loop"
FILE_TYPES = {"f32": 0, "f16": 1, "q8_0": 7, "q4_k": 14, "bf16": 32}
FORMAT_TYPES = {
    "f32": GGML_F32,
    "f16": GGML_F16,
    "bf16": GGML_BF16,
    "q8_0": GGML_Q8_0,
    "q4_k": GGML_Q4K,
}

ACTIVE_VOCAB = 200058
PADDED_VOCAB = 201024
WIDTH = 2304
EXPERTS = 128
LAYERS = 24
LOOP_START = 6
LOOP_END = 18
SIZE_LABEL = "26.4B"


def _meta(key: str, value: object) -> tuple[str, object]:
    return key, model_metadata_value(value)


def _tokenizer_metadata(model_dir: Path, eos_id: int) -> dict[str, object]:
    tokenizer_path = model_dir / "tokenizer.json"
    template_path = model_dir / "chat_template.jinja"
    if not tokenizer_path.is_file() or not template_path.is_file():
        raise FileNotFoundError(
            f"{model_dir} must contain tokenizer.json and chat_template.jinja"
        )
    raw = json.loads(tokenizer_path.read_text(encoding="utf-8"))
    vocab = raw["model"]["vocab"]
    added = raw.get("added_tokens", [])
    max_id = max(
        max(int(value) for value in vocab.values()),
        max((int(token["id"]) for token in added), default=-1),
    )
    if max_id + 1 != ACTIVE_VOCAB:
        raise ValueError(f"tokenizer vocabulary size {max_id + 1} != {ACTIVE_VOCAB}")
    tokens = [""] * ACTIVE_VOCAB
    token_types = [1] * ACTIVE_VOCAB
    for token, index in vocab.items():
        tokens[int(index)] = token
    for token in added:
        index = int(token["id"])
        tokens[index] = token["content"]
        token_types[index] = 3 if token.get("special", False) else 4
    merges = [
        " ".join(item) if isinstance(item, list) else str(item)
        for item in raw["model"].get("merges", [])
    ]
    template = template_path.read_text(encoding="utf-8")
    return {
        "tokenizer.ggml.model": "gpt2",
        "tokenizer.ggml.pre": "inkling2",
        "tokenizer.ggml.tokens": tokens,
        "tokenizer.ggml.token_type": token_types,
        "tokenizer.ggml.merges": merges,
        "tokenizer.ggml.eos_token_id": eos_id,
        "tokenizer.ggml.eot_token_id": eos_id,
        "tokenizer.ggml.padding_token_id": 199999,
        "tokenizer.ggml.add_bos_token": False,
        "tokenizer.ggml.add_eos_token": False,
        "tokenizer.ggml.clean_spaces": False,
        "tokenizer.chat_template": template,
    }


def metadata_entries(
    text: dict,
    config: dict,
    model_dir: Path,
    target_format: str,
) -> list[tuple[str, object]]:
    eos_id = int(config.get("eos_token_id", text.get("eos_token_id", 200006)))
    metadata = [
        ("general.architecture", ARCH),
        ("general.type", "model"),
        ("general.name", "Neutrino-2"),
        ("general.basename", "Neutrino-2"),
        ("general.size_label", SIZE_LABEL),
        ("general.file_type", FILE_TYPES[target_format]),
        ("general.quantization_version", 2),
        ("general.sampling.temp", 1.0),
        ("general.sampling.top_k", 50),
        ("general.sampling.top_p", 1.0),
        ("general.sampling.min_p", 0.0),
        ("general.license", "Fermion Community License 1.1"),
        (
            "general.license.link",
            "https://modelscope.cn/models/FermionResearch/Neutrino-2",
        ),
        (
            "general.source.url",
            "https://modelscope.cn/models/FermionResearch/Neutrino-2",
        ),
        (f"{ARCH}.block_count", int(text["num_hidden_layers"])),
        (f"{ARCH}.context_length", int(config.get("max_position_embeddings", 131072))),
        (f"{ARCH}.embedding_length", int(text["hidden_size"])),
        (f"{ARCH}.feed_forward_length", int(text["intermediate_size"])),
        (
            f"{ARCH}.attention.head_count",
            [int(text["num_attention_heads"])] * int(text["num_hidden_layers"]),
        ),
        (
            f"{ARCH}.attention.head_count_kv",
            [int(text["num_key_value_heads"])] * int(text["num_hidden_layers"]),
        ),
        (f"{ARCH}.attention.layer_norm_rms_epsilon", float(text["rms_norm_eps"])),
        (f"{ARCH}.expert_count", int(text["n_routed_experts"])),
        (f"{ARCH}.expert_used_count", int(text["num_experts_per_tok"])),
        (f"{ARCH}.attention.key_length", int(text["head_dim"])),
        (f"{ARCH}.attention.value_length", int(text["head_dim"])),
        (f"{ARCH}.vocab_size", int(text["vocab_size"])),
        (f"{ARCH}.vocab_size_unpadded", int(text["unpadded_vocab_size"])),
        (f"{ARCH}.expert_feed_forward_length", int(text["intermediate_size"])),
        (f"{ARCH}.attention.key_length_swa", int(text.get("swa_head_dim", text["head_dim"]))),
        (
            f"{ARCH}.attention.value_length_swa",
            int(text.get("swa_head_dim", text["head_dim"])),
        ),
        (f"{ARCH}.rope.dimension_count", 0),
        (f"{ARCH}.attention.sliding_window", int(text["sliding_window_size"])),
        (
            f"{ARCH}.attention.sliding_window_pattern",
            [
                layer in set(int(item) for item in text["local_layer_ids"])
                for layer in range(int(text["num_hidden_layers"]))
            ],
        ),
        (f"{ARCH}.shortconv.l_cache", int(text["sconv_kernel_size"])),
        (f"{ARCH}.expert_weights_scale", float(text.get("route_scale", 8.0))),
        (f"{ARCH}.activation.situ_beta", float(text.get("mlp_gate_softcap", 4.0))),
        (
            f"{ARCH}.activation.situ_linear_beta",
            float(text.get("mlp_up_softcap", 25.0)),
        ),
        (
            f"{ARCH}.attn_res.block_size",
            int(text["n_layers_per_attn_res_block"]),
        ),
        (
            f"{ARCH}.final_logit_softcapping",
            float(text.get("final_logit_softcapping", 30.0)),
        ),
        (f"{ARCH}.attention.relative_length", int(text["d_rel"])),
        (f"{ARCH}.attention.relative_extent", int(text["rel_extent"])),
        (f"{ARCH}.attention.qk_clip", float(text["qk_l2_clip_threshold"])),
        (f"{ARCH}.attention.relative_clip", float(text["rel_l2_clip_threshold"])),
        (f"{ARCH}.attention.log_scale_floor", int(text["log_scaling_n_floor"])),
        (f"{ARCH}.attention.log_scale_alpha", float(text["log_scaling_alpha"])),
        (f"{ARCH}.loop.start", int(text["loop_config"]["core_start"])),
        (f"{ARCH}.loop.end", int(text["loop_config"]["core_end"])),
        (f"{ARCH}.loop.count", int(text["loop_config"]["num_passes"])),
        (f"{ARCH}.loop.gate_rank", int(text["loop_config"]["gate_rank"])),
        (f"{ARCH}.loop.varying", bool(text["loop_config"].get("is_varloop", False))),
    ]
    metadata.extend(_tokenizer_metadata(model_dir, eos_id).items())
    return metadata


def _add_metadata(
    writer: GgufWriter,
    text: dict,
    config: dict,
    model_dir: Path,
    target_format: str,
) -> None:
    for key, value in metadata_entries(text, config, model_dir, target_format):
        writer.add_meta(key, model_metadata_value(value))


def _type_for(format_name: str, width: int, *, force_q8: bool = False) -> int:
    if force_q8 and format_name == "q4_k":
        return GGML_Q8_0
    if format_name == "q4_k" and width % 256:
        return GGML_Q8_0
    return FORMAT_TYPES[format_name]


def _encode(values: np.ndarray, ggml_type: int) -> bytes:
    array = np.ascontiguousarray(values, dtype=np.float32)
    if ggml_type == GGML_F32:
        return array.astype("<f4", copy=False).tobytes()
    if ggml_type == GGML_F16:
        return array.astype("<f2").tobytes()
    if ggml_type == GGML_BF16:
        return f32_to_bf16(array.astype("<f4", copy=False).tobytes())
    if ggml_type == GGML_Q8_0:
        return quantize_q8_0(array)
    if ggml_type == GGML_Q4K:
        return quantize_k("q4_k", array)
    raise ValueError(f"unsupported target GGML type {ggml_type}")


def _nbytes(ggml_type: int, dims: tuple[int, ...]) -> int:
    count = int(np.prod(dims))
    if ggml_type == GGML_F32:
        return count * 4
    if ggml_type in (GGML_F16, GGML_BF16):
        return count * 2
    if ggml_type == GGML_Q8_0:
        if count % 32:
            raise ValueError("Q8_0 tensor is not divisible by 32")
        return count // 32 * 34
    if ggml_type == GGML_Q4K:
        if count % 256:
            raise ValueError("Q4_K tensor is not divisible by 256")
        return count // 256 * 144
    raise ValueError(f"unsupported target GGML type {ggml_type}")


def _f32_small(container: fv51.Container, source: str, transform=None) -> np.ndarray:
    if source not in container.entries:
        raise fv51.FormatError(f"missing side tensor {source}")
    array = np.asarray(container.blob(source), dtype=np.float32)
    if transform is not None:
        array = np.asarray(transform(array), dtype=np.float32)
    return np.ascontiguousarray(array, dtype=np.float32)


def _add_f32(
    writer: GgufWriter,
    name: str,
    array: np.ndarray,
) -> None:
    array = np.ascontiguousarray(array, dtype=np.float32)
    dims = tuple(reversed(array.shape))
    writer.add_tensor(name, GGML_F32, dims, array.astype("<f4").tobytes())


def _add_linear_now(
    writer: GgufWriter,
    name: str,
    array: np.ndarray,
    target_format: str,
    *,
    force_q8: bool = False,
) -> None:
    array = np.ascontiguousarray(array, dtype=np.float32)
    if array.ndim != 2:
        raise ValueError(f"{name}: expected a matrix")
    ggml_type = _type_for(target_format, array.shape[1], force_q8=force_q8)
    dims = tuple(reversed(array.shape))
    writer.add_tensor(name, ggml_type, dims, _encode(array, ggml_type))


def _add_linear_chunks(
    writer: GgufWriter,
    name: str,
    rows: int,
    width: int,
    chunks,
    target_format: str,
    *,
    force_q8: bool = False,
) -> None:
    ggml_type = _type_for(target_format, width, force_q8=force_q8)
    dims = (width, rows)
    writer.add_tensor_chunks(
        name,
        ggml_type,
        dims,
        _nbytes(ggml_type, dims),
        lambda: (_encode(chunk, ggml_type) for chunk in chunks()),
    )


def _add_expert_tensor(
    writer: GgufWriter,
    container: fv51.Container,
    layer: int,
    side: str,
    name: str,
    codebook: np.ndarray,
    target_format: str,
) -> None:
    rows, cols = (2304, 2304) if side == "gu" else (2304, 1152)
    ggml_type = _type_for(target_format, cols)
    dims = (cols, rows, EXPERTS)
    meta = container.blob(f"L{layer:02d}.moe.meta", (EXPERTS, 4))

    def produce():
        for expert in range(EXPERTS):
            yield _encode(
                fv51.decode_expert(container, layer, side, expert, codebook, meta),
                ggml_type,
            )

    writer.add_tensor_chunks(
        name,
        ggml_type,
        dims,
        _nbytes(ggml_type, dims),
        produce,
    )


def _add_embedding_tensor(
    writer: GgufWriter,
    container: fv51.Container,
    codebook: np.ndarray,
    target_format: str,
) -> None:
    ggml_type = _type_for(target_format, WIDTH)
    dims = (WIDTH, PADDED_VOCAB)
    chunk_rows = 4096

    def produce():
        for start in range(0, PADDED_VOCAB, chunk_rows):
            stop = min(start + chunk_rows, PADDED_VOCAB)
            active_stop = min(stop, ACTIVE_VOCAB)
            rows = np.zeros((stop - start, WIDTH), dtype=np.float32)
            if start < active_stop:
                ids = np.arange(start, active_stop, dtype=np.int64)
                rows[: active_stop - start] = fv51.decode_embedding_rows(
                    container, ids, codebook
                )
            yield _encode(rows, ggml_type)

    writer.add_tensor_chunks(name="token_embd.weight", ggml_type=ggml_type, gguf_dims=dims, nbytes=_nbytes(ggml_type, dims), chunks=produce)


def _prepare_head_memmap(
    container: fv51.Container,
    codebook: np.ndarray,
    path: Path,
) -> np.memmap:
    inverse = np.asarray(container.blob("head.inv_perm"), dtype=np.int64)
    token_of_position = np.empty(ACTIVE_VOCAB, dtype=np.int64)
    token_of_position[inverse] = np.arange(ACTIVE_VOCAB, dtype=np.int64)
    output = np.memmap(path, dtype=np.float32, mode="w+", shape=(ACTIVE_VOCAB, WIDTH))
    for tier_start, tier_end in (
        (0, 32768),
        (32768, 98304),
        (98304, 200000),
        (200000, ACTIVE_VOCAB),
    ):
        step = 2048 if tier_start < 200000 else 64
        for start in range(tier_start, tier_end, step):
            stop = min(start + step, tier_end)
            positions = np.arange(start, stop, dtype=np.int64)
            rows = fv51.decode_head_rows(container, positions, codebook)
            output[token_of_position[positions]] = rows
    output.flush()
    return output


def _add_output_tensor(
    writer: GgufWriter,
    head: np.memmap,
    target_format: str,
) -> None:
    ggml_type = _type_for(target_format, WIDTH)
    dims = (WIDTH, PADDED_VOCAB)
    chunk_rows = 4096

    def produce():
        for start in range(0, PADDED_VOCAB, chunk_rows):
            stop = min(start + chunk_rows, PADDED_VOCAB)
            active_stop = min(stop, ACTIVE_VOCAB)
            rows = np.zeros((stop - start, WIDTH), dtype=np.float32)
            if start < active_stop:
                rows[: active_stop - start] = head[start:active_stop]
            yield _encode(rows, ggml_type)

    writer.add_tensor_chunks(
        "output.weight",
        ggml_type,
        dims,
        _nbytes(ggml_type, dims),
        produce,
    )


def _add_layer_tensors(
    writer: GgufWriter,
    container: fv51.Container,
    layer: int,
    text: dict,
    exp_codebook: np.ndarray,
    router_bias: np.ndarray,
    message_queries: np.ndarray,
    target_format: str,
) -> None:
    prefix = f"side.layers.{layer}"
    block = f"blk.{layer}"
    local = layer in set(int(item) for item in text["local_layer_ids"])
    small = lambda source, transform=None: _f32_small(
        container, f"{prefix}.{source}", transform
    )

    for att, gguf_name in (
        ("q", "attn_q.weight"),
        ("k", "attn_k.weight"),
        ("v", "attn_v.weight"),
        ("o", "attn_output.weight"),
        ("og", "attn_gate.weight"),
        ("rel", "attn_rel.weight"),
    ):
        rows, cols, _ = fv51.ATTN_SHAPES[att]
        _add_linear_chunks(
            writer,
            f"{block}.{gguf_name}",
            rows,
            cols,
            lambda att=att: (fv51.decode_attention(container, layer, att),),
            target_format,
        )

    _add_f32(writer, f"{block}.attn_q_clip.weight", small("self_attn.q_proj.norm.scale"))
    _add_f32(
        writer,
        f"{block}.attn_rel_clip.weight",
        small("self_attn.relative_position_bias.norm.scale"),
    )
    _add_f32(
        writer,
        f"{block}.attn_rel_bias.weight",
        small("self_attn.relative_position_bias.proj", lambda a: a.T),
    )
    _add_f32(
        writer,
        f"{block}.attn_sink_proj.weight",
        small("self_attn.sink_proj.weight"),
    )
    _add_f32(
        writer,
        f"{block}.attn_post_conv.weight",
        small("post_attention_convolution.conv1d.weight", lambda a: a.squeeze(1)),
    )
    _add_f32(
        writer,
        f"{block}.ffn_post_conv.weight",
        small("post_mlp_convolution.conv1d.weight", lambda a: a.squeeze(1)),
    )

    if local:
        _add_f32(writer, f"{block}.attn_norm.weight", small("input_layernorm.weight"))
        _add_f32(
            writer,
            f"{block}.attn_k_conv.weight",
            small("self_attn.k_proj.sconv.conv1d.weight", lambda a: a.squeeze(1)),
        )
        _add_f32(
            writer,
            f"{block}.attn_v_conv.weight",
            small("self_attn.v_proj.sconv.conv1d.weight", lambda a: a.squeeze(1)),
        )
    else:
        _add_f32(writer, f"{block}.attn_q_inp_norm.weight", small("q_input_layernorm.weight"))
        _add_f32(writer, f"{block}.attn_k_inp_norm.weight", small("k_input_layernorm.weight"))
        _add_f32(writer, f"{block}.attn_v_inp_norm.weight", small("v_input_layernorm.weight"))
        _add_f32(
            writer,
            f"{block}.attn_k_conv.weight",
            small("self_attn.k_proj.sconv.static_weight", lambda a: a.T[:, ::-1]),
        )
        _add_f32(
            writer,
            f"{block}.attn_v_conv.weight",
            small("self_attn.v_proj.sconv.static_weight", lambda a: a.T[:, ::-1]),
        )
        _add_linear_now(
            writer,
            f"{block}.attn_k_conv_proj.weight",
            small("self_attn.k_proj.sconv.weight_proj.weight"),
            target_format,
        )
        _add_linear_now(
            writer,
            f"{block}.attn_v_conv_proj.weight",
            small("self_attn.v_proj.sconv.weight_proj.weight"),
            target_format,
        )

    if layer > 0:
        query = small("attention_input.query")
        _add_f32(writer, f"{block}.attn_res_query.weight", query)
    _add_f32(writer, f"{block}.ffn_res_query.weight", small("mlp_input.query"))
    _add_f32(writer, f"{block}.ffn_norm.weight", small("post_attention_layernorm.weight"))
    _add_linear_now(
        writer,
        f"{block}.ffn_gate_inp.weight",
        small("mlp.gate.weight"),
        target_format,
        force_q8=target_format == "q4_k",
    )
    _add_f32(writer, f"{block}.exp_probs_b.bias", router_bias[layer])

    if LOOP_START <= layer < LOOP_END:
        _add_f32(
            writer,
            f"{block}.loop_msg_query.weight",
            message_queries[layer - LOOP_START],
        )
        for source_name, gguf_name in (
            ("q", "q"),
            ("k", "k"),
            ("v", "v"),
            ("mlp", "ffn"),
        ):
            base = f"{source_name}_message_gate"
            _add_f32(
                writer,
                f"{block}.loop_{gguf_name}_ctrl_down.weight",
                small(f"{base}.down_proj.weight"),
            )
            _add_f32(
                writer,
                f"{block}.loop_{gguf_name}_ctrl_gain.weight",
                small(f"{base}.message_gate_proj.weight"),
            )
            _add_f32(
                writer,
                f"{block}.loop_{gguf_name}_ctrl_forget.weight",
                small(f"{base}.forget_gate_proj.weight"),
            )

    _add_expert_tensor(
        writer,
        container,
        layer,
        "gu",
        f"{block}.ffn_gate_up_exps.weight",
        exp_codebook,
        target_format,
    )
    _add_expert_tensor(
        writer,
        container,
        layer,
        "dn",
        f"{block}.ffn_down_exps.weight",
        exp_codebook,
        target_format,
    )


def convert(
    model_dir: Path,
    output: Path,
    target_format: str = "q8_0",
    *,
    progress: bool = True,
) -> None:
    if target_format not in FORMAT_TYPES:
        raise ValueError(f"unknown format {target_format!r}")
    model_dir = Path(model_dir)
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    weights = model_dir / "neutrino-2-mac.weights"
    if not weights.is_file():
        raise FileNotFoundError(weights)
    config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    container = fv51.Container(weights)
    text = fv51.validate_model_contract(container)
    exp_codebook = fv51.expand_trellis_table(container.blob("exp_lut_i8"))
    vocab_codebook = fv51.expand_trellis_table(container.blob("vocab_lut_i8"))
    router_bias = np.asarray(container.blob("router_bias"), dtype=np.float32)
    message_queries = np.asarray(
        container.blob("side.message_input.query"), dtype=np.float32
    )

    temporary_head = output.parent / f".{output.name}.head.{os.getpid()}.f32"
    head = None
    writer = GgufWriter(output.with_suffix(output.suffix + ".tmp"))
    started = time.time()
    try:
        _add_metadata(writer, text, config, model_dir, target_format)
        _add_f32(
            writer,
            "token_embd_norm.weight",
            _f32_small(container, "side.embed_tokens.embed_norm.weight"),
        )
        _add_f32(writer, "output_norm.weight", _f32_small(container, "side.norm.weight"))
        _add_f32(
            writer,
            "output_res_query.weight",
            _f32_small(container, "side.final_input.query"),
        )
        _add_embedding_tensor(writer, container, vocab_codebook, target_format)
        head = _prepare_head_memmap(container, vocab_codebook, temporary_head)
        _add_output_tensor(writer, head, target_format)
        for layer in range(LAYERS):
            _add_layer_tensors(
                writer,
                container,
                layer,
                text,
                exp_codebook,
                router_bias,
                message_queries,
                target_format,
            )
            if progress:
                print(f"prepared layer {layer + 1}/{LAYERS}", flush=True)
        temporary = output.with_suffix(output.suffix + ".tmp")
        if temporary.exists():
            raise FileExistsError(temporary)
        writer.write()
        os.replace(temporary, output)
    finally:
        if head is not None:
            del head
        if temporary_head.exists():
            temporary_head.unlink()
        temporary = output.with_suffix(output.suffix + ".tmp")
        if temporary.exists():
            temporary.unlink()
    if progress:
        print(
            f"wrote {output} ({output.stat().st_size / 1e9:.2f} GB) in {time.time() - started:.1f}s",
            flush=True,
        )


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--format",
        choices=sorted(FORMAT_TYPES),
        default="q8_0",
        help="target weight format (default: q8_0)",
    )
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)
    convert(args.model_dir, args.output, args.format, progress=not args.quiet)


if __name__ == "__main__":
    main()
