"""Convert Inkling 2's DSpark speculator (`mtp.safetensors`) into a dflash GGUF.

The Inkling 2 release publishes `mtp.safetensors`: the DSpark draft that
speculates for the 26B target.  llama.cpp upstream can export it as a
`dflash` GGUF (`conversion/inkling2.py::Inkling2DSparkModel`), but that
export wants the original checkpoint's `mtp_config` *and* the target's
unembed in full precision, so it needs the 26B safetensors.

This converter takes the published artifacts instead:

* ``mtp.safetensors`` -- the three draft layers, the markov head, the fuse
  mix and the mask embedding;
* the target GGUF -- the unembed (``output.weight``), the embedding norm
  and the tokenizer;
* the original ``config.json`` -- its ``mtp_config`` block.

The result is the same ``dflash`` layout upstream llama.cpp expects, so
``llama-server --spec-type draft-dspark`` and this repository's DSpark
loader read the same file.

Layout (llama.cpp's DFlash tensor names):

* ``blk.{i}.attn_{q,k,v,output}`` plus the q/k norms and ``attn_norm``;
* ``blk.{i}.attn_{k,v}_ctx`` and ``blk.{i}.attn_k_ctx_norm`` -- the context
  projections of the Inkling variant;
* ``blk.{i}.ctx_mix`` -- one row of the fused target-feature mix per draft
  layer, and ``blk.{i}.ctx_norm`` -- its RMS norm;
* ``blk.{i}.ffn_{gate,up,down}`` and ``ffn_norm``;
* ``markov_w1`` (the previous token's embedding) and ``markov_w2`` (the
  bias projection, folded with the target's unembed);
* ``joint_proj`` (the rnn markov head), ``markov_ctx_mix`` and
  ``markov_ctx_norm``;
* ``mask_embd`` (one row per mask slot), ``output_norm`` and
  ``token_embd_norm``.

The fold follows upstream: ``markov_w2 = unembed @ hidden_out`` in float64,
row chunk by row chunk, with ``hidden_out``'s bias added on top.

The unembed comes from the target GGUF, so it carries that file's
quantization (Q8_0 for the ``IQ4_NL`` build).  Upstream folds the original
float32 unembed, so the draft's logits differ in the last bits; the draft
only proposes tokens and the target verifies them, so the speculative
output is unchanged.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from tools.converter.utils.gguf import (  # noqa: E402
    GGML_BF16,
    GGML_F16,
    GGML_F32,
    GGML_Q8_0,
    GgufWriter,
    MetaArray,
    MetaScalar,
    gguf_dims,
    open_safetensors,
    read_gguf_directory,
    read_gguf_tensor_bytes,
)

_T_UINT32 = 4
_T_INT32 = 5
_T_FLOAT32 = 6
_T_BOOL = 7


def _bf16_to_f32(raw: bytes) -> np.ndarray:
    """BF16 bytes to float32 (the top 16 bits of a float32)."""
    words = np.frombuffer(raw, dtype="<u2")
    return (words.astype(np.uint32) << 16).view(np.float32)


def _f16_to_f32(raw: bytes) -> np.ndarray:
    return np.frombuffer(raw, dtype="<f2").astype(np.float32)


def _f32(raw: bytes) -> np.ndarray:
    return np.frombuffer(raw, dtype="<f4")


def _dequant_q8_0(raw: bytes, rows: int, cols: int) -> np.ndarray:
    """Q8_0 blocks (f16 scale + 32 int8) to float32, row major."""
    if cols % 32:
        raise ValueError(f"Q8_0 needs a multiple of 32 columns, got {cols}")
    blocks = cols // 32
    data = np.frombuffer(raw, dtype=np.uint8).reshape(rows, blocks, 34)
    scales = data[:, :, :2].copy().view("<f2").reshape(rows, blocks).astype(np.float32)
    codes = data[:, :, 2:].view(np.int8).reshape(rows, blocks, 32).astype(np.float32)
    return (codes * scales[:, :, None]).reshape(rows, cols)


def _softmax(values: np.ndarray) -> np.ndarray:
    shifted = values.astype(np.float64) - values.astype(np.float64).max(axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=-1, keepdims=True)


def _mtp_tensor(mtp, name: str) -> np.ndarray:
    tensor = mtp.get(name)
    if tensor.dtype == "BF16":
        values = _bf16_to_f32(tensor.raw)
    elif tensor.dtype == "F16":
        values = _f16_to_f32(tensor.raw)
    elif tensor.dtype == "F32":
        values = _f32(tensor.raw)
    else:
        raise ValueError(f"{name}: unsupported dtype {tensor.dtype}")
    return values.reshape(tensor.shape)


def _write_tensor(writer: GgufWriter, name: str, values: np.ndarray) -> None:
    """Write a float32 array as F32 (the loader reads the draft in float32)."""
    contiguous = np.ascontiguousarray(values, dtype=np.float32)
    writer.add_tensor(name, GGML_F32, gguf_dims(contiguous.shape), contiguous.tobytes())


def convert(
    mtp_path: Path,
    target_path: Path,
    config_path: Path,
    out_path: Path,
) -> None:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    mtp_config = config.get("mtp_config")
    if not mtp_config:
        raise ValueError(f"{config_path}: no mtp_config block")
    for key in (
        "hidden_size",
        "num_hidden_layers",
        "num_attention_heads",
        "num_key_value_heads",
        "head_dim",
        "intermediate_size",
        "block_size",
        "markov_rank",
        "target_layer_ids",
        "local_layer_ids",
        "sliding_window_size",
    ):
        if key not in mtp_config:
            raise ValueError(f"{config_path}: mtp_config is missing {key}")
    if mtp_config.get("markov_head_type") != "rnn_hidden":
        raise ValueError(
            f"unsupported markov_head_type {mtp_config.get('markov_head_type')!r}"
        )
    if mtp_config.get("q_bias") or mtp_config.get("o_bias"):
        raise ValueError("the Inkling 2 DSpark export expects no q/o bias")

    mtp = open_safetensors(mtp_path)
    target_meta, target_tensors = read_gguf_directory(target_path)
    architecture = target_meta.get("general.architecture")
    if architecture not in ("inkling2_loop", "inkling2"):
        raise ValueError(f"{target_path}: architecture {architecture!r} is not Inkling 2")

    hidden = int(mtp_config["hidden_size"])
    layers = int(mtp_config["num_hidden_layers"])
    heads = int(mtp_config["num_attention_heads"])
    kv_heads = int(mtp_config["num_key_value_heads"])
    head_dim = int(mtp_config["head_dim"])
    ff = int(mtp_config["intermediate_size"])
    block_size = int(mtp_config["block_size"])
    rank = int(mtp_config["markov_rank"])
    targets = [int(value) for value in mtp_config["target_layer_ids"]]
    local_layers = [int(value) for value in mtp_config["local_layer_ids"]]

    # The unembed: the target's output head.
    unembed_info = target_tensors.get("output.weight")
    if unembed_info is None:
        raise ValueError(f"{target_path}: missing output.weight")
    unembed_type, unembed_dims, _unembed_length = unembed_info
    unembed_rows, unembed_cols = unembed_dims[1], unembed_dims[0]
    if unembed_cols != hidden:
        raise ValueError(f"{target_path}: unembed width {unembed_cols} != {hidden}")
    unembed_raw = read_gguf_tensor_bytes(target_path, "output.weight")
    if unembed_type == GGML_Q8_0:
        unembed = _dequant_q8_0(unembed_raw, unembed_rows, unembed_cols)
    elif unembed_type == GGML_F32:
        unembed = _f32(unembed_raw).reshape(unembed_rows, unembed_cols)
    else:
        raise ValueError(
            f"{target_path}: output.weight must be Q8_0 or F32, got type {unembed_type}"
        )

    tokens = target_meta.get("tokenizer.ggml.tokens")
    if not tokens:
        raise ValueError(f"{target_path}: missing tokenizer.ggml.tokens")
    vocab = len(tokens)

    # The markov head: markov_w2 = unembed @ hidden_out (+ bias).
    hidden_out = _mtp_tensor(mtp, "markov_head.hidden_out.weight")
    hidden_bias = _mtp_tensor(mtp, "markov_head.hidden_out.bias")
    if hidden_out.shape != (hidden, rank) or hidden_bias.shape != (hidden,):
        raise ValueError(
            f"hidden_out {hidden_out.shape} / bias {hidden_bias.shape} do not match "
            f"({hidden}, {rank})"
        )
    markov_w1 = _mtp_tensor(mtp, "markov_head.markov_w1.weight")
    if markov_w1.shape != (unembed_rows, rank):
        raise ValueError(f"markov_w1 {markov_w1.shape} does not match the unembed rows")
    # The draft's rows stop at the tokenizer's vocabulary; the padded rows are
    # only in the target's output head.
    markov_w1 = markov_w1[:vocab]

    tmp_path = out_path.with_name(out_path.name + ".tmp")
    writer = GgufWriter(tmp_path)
    writer.add_meta("general.architecture", "dflash")
    writer.add_meta("general.name", "LuceLoop 26B Fast DSpark")
    writer.add_meta("general.type", "dflash")
    writer.add_meta("dflash.block_count", MetaScalar(_T_UINT32, layers))
    writer.add_meta(
        "dflash.context_length", MetaScalar(_T_UINT32, int(mtp_config["max_position_embeddings"]))
    )
    writer.add_meta("dflash.embedding_length", MetaScalar(_T_UINT32, hidden))
    writer.add_meta("dflash.feed_forward_length", MetaScalar(_T_UINT32, ff))
    writer.add_meta("dflash.attention.head_count", MetaScalar(_T_UINT32, heads))
    writer.add_meta("dflash.attention.head_count_kv", MetaScalar(_T_UINT32, kv_heads))
    writer.add_meta("dflash.attention.key_length", MetaScalar(_T_UINT32, head_dim))
    writer.add_meta("dflash.attention.value_length", MetaScalar(_T_UINT32, head_dim))
    writer.add_meta(
        "dflash.attention.layer_norm_rms_epsilon",
        MetaScalar(_T_FLOAT32, float(mtp_config["rms_norm_eps"])),
    )
    # The block sees W positions before the anchor, llama.cpp's SWA sees n_swa - 1.
    writer.add_meta(
        "dflash.attention.sliding_window",
        MetaScalar(_T_UINT32, int(mtp_config["sliding_window_size"]) + 1),
    )
    writer.add_meta(
        "dflash.attention.sliding_window_pattern",
        MetaArray(_T_INT32, tuple(1 if i in local_layers else 0 for i in range(layers))),
    )
    writer.add_meta("dflash.rope.dimension_count", MetaScalar(_T_UINT32, head_dim))
    writer.add_meta(
        "dflash.rope.freq_base", MetaScalar(_T_FLOAT32, float(mtp_config["rope_theta"]))
    )
    writer.add_meta("dflash.block_size", MetaScalar(_T_UINT32, block_size))
    writer.add_meta("dflash.target_layers", MetaArray(_T_INT32, tuple(targets)))
    # Slot 0 is the anchor, it does not predict a token.
    writer.add_meta("dflash.sample_from_anchor", MetaScalar(_T_BOOL, False))
    writer.add_meta("dflash.has_confidence_head", MetaScalar(_T_BOOL, False))
    writer.add_meta("dflash.has_markov_context", MetaScalar(_T_BOOL, True))
    writer.add_meta("tokenizer.ggml.mask_token_id", MetaScalar(_T_UINT32, 0))

    # The tokenizer comes from the target: the draft shares its vocabulary.
    for key, value in target_meta.items():
        if not key.startswith("tokenizer.ggml.") or key == "tokenizer.ggml.mask_token_id":
            continue
        if key == "tokenizer.ggml.token_type":
            # llama.cpp wants the token types as int32.
            writer.add_meta(key, MetaArray(_T_INT32, tuple(int(item) for item in value)))
        elif key in ("tokenizer.ggml.tokens", "tokenizer.ggml.merges"):
            writer.add_meta(key, value)
        elif isinstance(value, bool):
            writer.add_meta(key, value)
        elif isinstance(value, int):
            # llama.cpp wants the token ids as uint32.
            writer.add_meta(key, MetaScalar(_T_UINT32, int(value)))
        elif isinstance(value, (str, float)):
            writer.add_meta(key, value)

    # The fuse mix: one row per draft layer plus one for the markov head.
    fuse = _mtp_tensor(mtp, "fuse_weight")
    if fuse.shape != (layers + 1, len(targets)):
        raise ValueError(f"fuse_weight {fuse.shape} does not match {(layers + 1, len(targets))}")
    alpha = _softmax(fuse)

    for layer in range(layers):
        prefix = f"layers.{layer}."
        block = f"blk.{layer}."
        _write_tensor(writer, block + "attn_q.weight", _mtp_tensor(mtp, prefix + "self_attn.q_proj.weight"))
        _write_tensor(writer, block + "attn_k.weight", _mtp_tensor(mtp, prefix + "self_attn.k_proj.weight"))
        _write_tensor(writer, block + "attn_v.weight", _mtp_tensor(mtp, prefix + "self_attn.v_proj.weight"))
        _write_tensor(
            writer,
            block + "attn_output.weight",
            _mtp_tensor(mtp, prefix + "self_attn.o_proj.weight"),
        )
        _write_tensor(writer, block + "attn_q_norm.weight", _mtp_tensor(mtp, prefix + "self_attn.q_norm.weight"))
        _write_tensor(writer, block + "attn_k_norm.weight", _mtp_tensor(mtp, prefix + "self_attn.k_norm.weight"))
        _write_tensor(writer, block + "attn_norm.weight", _mtp_tensor(mtp, prefix + "input_layernorm.weight"))
        _write_tensor(
            writer,
            block + "attn_k_ctx.weight",
            _mtp_tensor(mtp, prefix + "self_attn.k_proj_ctx.weight"),
        )
        _write_tensor(
            writer,
            block + "attn_v_ctx.weight",
            _mtp_tensor(mtp, prefix + "self_attn.v_proj_ctx.weight"),
        )
        _write_tensor(
            writer,
            block + "attn_k_ctx_norm.weight",
            _mtp_tensor(mtp, prefix + "self_attn.k_norm_ctx.weight"),
        )
        _write_tensor(writer, block + "ctx_norm.weight", _mtp_tensor(mtp, prefix + "dflare_norm.weight"))
        _write_tensor(writer, block + "ctx_mix.weight", alpha[layer])
        _write_tensor(writer, block + "ffn_gate.weight", _mtp_tensor(mtp, prefix + "mlp.gate_proj.weight"))
        _write_tensor(writer, block + "ffn_up.weight", _mtp_tensor(mtp, prefix + "mlp.up_proj.weight"))
        _write_tensor(writer, block + "ffn_down.weight", _mtp_tensor(mtp, prefix + "mlp.down_proj.weight"))
        _write_tensor(
            writer,
            block + "ffn_norm.weight",
            _mtp_tensor(mtp, prefix + "post_attention_layernorm.weight"),
        )

    # markov_w2 = unembed @ hidden_out, folded row by row in float64. The
    # bias folds with the unembed too: upstream's `_fold_markov_chunk` uses
    # `head @ weight` for the weight and `head @ bias` for the bias.
    markov_w2 = np.zeros((vocab, rank), dtype=np.float32)
    markov_w2_bias = np.zeros((vocab,), dtype=np.float32)
    chunk = 4096
    hidden_out_f64 = hidden_out.astype(np.float64)
    hidden_bias_f64 = hidden_bias.astype(np.float64)
    for start in range(0, vocab, chunk):
        stop = min(start + chunk, vocab)
        head = unembed[start:stop].astype(np.float64)
        markov_w2[start:stop] = (head @ hidden_out_f64).astype(np.float32)
        markov_w2_bias[start:stop] = (head @ hidden_bias_f64).astype(np.float32)
    _write_tensor(writer, "markov_w1.weight", markov_w1)
    _write_tensor(writer, "markov_w2.weight", markov_w2)
    writer.add_tensor(
        "markov_w2.bias",
        GGML_F32,
        gguf_dims((vocab,)),
        markov_w2_bias.tobytes(),
    )
    _write_tensor(
        writer,
        "joint_proj.weight",
        _mtp_tensor(mtp, "markov_head.rnn_proj.weight"),
    )
    joint_bias = _mtp_tensor(mtp, "markov_head.rnn_proj.bias")
    if joint_bias.shape != (3 * rank,):
        raise ValueError(f"rnn_proj.bias {joint_bias.shape} does not match {(3 * rank,)}")
    writer.add_tensor(
        "joint_proj.bias",
        GGML_F32,
        gguf_dims(joint_bias.shape),
        joint_bias.astype(np.float32).tobytes(),
    )
    _write_tensor(
        writer, "markov_ctx_norm.weight", _mtp_tensor(mtp, "markov_head.dflare_norm.weight")
    )
    _write_tensor(writer, "markov_ctx_mix.weight", alpha[-1])
    mask_embed = _mtp_tensor(mtp, "mask_embed")
    _write_tensor(
        writer,
        "mask_embd.weight",
        np.repeat(mask_embed[None, :], block_size - 1, axis=0),
    )
    _write_tensor(writer, "output_norm.weight", _mtp_tensor(mtp, "norm.weight"))
    embed_norm = read_gguf_tensor_bytes(target_path, "token_embd_norm.weight")
    writer.add_tensor(
        "token_embd_norm.weight",
        GGML_F32,
        gguf_dims((hidden,)),
        embed_norm,
    )
    # No `d2t`: the Inkling 2 DSpark drafts with the *target's* output head,
    # so the draft's logits already carry the target's padded vocabulary and
    # the markov head adds to them row by row.

    writer.write()
    shutil.move(tmp_path, out_path)
    print(f"wrote {out_path} ({out_path.stat().st_size} bytes)")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mtp", type=Path, required=True, help="mtp.safetensors")
    parser.add_argument("--target", type=Path, required=True, help="the target GGUF")
    parser.add_argument("--config", type=Path, required=True, help="the original config.json")
    parser.add_argument("--out", type=Path, required=True, help="the dflash GGUF to write")
    args = parser.parse_args()
    convert(args.mtp, args.target, args.config, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
