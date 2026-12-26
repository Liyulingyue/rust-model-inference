"""Stream Youdao's sharded BF16 Confucius4-T3PO checkpoint into one Qwen2 GGUF."""
from __future__ import annotations

import argparse
import json
import math
import re
import tempfile
from functools import partial
from pathlib import Path

import numpy as np

from tools.converter.utils.gguf import (
    GGML_BF16, GGML_F32, GGML_Q6K, GgufWriter, _tensor_nbytes,
    model_metadata_value, open_safetensors,
)
from tools.converter.utils.quantize_gguf import BLOCK_FORMATS, FILE_TYPES as SHARED_TYPES, quantize_tensor

FILE_TYPES = {**SHARED_TYPES, "q5_k_m": 17}
VOCAB = 152064
LAYERS = 48


def mapping():
    """HF key -> GGUF name and contiguous-first dimensions. No Q/K permutation."""
    tensors = {
        "model.embed_tokens.weight": ("token_embd.weight", (5120, VOCAB)),
        "lm_head.weight": ("output.weight", (5120, VOCAB)),
        "model.norm.weight": ("output_norm.weight", (5120,)),
    }
    for i in range(LAYERS):
        def add(key, name, *dims):
            tensors[f"model.layers.{i}.{key}"] = (f"blk.{i}.{name}", dims)

        add("input_layernorm.weight", "attn_norm.weight", 5120)
        add("post_attention_layernorm.weight", "ffn_norm.weight", 5120)
        for proj, width in [("q", 5120), ("k", 1024), ("v", 1024)]:
            add(f"self_attn.{proj}_proj.weight", f"attn_{proj}.weight", 5120, width)
            add(f"self_attn.{proj}_proj.bias", f"attn_{proj}.bias", width)
        add("self_attn.o_proj.weight", "attn_output.weight", 5120, 5120)
        add("mlp.gate_proj.weight", "ffn_gate.weight", 5120, 13824)
        add("mlp.up_proj.weight", "ffn_up.weight", 5120, 13824)
        add("mlp.down_proj.weight", "ffn_down.weight", 13824, 5120)
    return tensors


def metadata(root: Path, fmt: str):
    def read(filename):
        return json.loads((root / filename).read_bytes())

    config = read("config.json")
    expected = dict(architectures=["Qwen2ForCausalLM"], model_type="qwen2", hidden_act="silu",
                    dtype="bfloat16", torch_dtype="bfloat16",
                    hidden_size=5120, intermediate_size=13824, num_hidden_layers=LAYERS,
                    num_attention_heads=40, num_key_value_heads=8, rope_theta=1e6,
                    rms_norm_eps=1e-6, max_position_embeddings=32768, vocab_size=VOCAB,
                    tie_word_embeddings=False, use_sliding_window=False, rope_scaling=None,
                    layer_types=["full_attention"] * LAYERS, eos_token_id=151645, pad_token_id=151643)
    for key, value in expected.items():
        if config.get(key) != value:
            raise ValueError(f"unexpected Confucius4-T3PO config: {key}")
    generation = read("generation_config.json")
    # The runtime uses the published defaults for both upstream and local GGUFs.
    defaults = dict(eos_token_id=[151645, 151643], pad_token_id=151643, bos_token_id=151643,
                    do_sample=True, temperature=0.7, repetition_penalty=1.05, top_k=20, top_p=0.8)
    for key, value in defaults.items():
        if generation.get(key) != value:
            raise ValueError(f"unexpected Confucius4-T3PO generation config: {key}")
    tokenizer = read("tokenizer.json")
    bpe = tokenizer["model"]
    vocab = sorted(bpe["vocab"], key=bpe["vocab"].get)
    if (bpe["type"] != "BPE" or len(vocab) != 151643
            or any(i != bpe["vocab"][s] for i, s in enumerate(vocab))):
        raise ValueError("invalid Qwen2 BPE vocabulary")
    types = [1] * len(vocab)
    for token in sorted(tokenizer["added_tokens"], key=lambda t: t["id"]):
        if token["id"] != len(vocab):
            raise ValueError("invalid added token index")
        text = token["content"]
        vocab.append(text)
        types.append(4 if text in ("<tool_call>", "</tool_call>") else 3)
    if (len(vocab) != 151665 or len(set(vocab)) != len(vocab)
            or vocab[151643:151646] != ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]):
        raise ValueError("invalid Confucius4-T3PO control tokens")
    types.extend([5] * (VOCAB - len(vocab)))
    vocab.extend(f"[PAD{i}]" for i in range(len(vocab), VOCAB))
    merges = [" ".join(pair) if isinstance(pair, list) else pair for pair in bpe["merges"]]
    template = read("tokenizer_config.json")["chat_template"]
    if len(merges) != 151387 or not isinstance(template, str) or not template.strip():
        raise ValueError("invalid Qwen2 merges or ChatML template")
    return {
        "general.architecture": "qwen2", "general.type": "model", "general.name": "Confucius4-T3PO",
        "general.file_type": FILE_TYPES[fmt], "general.quantization_version": 2,
        "general.sampling.top_k": generation["top_k"], "general.sampling.top_p": generation["top_p"],
        "general.sampling.temp": generation["temperature"],
        "general.sampling.penalty_repeat": generation["repetition_penalty"],
        "qwen2.block_count": LAYERS, "qwen2.context_length": 32768,
        "qwen2.embedding_length": 5120, "qwen2.feed_forward_length": 13824,
        "qwen2.attention.head_count": 40, "qwen2.attention.head_count_kv": 8,
        "qwen2.rope.freq_base": 1e6, "qwen2.attention.layer_norm_rms_epsilon": 1e-6,
        "tokenizer.ggml.model": "gpt2", "tokenizer.ggml.pre": "qwen2",
        "tokenizer.ggml.tokens": vocab, "tokenizer.ggml.token_type": types,
        "tokenizer.ggml.merges": merges, "tokenizer.ggml.eos_token_id": 151645,
        "tokenizer.ggml.padding_token_id": 151643, "tokenizer.ggml.add_bos_token": False,
        "tokenizer.chat_template": template,
    }


def target(name, dims, fmt):
    if len(dims) == 1 or fmt == "f32":
        return GGML_F32
    if fmt == "q5_k_m":
        # Youdao's mixed Q5_K_M uses Q6_K for the head and 24 V/down pairs.
        if name == "output.weight":
            return GGML_Q6K
        if name.endswith((".attn_v.weight", ".ffn_down.weight")):
            i = int(name.split(".")[1])
            if i < 6 or i >= 42 or i % 3 == 2:
                return GGML_Q6K
        fmt = "q5_k"
    return BLOCK_FORMATS[fmt][1]


def payload(name, raw, dims, fmt):
    kind = target(name, dims, fmt)
    if kind == GGML_F32:
        return (np.frombuffer(raw, "<u2").astype("<u4") << 16).tobytes()
    if fmt == "q5_k_m":
        fmt = "q6_k" if kind == GGML_Q6K else "q5_k"
    actual, encoded = quantize_tensor(name, raw, GGML_BF16, dims, fmt)
    if actual != kind:
        raise ValueError(f"{name}: unexpected quantization fallback")
    return encoded


def chunks(path, start, size, name, dims, fmt):
    with path.open("rb") as f:
        f.seek(start)
        while size:
            n = min(size, 8 << 20)
            data = f.read(n)
            if len(data) != n:
                raise ValueError(f"{name}: truncated weight")
            yield payload(name, data, dims, fmt)
            size -= n


def add_shards(writer, root, fmt):
    index = json.loads((root / "model.safetensors.index.json").read_bytes())["weight_map"]
    tensors = mapping()
    if index.keys() != tensors.keys():
        raise ValueError("expected exactly the 579 Confucius4-T3PO tensors")
    for filename in sorted(set(index.values())):
        if not re.fullmatch(r"model-[0-9]{5}-of-[0-9]{5}\.safetensors", filename):
            raise ValueError(f"invalid shard name: {filename}")
        shard = open_safetensors(root / filename)
        keys = {key for key, value in index.items() if value == filename}
        if set(shard.header) - {"__metadata__"} != keys:
            raise ValueError(f"{filename}: tensor index disagrees with header")
        pos = 0
        for key in sorted(keys, key=lambda k: shard.header[k]["data_offsets"][0]):
            src = shard.header[key]
            name, dims = tensors[key]
            size = math.prod(dims) * 2
            if (src["dtype"] != "BF16" or tuple(src["shape"]) != dims[::-1]
                    or src["data_offsets"] != [pos, pos + size]):
                raise ValueError(f"{key}: invalid dtype, shape or data offsets")
            kind = target(name, dims, fmt)
            reader = partial(chunks, shard.path, shard.data_offset + pos, size, name, dims, fmt)
            writer.add_tensor_chunks(name, kind, dims, _tensor_nbytes(kind, dims), reader)
            pos += size
        if shard.data_offset + pos != shard.file_size:
            raise ValueError(f"{filename}: unexpected shard length")


def convert(root: Path, output: Path, fmt: str):
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "model.gguf"
        writer = GgufWriter(stage)
        for key, value in metadata(root, fmt).items():
            writer.add_meta(key, model_metadata_value(value))
        add_shards(writer, root, fmt)
        writer.write()
        # Reserve the destination exclusively, including on filesystems without hard links.
        output.touch(exist_ok=False)
        stage.replace(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--format", choices=sorted(FILE_TYPES), default="bf16")
    args = parser.parse_args()
    convert(args.checkpoint, args.output, args.format)


if __name__ == "__main__":
    main()
