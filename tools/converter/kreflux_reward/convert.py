"""Convert Kreflux-Reward-9B (Qwen3.5 + scalar reward head) to GGUF.

The source checkpoint is a Hugging Face ``Qwen3_5ForSequenceClassification``
with 427 BF16 tensors: the 32-layer ``qwen3_5_text`` trunk plus a scalar
``score.weight`` projection.  The pinned llama.cpp converter owns the
Qwen3.5 tensor mapping and linear-attention head reordering; this adapter
registers the sequence-classification architecture, drops the absent MTP
block, maps ``score.weight`` to the existing ``cls.output.weight`` contract,
and preserves the tokenizer's NFC normalizer in GGUF metadata.

Usage::

    python -m tools.converter.kreflux_reward.convert \
        /path/to/Kreflux-Reward-9B \
        --llama-cpp /path/to/llama.cpp \
        --outfile models/Kreflux-Reward-9B-BF16.gguf \
        --quant bf16
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

from tools.converter.utils.gguf import (
    GGML_BF16,
    GGML_F16,
    GGML_F32,
    read_gguf_directory,
)
from tools.converter.utils.quantize_gguf import quantize_gguf


MODEL_ID = "Kreflux-AI/Kreflux-Reward-9B"
MODEL_REVISION = "9ab32077a19a73b78cf999e66647c3032561b21e"
MODEL_SHA256 = "70ccc0e1cb51b4622f4420f346e5787f1fc6388c72270724b1d18fe017ebb897"
MODEL_SIZE = 15_873_433_624
CONFIG_SHA256 = "f9906f80e5250f08c82d6914e10957eca9130ff9d0d062000d4161329a513a6a"
TOKENIZER_SHA256 = "87a7830d63fcf43bf241c3c5242e96e62dd3fdc29224ca26fed8ea333db72de4"
TOKENIZER_CONFIG_SHA256 = "83febe739ecefd99f984f546dfdc10149cedf293b9ee0291b99894341188b613"
CHAT_TEMPLATE_SHA256 = "a4aee8afcf2e0711942cf848899be66016f8d14a889ff9ede07bca099c28f715"
LLAMA_CPP_COMMIT = "b96806d96061049a5b574269b049bf6241d63d46"
ARCHITECTURE = "Qwen3_5ForSequenceClassification"

QUANT_CHOICES = ("bf16", "f16", "f32", "q8_0", "q4_k", "q5_k", "q6_k")

_LLAMA_CONVERTER = r'''
import sys
from pathlib import Path

llama_cpp, model, outfile, outtype = sys.argv[1:5]
sys.path.insert(0, llama_cpp)
sys.path.insert(0, str(Path(llama_cpp) / "gguf-py"))

import conversion
from conversion.base import ModelBase, gguf
from conversion.qwen import Qwen3_5TextModel


@ModelBase.register("Qwen3_5ForSequenceClassification")
class KrefluxRewardModel(Qwen3_5TextModel):
    # The published classifier checkpoint has no MTP tensors even though the
    # config still carries mtp_num_hidden_layers=1.
    no_mtp = True
    model_arch = gguf.MODEL_ARCH.QWEN35

    def set_vocab(self):
        super().set_vocab()
        self.gguf_writer.add_bool("tokenizer.ggml.normalizer.nfc", True)

    def set_gguf_parameters(self):
        super().set_gguf_parameters()
        self.gguf_writer.add_uint32("qwen35.pooling_type", 3)
        self.gguf_writer.add_string("qwen35.classifier.task", "scalar_reward")
        self.gguf_writer.add_string(
            "qwen35.classifier.prompt_format", "kreflux_reward_v1"
        )
        self.gguf_writer.add_uint32("qwen35.classifier.num_labels", 1)
        self.gguf_writer.add_string(
            "qwen35.classifier.source_sha256",
            "70ccc0e1cb51b4622f4420f346e5787f1fc6388c72270724b1d18fe017ebb897",
        )

    def modify_tensors(self, data_torch, name, bid):
        if name == "score.weight":
            hidden = int(self.hparams["hidden_size"])
            if tuple(data_torch.shape) != (1, hidden):
                raise ValueError(
                    f"score.weight shape {tuple(data_torch.shape)} != (1, {hidden})"
                )
            # llama.cpp's GGUF writer reverses the numpy dimensions on disk.
            # Keeping [1, hidden] here therefore lands as GGML dims
            # [hidden, 1] (n_in=hidden, n_out=1) with the same contiguous
            # scalar weight vector expected by Qwen35Model::score_logits.
            yield ("cls.output.weight", data_torch.contiguous())
            return
        yield from super().modify_tensors(data_torch, name, bid)


# get_model_class() first looks in this static architecture-to-module map,
# then fetches the class registered above from ModelBase.
conversion.TEXT_MODEL_MAP["Qwen3_5ForSequenceClassification"] = "qwen"


import convert_hf_to_gguf

sys.argv = [
    "convert_hf_to_gguf.py",
    model,
    "--outfile",
    outfile,
    "--outtype",
    outtype,
    "--no-nextn",
]
convert_hf_to_gguf.main()
'''


def _shape(config: dict, name: str) -> tuple[int, ...]:
    hidden = int(config["hidden_size"])
    intermediate = int(config["intermediate_size"])
    q_width = int(config["num_attention_heads"]) * int(config["head_dim"]) * 2
    kv_width = int(config["num_key_value_heads"]) * int(config["head_dim"])
    linear_qkv = (
        2 * int(config["linear_num_key_heads"]) * int(config["linear_key_head_dim"])
        + int(config["linear_num_value_heads"]) * int(config["linear_value_head_dim"])
    )
    linear_z = int(config["linear_num_value_heads"]) * int(config["linear_value_head_dim"])

    if name == "model.language_model.embed_tokens.weight":
        return (int(config["vocab_size"]), hidden)
    if name == "model.language_model.norm.weight":
        return (hidden,)
    if name == "score.weight":
        return (1, hidden)
    if name.startswith("model.language_model.layers."):
        parts = name.split(".")
        layer = int(parts[3])
        suffix = ".".join(parts[4:])
        common = {
            "input_layernorm.weight": (hidden,),
            "post_attention_layernorm.weight": (hidden,),
            "mlp.down_proj.weight": (hidden, intermediate),
            "mlp.gate_proj.weight": (intermediate, hidden),
            "mlp.up_proj.weight": (intermediate, hidden),
        }
        if suffix in common:
            return common[suffix]
        if config["layer_types"][layer] == "full_attention":
            return {
                "self_attn.k_norm.weight": (int(config["head_dim"]),),
                "self_attn.k_proj.weight": (kv_width, hidden),
                "self_attn.o_proj.weight": (hidden, q_width // 2),
                "self_attn.q_norm.weight": (int(config["head_dim"]),),
                "self_attn.q_proj.weight": (q_width, hidden),
                "self_attn.v_proj.weight": (kv_width, hidden),
            }[suffix]
        return {
            "linear_attn.A_log": (int(config["linear_num_value_heads"]),),
            "linear_attn.conv1d.weight": (
                linear_qkv,
                1,
                int(config["linear_conv_kernel_dim"]),
            ),
            "linear_attn.dt_bias": (int(config["linear_num_value_heads"]),),
            "linear_attn.in_proj_a.weight": (int(config["linear_num_value_heads"]), hidden),
            "linear_attn.in_proj_b.weight": (int(config["linear_num_value_heads"]), hidden),
            "linear_attn.in_proj_qkv.weight": (linear_qkv, hidden),
            "linear_attn.in_proj_z.weight": (linear_z, hidden),
            "linear_attn.norm.weight": (int(config["linear_value_head_dim"]),),
            "linear_attn.out_proj.weight": (hidden, linear_z),
        }[suffix]
    raise KeyError(name)


def expected_tensor_shapes(config: dict) -> dict[str, tuple[int, ...]]:
    names = [
        "model.language_model.embed_tokens.weight",
        "model.language_model.norm.weight",
        "score.weight",
    ]
    for layer in range(int(config["num_hidden_layers"])):
        prefix = f"model.language_model.layers.{layer}."
        names.extend(
            prefix + suffix
            for suffix in [
                "input_layernorm.weight",
                "mlp.down_proj.weight",
                "mlp.gate_proj.weight",
                "mlp.up_proj.weight",
                "post_attention_layernorm.weight",
            ]
        )
        if config["layer_types"][layer] == "full_attention":
            names.extend(
                prefix + suffix
                for suffix in [
                    "self_attn.k_norm.weight",
                    "self_attn.k_proj.weight",
                    "self_attn.o_proj.weight",
                    "self_attn.q_norm.weight",
                    "self_attn.q_proj.weight",
                    "self_attn.v_proj.weight",
                ]
            )
        else:
            names.extend(
                prefix + suffix
                for suffix in [
                    "linear_attn.A_log",
                    "linear_attn.conv1d.weight",
                    "linear_attn.dt_bias",
                    "linear_attn.in_proj_a.weight",
                    "linear_attn.in_proj_b.weight",
                    "linear_attn.in_proj_qkv.weight",
                    "linear_attn.in_proj_z.weight",
                    "linear_attn.norm.weight",
                    "linear_attn.out_proj.weight",
                ]
            )
    return {name: _shape(config, name) for name in names}


def validate_config(config: dict) -> None:
    if config.get("architectures") != [ARCHITECTURE]:
        raise ValueError(f"unsupported architecture: {config.get('architectures')!r}")
    if config.get("model_type") != "qwen3_5_text":
        raise ValueError(f"expected model_type=qwen3_5_text, got {config.get('model_type')!r}")
    required = {
        "attention_bias": False,
        "attention_dropout": 0.0,
        "attn_output_gate": True,
        "bos_token_id": None,
        "dtype": "bfloat16",
        "eos_token_id": 248044,
        "full_attention_interval": 4,
        "head_dim": 256,
        "hidden_act": "silu",
        "hidden_size": 4096,
        "intermediate_size": 12288,
        "linear_conv_kernel_dim": 4,
        "linear_key_head_dim": 128,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 32,
        "linear_value_head_dim": 128,
        "mamba_ssm_dtype": "float32",
        "max_position_embeddings": 262144,
        "mtp_num_hidden_layers": 1,
        "num_attention_heads": 16,
        "num_hidden_layers": 32,
        "num_key_value_heads": 4,
        "pad_token_id": 248044,
        "partial_rotary_factor": 0.25,
        "rms_norm_eps": 1e-6,
        "tie_word_embeddings": False,
        "vocab_size": 248320,
    }
    for key, expected in required.items():
        if config.get(key) != expected:
            raise ValueError(f"{key}: expected {expected!r}, got {config.get(key)!r}")
    expected_layers = [
        "linear_attention" if i % 4 != 3 else "full_attention"
        for i in range(32)
    ]
    if config.get("layer_types") != expected_layers:
        raise ValueError("layer_types does not match the 24 GDN + 8 full-attention contract")
    rope = config.get("rope_parameters", {})
    for key, expected in {
        "mrope_interleaved": True,
        "mrope_section": [11, 11, 10],
        "partial_rotary_factor": 0.25,
        "rope_theta": 10000000,
        "rope_type": "default",
    }.items():
        if rope.get(key) != expected:
            raise ValueError(f"rope_parameters.{key}: expected {expected!r}, got {rope.get(key)!r}")
    if config.get("id2label") != {"0": "LABEL_0"} or config.get("label2id") != {"LABEL_0": 0}:
        raise ValueError("Kreflux-Reward-9B must expose exactly one scalar label")
    if any(key.endswith("_config") for key in config):
        raise ValueError("unexpected multimodal config in text-only reward checkpoint")


def read_safetensors_inventory(path: Path) -> dict[str, tuple[str, tuple[int, ...]]]:
    with path.open("rb") as source:
        header_len = int.from_bytes(source.read(8), "little")
        if header_len <= 0 or header_len > 16 * 1024 * 1024:
            raise ValueError(f"invalid safetensors header length {header_len}")
        header = json.loads(source.read(header_len))
    return {
        name: (info["dtype"], tuple(info["shape"]))
        for name, info in header.items()
        if name != "__metadata__"
    }


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(16 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def validate_tensor_inventory(
    inventory: dict[str, tuple[str, tuple[int, ...]]],
    expected: dict[str, tuple[int, ...]],
) -> None:
    actual = set(inventory)
    wanted = set(expected)
    if extra := sorted(actual - wanted):
        raise ValueError(f"unexpected tensor {extra[0]!r}")
    if missing := sorted(wanted - actual):
        raise ValueError(f"missing tensor {missing[0]!r}")
    for name, shape in expected.items():
        dtype, actual_shape = inventory[name]
        if dtype != "BF16":
            raise ValueError(f"{name}: dtype {dtype}, expected BF16")
        if tuple(actual_shape) != tuple(shape):
            raise ValueError(f"{name}: shape {actual_shape}, expected {shape}")


def validate_tokenizer(model: Path) -> None:
    tokenizer_path = model / "tokenizer.json"
    tokenizer_config_path = model / "tokenizer_config.json"
    template_path = model / "chat_template.jinja"
    if file_sha256(tokenizer_path) != TOKENIZER_SHA256:
        raise ValueError("tokenizer.json does not match the pinned SHA-256")
    if file_sha256(tokenizer_config_path) != TOKENIZER_CONFIG_SHA256:
        raise ValueError("tokenizer_config.json does not match the pinned SHA-256")
    if file_sha256(template_path) != CHAT_TEMPLATE_SHA256:
        raise ValueError("chat_template.jinja does not match the pinned SHA-256")
    tokenizer = json.loads(tokenizer_path.read_text(encoding="utf-8"))
    if tokenizer.get("model", {}).get("type") != "BPE":
        raise ValueError("Kreflux-Reward-9B requires a BPE tokenizer")
    if tokenizer.get("normalizer") != {"type": "NFC"}:
        raise ValueError("Kreflux-Reward-9B requires the NFC tokenizer normalizer")
    tokenizer_config = json.loads(tokenizer_config_path.read_text(encoding="utf-8"))
    if tokenizer_config.get("bos_token") is not None:
        raise ValueError("Kreflux-Reward-9B requires no BOS token")
    if tokenizer_config.get("eos_token") != "<|im_end|>":
        raise ValueError("Kreflux-Reward-9B requires EOS=<|im_end|>")
    if tokenizer_config.get("pad_token") != "<|endoftext|>":
        raise ValueError("Kreflux-Reward-9B requires PAD=<|endoftext|>")


def validate_source(model: Path) -> None:
    config_path = model / "config.json"
    if file_sha256(config_path) != CONFIG_SHA256:
        raise ValueError("config.json does not match the pinned SHA-256")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    validate_config(config)
    validate_tokenizer(model)
    weights = model / "model.safetensors"
    if not weights.is_file():
        raise FileNotFoundError(f"missing {weights}")
    if weights.stat().st_size != MODEL_SIZE:
        raise ValueError(
            f"model.safetensors size {weights.stat().st_size}, expected {MODEL_SIZE}"
        )
    digest = file_sha256(weights)
    if digest != MODEL_SHA256:
        raise ValueError(
            f"model.safetensors SHA-256 {digest}, expected {MODEL_SHA256}"
        )
    validate_tensor_inventory(
        read_safetensors_inventory(weights),
        expected_tensor_shapes(config),
    )


def _run_llama_converter(
    model: Path,
    outfile: Path,
    llama_cpp: Path,
    outtype: str,
) -> None:
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as wrapper:
        wrapper.write(_LLAMA_CONVERTER)
        wrapper_path = Path(wrapper.name)
    try:
        subprocess.run(
            [
                sys.executable,
                str(wrapper_path),
                str(llama_cpp),
                str(model),
                str(outfile),
                outtype,
            ],
            check=True,
        )
    finally:
        wrapper_path.unlink(missing_ok=True)


def expected_output_head_type(quant: str) -> int:
    if quant == "f16":
        return GGML_F16
    if quant == "f32":
        return GGML_F32
    return GGML_BF16


def validate_output_contract(
    metadata: dict[str, object],
    tensors: dict[str, tuple[int, tuple[int, ...], int]],
    quant: str = "bf16",
) -> None:
    if metadata.get("general.architecture") != "qwen35":
        raise ValueError(
            f"output architecture {metadata.get('general.architecture')!r} != 'qwen35'"
        )
    if metadata.get("qwen35.block_count") != 32:
        raise ValueError(
            f"output block_count {metadata.get('qwen35.block_count')!r} != 32"
        )
    if metadata.get("qwen35.embedding_length") != 4096:
        raise ValueError("output is missing qwen35.embedding_length=4096")
    if metadata.get("qwen35.context_length") != 262144:
        raise ValueError("output is missing qwen35.context_length=262144")
    if metadata.get("qwen35.classifier.task") != "scalar_reward":
        raise ValueError("output is missing qwen35.classifier.task=scalar_reward")
    if metadata.get("qwen35.classifier.prompt_format") != "kreflux_reward_v1":
        raise ValueError("output is missing qwen35.classifier.prompt_format=kreflux_reward_v1")
    if metadata.get("qwen35.classifier.num_labels") != 1:
        raise ValueError("output is missing qwen35.classifier.num_labels=1")
    if metadata.get("qwen35.pooling_type") != 3:
        raise ValueError("output is missing qwen35.pooling_type=3")
    if metadata.get("qwen35.classifier.source_sha256") != MODEL_SHA256:
        raise ValueError("output is missing the pinned source SHA-256")
    if metadata.get("tokenizer.ggml.normalizer.nfc") is not True:
        raise ValueError("output is missing tokenizer.ggml.normalizer.nfc=true")
    if metadata.get("tokenizer.ggml.eos_token_id") != 248046:
        raise ValueError("output EOS token id is not 248046")
    if metadata.get("tokenizer.ggml.padding_token_id") != 248044:
        raise ValueError("output padding token id is not 248044")
    if "tokenizer.ggml.bos_token_id" in metadata:
        raise ValueError("output unexpectedly declares a BOS token")
    if len(tensors) != 427:
        raise ValueError(f"output has {len(tensors)} tensors, expected 427")
    if "output.weight" in tensors:
        raise ValueError("output unexpectedly contains an LM head output.weight")
    if any(name.startswith("blk.32.") for name in tensors):
        raise ValueError("output unexpectedly contains an MTP block")
    if "cls.output.weight" not in tensors:
        raise ValueError("output is missing cls.output.weight")
    head_type, head_dims, _ = tensors["cls.output.weight"]
    if head_dims != (4096, 1):
        raise ValueError(
            f"cls.output.weight GGML dims {head_dims} != (4096, 1)"
        )
    expected_head_type = expected_output_head_type(quant)
    if head_type != expected_head_type:
        raise ValueError(
            f"cls.output.weight type {head_type} is not {expected_head_type} for {quant}"
        )


def validate_output_gguf(path: Path, quant: str = "bf16") -> None:
    metadata, tensors = read_gguf_directory(path)
    validate_output_contract(metadata, tensors, quant)


def convert(
    model: Path,
    outfile: Path,
    llama_cpp: Path,
    quant: str = "bf16",
) -> None:
    if quant not in QUANT_CHOICES:
        raise ValueError(f"unsupported quant {quant!r}; expected one of {QUANT_CHOICES}")
    if outfile.exists():
        raise FileExistsError(outfile)
    if not (llama_cpp / "convert_hf_to_gguf.py").is_file():
        raise FileNotFoundError(f"missing llama.cpp converter under {llama_cpp}")
    validate_source(model)
    outfile.parent.mkdir(parents=True, exist_ok=True)
    direct_type = quant if quant in ("bf16", "f16", "f32") else "bf16"
    if direct_type == quant:
        _run_llama_converter(model, outfile, llama_cpp, direct_type)
    else:
        temporary = outfile.with_name(outfile.name + ".bf16.tmp")
        if temporary.exists():
            raise FileExistsError(temporary)
        try:
            _run_llama_converter(model, temporary, llama_cpp, direct_type)
            quantize_gguf(
                temporary,
                outfile,
                target_format=quant,
                keep=("cls.output.weight",),
            )
        finally:
            temporary.unlink(missing_ok=True)
    validate_output_gguf(outfile, quant)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="Kreflux-Reward-9B model directory")
    parser.add_argument("--llama-cpp", required=True, type=Path, help="pinned llama.cpp checkout")
    parser.add_argument("--outfile", required=True, type=Path, help="output GGUF path")
    parser.add_argument("--quant", choices=QUANT_CHOICES, default="bf16")
    args = parser.parse_args()
    convert(args.model, args.outfile, args.llama_cpp, args.quant)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
