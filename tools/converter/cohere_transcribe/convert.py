"""Convert CohereLabs/cohere-transcribe-2.0 to a Cohere ASR v2 GGUF.

The checkpoint is a BF16 encoder-decoder Transformer:

* a 48-layer FastConformer encoder (1280 wide, 8 heads, conv kernel 9),
* an 8-layer decoder (1024 wide, 8 query / 4 KV heads, cross-attention),
* a tied 16384-token BPE embedding and a 128-bin log-mel front end.

The smaller ``cohere-transcribe-2.0-nano`` checkpoint keeps the same
contract with a narrower encoder (768 wide, 24 layers) and a shallower
decoder (4 layers); both are described by the profile table below, which
the converter detects from the released ``config.json`` and records in the
GGUF as ``cohere_asr_v2.profile``.

The converter streams ``model.safetensors``, validates the full tensor
inventory against the released contract, and writes a self-contained GGUF:
the tokenizer JSON, the processor contract and the prompt template are
embedded as metadata. The default output is BF16, which is the source dtype
and therefore lossless. ``--outtype f16``/``f32`` change the projection
storage; ``--outtype q8_0``/``q4_0``/``q4_k`` first write the BF16 file and
then run the repository's shared quantizer, keeping the tied embedding/head
in BF16 so the embedding row lookup stays exact.

Usage:

    models/.venv/bin/python -m tools.converter.cohere_transcribe.convert \
        models/cohere-transcribe-2.0 models/cohere-transcribe-2.0-bf16.gguf

    models/.venv/bin/python -m tools.converter.cohere_transcribe.convert \
        models/cohere-transcribe-2.0-nano models/cohere-transcribe-2.0-nano-bf16.gguf

    models/.venv/bin/python -m tools.converter.cohere_transcribe.convert \
        models/cohere-transcribe-2.0 models/cohere-transcribe-2.0-q4_k.gguf \
        --outtype q4_k
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import struct
import sys
from collections.abc import Iterator
from pathlib import Path

import numpy as np

from tools.converter.utils.gguf import (
    GGML_Q4K,
    GGML_Q4_0,
    GGML_Q4_1,
    GGML_Q5K,
    GGML_Q6K,
    GGML_Q8_0,
    GGML_BF16,
    GGML_F16,
    GGML_F32,
    GgufWriter,
    _read_gguf,
    _tensor_nbytes,
    f32_to_bf16,
    f32_to_f16,
    gguf_dims,
    open_safetensors,
)
from tools.converter.cohere_transcribe.frontend import frontend_tables

ARCH = "cohere_asr_v2"
KP = "cohere_asr_v2"
TOKENIZER_SHA256 = "e1d0e811976d86979b8d4320d26b52c626b45588b1d9bb39846613bdb054fee5"
PROCESSOR_SHA256 = "c6b8badb39b4621af0348edf9c2fca088ff178d8b6e664933c5023ced493b773"
GENERATION_SHA256 = "66f1c7bee7c16a0ec29b660a9c178693aa3aebc527b5b49491eae5485f947bf4"

# The released checkpoints of the Cohere Transcribe 2 family. The profile is
# detected from `config.json`, whose SHA256 pins the whole configuration
# contract; every other hash pins the files the converter reads.
PROFILES: dict[str, dict] = {
    "2.0": {
        "config_sha256": "ef82fbeab78cb16d616784ca68a0b718c1fefde75bb22de1703fb7a9fa006a68",
        "source_sha256": "fa297096a0ca09110b7d21c89a8987ed5e8bfbd377809221dd45f0da11319e30",
        "source_bytes": 4_294_823_566,
        "tensors": 1827,
        "encoder_hidden_size": 1280,
        "encoder_layers": 48,
        "encoder_ffn_dim": 3840,
        "decoder_layers": 8,
        "decoder_encoder_hidden_size": 1280,
        "word_boundary_layer": 24,
    },
    "2.0-nano": {
        "config_sha256": "257e3681520efc671c34dc065cb04efdb93cb0688ace7654ea2662e5ee506d95",
        "source_sha256": "4b59b6cec716eb988ac7e2e519293d42c5ddd6c615f58914849508f6d2bedc14",
        "source_bytes": 912_147_414,
        "tensors": 939,
        "encoder_hidden_size": 768,
        "encoder_layers": 24,
        "encoder_ffn_dim": 2304,
        "decoder_layers": 4,
        "decoder_encoder_hidden_size": 768,
        "word_boundary_layer": 18,
    },
}

MATRIX_TYPES = {"bf16", "f16", "f32"}
QUANTIZED_TYPES = {"q8_0", "q4_0", "q4_1", "q4_k", "q5_k", "q6_k"}
FILE_TYPES = {
    "f32": 0,
    "f16": 1,
    "bf16": 32,
    "q8_0": 7,
    "q4_0": 2,
    "q4_1": 3,
    "q4_k": 14,
    "q5_k": 16,
    "q6_k": 18,
}
QUANT_TYPES = {
    "q8_0": GGML_Q8_0,
    "q4_0": GGML_Q4_0,
    "q4_1": GGML_Q4_1,
    "q4_k": GGML_Q4K,
    "q5_k": GGML_Q5K,
    "q6_k": GGML_Q6K,
}

SKIPPED = [re.compile(r"encoder\.layers\.\d+\.conv\.batch_norm\.num_batches_tracked")]
CHUNK_BYTES = 8 * 1024 * 1024


def read_json(model_dir: Path, name: str) -> dict:
    with (model_dir / name).open(encoding="utf-8") as source:
        return json.load(source)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require_sha256(path: Path, expected: str) -> None:
    require(path.is_file(), f"missing {path.name}")
    actual = sha256_file(path)
    require(actual == expected, f"unexpected {path.name} SHA256 {actual}; expected {expected}")


def detect_profile(model_dir: Path) -> tuple[str, dict]:
    """The profile of the checkpoint in `model_dir`, detected from its config."""
    config_path = model_dir / "config.json"
    require(config_path.is_file(), "missing config.json")
    digest = sha256_file(config_path)
    for name, profile in PROFILES.items():
        if profile["config_sha256"] == digest:
            return name, profile
    raise ValueError(f"unknown config.json SHA256 {digest}; expected one of the released profiles")


def validate_contract(
    model_dir: Path, profile: dict
) -> tuple[dict, dict, dict, dict, bytes]:
    require_sha256(model_dir / "processor_config.json", PROCESSOR_SHA256)
    require_sha256(model_dir / "generation_config.json", GENERATION_SHA256)
    require_sha256(model_dir / "tokenizer.json", TOKENIZER_SHA256)
    cfg = read_json(model_dir, "config.json")
    proc = read_json(model_dir, "processor_config.json")
    gen = read_json(model_dir, "generation_config.json")
    tokenizer_bytes = (model_dir / "tokenizer.json").read_bytes()
    tok = json.loads(tokenizer_bytes)

    require(cfg.get("model_type") == "cohere_asr_v2", "config model_type is not cohere_asr_v2")
    require(
        cfg.get("architectures") == ["CohereAsrV2ForConditionalGeneration"],
        "unexpected architectures",
    )
    require(cfg.get("is_encoder_decoder") is True, "expected an encoder-decoder checkpoint")
    require(cfg.get("tie_word_embeddings") is True, "expected tied word embeddings")
    require(cfg.get("vocab_size") == 16384, "unexpected vocabulary size")
    require(cfg.get("pad_token_id") == 2, "unexpected pad token")
    require(cfg.get("bos_token_id") == 4, "unexpected bos token")
    require(cfg.get("eos_token_id") == 3, "unexpected eos token")
    require(cfg.get("decoder_start_token_id") == 13764, "unexpected decoder start token")

    enc = cfg.get("encoder_config", {})
    dec = cfg.get("decoder_config", {})
    expected_enc = {
        "model_type": "cohere_asr_v2_encoder",
        "hidden_size": profile["encoder_hidden_size"],
        "num_hidden_layers": profile["encoder_layers"],
        "num_attention_heads": 8,
        "intermediate_size": profile["encoder_ffn_dim"],
        "attention_bias": False,
        "mlp_bias": True,
        "rms_norm_eps": 2.44140625e-10,
        "convolution_bias": True,
        "conv_kernel_size": 9,
        "subsampling_factor": 8,
        "subsampling_conv_channels": 256,
        "subsampling_conv_kernel_size": 3,
        "subsampling_conv_stride": 2,
        "num_mel_bins": 128,
        "attention_output_bias": True,
        "feed_forward_residual_scale": 0.5,
        "qk_norm": True,
        "subsampling_act": "silu",
    }
    for key, value in expected_enc.items():
        require(enc.get(key) == value, f"encoder_config.{key} is not {value!r}")
    require(
        enc.get("rope_parameters") == {"rope_type": "default", "rope_theta": 10000.0},
        "unexpected encoder RoPE parameters",
    )

    expected_dec = {
        "model_type": "cohere_asr_v2_decoder",
        "vocab_size": 16384,
        "hidden_size": 1024,
        "num_hidden_layers": profile["decoder_layers"],
        "num_attention_heads": 8,
        "num_key_value_heads": 4,
        "head_dim": 128,
        "intermediate_size": 3072,
        "rms_norm_eps": 2.44140625e-10,
        "attention_bias": False,
        "mlp_bias": False,
        "max_position_embeddings": 4096,
        "pad_token_id": 2,
        "bos_token_id": 4,
        "eos_token_id": 3,
        "encoder_hidden_size": profile["decoder_encoder_hidden_size"],
    }
    for key, value in expected_dec.items():
        require(dec.get(key) == value, f"decoder_config.{key} is not {value!r}")
    require(
        dec.get("rope_parameters") == {"rope_type": "default", "rope_theta": 10000.0},
        "unexpected decoder RoPE parameters",
    )

    align = cfg.get("alignment_head_config", {})
    expected_align = {
        "model_type": "cohere_asr_v2_alignment_head",
        "word_timestamp_layer": 8,
        "vocab_size": 14965,
        "hidden_size": 256,
        "kernel_size": 5,
        "word_boundary_dilations": [1, 2, 4, 8],
        "word_boundary_layer": profile["word_boundary_layer"],
    }
    for key, value in expected_align.items():
        require(align.get(key) == value, f"alignment_head_config.{key} is not {value!r}")

    fe = proc.get("feature_extractor", {})
    expected_fe = {
        "feature_extractor_type": "CohereAsrFeatureExtractor",
        "feature_size": 128,
        "sampling_rate": 16000,
        "n_fft": 512,
        "win_length": 400,
        "hop_length": 160,
        "preemphasis": 0.97,
        "padding_value": 0.0,
        "dither": 1e-05,
        "max_audio_clip_s": 35,
        "overlap_chunk_second": 5,
        "padding_side": "right",
        "return_attention_mask": True,
    }
    for key, value in expected_fe.items():
        require(fe.get(key) == value, f"feature_extractor.{key} is not {value!r}")
    require(proc.get("subsampling_factor") == 8, "unexpected processor subsampling factor")
    require(
        proc.get("prompt_template")
        == [
            "\u2581",
            "<|startofcontext|>",
            "<|startoftranscript|>",
            "<|pnc|>",
            "<|{transcript_mode}|>",
            "<|{language}|>",
        ],
        "unexpected prompt template",
    )
    languages = proc.get("prompt_slots", {}).get("language", {})
    modes = proc.get("prompt_slots", {}).get("transcript_mode", {})
    require(
        languages.get("values")
        == ["ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh"],
        "unexpected language list",
    )
    require(languages.get("auto") == "unklang", "unexpected auto language token")
    require(modes.get("values") == ["verbatim", "clean"], "unexpected transcript modes")
    require(modes.get("default") == "verbatim", "unexpected default transcript mode")
    require(gen.get("max_length") == 512, "unexpected generation max_length")

    require(tok.get("model", {}).get("type") == "BPE", "tokenizer is not BPE")
    require(tok["model"].get("byte_fallback") is True, "tokenizer lacks byte fallback")
    require(tok.get("pre_tokenizer") is None, "tokenizer unexpectedly pre-tokenizes")
    decoder = tok.get("decoder", {})
    require(decoder.get("type") == "Sequence", "unexpected tokenizer decoder")
    require(
        [entry.get("type") for entry in decoder.get("decoders", [])]
        == ["Replace", "ByteFallback", "Fuse", "Strip"],
        "unexpected tokenizer decoder chain",
    )
    vocab = tok["model"]["vocab"]
    added = {entry["id"]: entry["content"] for entry in tok.get("added_tokens", [])}
    require(len(vocab) == 16384, "tokenizer vocabulary size is not 16384")
    require(max(added) == 254, "unexpected added-token range")
    for token, token_id in {
        "<unk>": 0,
        "<pad>": 2,
        "<|endoftext|>": 3,
        "<|startoftranscript|>": 4,
        "<|pnc|>": 5,
        "<|startofcontext|>": 7,
        "\u2581": 13764,
    }.items():
        require(vocab.get(token) == token_id, f"token {token!r} is not id {token_id}")
    for token, token_id in {
        "<|verbatim|>": 221,
        "<|clean|>": 222,
        "<|unklang|>": 21,
        "<|en|>": 62,
        "<|zh|>": 50,
    }.items():
        require(vocab.get(token) == token_id, f"token {token!r} is not id {token_id}")
    return cfg, proc, gen, tok, tokenizer_bytes


def source_contract(model_dir: Path, profile: dict):
    cfg, proc, gen, tok, tokenizer_bytes = validate_contract(model_dir, profile)
    model_path = model_dir / "model.safetensors"
    require(model_path.is_file(), "missing model.safetensors")
    require(model_path.stat().st_size == profile["source_bytes"], "unexpected model.safetensors size")
    require_sha256(model_path, profile["source_sha256"])
    source = open_safetensors(model_path)
    header = {name: info for name, info in source.header.items() if name != "__metadata__"}
    require(len(header) == profile["tensors"], "unexpected safetensors tensor count")
    metadata = source.header.get("__metadata__") or {}
    require(metadata.get("residual_stream_scale") == "64", "unexpected residual_stream_scale")
    return cfg, proc, gen, tok, tokenizer_bytes, source, header


def bf16_to_f32_bytes(raw: bytes) -> bytes:
    values = np.frombuffer(raw, dtype="<u2")
    return (values.astype(np.uint32) << np.uint32(16)).view(np.float32).tobytes()


def tensor_payload(
    source,
    key: str,
    expected_shape: tuple[int, ...],
    *,
    outtype: str,
    dims: tuple[int, ...] | None = None,
) -> tuple[int, tuple[int, ...], bytes]:
    info = source.header[key]
    require(info["dtype"] == "BF16", f"{key}: expected BF16 source, got {info['dtype']}")
    require(tuple(info["shape"]) == expected_shape, f"{key}: unexpected shape {info['shape']}")
    tensor = source.get(key)
    raw = tensor.raw
    require(len(raw) == math.prod(expected_shape) * 2, f"{key}: truncated payload")
    shape = gguf_dims(expected_shape) if dims is None else dims
    if outtype == "bf16":
        return GGML_BF16, shape, raw
    f32 = np.frombuffer(bf16_to_f32_bytes(raw), dtype="<f4")
    if outtype == "f32":
        return GGML_F32, shape, f32.astype("<f4").tobytes()
    require(outtype == "f16", f"{key}: unsupported matrix type {outtype}")
    require(
        np.isfinite(f32).all() and float(np.abs(f32).max(initial=0.0)) <= 65504.0,
        f"{key}: values do not fit F16",
    )
    return GGML_F16, shape, f32.astype("<f2").tobytes()


def convert(model_dir: Path, output: Path, outtype: str) -> dict[str, tuple[int, tuple[int, ...], int]]:
    profile_name, profile = detect_profile(model_dir)
    cfg, proc, gen, tok, tokenizer_bytes, source, header = source_contract(model_dir, profile)
    enc = cfg["encoder_config"]
    dec = cfg["decoder_config"]
    n_enc = enc["num_hidden_layers"]
    n_dec = dec["num_hidden_layers"]
    matrix_type = outtype if outtype in MATRIX_TYPES else "bf16"

    quantized = outtype in QUANTIZED_TYPES
    actual_output = output
    if quantized:
        output = output.with_name(f".{output.name}.bf16")
    partial = output.with_name(f".{output.name}.partial")
    if output.exists() or partial.exists():
        raise FileExistsError(output)

    writer = GgufWriter(partial)
    writer.add_meta("general.architecture", ARCH)
    writer.add_meta("general.name", "Cohere Transcribe 2" + ("" if profile_name == "2.0" else " Nano"))
    writer.add_meta("general.license", "apache-2.0")
    writer.add_meta("general.file_type", FILE_TYPES[outtype])
    writer.add_meta(f"{KP}.profile", profile_name)
    writer.add_meta(f"{KP}.source_sha256", profile["source_sha256"])
    writer.add_meta(f"{KP}.vocab_size", cfg["vocab_size"])
    writer.add_meta(f"{KP}.encoder.n_layers", n_enc)
    writer.add_meta(f"{KP}.encoder.d_model", enc["hidden_size"])
    writer.add_meta(f"{KP}.encoder.n_heads", enc["num_attention_heads"])
    writer.add_meta(f"{KP}.encoder.head_dim", enc["hidden_size"] // enc["num_attention_heads"])
    writer.add_meta(f"{KP}.encoder.ffn_dim", enc["intermediate_size"])
    writer.add_meta(f"{KP}.encoder.conv_kernel", enc["conv_kernel_size"])
    writer.add_meta(f"{KP}.encoder.subsampling_factor", enc["subsampling_factor"])
    writer.add_meta(f"{KP}.encoder.subsampling_channels", enc["subsampling_conv_channels"])
    writer.add_meta(f"{KP}.encoder.rms_norm_eps", float(enc["rms_norm_eps"]))
    writer.add_meta(f"{KP}.encoder.rope_theta", float(enc["rope_parameters"]["rope_theta"]))
    writer.add_meta(
        f"{KP}.encoder.ff_residual_scale", float(enc["feed_forward_residual_scale"])
    )
    writer.add_meta(f"{KP}.encoder.qk_norm", bool(enc["qk_norm"]))
    writer.add_meta(f"{KP}.decoder.n_layers", n_dec)
    writer.add_meta(f"{KP}.decoder.d_model", dec["hidden_size"])
    writer.add_meta(f"{KP}.decoder.n_heads", dec["num_attention_heads"])
    writer.add_meta(f"{KP}.decoder.n_kv_heads", dec["num_key_value_heads"])
    writer.add_meta(f"{KP}.decoder.head_dim", dec["head_dim"])
    writer.add_meta(f"{KP}.decoder.ffn_dim", dec["intermediate_size"])
    writer.add_meta(f"{KP}.decoder.max_ctx", dec["max_position_embeddings"])
    writer.add_meta(f"{KP}.decoder.rms_norm_eps", float(dec["rms_norm_eps"]))
    writer.add_meta(f"{KP}.decoder.rope_theta", float(dec["rope_parameters"]["rope_theta"]))
    writer.add_meta(f"{KP}.decoder.start_token_id", cfg["decoder_start_token_id"])
    writer.add_meta(f"{KP}.decoder.max_length", int(gen["max_length"]))
    writer.add_meta(f"{KP}.decoder.eos_token_id", cfg["eos_token_id"])
    writer.add_meta(f"{KP}.decoder.encoder_hidden_size", dec["encoder_hidden_size"])
    writer.add_meta(f"{KP}.residual_stream_scale", 64.0)
    writer.add_meta(f"{KP}.audio.sample_rate", proc["feature_extractor"]["sampling_rate"])
    writer.add_meta(f"{KP}.audio.n_mels", proc["feature_extractor"]["feature_size"])
    writer.add_meta(f"{KP}.audio.n_fft", proc["feature_extractor"]["n_fft"])
    writer.add_meta(f"{KP}.audio.hop_length", proc["feature_extractor"]["hop_length"])
    writer.add_meta(f"{KP}.audio.win_length", proc["feature_extractor"]["win_length"])
    writer.add_meta(f"{KP}.audio.preemphasis", float(proc["feature_extractor"]["preemphasis"]))
    writer.add_meta(f"{KP}.audio.dither", float(proc["feature_extractor"]["dither"]))
    writer.add_meta(f"{KP}.audio.max_clip_s", proc["feature_extractor"]["max_audio_clip_s"])
    writer.add_meta(
        f"{KP}.audio.overlap_chunk_s", proc["feature_extractor"]["overlap_chunk_second"]
    )
    writer.add_meta(f"{KP}.supported_languages", proc["prompt_slots"]["language"]["values"])
    writer.add_meta(f"{KP}.transcript_modes", proc["prompt_slots"]["transcript_mode"]["values"])
    writer.add_meta(
        f"{KP}.auto_language_token", "<|" + proc["prompt_slots"]["language"]["auto"] + "|>"
    )
    writer.add_meta(f"{KP}.prompt_template", proc["prompt_template"])
    writer.add_meta(f"{KP}.timestamp_heads", "word_ctc_boundary")
    align_cfg = cfg["alignment_head_config"]
    writer.add_meta(
        f"{KP}.alignment.word_timestamp_layer", int(align_cfg["word_timestamp_layer"])
    )
    writer.add_meta(
        f"{KP}.alignment.word_boundary_layer", int(align_cfg["word_boundary_layer"])
    )
    writer.add_meta(f"{KP}.alignment.vocab_size", int(align_cfg["vocab_size"]))
    writer.add_meta(f"{KP}.alignment.hidden_size", int(align_cfg["hidden_size"]))
    writer.add_meta(f"{KP}.alignment.kernel_size", int(align_cfg["kernel_size"]))
    writer.add_meta(
        f"{KP}.alignment.dilations", [int(value) for value in align_cfg["word_boundary_dilations"]]
    )
    alignment_bytes = (model_dir / "alignment_tokenizer" / "tokenizer.json").read_bytes()
    alignment_json = json.loads(alignment_bytes)
    alignment_vocab = alignment_json["model"]["vocab"]
    require("▁" in alignment_vocab, "the alignment tokenizer has no word-start token")
    blank_id = int(alignment_vocab["▁"])
    require(
        blank_id == int(align_cfg["vocab_size"]) - 1,
        "the alignment tokenizer's blank is not the last class",
    )
    writer.add_meta(f"{KP}.alignment.blank_id", blank_id)
    writer.add_meta(
        f"{KP}.alignment.boundary_window_frames",
        int(proc["word_boundary_window_frames"]),
    )
    writer.add_meta(
        f"{KP}.alignment.boundary_penalty", float(proc["word_boundary_penalty"])
    )
    writer.add_meta(
        f"{KP}.alignment.boundary_min_duration_frames",
        int(proc["word_boundary_min_duration_frames"]),
    )

    writer.add_meta("tokenizer.ggml.model", "huggingface")
    writer.add_meta("tokenizer.huggingface.json", tokenizer_bytes.decode("utf-8"))
    writer.add_meta("tokenizer.huggingface.alignment_json", alignment_bytes.decode("utf-8"))
    writer.add_meta("tokenizer.ggml.bos_token_id", dec["bos_token_id"])
    writer.add_meta("tokenizer.ggml.eos_token_id", dec["eos_token_id"])
    writer.add_meta("tokenizer.ggml.padding_token_id", dec["pad_token_id"])
    writer.add_meta("tokenizer.ggml.unknown_token_id", 0)
    writer.add_meta("tokenizer.ggml.add_bos_token", False)
    writer.add_meta("tokenizer.ggml.add_eos_token", False)

    used: set[str] = set()
    inventory: dict[str, tuple[int, tuple[int, ...], int]] = {}
    counts = {"matrix": 0, "f32": 0}

    def add(name: str, key: str, kind: str = "matrix") -> None:
        require(key in header, f"missing source tensor {key}")
        used.add(key)
        shape = tuple(header[key]["shape"])
        if kind == "f32":
            info = source.header[key]
            require(info["dtype"] == "BF16", f"{key}: expected BF16 source")
            dims = gguf_dims(shape)
            nbytes = math.prod(shape) * 4

            def chunks() -> Iterator[bytes]:
                raw = bf16_to_f32_bytes(source.get(key).raw)
                require(len(raw) == nbytes, f"{key}: truncated payload")
                for offset in range(0, nbytes, CHUNK_BYTES):
                    yield raw[offset : offset + CHUNK_BYTES]

            writer.add_tensor_chunks(name, GGML_F32, dims, nbytes, chunks)
            inventory[name] = (GGML_F32, dims, nbytes)
            counts["f32"] += 1
            return
        if kind == "conv1x1":
            # A 1x1 convolution kernel is a projection with a trailing axis
            # of one; the GGUF keeps the two matrix dimensions.
            require(
                len(shape) == 3 and shape[2] == 1,
                f"{key}: expected a 1x1 kernel, got {shape}",
            )
            dims = gguf_dims(shape[:2])
        else:
            require(len(shape) == 2, f"{key}: a projection must be 2-D, got {shape}")
            dims = gguf_dims(shape)
        ggml_type = {
            "bf16": GGML_BF16,
            "f16": GGML_F16,
            "f32": GGML_F32,
        }[matrix_type]
        nbytes = math.prod(shape) * {GGML_BF16: 2, GGML_F16: 2, GGML_F32: 4}[ggml_type]

        def chunks() -> Iterator[bytes]:
            actual_type, actual_dims, raw = tensor_payload(
                source, key, shape, outtype=matrix_type, dims=dims
            )
            require(actual_type == ggml_type, f"{key}: unexpected output type")
            require(actual_dims == dims, f"{key}: unexpected output dims")
            require(len(raw) == nbytes, f"{key}: truncated payload")
            for offset in range(0, nbytes, CHUNK_BYTES):
                yield raw[offset : offset + CHUNK_BYTES]

        writer.add_tensor_chunks(name, ggml_type, dims, nbytes, chunks)
        inventory[name] = (ggml_type, dims, nbytes)
        counts["matrix"] += 1

    # The official feature extractor ignores the BF16 tables stored in the
    # checkpoint and rebuilds them in F32. Store the rebuilt tables so the
    # runtime follows the same contract.
    mel_fb, window = frontend_tables(proc["feature_extractor"])
    for name, values, shape in (
        ("fe.mel_fb", mel_fb, (1, 128, 257)),
        ("fe.window", window, (400,)),
    ):
        dims = gguf_dims(shape)
        raw = values.tobytes()
        writer.add_tensor(name, GGML_F32, dims, raw)
        inventory[name] = (GGML_F32, dims, len(raw))
    counts["f32"] += 2
    used.update(
        {
            "preprocessor.featurizer.fb",
            "preprocessor.featurizer.window",
        }
    )

    # 8x subsampling: 3x3 / depthwise / 1x1 / depthwise / 1x1.
    for index in (0, 2, 3, 5, 6):
        add(f"enc.pre.conv.{index}.weight", f"encoder.pre_encode.conv.{index}.weight", "f32")
        add(f"enc.pre.conv.{index}.bias", f"encoder.pre_encode.conv.{index}.bias", "f32")
    add("enc.pre.out.weight", "encoder.pre_encode.out.weight")
    add("enc.pre.out.bias", "encoder.pre_encode.out.bias", "f32")

    for layer in range(n_enc):
        src = f"encoder.layers.{layer}"
        dst = f"enc.blk.{layer}"
        for ff in (1, 2):
            add(f"{dst}.ff{ff}.norm.weight", f"{src}.norm_feed_forward{ff}.weight", "f32")
            for projection in ("gate", "up", "down"):
                add(
                    f"{dst}.ff{ff}.{projection}.weight",
                    f"{src}.feed_forward{ff}.{projection}_proj.weight",
                )
                add(
                    f"{dst}.ff{ff}.{projection}.bias",
                    f"{src}.feed_forward{ff}.{projection}_proj.bias",
                    "f32",
                )
        add(f"{dst}.attn.norm.weight", f"{src}.norm_self_att.weight", "f32")
        for projection in ("q", "k", "v"):
            add(
                f"{dst}.attn.{projection}.weight",
                f"{src}.self_attn.linear_{projection}.weight",
            )
        add(f"{dst}.attn.q_norm.weight", f"{src}.self_attn.q_norm.weight", "f32")
        add(f"{dst}.attn.k_norm.weight", f"{src}.self_attn.k_norm.weight", "f32")
        add(f"{dst}.attn.out.weight", f"{src}.self_attn.linear_out.weight")
        add(f"{dst}.attn.out.bias", f"{src}.self_attn.linear_out.bias", "f32")
        add(f"{dst}.conv.norm.weight", f"{src}.norm_conv.weight", "f32")
        add(f"{dst}.conv.pw1.weight", f"{src}.conv.pointwise_conv1.weight", "f32")
        add(f"{dst}.conv.pw1.bias", f"{src}.conv.pointwise_conv1.bias", "f32")
        add(f"{dst}.conv.dw.weight", f"{src}.conv.depthwise_conv.weight", "f32")
        add(f"{dst}.conv.dw.bias", f"{src}.conv.depthwise_conv.bias", "f32")
        add(f"{dst}.conv.bn.weight", f"{src}.conv.batch_norm.weight", "f32")
        add(f"{dst}.conv.bn.bias", f"{src}.conv.batch_norm.bias", "f32")
        add(f"{dst}.conv.bn.mean", f"{src}.conv.batch_norm.running_mean", "f32")
        add(f"{dst}.conv.bn.var", f"{src}.conv.batch_norm.running_var", "f32")
        add(f"{dst}.conv.pw2.weight", f"{src}.conv.pointwise_conv2.weight", "f32")
        add(f"{dst}.conv.pw2.bias", f"{src}.conv.pointwise_conv2.bias", "f32")
    add("enc.out_norm.weight", "encoder.final_norm.weight", "f32")

    dp = "transf_decoder._decoder"
    add("enc.bridge.weight", f"{dp}.encoder_bridge.weight")
    add("dec.emb.weight", f"{dp}.embedding.token_embedding.weight")
    for layer in range(n_dec):
        src = f"{dp}.layers.{layer}"
        dst = f"dec.blk.{layer}"
        add(f"{dst}.attn_norm.weight", f"{src}.self_norm.weight", "f32")
        for projection in ("q", "k", "v", "o"):
            add(
                f"{dst}.attn_{projection}.weight",
                f"{src}.self_attention.{projection}_proj.weight",
            )
        add(f"{dst}.attn_q_norm.weight", f"{src}.self_attention.q_norm.weight", "f32")
        add(f"{dst}.attn_k_norm.weight", f"{src}.self_attention.k_norm.weight", "f32")
        add(f"{dst}.cross_norm.weight", f"{src}.cross_norm.weight", "f32")
        for projection in ("q", "k", "v", "o"):
            add(
                f"{dst}.cross_{projection}.weight",
                f"{src}.cross_attention.{projection}_proj.weight",
            )
        add(f"{dst}.cross_q_norm.weight", f"{src}.cross_attention.q_norm.weight", "f32")
        add(f"{dst}.cross_k_norm.weight", f"{src}.cross_attention.k_norm.weight", "f32")
        add(f"{dst}.ffn_norm.weight", f"{src}.ffn_norm.weight", "f32")
        for projection in ("gate", "up", "down"):
            add(f"{dst}.ffn_{projection}.weight", f"{src}.ffn.{projection}_proj.weight")
    add("dec.out_norm.weight", f"{dp}.final_norm.weight", "f32")

    # The word timestamp (CTC) head and the word boundary head. The CTC head
    # is a 1x1 convolution over the encoder's block 8 output, so its weight
    # is a plain projection; the boundary head is a small dilated CNN over
    # the spectrogram frames.
    alignment_hidden = enc["hidden_size"]
    alignment_width = 256
    add("align.ts.head.weight", "aux_ctc.heads.8.net.1.weight", "conv1x1")
    add("align.ts.head.bias", "aux_ctc.heads.8.net.1.bias", "f32")
    add("align.bnd.proj.weight", "aux_ctc.boundary_head.enc_proj.weight")
    add("align.bnd.proj.bias", "aux_ctc.boundary_head.enc_proj.bias", "f32")
    add("align.bnd.sub", "aux_ctc.boundary_head.sub", "f32")
    add("align.bnd.mel.weight", "aux_ctc.boundary_head.mel_proj.weight", "f32")
    add("align.bnd.mel.bias", "aux_ctc.boundary_head.mel_proj.bias", "f32")
    for block in range(4):
        src = f"aux_ctc.boundary_head.blocks.{block}"
        dst = f"align.bnd.blk.{block}"
        add(f"{dst}.norm.weight", f"{src}.norm.weight", "f32")
        add(f"{dst}.norm.bias", f"{src}.norm.bias", "f32")
        add(f"{dst}.conv.weight", f"{src}.conv.weight", "f32")
        add(f"{dst}.conv.bias", f"{src}.conv.bias", "f32")
        add(f"{dst}.pw.weight", f"{src}.pw.weight", "f32")
        add(f"{dst}.pw.bias", f"{src}.pw.bias", "f32")
    add("align.bnd.out.weight", "aux_ctc.boundary_head.out.weight", "f32")
    add("align.bnd.out.bias", "aux_ctc.boundary_head.out.bias", "f32")
    require(alignment_hidden == enc["hidden_size"], "unexpected encoder width")
    require(alignment_width == 256, "unexpected alignment head width")

    leftover = [
        name
        for name in header
        if name not in used and not any(pattern.fullmatch(name) for pattern in SKIPPED)
    ]
    require(not leftover, f"{len(leftover)} tensors were not converted: {leftover[:8]}")
    skipped = [name for name in header if name not in used]
    if skipped:
        print(f"skipped {len(skipped)} training tensors (batch-norm counters)")

    partial.touch(exist_ok=False)
    try:
        writer.write()
        os.replace(partial, output)
    finally:
        partial.unlink(missing_ok=True)
    print(
        f"wrote {output}: {counts['matrix']} projections ({matrix_type}), "
        f"{counts['f32']} F32 vectors/convolutions"
    )

    if quantized:
        from tools.converter.utils.quantize_gguf import quantize_gguf

        if actual_output.exists():
            raise FileExistsError(actual_output)
        # The word timestamp heads are a few kilobytes of small matrices
        # and they decide the word boundaries, so they keep their float
        # type instead of crossing to a 4-bit block format.
        keep = ("dec.emb.weight",) + tuple(
            sorted(name for name in inventory if name.startswith("align."))
        )
        quantize_gguf(
            output,
            actual_output,
            target_format=outtype,
            keep=keep,
            progress_every=200,
        )
        output.unlink()
        print(f"wrote {actual_output}: {outtype} (dec.emb.weight kept BF16)")
    return inventory


def expected_quantized_inventory(
    inventory: dict[str, tuple[int, tuple[int, ...], int]], outtype: str
) -> dict[str, tuple[int, tuple[int, ...]]]:
    target = QUANT_TYPES.get(outtype)
    expected = {}
    for name, (ggml_type, dims, _nbytes) in inventory.items():
        if outtype not in QUANTIZED_TYPES:
            final_type = ggml_type
        elif ggml_type == GGML_F32:
            final_type = GGML_F32
        elif name == "dec.emb.weight":
            final_type = GGML_BF16
        elif name.startswith("align."):
            # The timestamp heads stay in their source float type; see
            # the `keep` list in `convert`.
            final_type = ggml_type
        else:
            require(target is not None, f"missing quantized type for {outtype}")
            final_type = target
        expected[name] = (final_type, dims)
    return expected


def verify(
    output: Path,
    inventory: dict[str, tuple[int, tuple[int, ...], int]],
    outtype: str,
) -> None:
    metadata, tensors = _read_gguf(output)
    require(metadata.get("general.architecture") == ARCH, "wrong GGUF architecture")
    require(metadata.get("general.file_type") == FILE_TYPES[outtype], "wrong GGUF file type")
    profile_name = metadata.get(f"{KP}.profile")
    require(profile_name in PROFILES, f"unknown Cohere ASR v2 profile {profile_name!r}")
    profile = PROFILES[profile_name]
    require(
        metadata.get(f"{KP}.source_sha256") == profile["source_sha256"],
        "wrong source SHA256",
    )
    require(
        metadata.get(f"{KP}.timestamp_heads") == "word_ctc_boundary",
        "unexpected timestamp heads",
    )
    require(
        "tokenizer.huggingface.alignment_json" in metadata,
        "missing embedded alignment tokenizer",
    )
    require("tokenizer.huggingface.json" in metadata, "missing embedded tokenizer")
    expected = expected_quantized_inventory(inventory, outtype)
    require(set(tensors) == set(expected), "GGUF tensor inventory differs from the contract")
    for name, (ggml_type, dims) in expected.items():
        actual_type, actual_dims, nbytes, _offset = tensors[name]
        require(actual_type == ggml_type, f"{name}: GGUF type {actual_type} != {ggml_type}")
        require(actual_dims == dims, f"{name}: GGUF dims {actual_dims} != {dims}")
        require(nbytes == _tensor_nbytes(actual_type, actual_dims), f"{name}: bad payload size")
    print(f"verified {len(tensors)} tensors ({outtype}): {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--outtype",
        choices=sorted(MATRIX_TYPES | QUANTIZED_TYPES),
        default="bf16",
        help="projection storage; BF16 is the lossless source dtype",
    )
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    inventory = convert(args.model_dir, args.output, args.outtype)
    if args.verify:
        verify(args.output, inventory, args.outtype)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, FileNotFoundError, FileExistsError, KeyError) as error:
        print(f"error: {error}", file=sys.stderr)
        raise SystemExit(1)
