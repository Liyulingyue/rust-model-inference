"""Shape-contract tests for the Qwen4 FP8 converter.

The test builds a tiny synthetic checkpoint with the same tensor layout as
Qwen/Qwen4-35B-A3B-FP8: block-scaled FP8 expert projections, a per-tensor
scaled PLE table split into shards, hyper-connection tensors, both attention
layer types, an MTP block and a one-block Qwen3-VL vision tower.
"""
import json
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

from tools.converter.qwen4exp.convert import (
    ConversionError,
    convert,
    convert_mmproj,
    expected_text_shapes,
    expected_vision_shapes,
    read_tokenizer,
    verify_manifest,
)
from tools.converter.utils.gguf import (
    GGML_F32,
    GGML_Q4K,
    GGML_Q8_0,
    f32_to_bf16,
    read_gguf_directory,
    read_gguf_tensor_bytes,
)
from tools.converter.utils.kquants import quantize_k

DTYPE_BYTES = {"BF16": 2, "F32": 4, "F8_E4M3": 1, "I64": 8}


def _config() -> dict:
    return {
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "model_type": "qwen4_moe",
        "_name_or_path": "synthetic-qwen4",
        "image_token_id": 30,
        "quantization_config": {
            "quant_method": "fp8",
            "weight_block_size": [128, 128],
        },
        "text_config": {
            "model_type": "qwen4_moe_text",
            "hidden_size": 128,
            "num_hidden_layers": 4,
            "layer_types": ["linear_attention", "linear_attention",
                            "linear_attention", "full_attention"],
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "num_experts": 2,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": 16,
            "shared_expert_intermediate_size": 16,
            "hc_count": 2,
            "hc_lowrank": 8,
            "indexer_n_heads": 2,
            "indexer_head_dim": 8,
            "indexer_budget": 16,
            "indexer_compress_ratio": 2,
            "ngram_size": 3,
            "heads_per_ngram": 2,
            "ple_conv_kernel_size": 4,
            "ple_layer_ids": [2],
            "split_ngram_parts": 3,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
            "linear_key_head_dim": 8,
            "linear_value_head_dim": 16,
            "linear_conv_kernel_dim": 4,
            "max_position_embeddings": 128,
            "rms_norm_eps": 1e-6,
            "full_attention_interval": 4,
            "mtp_num_hidden_layers": 1,
            "mtp": {"num_hidden_layers": 1},
            "vocab_size": 32,
            "eos_token_id": 31,
            "rope_parameters": {
                "rope_theta": 10000000,
                "mrope_section": [11, 11, 10],
                "partial_rotary_factor": 0.25,
            },
        },
        "vision_config": {
            "hidden_size": 16,
            "depth": 1,
            "intermediate_size": 32,
            "out_hidden_size": 64,
            "patch_size": 2,
            "temporal_patch_size": 2,
            "in_channels": 3,
            "num_heads": 2,
            "num_position_embeddings": 4,
            "spatial_merge_size": 2,
        },
    }


def _dtype_for(name: str, shape: tuple[int, ...]) -> str:
    if name.endswith(("layer_multipliers", "ngram_heads_offsets", "ngram_heads_vocab_sizes")):
        return "I64"
    if name.endswith(".weight_scale_inv"):
        return "F32"
    if name.endswith("ngram_embedding.weight_scale"):
        return "BF16"
    if name.endswith(".weight_scale"):
        return "BF16"
    if ".mlp.experts." in name and name.endswith(".weight"):
        return "F8_E4M3"
    if ".ngram_embedding.shard_" in name:
        return "F8_E4M3"
    return "BF16"


def _values_for(name: str, shape: tuple[int, ...]) -> np.ndarray:
    if name.endswith("layer_multipliers"):
        return np.array([23_703_573_157_769, 5, 7], dtype="<i8")
    if name.endswith("ngram_heads_offsets"):
        return np.array([0, 8, 16, 24], dtype="<i8")
    if name.endswith("ngram_heads_vocab_sizes"):
        return np.array([8, 8, 8, 8], dtype="<i8")
    if name.endswith(".weight_scale_inv"):
        return np.full(shape, 2.0, dtype=np.float32)
    if name.endswith("ngram_embedding.weight_scale"):
        return np.array([0.5], dtype=np.float32)
    if _dtype_for(name, shape) == "F8_E4M3":
        return np.full(shape, 1.0, dtype=np.uint8)
    return np.full(shape, 1.0, dtype=np.float32)


def _payload(name: str, shape: tuple[int, ...], values: np.ndarray) -> bytes:
    dtype = _dtype_for(name, shape)
    if dtype == "BF16":
        return f32_to_bf16(np.ascontiguousarray(values, dtype=np.float32).tobytes())
    if dtype == "F32":
        return np.ascontiguousarray(values, dtype="<f4").tobytes()
    if dtype == "I64":
        return np.ascontiguousarray(values, dtype="<i8").tobytes()
    if dtype == "F8_E4M3":
        # E4M3FN bit pattern 0x38 is exactly 1.0; scales turn it into 2.0.
        return np.full(shape, 0x38, dtype=np.uint8).tobytes()
    raise AssertionError(dtype)


def _write_safetensors(path: Path, tensors: dict[str, tuple[str, tuple[int, ...], bytes]]) -> None:
    header = {}
    data = bytearray()
    for name, (dtype, shape, payload) in tensors.items():
        start = len(data)
        data.extend(payload)
        header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [start, len(data)]}
    encoded = json.dumps(header, separators=(",", ":")).encode()
    path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + data)


def _build_checkpoint(root: Path, config: dict | None = None, *,
                      f32_tensors: dict[str, np.ndarray] | None = None) -> dict:
    config = config if config is not None else _config()
    f32_tensors = f32_tensors or {}
    (root / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (root / "preprocessor_config.json").write_text(json.dumps({
        "image_mean": [0.5, 0.5, 0.5],
        "image_std": [0.5, 0.5, 0.5],
    }), encoding="utf-8")

    shapes = expected_text_shapes(config)
    ple_layer = "model.language_model.layers.1.ple.ple_embedding."
    shard_rows = (12, 10, 10)
    for part, rows in enumerate(shard_rows):
        shapes[ple_layer + f"ngram_embedding.shard_{part}.weight"] = (rows, 32)
    shapes.update(expected_vision_shapes(config))

    groups: dict[str, dict] = {"model-00001-of-00002.safetensors": {},
                               "model-00002-of-00002.safetensors": {}}
    weight_map: dict[str, str] = {}
    for index, name in enumerate(sorted(shapes)):
        shape = shapes[name]
        shard = list(groups)[index % 2]
        if name in f32_tensors:
            values = np.asarray(f32_tensors[name], dtype="<f4")
            assert values.shape == shape
            groups[shard][name] = ("F32", shape, values.tobytes())
        else:
            dtype = _dtype_for(name, shape)
            values = _values_for(name, shape)
            groups[shard][name] = (dtype, shape, _payload(name, shape, values))
        weight_map[name] = shard
    for shard, tensors in groups.items():
        _write_safetensors(root / shard, tensors)
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": weight_map}), encoding="utf-8")

    vocab = {f"token{i}": i for i in range(24)}
    added_tokens = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "<|fim_prefix|>",
                    "<tool_call>", "custom-added", "<|vision_start|>"]
    added = [{"id": 24 + index, "content": token, "special": index not in (3, 4, 6)}
             for index, token in enumerate(added_tokens)]
    # The published checkpoint carries its compatible BPE files in this subdirectory.
    tokenizer_dir = root / "tokenizer-compat"
    tokenizer_dir.mkdir()
    (tokenizer_dir / "tokenizer.json").write_text(json.dumps({
        "model": {"type": "BPE", "ignore_merges": True, "vocab": vocab,
                  "merges": ["a b", "b c", "c d"]},
        "added_tokens": added,
    }), encoding="utf-8")
    (tokenizer_dir / "tokenizer_config.json").write_text(json.dumps({
        "eos_token": "<|im_end|>",
        "pad_token": "<|endoftext|>",
        "additional_special_tokens": ["<think>"],
    }), encoding="utf-8")
    (tokenizer_dir / "chat_template.jinja").write_text("{{ messages }}", encoding="utf-8")
    return config


class Qwen4ConverterTest(unittest.TestCase):
    def assert_metadata_wire_types(self, output, fields):
        raw = output.read_bytes()
        for key, expected_types in fields.items():
            with self.subTest(key=key):
                encoded = key.encode("utf-8")
                offset = raw.index(struct.pack("<Q", len(encoded)) + encoded) + 8 + len(encoded)
                self.assertEqual(struct.unpack_from("<" + "I" * len(expected_types), raw, offset),
                                 expected_types)

    def test_f32_metadata_tensor_names_and_fp8_dequant(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _build_checkpoint(root)
            output = root / "qwen4-f32.gguf"
            convert(root, output, "f32")
            metadata, tensors = read_gguf_directory(output)

            self.assertEqual(metadata["general.architecture"], "qwen4exp")
            self.assertEqual(metadata["qwen4exp.block_count"], 5)
            self.assertEqual(metadata["qwen4exp.embedding_length"], 128)
            self.assertEqual(metadata["qwen4exp.attention.head_count"], 4)
            self.assertEqual(metadata["qwen4exp.attention.head_count_kv"], 2)
            self.assertEqual(metadata["qwen4exp.expert_count"], 2)
            self.assertEqual(metadata["qwen4exp.ssm.inner_size"], 64)
            self.assertEqual(metadata["qwen4exp.attention.compress_ratios"], [0, 0, 0, 2, 2])
            self.assertEqual(metadata["qwen4exp.attention.recurrent_layers"],
                             [True, True, True, False, False])
            self.assertEqual(metadata["qwen4exp.hyper_connection.count"], 2)
            self.assertEqual(metadata["qwen4exp.hyper_connection.low_rank"], 8)
            self.assertEqual(metadata["qwen4exp.nextn_predict_layers"], 1)
            self.assertEqual(metadata["qwen4exp.ple.layers"], [1])
            self.assertEqual(metadata["qwen4exp.ple.layer_multipliers"], [23_703_573_157_769, 5, 7])
            self.assertEqual(metadata["qwen4exp.ple.eos_token_id"], 31)
            self.assertEqual(metadata["qwen4exp.ple.head_offsets"], [0, 8, 16, 24])
            self.assertEqual(metadata["qwen4exp.ple.head_vocab_sizes"], [8, 8, 8, 8])
            self.assertEqual(metadata["qwen4exp.embedding_length_per_layer_input"], 32)
            self.assertEqual(len(metadata["tokenizer.ggml.tokens"]), 32)
            self.assertEqual(metadata["tokenizer.ggml.token_type"][0], 1)
            self.assertEqual(metadata["tokenizer.ggml.token_type"][24], 3)
            self.assertEqual(metadata["tokenizer.ggml.token_type"][27], 3)  # Config-declared CONTROL.
            self.assertEqual(metadata["tokenizer.ggml.token_type"][28], 3)  # FIM marker CONTROL.
            self.assertEqual(metadata["tokenizer.ggml.token_type"][30], 4)  # USER_DEFINED.
            self.assertEqual(metadata["tokenizer.ggml.eos_token_id"], 26)
            self.assertEqual(metadata["tokenizer.ggml.padding_token_id"], 24)
            self.assertEqual(metadata["qwen4exp.ple.image_token_id"], 30)
            # GGUF wire types: UINT32=4, INT32=5, FLOAT32=6, BOOL=7, ARRAY=9, UINT64=10.
            self.assert_metadata_wire_types(output, {
                "general.file_type": (4,),
                "general.quantization_version": (4,),
                "qwen4exp.block_count": (4,),
                "qwen4exp.attention.layer_norm_rms_epsilon": (6,),
                "qwen4exp.rope.freq_base": (6,),
                "qwen4exp.attention.recurrent_layers": (9, 7),
                "qwen4exp.attention.compress_ratios": (9, 5),
                "qwen4exp.ple.image_token_id": (4,),
                "qwen4exp.ple.layer_multipliers": (9, 10),
                "qwen4exp.ple.head_offsets": (9, 10),
                "qwen4exp.ple.head_vocab_sizes": (9, 10),
                "tokenizer.ggml.eos_token_id": (4,),
                "tokenizer.ggml.token_type": (9, 5),
            })

            # merged [down | inject]: [8 + 2, 256] -> GGUF {256, 10}
            self.assertEqual(tensors["blk.0.hc_attn_down_inject.weight"][1], (256, 10))
            # merged [qkv | z]: [96 + 64, 128] -> GGUF {128, 160}
            self.assertEqual(tensors["blk.0.attn_qkv_gate.weight"][1], (128, 160))
            # merged [beta | alpha]: [8, 128] -> GGUF {128, 8}
            self.assertEqual(tensors["blk.0.ssm_beta_alpha.weight"][1], (128, 8))
            self.assertEqual(tensors["blk.0.ssm_conv1d.weight"][1], (4, 96))
            self.assertEqual(tensors["blk.3.attn_q.weight"][1], (128, 128))
            self.assertNotIn("blk.3.attn_qkv_gate.weight", tensors)
            self.assertEqual(tensors["blk.4.nextn.eh_proj.weight"][1], (256, 128))
            self.assertEqual(tensors["blk.0.ffn_gate_exps.weight"][1], (128, 16, 2))
            self.assertEqual(tensors["blk.0.ffn_down_exps.weight"][1], (16, 128, 2))
            self.assertEqual(tensors["per_layer_token_embd.weight"][1], (32, 32))

            # FP8 block scale 2.0 on a 1.0 payload must decode to 2.0.
            first = np.frombuffer(
                read_gguf_tensor_bytes(output, "blk.0.ffn_gate_exps.weight"),
                dtype="<f4")[0]
            self.assertEqual(float(first), 2.0)
            # PLE shards use the per-tensor 0.5 scale.
            first = np.frombuffer(
                read_gguf_tensor_bytes(output, "per_layer_token_embd.weight"),
                dtype="<f4")[0]
            self.assertEqual(float(first), 0.5)
            # Gemma-style norm offset: 1.0 checkpoint value becomes 2.0.
            q_norm = np.frombuffer(
                read_gguf_tensor_bytes(output, "blk.3.attn_q_norm.weight"), dtype="<f4")
            np.testing.assert_array_equal(q_norm, np.full(16, 2.0, dtype=np.float32))
            # A_log is exported as -exp(A_log).
            ssm_a = np.frombuffer(
                read_gguf_tensor_bytes(output, "blk.0.ssm_a"), dtype="<f4")
            np.testing.assert_allclose(ssm_a, np.full(4, -np.e, dtype=np.float32), rtol=1e-6)

            # Both zero-centered MTP RMSNorm payloads require the same offset.
            for norm, size in (("enorm", 128), ("hnorm", 256)):
                name = f"blk.4.nextn.{norm}.weight"
                self.assertEqual(tensors[name][:2], (GGML_F32, (size,)))
                values = np.frombuffer(read_gguf_tensor_bytes(output, name), dtype="<f4")
                np.testing.assert_array_equal(values, np.full(size, 2.0, dtype=np.float32))

    def test_ple_image_token_prefers_nested_config(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = _config()
            config["text_config"]["image_token_id"] = 29
            _build_checkpoint(root, config)
            output = root / "qwen4-f32.gguf"
            convert(root, output, "f32")
            metadata, _ = read_gguf_directory(output)
            self.assertEqual(metadata["qwen4exp.ple.image_token_id"], 29)

    def test_official_tokenizer_requires_companion_config(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = _build_checkpoint(root)
            (root / "tokenizer-compat" / "tokenizer_config.json").unlink()
            with self.assertRaisesRegex(ConversionError, "tokenizer-compat/tokenizer_config.json"):
                read_tokenizer(root, config)

    def test_gdn_tiles_value_heads_in_gguf(self):
        cases = (
            # Real Qwen4-35B-A3B geometry and llama.cpp's source-head order.
            (16, 32, 128, 128, [*range(0, 32, 2), *range(1, 32, 2)]),
            # A different group ratio and unequal K/V head widths.
            (2, 6, 8, 16, [0, 3, 1, 4, 2, 5]),
            (2, 2, 8, 16, [0, 1]),
        )
        for k_heads, v_heads, k_dim, v_dim, head_order in cases:
            with self.subTest(k_heads=k_heads, v_heads=v_heads), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                config = _config()
                config["text_config"].update(
                    linear_num_key_heads=k_heads, linear_num_value_heads=v_heads,
                    linear_key_head_dim=k_dim, linear_value_head_dim=v_dim,
                )
                prefix = "model.language_model.layers.0.linear_attn."
                shapes = [(name.removeprefix(prefix), shape)
                          for name, shape in expected_text_shapes(config).items() if name.startswith(prefix)]
                source = {
                    name: i + np.arange(np.prod(shape), dtype=np.float32).reshape(shape) / 1024
                    for i, (name, shape) in enumerate(shapes)
                }
                _build_checkpoint(root, config, f32_tensors={
                    prefix + name: values for name, values in source.items()
                })

                channels = [head * v_dim + i for head in head_order for i in range(v_dim)]
                qk = 2 * k_heads * k_dim
                qkv_channels = [*range(qk), *(qk + i for i in channels)]
                expected = {
                    "attn_qkv_gate.weight": np.concatenate((
                        source["in_proj_qkv.weight"][qkv_channels], source["in_proj_z.weight"][channels])),
                    "ssm_conv1d.weight": source["conv1d.weight"][qkv_channels, 0, :],
                    "ssm_beta_alpha.weight": np.concatenate((
                        source["in_proj_b.weight"][head_order], source["in_proj_a.weight"][head_order])),
                    "ssm_a": -np.exp(source["A_log"][head_order]),
                    "ssm_dt.bias": source["dt_bias"][head_order],
                    "ssm_norm.weight": source["norm.weight"],
                    "ssm_out.weight": source["out_proj.weight"][:, channels],
                }
                output = root / "qwen4-f32.gguf"
                convert(root, output, "f32")
                _, tensors = read_gguf_directory(output)
                for suffix, values in expected.items():
                    with self.subTest(tensor=suffix):
                        name = "blk.0." + suffix
                        self.assertEqual(tensors[name][:2], (GGML_F32, values.shape[::-1]))
                        payload = read_gguf_tensor_bytes(output, name)
                        np.testing.assert_array_equal(np.frombuffer(payload, dtype="<f4"), values.ravel())

                if (k_heads, v_heads) == (16, 32):
                    # A Q4_K block spans two 128-channel heads, so column order
                    # must be fixed before quantization, not by shuffling blocks.
                    output = root / "qwen4-q4_k.gguf"
                    convert(root, output, "q4_k")
                    _, tensors = read_gguf_directory(output)
                    name = "blk.0.ssm_out.weight"
                    self.assertEqual(tensors[name][0], GGML_Q4K)
                    self.assertEqual(read_gguf_tensor_bytes(output, name),
                                     quantize_k("q4_k", expected["ssm_out.weight"].ravel()))

    def test_quantized_formats_and_ple_fallback(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _build_checkpoint(root)
            for kind, file_type in (("q8_0", 7), ("q4_0", 2), ("q4_1", 3), ("q6_k", 18)):
                output = root / f"qwen4-{kind}.gguf"
                convert(root, output, kind)
                metadata, tensors = read_gguf_directory(output)
                self.assertEqual(metadata["general.file_type"], file_type)
                if kind == "q8_0":
                    self.assertEqual(tensors["blk.0.ffn_gate_exps.weight"][0], GGML_Q8_0)
                self.assertEqual(tensors["blk.0.ffn_gate_inp.weight"][0], GGML_F32)
                self.assertEqual(tensors["blk.0.ssm_conv1d.weight"][0], GGML_F32)
                self.assertEqual(tensors["blk.3.attn_q_norm.weight"][0], GGML_F32)
            output = root / "qwen4-q4_k.gguf"
            convert(root, output, "q4_k")
            _metadata, tensors = read_gguf_directory(output)
            # The 32-wide PLE rows cannot use a 256-value k-quant block.
            self.assertEqual(tensors["per_layer_token_embd.weight"][0], GGML_Q8_0)
            # The synthetic 128-wide matrices are also below the 256-value k-quant block.
            self.assertEqual(tensors["blk.3.attn_q.weight"][0], GGML_Q8_0)

    def test_manifest_verification_and_mmproj(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _build_checkpoint(root)
            files = []
            for name in sorted(path.name for path in root.glob("model-*.safetensors")):
                raw = (root / name).read_bytes()
                import hashlib
                files.append({"Path": name, "Size": len(raw),
                              "Sha256": hashlib.sha256(raw).hexdigest()})
            for name in ("config.json", "model.safetensors.index.json"):
                raw = (root / name).read_bytes()
                import hashlib
                files.append({"Path": name, "Size": len(raw),
                              "Sha256": hashlib.sha256(raw).hexdigest()})
            (root / "modelscope-files.json").write_text(
                json.dumps({"revision": "test-revision", "files": files}), encoding="utf-8")
            manifest = verify_manifest(root, [entry["Path"] for entry in files])
            self.assertEqual(manifest["revision"], "test-revision")

            output = root / "qwen4-f16.gguf"
            convert(root, output, "f16")
            metadata, _tensors = read_gguf_directory(output)
            self.assertIn("qwen4exp.source_revision", metadata)

            mmproj = root / "mmproj-f16.gguf"
            convert_mmproj(root, mmproj, "f16")
            vision_meta, vision_tensors = read_gguf_directory(mmproj)
            self.assertEqual(vision_meta["general.architecture"], "clip")
            self.assertEqual(vision_meta["general.type"], "mmproj")
            self.assertEqual(vision_meta["clip.vision.projection_dim"], 64)
            self.assertEqual(vision_meta["clip.vision.patch_size"], 2)
            self.assert_metadata_wire_types(mmproj, {
                "general.file_type": (4,),
                "general.quantization_version": (4,),
                "clip.has_vision_encoder": (7,),
                "clip.vision.patch_size": (4,),
                "clip.vision.attention.layer_norm_epsilon": (6,),
                "clip.vision.image_mean": (9, 6),
                "clip.vision.is_deepstack_layers": (9, 7),
            })
            self.assertEqual(vision_tensors["v.patch_embd.weight"][1], (2, 2, 3, 16))
            self.assertEqual(vision_tensors["v.patch_embd.weight.1"][1], (2, 2, 3, 16))
            self.assertEqual(vision_tensors["v.blk.0.attn_qkv.weight"][1], (16, 48))
            self.assertEqual(vision_tensors["mm.0.weight"][1], (64, 64))

            # A byte appended to a shard must fail the size check before any output.
            shard = root / "model-00001-of-00002.safetensors"
            shard.write_bytes(shard.read_bytes() + b"\x00")
            with self.assertRaisesRegex(ConversionError, "size differs"):
                convert(root, root / "corrupt.gguf", "f32")


if __name__ == "__main__":
    unittest.main()
