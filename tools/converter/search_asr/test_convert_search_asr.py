import json
import math
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

from tools.converter.search_asr import convert_search_asr as converter
from tools.converter.utils.gguf import (
    GGML_BF16,
    GGML_F16,
    GGML_F32,
    GGML_Q8_0,
    read_gguf_directory,
    read_gguf_tensor_bytes,
)


def _values(shape, seed):
    count = math.prod(shape)
    values = ((np.arange(count, dtype=np.float32) * 17.0 + seed * 13.0) % 101.0)
    values = (values - 50.0) / 64.0
    return values.reshape(shape)


def _bf16(values):
    values = np.asarray(values, dtype=np.float32)
    return (values.view(np.uint32) >> np.uint32(16)).astype("<u2").tobytes()


def _write_safetensors(path, tensors):
    header = {}
    payload = bytearray()
    for name, (shape, raw) in tensors.items():
        start = len(payload)
        payload.extend(raw)
        header[name] = {
            "dtype": "BF16",
            "shape": list(shape),
            "data_offsets": [start, len(payload)],
        }
    encoded = json.dumps(header, separators=(",", ":")).encode()
    encoded += b" " * ((8 - len(encoded) % 8) % 8)
    path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + payload)


def _source(root, *, include_text=True, include_audio=True, include_tokenizer=True):
    hidden = 32
    heads = 4
    kv_heads = 2
    head_dim = 8
    experts = 2
    expert_ffn = 64
    vocab = 12
    text_config = {
        "hidden_size": hidden,
        "num_hidden_layers": 1,
        "num_attention_heads": heads,
        "num_key_value_heads": kv_heads,
        "head_dim": head_dim,
        "intermediate_size": expert_ffn,
        "moe_intermediate_size": expert_ffn,
        "num_experts": experts,
        "num_experts_per_tok": 1,
        "shared_expert_intermediate_size": 0,
        "max_position_embeddings": 64,
        "rms_norm_eps": 1e-6,
        "rope_parameters": {
            "rope_theta": 1_000_000.0,
            "mrope_section": [24, 20, 20],
        },
        "vocab_size": vocab,
        "tie_word_embeddings": False,
        "use_qk_norm": True,
    }
    audio_config = {
        "d_model": hidden,
        "encoder_ffn_dim": expert_ffn,
        "encoder_layers": 1,
        "encoder_attention_heads": heads,
        "num_mel_bins": 128,
        "output_dim": 16,
        "downsample_hidden_size": 8,
        "max_source_positions": 16,
        "activation_function": "gelu",
        "layer_norm_eps": 1e-5,
    }
    config = {
        "architectures": ["Qwen3OmniMoeForConditionalGeneration"],
        "model_type": "qwen3_omni_moe",
        "enable_audio_output": False,
        "thinker_config": {
            "text_config": text_config,
            "audio_config": audio_config,
        },
    }
    (root / "config.json").write_text(json.dumps(config), encoding="utf-8")
    if include_tokenizer:
        tokenizer = {
            "model": {
                "type": "BPE",
                "vocab": {f"t{index}": index for index in range(8)},
                "merges": [["t", "0"]],
            },
            "added_tokens": [
                {"id": 8, "content": "<|endoftext|>", "special": True},
                {"id": 9, "content": "<tool_call>", "special": False},
                {"id": 10, "content": "<|im_end|>", "special": True},
            ],
        }
        (root / "tokenizer.json").write_text(json.dumps(tokenizer), encoding="utf-8")
        (root / "tokenizer_config.json").write_text(
            json.dumps({"eos_token": "<|im_end|>", "bos_token": None}),
            encoding="utf-8",
        )
        (root / "chat_template.jinja").write_text("{{ messages }}", encoding="utf-8")

    tensors = {}

    def add(name, shape, seed):
        tensors[name] = (shape, _bf16(_values(shape, seed)))

    if include_text:
        add("thinker.model.embed_tokens.weight", (vocab, hidden), 1)
        add("thinker.lm_head.weight", (vocab, hidden), 2)
        add("thinker.model.norm.weight", (hidden,), 3)
        prefix = "thinker.model.layers.0"
        add(f"{prefix}.input_layernorm.weight", (hidden,), 4)
        add(f"{prefix}.post_attention_layernorm.weight", (hidden,), 5)
        add(f"{prefix}.self_attn.q_norm.weight", (head_dim,), 6)
        add(f"{prefix}.self_attn.k_norm.weight", (head_dim,), 7)
        add(f"{prefix}.self_attn.q_proj.weight", (heads * head_dim, hidden), 8)
        add(f"{prefix}.self_attn.k_proj.weight", (kv_heads * head_dim, hidden), 9)
        add(f"{prefix}.self_attn.v_proj.weight", (kv_heads * head_dim, hidden), 10)
        add(f"{prefix}.self_attn.o_proj.weight", (hidden, heads * head_dim), 11)
        add(f"{prefix}.mlp.gate.weight", (experts, hidden), 12)
        for expert in range(experts):
            add(
                f"{prefix}.mlp.experts.{expert}.gate_proj.weight",
                (expert_ffn, hidden),
                20 + expert * 3,
            )
            add(
                f"{prefix}.mlp.experts.{expert}.up_proj.weight",
                (expert_ffn, hidden),
                21 + expert * 3,
            )
            add(
                f"{prefix}.mlp.experts.{expert}.down_proj.weight",
                (hidden, expert_ffn),
                22 + expert * 3,
            )

    if include_audio:
        prefix = "thinker.audio_tower"
        add(f"{prefix}.conv2d1.weight", (8, 1, 3, 3), 40)
        add(f"{prefix}.conv2d1.bias", (8,), 41)
        add(f"{prefix}.conv2d2.weight", (8, 8, 3, 3), 42)
        add(f"{prefix}.conv2d2.bias", (8,), 43)
        add(f"{prefix}.conv2d3.weight", (8, 8, 3, 3), 44)
        add(f"{prefix}.conv2d3.bias", (8,), 45)
        add(f"{prefix}.conv_out.weight", (hidden, 128), 46)
        add(f"{prefix}.ln_post.weight", (hidden,), 47)
        add(f"{prefix}.ln_post.bias", (hidden,), 48)
        layer = f"{prefix}.layers.0"
        add(f"{layer}.self_attn_layer_norm.weight", (hidden,), 50)
        add(f"{layer}.self_attn_layer_norm.bias", (hidden,), 51)
        for offset, projection in enumerate(("q_proj", "k_proj", "v_proj", "out_proj")):
            add(f"{layer}.self_attn.{projection}.weight", (hidden, hidden), 52 + offset * 2)
            add(f"{layer}.self_attn.{projection}.bias", (hidden,), 53 + offset * 2)
        add(f"{layer}.final_layer_norm.weight", (hidden,), 60)
        add(f"{layer}.final_layer_norm.bias", (hidden,), 61)
        add(f"{layer}.fc1.weight", (expert_ffn, hidden), 62)
        add(f"{layer}.fc1.bias", (expert_ffn,), 63)
        add(f"{layer}.fc2.weight", (hidden, expert_ffn), 64)
        add(f"{layer}.fc2.bias", (hidden,), 65)
        add(f"{prefix}.proj1.weight", (hidden, hidden), 66)
        add(f"{prefix}.proj1.bias", (hidden,), 67)
        add(f"{prefix}.proj2.weight", (16, hidden), 68)
        add(f"{prefix}.proj2.bias", (16,), 69)

    shard = "model-00001-of-00001.safetensors"
    _write_safetensors(root / shard, tensors)
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {name: shard for name in tensors}}),
        encoding="utf-8",
    )
    return tensors


class SearchAsrConverterTest(unittest.TestCase):
    def test_output_paths_are_precision_explicit(self):
        model = Path("/tmp/models/Search-ASR")
        out = Path("/tmp/out")
        for kind, suffix in (("bf16", "BF16"), ("f16", "F16"), ("q8_0", "Q8_0")):
            with self.subTest(kind=kind):
                main, mmproj = converter.output_paths(
                    model, out, converter.QUANTS[kind]
                )
                self.assertEqual(main.name, f"Search-ASR-{suffix}.gguf")
                self.assertEqual(mmproj.name, f"mmproj-Search-ASR-{suffix}.gguf")

    def test_sinusoid_table_matches_the_llama_cpp_formula(self):
        position = converter.sinusoid_position_embedding(
            channels=8, length=4, max_timescale=10_000.0
        )
        self.assertEqual(position.shape, (4, 8))
        self.assertEqual(position.dtype, np.float32)
        np.testing.assert_array_equal(
            position[0], np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.float32)
        )
        np.testing.assert_allclose(
            position[1],
            np.array(
                [
                    0.8414710,
                    0.0463992,
                    0.0021544,
                    0.0001000,
                    0.5403023,
                    0.9989230,
                    0.9999977,
                    1.0000000,
                ],
                dtype=np.float32,
            ),
            rtol=0.0,
            atol=2e-7,
        )
        self.assertTrue(np.isfinite(position).all())

    def test_tokenizer_metadata_keeps_unused_and_user_defined_types(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            _source(root, include_text=False, include_audio=False)
            tokenizer = converter.load_tokenizer(root, 12)
            self.assertEqual(tokenizer.token_types[:11], (1,) * 8 + (3, 4, 3))
            self.assertEqual(tokenizer.token_types[11], 5)
            self.assertEqual(tokenizer.tokens[11], "[PAD11]")
            self.assertEqual(tokenizer.bos_token_id, 10)
            self.assertEqual(tokenizer.eos_token_id, 10)
            self.assertEqual(tokenizer.merges, ("t 0",))

    def test_load_config_accepts_qwen3_omni_head_dim(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            _source(root, include_text=False, include_audio=False)
            config_path = root / "config.json"
            config = json.loads(config_path.read_text(encoding="utf-8"))
            text = config["thinker_config"]["text_config"]
            text.update(
                {
                    "hidden_size": 2048,
                    "num_hidden_layers": 48,
                    "num_attention_heads": 32,
                    "num_key_value_heads": 4,
                    "head_dim": 128,
                    "moe_intermediate_size": 768,
                    "num_experts": 128,
                    "num_experts_per_tok": 8,
                }
            )
            audio = config["thinker_config"]["audio_config"]
            audio.update(
                {
                    "d_model": 1280,
                    "encoder_ffn_dim": 5120,
                    "encoder_layers": 32,
                    "encoder_attention_heads": 20,
                    "output_dim": 2048,
                    "downsample_hidden_size": 480,
                    "max_source_positions": 1500,
                }
            )
            config_path.write_text(json.dumps(config), encoding="utf-8")
            loaded = converter.load_config(root)
            self.assertEqual(loaded.text.query_dim, 4096)
            self.assertEqual(loaded.text.kv_dim, 512)

    def test_real_tokenizer_shape_has_151643_normal_and_388_unused_tokens(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            _source(root, include_text=False, include_audio=False)
            added_contents = [
                "<|endoftext|>",
                "<|im_start|>",
                "<|im_end|>",
                "<|object_ref_start|>",
                "<|object_ref_end|>",
                "<|box_start|>",
                "<|box_end|>",
                "<|quad_start|>",
                "<|quad_end|>",
                "<|vision_start|>",
                "<|vision_end|>",
                "<|vision_pad|>",
                "<|image_pad|>",
                "<|video_pad|>",
                "<tool_call>",
                "</tool_call>",
                "<|fim_prefix|>",
                "<|fim_middle|>",
                "<|fim_suffix|>",
                "<|fim_pad|>",
                "<|repo_name|>",
                "<|file_sep|>",
                "<tool_response>",
                "</tool_response>",
                "<think>",
                "</think>",
                "<|audio_start|>",
                "<|audio_end|>",
                "<tts_pad>",
                "<tts_text_bos>",
                "<tts_text_eod>",
                "<tts_text_bos_single>",
                "<|audio_pad|>",
            ]
            tokenizer = {
                "model": {
                    "type": "BPE",
                    "vocab": {f"t{index}": index for index in range(151643)},
                    "merges": [["t", "0"]],
                },
                "added_tokens": [
                    {
                        "id": 151643 + index,
                        "content": content,
                        "special": index < 14 or index >= 26,
                    }
                    for index, content in enumerate(added_contents)
                ],
            }
            (root / "tokenizer.json").write_text(json.dumps(tokenizer), encoding="utf-8")
            (root / "tokenizer_config.json").write_text(
                json.dumps({"eos_token": "<|im_end|>", "bos_token": None}),
                encoding="utf-8",
            )
            (root / "chat_template.jinja").write_text("{{ messages }}", encoding="utf-8")
            loaded = converter.load_tokenizer(root, 152064)
            self.assertEqual(len(loaded.tokens), 152064)
            self.assertEqual(loaded.token_types.count(converter.TOKEN_NORMAL), 151643)
            self.assertEqual(loaded.token_types.count(converter.TOKEN_CONTROL), 27)
            self.assertEqual(loaded.token_types.count(converter.TOKEN_USER_DEFINED), 6)
            self.assertEqual(loaded.token_types.count(converter.TOKEN_UNUSED), 388)
            self.assertEqual(loaded.tokens[151676], "[PAD151676]")
            self.assertEqual(loaded.tokens[152063], "[PAD152063]")
            self.assertEqual(loaded.bos_token_id, 151645)
            self.assertEqual(loaded.eos_token_id, 151645)

    def test_main_export_maps_moe_tensors_and_router_precision(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            sources = _source(root, include_text=True, include_audio=False)
            out = root / "out"
            main, _ = converter.export_model(
                root, out, quant_kind="bf16", only="main"
            )
            metadata, tensors = read_gguf_directory(main)
            self.assertEqual(metadata["general.architecture"], "qwen3vlmoe")
            self.assertEqual(metadata["general.type"], "model")
            self.assertEqual(metadata["general.file_type"], 32)
            self.assertEqual(metadata["general.quantization_version"], 2)
            self.assertEqual(metadata["qwen3vlmoe.block_count"], 1)
            self.assertEqual(metadata["qwen3vlmoe.embedding_length"], 32)
            self.assertEqual(metadata["qwen3vlmoe.expert_count"], 2)
            self.assertEqual(metadata["qwen3vlmoe.rope.dimension_sections"], [24, 20, 20, 0])
            self.assertEqual(metadata["tokenizer.ggml.tokens"][-1], "[PAD11]")
            self.assertEqual(
                metadata["tokenizer.ggml.token_type"],
                [1] * 8 + [3, 4, 3, 5],
            )
            self.assertEqual(metadata["tokenizer.chat_template"], "{{ messages }}")

            self.assertEqual(tensors["token_embd.weight"][:2], (GGML_BF16, (32, 12)))
            self.assertEqual(tensors["output.weight"][:2], (GGML_BF16, (32, 12)))
            self.assertEqual(tensors["output_norm.weight"][0], GGML_F32)
            self.assertEqual(tensors["blk.0.attn_q.weight"][:2], (GGML_BF16, (32, 32)))
            self.assertEqual(tensors["blk.0.attn_k.weight"][:2], (GGML_BF16, (32, 16)))
            self.assertEqual(
                tensors["blk.0.attn_output.weight"][:2], (GGML_BF16, (32, 32))
            )
            self.assertEqual(tensors["blk.0.ffn_gate_inp.weight"][0], GGML_F32)
            self.assertEqual(
                tensors["blk.0.ffn_gate_inp.weight"][1], (32, 2)
            )
            self.assertEqual(
                tensors["blk.0.ffn_gate_exps.weight"][:2], (GGML_BF16, (32, 64, 2))
            )
            expected_gate = b"".join(
                sources[f"thinker.model.layers.0.mlp.experts.{expert}.gate_proj.weight"][1]
                for expert in range(2)
            )
            self.assertEqual(
                read_gguf_tensor_bytes(main, "blk.0.ffn_gate_exps.weight"),
                expected_gate,
            )
            self.assertEqual(tensors["blk.0.attn_q_norm.weight"][0], GGML_F32)
            self.assertEqual(tensors["blk.0.ffn_norm.weight"][0], GGML_F32)

    def test_mmproj_export_maps_audio_and_forces_conv_precision(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            _source(root, include_text=False, include_audio=True)
            out = root / "out"
            _, mmproj = converter.export_model(
                root, out, quant_kind="bf16", only="mmproj"
            )
            metadata, tensors = read_gguf_directory(mmproj)
            self.assertEqual(metadata["general.architecture"], "clip")
            self.assertEqual(metadata["general.type"], "mmproj")
            self.assertEqual(metadata["general.file_type"], 32)
            self.assertEqual(metadata["general.quantization_version"], 2)
            self.assertFalse(metadata["clip.has_vision_encoder"])
            self.assertTrue(metadata["clip.has_audio_encoder"])
            self.assertEqual(metadata["clip.audio.projector_type"], "qwen3a")
            self.assertEqual(metadata["clip.audio.embedding_length"], 32)
            self.assertEqual(metadata["clip.audio.feed_forward_length"], 64)
            self.assertEqual(metadata["clip.audio.block_count"], 1)
            self.assertEqual(metadata["clip.audio.num_mel_bins"], 128)
            self.assertEqual(metadata["clip.audio.projection_dim"], 16)
            self.assertTrue(metadata["clip.use_gelu"])
            self.assertEqual(len(tensors), 30)

            self.assertEqual(tensors["a.position_embd.weight"][:2], (GGML_F32, (32, 16)))
            self.assertEqual(
                tensors["a.conv2d.1.weight"][:2], (GGML_F16, (3, 3, 1, 8))
            )
            self.assertEqual(
                tensors["a.conv2d.1.bias"][:2], (GGML_F32, (1, 1, 8))
            )
            self.assertEqual(
                tensors["a.conv2d.2.weight"][:2], (GGML_F16, (3, 3, 8, 8))
            )
            self.assertEqual(
                tensors["a.conv_out.weight"][:2], (GGML_F16, (128, 32))
            )
            self.assertEqual(
                tensors["a.blk.0.attn_q.weight"][:2], (GGML_BF16, (32, 32))
            )
            self.assertEqual(tensors["a.blk.0.attn_q.bias"][0], GGML_F32)
            self.assertEqual(tensors["a.blk.0.ln1.weight"][0], GGML_F32)
            self.assertEqual(tensors["a.blk.0.ln2.bias"][0], GGML_F32)
            self.assertEqual(
                tensors["a.blk.0.ffn_up.weight"][:2], (GGML_BF16, (32, 64))
            )
            self.assertEqual(
                tensors["a.blk.0.ffn_down.weight"][:2], (GGML_BF16, (64, 32))
            )
            self.assertEqual(
                tensors["mm.a.mlp.2.weight"][:2], (GGML_BF16, (32, 16))
            )

    def test_q8_0_export_quantizes_linears_but_keeps_norms_and_router_f32(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            _source(root, include_text=True, include_audio=True)
            out = root / "out"
            main, mmproj = converter.export_model(
                root, out, quant_kind="q8_0", only="all"
            )
            main_meta, main_tensors = read_gguf_directory(main)
            mm_meta, mm_tensors = read_gguf_directory(mmproj)
            self.assertEqual(main_meta["general.file_type"], 7)
            self.assertEqual(mm_meta["general.file_type"], 7)
            self.assertEqual(main_tensors["token_embd.weight"][0], GGML_Q8_0)
            self.assertEqual(main_tensors["blk.0.attn_q.weight"][0], GGML_Q8_0)
            self.assertEqual(main_tensors["blk.0.ffn_gate_exps.weight"][0], GGML_Q8_0)
            self.assertEqual(main_tensors["blk.0.ffn_gate_inp.weight"][0], GGML_F32)
            self.assertEqual(main_tensors["output_norm.weight"][0], GGML_F32)
            self.assertEqual(mm_tensors["a.conv_out.weight"][0], GGML_F16)
            self.assertEqual(mm_tensors["a.blk.0.attn_q.weight"][0], GGML_Q8_0)
            self.assertEqual(mm_tensors["a.blk.0.attn_q.bias"][0], GGML_F32)
            self.assertEqual(mm_tensors["mm.a.mlp.2.weight"][0], GGML_Q8_0)

    def test_f16_export_uses_f16_for_matrices(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            _source(root, include_text=True, include_audio=True)
            out = root / "out"
            main, mmproj = converter.export_model(
                root, out, quant_kind="f16", only="all"
            )
            main_meta, main_tensors = read_gguf_directory(main)
            mm_meta, mm_tensors = read_gguf_directory(mmproj)
            self.assertEqual(main_meta["general.file_type"], 1)
            self.assertEqual(mm_meta["general.file_type"], 1)
            self.assertEqual(main_meta["general.quantization_version"], 2)
            self.assertEqual(main_tensors["token_embd.weight"][0], GGML_F16)
            self.assertEqual(main_tensors["blk.0.ffn_up_exps.weight"][0], GGML_F16)
            self.assertEqual(main_tensors["blk.0.ffn_gate_inp.weight"][0], GGML_F32)
            self.assertEqual(mm_tensors["a.blk.0.ffn_up.weight"][0], GGML_F16)
            self.assertEqual(mm_tensors["a.conv2d.1.weight"][0], GGML_F16)

    def test_mmproj_only_does_not_require_tokenizer_files(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            _source(
                root,
                include_text=False,
                include_audio=True,
                include_tokenizer=False,
            )
            _, mmproj = converter.export_model(
                root, root / "out", quant_kind="f16", only="mmproj"
            )
            metadata, _ = read_gguf_directory(mmproj)
            self.assertEqual(metadata["general.architecture"], "clip")

    def test_source_inventory_rejects_an_unmapped_text_tensor(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            sources = _source(root, include_text=True, include_audio=False)
            sources["thinker.model.unexpected.weight"] = (
                (1,),
                _bf16(np.array([1.0], dtype=np.float32)),
            )
            _write_safetensors(
                root / "model-00001-of-00001.safetensors", sources
            )
            (root / "model.safetensors.index.json").write_text(
                json.dumps(
                    {
                        "weight_map": {
                            name: "model-00001-of-00001.safetensors"
                            for name in sources
                        }
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "source inventory mismatch"):
                converter.export_model(root, root / "out", only="main")

    def test_shared_expert_is_rejected_instead_of_silently_dropped(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            _source(root, include_text=False, include_audio=False)
            config = json.loads((root / "config.json").read_text(encoding="utf-8"))
            config["thinker_config"]["text_config"]["shared_expert_intermediate_size"] = 64
            (root / "config.json").write_text(json.dumps(config), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "shared_expert_intermediate_size"):
                converter.load_config(root)


if __name__ == "__main__":
    unittest.main()
