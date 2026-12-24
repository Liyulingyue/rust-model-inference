import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from tools.converter.ace_music.convert_ace_music import (
    ARCH,
    COMPONENTS,
    ContractError,
    TOWER_EXTRAS,
    convert,
    expected_shapes,
    read_configs,
    target_name,
)
from tools.converter.utils.gguf import GGML_BF16, GGML_F32, GGML_Q8_0, _read_gguf, f32_to_bf16

ORACLE = Path(__file__).parents[2] / "oracle" / "ace_music"


def mini_configs() -> dict:
    """A shrunken but self-consistent copy of the release configs."""
    lm = {
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "model_type": "qwen3_5",
        "text_config": {
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 4,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 32,
            "vocab_size": 64,
            "max_position_embeddings": 512,
            "rms_norm_eps": 1e-6,
            "hidden_act": "silu",
            "attention_bias": False,
            "attn_output_gate": True,
            "tie_word_embeddings": True,
            "partial_rotary_factor": 0.25,
            "linear_conv_kernel_dim": 4,
            "linear_key_head_dim": 4,
            "linear_value_head_dim": 4,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
            "full_attention_interval": 4,
            "eos_token_id": 63,
            "layer_types": [
                "linear_attention",
                "linear_attention",
                "linear_attention",
                "full_attention",
            ],
            "rope_parameters": {
                "rope_type": "default",
                "rope_theta": 10000000.0,
                "partial_rotary_factor": 0.25,
                "mrope_interleaved": True,
                "mrope_section": [2, 1, 1],
            },
        },
    }
    loop = {"layout": [1, 2, 1], "depth": 2, "injection": "orthoinj", "ortho_eps": 1e-6}
    dit = {
        "patch_size": 1,
        "tower": {
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 4,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 32,
            "linear_num_value_heads": 4,
            "linear_num_key_heads": 2,
            "linear_key_head_dim": 4,
            "linear_value_head_dim": 4,
            "linear_conv_kernel_dim": 4,
            "max_position_embeddings": 512,
            "rms_norm_eps": 1e-6,
            "rope_parameters": {
                "type": "default",
                "rope_theta": 10000000.0,
                "partial_rotary_factor": 0.25,
            },
        },
        "text_tower": {
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_hidden_layers": 4,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 32,
            "linear_num_value_heads": 4,
            "linear_num_key_heads": 2,
            "linear_key_head_dim": 4,
            "linear_value_head_dim": 4,
            "linear_conv_kernel_dim": 4,
            "vocab_size": 64,
            "attn_output_gate": True,
            "full_attention_interval": 4,
            "layer_types": [
                "linear_attention",
                "linear_attention",
                "linear_attention",
                "full_attention",
            ],
        },
        "sampler": {
            "num_steps": 50,
            "cfg_scale": 1.0,
            "guidance_mode": "apg",
            "shift": 1.0,
            "apg_momentum": -0.75,
            "apg_eta": 0.0,
            "apg_norm_threshold": 2.5,
            "cfg_interval_start": 0.0,
            "cfg_interval_end": 1.0,
        },
    }
    decoder = {
        "width": 8,
        "latent_channels": 8,
        "fft_size": 512,
        "hop_size": 60,
        "samples_per_latent": 240,
        "chunk_frames": 16,
        "chunk_overlap": 4,
    }
    drafter = {
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 2,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 32,
        "vocab_size": 64,
        "block_size": 8,
        "num_anchors": 4,
        "markov_rank": 16,
        "enable_confidence_head": True,
        "confidence_head_with_markov": True,
        "target_layer_ids": [1, 2],
        "target_layer_ids_by_depth": {"2": [1, 2]},
        "rms_norm_eps": 1e-6,
        "rope_parameters": {"rope_type": "default", "rope_theta": 10000000.0},
        "max_position_embeddings": 512,
        # The draft's text limit and its mask: the same id the mini target's
        # eos token is.
        "eos_token_id": 63,
        "mask_token_id": 63,
    }
    return {
        "root": {"model": "ace-music-v1-flash"},
        "lm": lm,
        "loop": loop,
        "dit": dit,
        "decoder": decoder,
        "drafter": drafter,
    }


MINI_EXTRAS = {
    "music_token_embed": (8, 16),
    "music_token_proj": 16,
    "mask_embed_rows": 2,
    "time_embed_rows": 32,
    "proj_in_channels": 64,
    "silence_frames": 16,
    "t_embed_width": 32,
}


def write_checkpoint(root: Path, configs: dict) -> dict:
    """Write a synthetic checkpoint; returns component -> header."""
    headers = {}
    with mock.patch.dict(TOWER_EXTRAS, MINI_EXTRAS):
        expected = expected_shapes(configs)
    for component, shapes in expected.items():
        relative, _ = COMPONENTS[component]
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        header = {}
        payload = bytearray()
        for name, shape in shapes.items():
            raw = f32_to_bf16(np.full(shape, 0.25, dtype=np.float32).tobytes())
            header[name] = {
                "dtype": "BF16",
                "shape": list(shape),
                "data_offsets": [len(payload), len(payload) + len(raw)],
            }
            payload.extend(raw)
        encoded = json.dumps(header).encode()
        encoded += b" " * (-len(encoded) % 8)
        path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + bytes(payload))
        headers[component] = header
    (root / "config.json").write_text(json.dumps(configs["root"]), encoding="utf-8")
    (root / "lm/config.json").write_text(json.dumps(configs["lm"]), encoding="utf-8")
    (root / "lm/loop/config.json").write_text(json.dumps(configs["loop"]), encoding="utf-8")
    (root / "dit/config.json").write_text(json.dumps(configs["dit"]), encoding="utf-8")
    (root / "decoder/config.json").write_text(
        json.dumps(configs["decoder"]), encoding="utf-8"
    )
    (root / "drafter/config.json").write_text(
        json.dumps(configs["drafter"]), encoding="utf-8"
    )
    vocab = {f"tok{i}": i for i in range(16)}
    (root / "lm/tokenizer.json").write_text(
        json.dumps(
            {
                "model": {"type": "BPE", "vocab": vocab, "merges": []},
                "normalizer": {"type": "NFC"},
                "added_tokens": [{"id": 16, "content": "<|extra|>", "special": True}],
            }
        ),
        encoding="utf-8",
    )
    (root / "lm/chat_template.jinja").write_text("{{ messages }}", encoding="utf-8")
    return headers


def _replace_tensor(root: Path, component: str, name: str, values: np.ndarray) -> None:
    """Replace one tensor's payload in a synthetic checkpoint."""
    relative, _ = COMPONENTS[component]
    path = root / relative
    raw = path.read_bytes()
    header_len = struct.unpack("<Q", raw[:8])[0]
    header = json.loads(raw[8 : 8 + header_len])
    start, end = header[name]["data_offsets"]
    payload = bytearray(raw[8 + header_len :])
    payload[start:end] = f32_to_bf16(
        np.ascontiguousarray(values, dtype=np.float32).tobytes()
    )
    encoded = json.dumps(header).encode()
    encoded += b" " * (-len(encoded) % 8)
    path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + bytes(payload))


class ContractTests(unittest.TestCase):
    def test_release_inventory_matches_the_official_checkpoint(self):
        """The pinned release config must describe the shipped tensors."""
        config_path = ORACLE / "release-config.json"
        if not config_path.is_file():
            self.skipTest("the pinned release config is not in the tree")
        configs = json.loads(config_path.read_text(encoding="utf-8"))
        expected = expected_shapes(configs)
        self.assertEqual(
            {name: len(shapes) for name, shapes in expected.items()},
            {"lm": 320, "loop": 3, "dit": 1003, "decoder": 76, "drafter": 64},
        )

    def test_conversion_writes_the_expected_namespace_and_types(self):
        configs = mini_configs()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_checkpoint(root, configs)
            output = root / "ace.gguf"
            with mock.patch.dict(TOWER_EXTRAS, MINI_EXTRAS):
                written = convert(root, output, "bf16")
            metadata, tensors = _read_gguf(output)
            self.assertEqual(metadata["general.architecture"], ARCH)
            self.assertEqual(metadata[f"{ARCH}.embedding_length"], 32)
            self.assertEqual(metadata[f"{ARCH}.block_count"], 4)
            self.assertEqual(metadata[f"{ARCH}.loop.depth"], 2)
            self.assertEqual(metadata[f"{ARCH}.loop.core_start"], 1)
            self.assertEqual(metadata[f"{ARCH}.tensor_count"], len(written))

            # The draft declares the shape the DSpark loader reads: the
            # engine loads the draft as a sidecar, so the file has to carry
            # the same hyper-parameters llama.cpp's DFlash reads.
            self.assertEqual(metadata[f"{ARCH}.drafter.hidden_size"], 32)
            self.assertEqual(metadata[f"{ARCH}.drafter.intermediate_size"], 64)
            self.assertEqual(metadata[f"{ARCH}.drafter.attention_heads"], 2)
            self.assertEqual(metadata[f"{ARCH}.drafter.attention_heads_kv"], 1)
            self.assertEqual(metadata[f"{ARCH}.drafter.head_dim"], 32)
            self.assertEqual(metadata[f"{ARCH}.drafter.text_limit"], 63)
            self.assertEqual(metadata[f"{ARCH}.drafter.mask_token_id"], 63)
            self.assertEqual(metadata[f"{ARCH}.drafter.target_layers"], [1, 2])
            self.assertEqual(metadata["tokenizer.ggml.mask_token_id"], 63)

            # The LM, the loop, the DiT, the decoder and the drafter all live
            # in one package, each under its own namespace.
            self.assertTrue("blk.0.attn_qkv.weight" in tensors)
            self.assertTrue("blk.3.attn_q.weight" in tensors, "blk.3.attn_q.weight")
            self.assertTrue("token_embd.weight" in tensors, "token_embd.weight")
            self.assertTrue("loop.projection.weight" in tensors, "loop.projection.weight")
            self.assertTrue("dit.model.blk.0.attn_qkv.weight" in tensors, "dit.model.blk.0.attn_qkv.weight")
            self.assertTrue("dit.model.blk.3.attn_q.weight" in tensors, "dit.model.blk.3.attn_q.weight")
            self.assertTrue("dit.prompt_encoder.token_embd.weight" in tensors, "dit.prompt_encoder.token_embd.weight")
            self.assertTrue("dit.lyrics_encoder.blk.3.attn_q.weight" in tensors, "dit.lyrics_encoder.blk.3.attn_q.weight")
            self.assertTrue("dit.model.flow_head.weight" in tensors, "dit.model.flow_head.weight")
            self.assertTrue("decoder.decoder_stream.0.conv1.weight" in tensors, "decoder.decoder_stream.0.conv1.weight")
            self.assertTrue("drafter.blk.0.attn_q.weight" in tensors, "drafter.blk.0.attn_q.weight")
            self.assertTrue("drafter.output.weight" in tensors, "drafter.output.weight")

            # The norms stay F32 in every mode; the projections follow the
            # requested mode.
            self.assertEqual(tensors["blk.0.attn_norm.weight"][0], GGML_F32)
            self.assertEqual(tensors["blk.0.ssm_a"][0], GGML_F32)
            self.assertEqual(tensors["blk.0.ssm_conv1d.weight"][0], GGML_F32)
            self.assertEqual(tensors["blk.0.attn_qkv.weight"][0], GGML_BF16)
            # The decoder never leaves F32 and the DiT never leaves BF16.
            self.assertEqual(
                tensors["decoder.decoder_stream.0.conv1.weight"][0], GGML_F32
            )
            self.assertEqual(tensors["dit.model.blk.0.attn_qkv.weight"][0], GGML_BF16)
            # The tied output head is not duplicated.
            self.assertNotIn("output.weight", tensors)

    def test_quantised_mode_only_touches_the_language_model(self):
        configs = mini_configs()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_checkpoint(root, configs)
            output = root / "ace.gguf"
            with mock.patch.dict(TOWER_EXTRAS, MINI_EXTRAS):
                convert(root, output, "q8_0")
            _, tensors = _read_gguf(output)
            self.assertEqual(tensors["blk.0.attn_qkv.weight"][0], GGML_Q8_0)
            self.assertEqual(tensors["dit.model.blk.0.attn_qkv.weight"][0], GGML_BF16)
            self.assertEqual(
                tensors["decoder.decoder_stream.0.conv1.weight"][0], GGML_F32
            )

    def test_ssm_a_carries_the_negated_exponential(self):
        """The trunk multiplies softplus(dt) * ssm_a, so the sign is baked in."""
        configs = mini_configs()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_checkpoint(root, configs)
            output = root / "ace.gguf"
            with mock.patch.dict(TOWER_EXTRAS, MINI_EXTRAS):
                convert(root, output, "bf16")
            _, tensors = _read_gguf(output)
            dtype, _, length, offset = tensors["blk.0.ssm_a"]
            self.assertEqual(dtype, GGML_F32)
            with output.open("rb") as stream:
                stream.seek(offset)
                values = np.frombuffer(stream.read(length), dtype="<f4")
            # The synthetic checkpoint fills every tensor with 0.25.
            np.testing.assert_allclose(values, -np.exp(np.float32(0.25)), rtol=1e-6)

    def test_zero_centred_norms_carry_the_added_one(self):
        """Qwen3.5 applies `1 + weight`; the trunk multiplies by the weight."""
        configs = mini_configs()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_checkpoint(root, configs)
            output = root / "ace.gguf"
            with mock.patch.dict(TOWER_EXTRAS, MINI_EXTRAS):
                convert(root, output, "bf16")
            _, tensors = _read_gguf(output)
            for name in (
                "blk.0.attn_norm.weight",
                "blk.0.post_attention_norm.weight",
                "blk.3.attn_q_norm.weight",
                "blk.3.attn_k_norm.weight",
                "output_norm.weight",
                "drafter.blk.0.attn_norm.weight",
            ):
                dtype, _, length, offset = tensors[name]
                self.assertEqual(dtype, GGML_F32, name)
                with output.open("rb") as stream:
                    stream.seek(offset)
                    values = np.frombuffer(stream.read(length), dtype="<f4")
                # The synthetic checkpoint fills every tensor with 0.25.
                np.testing.assert_allclose(values, 1.25, rtol=1e-6, err_msg=name)
            # The GDN's gated norm keeps its plain weight.
            dtype, _, length, offset = tensors["blk.0.ssm_norm.weight"]
            self.assertEqual(dtype, GGML_F32)
            with output.open("rb") as stream:
                stream.seek(offset)
                values = np.frombuffer(stream.read(length), dtype="<f4")
            np.testing.assert_allclose(values, 0.25, rtol=1e-6)

    def test_the_flow_projections_are_matrices_and_the_output_one_is_transposed(self):
        """The flow model applies proj_in and proj_out as matrices.

        proj_in is a one-by-one convolution, so its weight is (out, in) and
        the GGUF's (n_in, n_out) order needs no transpose. proj_out is a
        *transposed* convolution, so its weight is (in, out) and the payload
        has to be transposed -- and the projection is square, so only the
        values can tell the two apart.
        """
        configs = mini_configs()
        hidden = configs["dit"]["tower"]["hidden_size"]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_checkpoint(root, configs)
            # Values that bfloat16 holds exactly, so the payload can be
            # compared element by element.
            source = ((np.arange(hidden * hidden) % 64) * 0.25).astype(np.float32)
            _replace_tensor(
                root, "dit", "model.proj_out.weight", source.reshape(hidden, hidden, 1)
            )
            output = root / "ace.gguf"
            with mock.patch.dict(TOWER_EXTRAS, MINI_EXTRAS):
                convert(root, output, "bf16")
            _, tensors = _read_gguf(output)

            dtype, dims, length, offset = tensors["dit.model.proj_out.weight"]
            self.assertEqual(dtype, GGML_BF16)
            self.assertEqual(dims, (hidden, hidden))
            with output.open("rb") as stream:
                stream.seek(offset)
                raw = stream.read(length)
            written = (
                (np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16)
                .view("<f4")
                .reshape(hidden, hidden)
            )
            expected = source.reshape(hidden, hidden).T
            np.testing.assert_allclose(
                written.astype(np.float32),
                expected,
                rtol=1e-2,
                err_msg="the output projection was not transposed",
            )

            # The input projection is (out, in), so it is not transposed.
            dtype, dims, length, offset = tensors["dit.model.proj_in.weight"]
            self.assertEqual(dtype, GGML_BF16)
            self.assertEqual(dims, (MINI_EXTRAS["proj_in_channels"], hidden))

    def test_the_final_norm_and_the_refiner_scale_stay_float32(self):
        """The upstream folds the one into the norm and keeps the scale F32.

        A bfloat16 payload rounds `1 + weight` and moves the tower's output
        by a third of a percent, and the refiner's scale is a float32
        buffer in the upstream.
        """
        configs = mini_configs()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_checkpoint(root, configs)
            output = root / "ace.gguf"
            with mock.patch.dict(TOWER_EXTRAS, MINI_EXTRAS):
                convert(root, output, "bf16")
            _, tensors = _read_gguf(output)
            for name in (
                "dit.model.final_norm.weight",
                "dit.model.blk.3.refiner_scale",
            ):
                if name not in tensors:
                    continue
                dtype, _, _, _ = tensors[name]
                self.assertEqual(dtype, GGML_F32, name)

    def test_missing_tensor_is_rejected(self):
        configs = mini_configs()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_checkpoint(root, configs)
            path = root / "lm/model.safetensors"
            raw = path.read_bytes()
            header_len = struct.unpack("<Q", raw[:8])[0]
            header = json.loads(raw[8 : 8 + header_len])
            del header["model.language_model.norm.weight"]
            encoded = json.dumps(header).encode()
            encoded += b" " * (-len(encoded) % 8)
            path.write_bytes(
                struct.pack("<Q", len(encoded)) + encoded + raw[8 + header_len :]
            )
            with self.assertRaises(ContractError):
                with mock.patch.dict(TOWER_EXTRAS, MINI_EXTRAS):
                    convert(root, root / "ace.gguf", "bf16")

    def test_unmapped_tensor_is_rejected(self):
        configs = mini_configs()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_checkpoint(root, configs)
            with self.assertRaises(ContractError):
                target_name("lm", "model.language_model.layers.0.mystery.weight")

    def test_loop_layout_must_cover_the_physical_stack(self):
        configs = mini_configs()
        configs["loop"]["layout"] = [1, 2, 2]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_checkpoint(root, configs)
            with self.assertRaises(ContractError):
                with mock.patch.dict(TOWER_EXTRAS, MINI_EXTRAS):
                    convert(root, root / "ace.gguf", "bf16")


if __name__ == "__main__":
    unittest.main()
