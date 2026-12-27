import json
from pathlib import Path
import struct
import tempfile
import unittest

import numpy as np
import torch

from tools.converter.utils.gguf import (
    GGML_BF16,
    GGML_F16,
    GGML_F32,
    GGML_Q4K,
    GGML_Q4_0,
    GGML_Q4_1,
    GGML_Q5K,
    GGML_Q6K,
    GGML_Q8_0,
    open_safetensors,
    read_gguf_directory,
    read_gguf_tensor_bytes,
)
from tools.converter.voxcpm2.contract import AUDIO_SPECIALS, BASE_SPECIALS, check_specials, check_tokenizer
from tools.converter.voxcpm2.convert import (
    add_network_tensor,
    check_safetensors,
    expected_codec_tensors,
    expected_network_tensors,
    fold_weight_norm,
    target_type,
)
from tools.converter.utils.gguf import GgufWriter


class TestVoxCPM2Converter(unittest.TestCase):
    def test_tokenizer_reference_markers_are_not_the_prompt_aliases(self):
        def entry(text):
            return dict(content=text, special=True, normalized=False, lstrip=False, rstrip=False, single_word=False)

        specials = BASE_SPECIALS | AUDIO_SPECIALS
        decoder = {str(i): entry(token) for i, token in specials.items()}
        config = {"added_tokens_decoder": decoder}
        check_specials(config)
        decoder["103"]["content"] = "<|ref_audio_start|>"
        with self.assertRaisesRegex(ValueError, r"103.content"):
            check_specials(config)
        vocabulary = specials | {103: "<|ref_audio_start|>", 104: "<|ref_audio_end|>"}
        tokenizer = {
            "model": {"type": "BPE", "vocab": {vocabulary.get(i, str(i)): i for i in range(73440)}},
            "added_tokens": [dict(id=i, **entry(token)) for i, token in BASE_SPECIALS.items()],
        }
        check_tokenizer(tokenizer)
        tokenizer["added_tokens"][0]["normalized"] = True
        with self.assertRaisesRegex(ValueError, "normalized"):
            check_tokenizer(tokenizer)
        tokenizer["model"]["vocab"]["<|ref_audio_start|>"] = 104
        with self.assertRaisesRegex(ValueError, "contiguous"):
            check_tokenizer(tokenizer)

    def test_checkpoint_inventory_checks_grouped_attention_and_transpose_channels(self):
        net = expected_network_tensors()
        self.assertEqual(len(net), 577)
        self.assertEqual(net["base_lm.embed_tokens.weight"], (73448, 2048))
        self.assertEqual(net["feat_encoder.encoder.layers.11.self_attn.o_proj.weight"], (1024, 2048))
        self.assertEqual(net["feat_decoder.estimator.decoder.layers.11.self_attn.k_proj.weight"], (256, 1024))
        vae = expected_codec_tensors()
        self.assertEqual(len(vae), 312)
        self.assertEqual(vae["encoder.block.4.block.2.block.1.weight_v"], (1024, 1, 7))
        self.assertEqual(vae["decoder.model.2.block.1.weight_v"], (2048, 1024, 16))
        self.assertEqual(vae["decoder.sr_cond_model.7.bias_embed.weight"], (4, 64))

    def test_safetensors_reject_wrong_inventory_and_overlapping_payload(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "source.safetensors"
            def write(header):
                prefix = json.dumps(header).encode()
                checkpoint.write_bytes(struct.pack("<Q", len(prefix)) + prefix + b"\0" * 8)
            write({"w": {"dtype": "BF16", "shape": [2], "data_offsets": [0, 4]},
                   "v": {"dtype": "BF16", "shape": [2], "data_offsets": [2, 6]}})
            with self.assertRaisesRegex(ValueError, "offset"):
                check_safetensors(open_safetensors(checkpoint), {"w": (2,), "v": (2,)})
            with self.assertRaisesRegex(ValueError, "missing.*head"):
                check_safetensors(open_safetensors(checkpoint), {"w": (2,), "head": (2,)})
            with self.assertRaisesRegex(ValueError, "w.*shape"):
                check_safetensors(open_safetensors(checkpoint), {"w": (1, 2), "v": (2,)})

    def test_f32_export_widens_bf16_exactly_and_reverses_dimensions(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "source.safetensors"
            output = Path(directory) / "result.gguf"
            name = "base_lm.layers.0.self_attn.q_proj.weight"
            payload = struct.pack("<6H", 0x8000, 0x3F80, 0xC128, 0x3380, 0x007F, 0x0001)
            original = {name: {"dtype": "BF16", "shape": [2, 3], "data_offsets": [0, len(payload)]}}
            header = json.dumps(original).encode()
            checkpoint.write_bytes(struct.pack("<Q", len(header)) + header + payload)
            writer = GgufWriter(output)
            add_network_tensor(writer, open_safetensors(checkpoint), name, "f32")
            writer.write()
            self.assertEqual(read_gguf_directory(output)[1][name], (GGML_F32, (3, 2), 24))
            self.assertEqual(struct.unpack("<6I", read_gguf_tensor_bytes(output, name)),
                             (0x80000000, 0x3F800000, 0xC1280000, 0x33800000, 0x007F0000, 0x00010000))

    def test_only_block_aligned_transformer_projections_get_quantized(self):
        projection = "feat_encoder.encoder.layers.11.mlp.down_proj.weight"
        for storage, quant in {
            "bf16": GGML_BF16, "f16": GGML_F16, "q8_0": GGML_Q8_0, "q4_0": GGML_Q4_0,
            "q4_1": GGML_Q4_1, "q4_k": GGML_Q4K, "q5_k": GGML_Q5K, "q6_k": GGML_Q6K,
        }.items():
            with self.subTest(storage=storage):
                self.assertEqual(target_type(projection, (2, 256), storage), quant)
                self.assertEqual(target_type("base_lm.embed_tokens.weight", (2, 256), storage), GGML_BF16)
                self.assertEqual(target_type("stop_head.weight", (2, 256), storage), GGML_BF16)
                self.assertEqual(target_type("base_lm.layers.0.input_layernorm.weight", (256,), storage), GGML_BF16)
        self.assertEqual(target_type(projection, (256, 31), "q8_0"), GGML_BF16)
        self.assertEqual(target_type(projection, (256, 32), "q4_k"), GGML_BF16)

    def test_weight_norm_uses_independent_dim_zero_rows(self):
        v = torch.tensor([[[3.0, 4.0], [0.0, 0.0]], [[0.0, 0.0], [0.0, -5.0]]])
        g = torch.tensor([[[10.0]], [[15.0]]])
        folded = fold_weight_norm(g, v)
        np.testing.assert_allclose(folded.numpy(), [[[6, 8], [0, 0]], [[0, 0], [0, -15]]], atol=1e-6)
        with self.assertRaisesRegex(ValueError, "weight norm shape"):
            fold_weight_norm(g.reshape(2), v)
        with self.assertRaisesRegex(ValueError, "finite"):
            fold_weight_norm(g, torch.zeros_like(v))


if __name__ == "__main__":
    unittest.main()
