"""Synthetic converter checks. No upstream files, GPU or PyTorch required."""

import hashlib
import json
import math
from pathlib import Path
import struct
import tempfile
import unittest

import numpy as np

from tools.converter.drama3 import convert as d
from tools.converter.utils import gguf as g


def shard(path, tensors):
    header, data = {}, bytearray()
    for name, (dtype, shape, raw) in tensors.items():
        header[name] = {
            "dtype": dtype, "shape": shape, "data_offsets": [len(data), len(data) + len(raw)],
        }
        data.extend(raw)
    meta = json.dumps(header).encode()
    meta += b" " * (-len(meta) % 8)
    path.write_bytes(struct.pack("<Q", len(meta)) + meta + data)
    return g.open_safetensors(path)


def decode_q4_k(data):
    from tools.converter.utils.kquants import _get_scale_min_k4

    blocks = np.frombuffer(data, dtype=np.uint8).reshape(-1, 144)
    out = np.empty((len(blocks), 8, 32), dtype=np.float32)
    for row, block in enumerate(blocks):
        step, bias = struct.unpack_from("<ee", block)
        for j in range(8):
            scale, minimum = _get_scale_min_k4(j, block[4:16])
            start = 16 + 32 * (j // 2)
            codes = (block[start:start+32] >> (4 * (j % 2))) & 15
            out[row, j] = (step * scale) * codes - bias * minimum
    return out.ravel()


class Drama3ConvertTest(unittest.TestCase):
    def test_fp8_dequant_before_encoding(self):
        # Split a 2x2 grid between two reads, with the scales in a different shard.
        name = "model.language_model.layers.0.mlp.experts.1.gate_proj.weight"
        raw = bytes([0x01, 0x38, 0x7E, 0xFE]) * (256 * 256 // 4)
        scales = np.array([[0.25, 0.5], [1, 2]], dtype="<f4")
        values = np.tile([1 / 512, 1, 448, -448], (256, 64)).astype("<f4")
        values *= scales.repeat(128, axis=0).repeat(128, axis=1)
        with tempfile.TemporaryDirectory() as root:
            source = shard(Path(root) / "a", {name: ("F8_E4M3", [256, 256], raw)})
            scale = shard(Path(root) / "b", {name + "_scale_inv": ("F32", [2, 2], scales.tobytes())})
            for mode in d.FORMATS:
                with self.subTest(mode=mode):
                    chunks = list(d.tensor_chunks(name, source, scale, mode, max_values=32768))
                    self.assertEqual(len(chunks), 2)
                    data = b"".join(chunks)
                    self.assertEqual(len(data), g._tensor_nbytes(d.FORMATS[mode][1], (256, 256)))
                    if mode == "f32":
                        self.assertEqual(data, values.tobytes())
                    elif mode == "f16":
                        self.assertEqual(data, values.astype("<f2").tobytes())
                    elif mode == "q8_0":
                        self.assertEqual(data, g.quantize_q8_0(values))
                        blocks = np.frombuffer(data, dtype=np.uint8).reshape(-1, 34)
                        gain = blocks[:, :2].copy().view("<f2").astype("<f4")
                        decoded = gain * blocks[:, 2:].view(np.int8)
                        self.assert_relative_error(decoded, values, 0.015)
                    elif mode == "q4_k":
                        from tools.converter.utils.kquants import quantize_q4_k
                        self.assertEqual(data, quantize_q4_k(values.ravel()))
                        self.assert_relative_error(decode_q4_k(data), values, 0.10)

    def assert_relative_error(self, actual, expected, bound):
        diff = actual.reshape(expected.shape) - expected
        self.assertLess(np.sqrt(np.sum(diff**2) / np.sum(expected**2)), bound)

    def test_nonfinite_fp8_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            source = shard(Path(root) / "shard", {
                "w": ("F8_E4M3", [128, 128], bytes([0xff]) * (128 * 128)),
                "w_scale_inv": ("F32", [1, 1], struct.pack("<f", 1.0)),
            })
            with self.assertRaisesRegex(ValueError, "non-finite weight"):
                list(d.tensor_chunks("w", source, source, "q8_0"))

    def test_projection_policy(self):
        for name in ["model.language_model.embed_tokens.weight", "audio_decoder.codebook_embeddings.weight",
                     "audio_decoder_mtp_shared.layers.0.semantic_embedding.weight",
                     "audio_decoder_mtp.layers.0.codebook_embedding.weight"]:
            self.assertEqual(d.target_format(name, (100, 256), "BF16", "q8_0"), "bf16")
        self.assertEqual(d.target_format("norm.weight", (256,), "F32", "q4_k"), "f32")
        self.assertEqual(d.target_format("conv1d.weight", (4, 1, 256), "BF16", "q8_0"), "bf16")
        self.assertEqual(d.target_format("lm_head.weight", (5, 128), "BF16", "q4_k"), "bf16")
        self.assertEqual(d.target_format("lm_head.weight", (5, 128), "BF16", "q8_0"), "q8_0")
        self.assertEqual(d.target_format("down_proj.weight", (8, 128), "F8_E4M3", "q4_k"), "bf16")

    def test_model_roundtrip_and_rejection(self):
        config = {
            "model_type": "fish_omni", "architectures": ["FishOmniModel"],
            "quantization_config": None,
            "text_config": {
                "hidden_size": 2, "num_hidden_layers": 2, "vocab_size": 4100,
                "layer_types": ["linear_attention", "full_attention"], "num_experts": 1,
                "linear_num_value_heads": 2, "linear_num_key_heads": 1,
                "linear_value_head_dim": 2, "linear_key_head_dim": 2, "linear_conv_kernel_dim": 4,
                "shared_expert_intermediate_size": 4, "moe_intermediate_size": 4,
                "head_dim": 2, "num_attention_heads": 2, "num_key_value_heads": 1,
            },
            "audio_decoder_config": {
                "dim": 2, "num_codebooks": 10, "vocab_size": 4096, "decoder_type": "codebook_mtp_shared",
                "shared_enrichment_layers": 1, "n_head": 2, "n_local_heads": 1,
                "head_dim": 2, "intermediate_size": 4,
            },
        }
        with tempfile.TemporaryDirectory() as root:
            src, dst = Path(root), Path(root) / "converted"
            (src / "config.json").write_text(json.dumps(config))
            (src / "tokenizer.json").write_bytes(b'{"fixture":"v1"}\n')
            source = {
                key: ("F32", shape, bytes(4 * math.prod(shape)))
                for key, shape in d.expected_shapes(config)
            }
            file = src / "model.safetensors"
            shard(file, source)
            d.convert(src, dst, "f16")
            metadata, tensors = g.read_gguf_directory(dst / "model.gguf")
            self.assertEqual(set(tensors), set(source))
            self.assertEqual(metadata["general.architecture"], "drama3")
            self.assertEqual(tensors["lm_head.weight"], (g.GGML_F16, (2, 4100), 16400))
            self.assertNotIn("quantization_config", json.loads((dst / "config.json").read_text()))
            for key in ("config", "tokenizer"):
                digest = hashlib.sha256((dst / f"{key}.json").read_bytes()).hexdigest()
                self.assertEqual(metadata[f"drama3.{key}_sha256"], digest)
            with self.assertRaises(FileExistsError):
                d.convert(src, dst, "f16")
            source["model.language_model.norm.weight"] = ("F32", (2,), struct.pack("<ff", 1e5, 0))
            shard(file, source)
            with self.assertRaisesRegex(ValueError, "F16 overflow"):
                d.convert(src, src / "bad", "f16")
            self.assertFalse((src / "bad").exists())
            del source["audio_decoder_mtp.heads.8.weight"]
            shard(file, source)
            with self.assertRaisesRegex(ValueError, "heads.8.weight"):
                d.convert(src, src / "bad", "f32")
            self.assertFalse((src / "bad").exists())


if __name__ == "__main__":
    unittest.main()
