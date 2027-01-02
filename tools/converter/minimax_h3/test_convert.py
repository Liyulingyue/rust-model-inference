import tempfile
import unittest
from pathlib import Path

import numpy as np

from . import convert as h3


class Conversion(unittest.TestCase):
    def test_physical_shards_and_hidden_layer_cutoff(self):
        self.assertEqual(len(h3.SHARDS), 27)
        self.assertNotIn("text_encoder/model-00012-of-00014.safetensors", h3.SHARDS)
        self.assertEqual(
            h3.tensor_name("text_encoder", "model.language_model.layers.49.mlp.down_proj.weight", "fl2va"),
            "text.layers.49.mlp.down_proj.weight",
        )
        self.assertIsNone(
            h3.tensor_name(
                "text_encoder", "model.language_model.layers.50.self_attn.v_proj.weight", "fl2va"
            )
        )
        self.assertIsNone(h3.tensor_name("text_encoder", "lm_head.weight", "fl2va"))
        self.assertEqual(
            h3.tensor_name("text_encoder", "model.visual.pos_embed.weight", "fl2va"),
            "vision.pos_embed.weight",
        )
        self.assertNotEqual(
            *(
                h3.tensor_name("transformer", "condition_proj.bias", variant)
                for variant in ("fl2va", "ref2va")
            )
        )

    def test_refuses_mixed_or_corrupt_sources(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.safetensors"
            path.write_bytes(b"wrong checkpoint")
            with self.assertRaisesRegex(ValueError, "SHA256"):
                h3.verify(path, "0" * 64)

    def test_quantized_rows_and_exceptions(self):
        for fmt in h3.FILE_TYPES:
            a = np.linspace(-1, 1, 3 * 256, dtype=np.float32).reshape(3, 256)
            kind, raw = h3.encode("text.proj.weight", a, fmt)
            self.assertEqual(kind, h3.BLOCK_FORMATS[fmt][1] if fmt != "f32" else 0)
            self.assertEqual(len(raw), h3.gguf._tensor_nbytes(kind, (256, 3)))
            self.assertEqual(h3.encode("text.proj.bias", a[0], fmt)[0], 0)
        self.assertEqual(h3.encode("video.decoder.x_embedder.weight", a[:, :24], "q4_k")[0], 0)

    def test_k_format_preserves_compression_for_non_k_rows(self):
        for fmt in ("q4_k", "q5_k", "q6_k"):
            key = "fl2va.blocks.0.adaln_proj.linear.weight"
            self.assertEqual(h3.storage(key, (96768, 2688), fmt), "q8_0")
            self.assertEqual(h3.storage(key, (96768, 5376), fmt), fmt)
            self.assertEqual(h3.storage("audio.layer.weight", (1024, 1024), fmt), "f32")
            self.assertEqual(h3.storage("vision.pos_embed.weight", (2304, 1152), fmt), "f32")

    def test_keep_original_dit_input_time_and_output_precision(self):
        for variant in ("fl2va", "ref2va"):
            for fmt in h3.FILE_TYPES:
                for suffix in (
                    "video_patch_proj.weight",
                    "audio_patch_proj.weight",
                    "time_embedder.proj_in.weight",
                    "time_embedder.proj_out.weight",
                    "final_layer.video_out.weight",
                    "final_layer.audio_out.weight",
                ):
                    self.assertEqual(h3.storage(f"{variant}.{suffix}", (32, 5376), fmt), "f32")
                self.assertEqual(h3.storage(f"{variant}.condition_proj.weight", (5376, 5120), fmt), fmt)

    def test_quantized_bundles_keep_original_visual_projection_precision(self):
        values = np.linspace(-1, 1, 2 * 1152, dtype=np.float32).reshape(2, 1152)
        for fmt in ("q8_0", "q4_0", "q4_1", "q4_k", "q5_k", "q6_k"):
            kind, raw = h3.encode("vision.blocks.0.attn.qkv.weight", values, fmt)
            self.assertEqual(kind, h3.BLOCK_FORMATS["bf16"][1])
            self.assertEqual(len(raw), h3.gguf._tensor_nbytes(kind, (1152, 2)))
            self.assertEqual(h3.storage("text.layers.0.mlp.gate_proj.weight", (25600, 5120), fmt), fmt)
            self.assertEqual(h3.storage("vision.blocks.0.mlp.linear_fc2.weight", (1152, 4304), fmt), "bf16")

    def test_upsample_kernel_is_scattered_in_time_major_order(self):
        v = np.arange(1, 13, dtype=np.float32).reshape(2, 3, 2)
        g = np.linalg.norm(v, axis=(1, 2), keepdims=True)
        w = h3.fold_kernel(v, g, transpose=True)
        np.testing.assert_allclose(w, v.transpose(2, 1, 0).reshape(6, 2), rtol=1e-6)

    def test_invalid_source_geometry_and_torn_package(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "index|partition|missing"):
                h3.convert(Path(tmp), Path(tmp), "fl2va", "q8_0", 0)
            self.assertEqual(list(Path(tmp).glob("*.gguf")), [])


if __name__ == "__main__":
    unittest.main()
