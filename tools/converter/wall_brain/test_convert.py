import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from tools.converter.thx02.convert_thx02 import tensor_type
from tools.converter.wall_brain import convert as wall
from tools.oracle.thx02.oracle import dequantize


class WallBrainConversion(unittest.TestCase):
    def test_k_chunks_preserve_row_order_within_quantization_error(self):
        rows = np.random.default_rng(42).standard_normal((7, 256)).astype("<f4")
        for fmt, kind, limit in (
            ("q4_k", 12, 0.10),
            ("q5_k", 13, 0.05),
            ("q6_k", 14, 0.03),
        ):
            chunks = (row.tobytes() for row in rows)
            raw = b"".join(wall.k_chunks(chunks, fmt))
            decoded = dequantize(raw, kind, rows.size).reshape(rows.shape)
            error = np.linalg.norm(rows - decoded, axis=1) / np.linalg.norm(
                rows, axis=1
            )
            self.assertLess(error.max(), limit, fmt)

    def test_untied_head_and_temporal_patch_pair(self):
        config = {
            "text_config": {
                "hidden_size": 4096,
                "intermediate_size": 12288,
                "vocab_size": 248320,
                "linear_num_key_heads": 16,
                "linear_num_value_heads": 32,
                "linear_key_head_dim": 128,
                "linear_value_head_dim": 128,
                "layer_types": ["linear_attention", "full_attention"],
                "head_dim": 256,
                "num_attention_heads": 16,
                "num_key_value_heads": 4,
                "linear_conv_kernel_dim": 4,
            },
            "vision_config": {
                "hidden_size": 1152,
                "intermediate_size": 4304,
                "depth": 0,
                "patch_size": 16,
                "num_position_embeddings": 2304,
                "spatial_merge_size": 2,
                "out_hidden_size": 4096,
            },
        }
        specs = {s.name: s for s in wall.specs(config)}
        self.assertEqual(specs["output.weight"].source, "lm_head.weight")
        self.assertEqual(specs["output.weight"].shape, (248320, 4096))
        self.assertEqual(
            specs["token_embd.weight"].source,
            "model.language_model.embed_tokens.weight",
        )
        self.assertEqual(specs["blk.0.ssm_conv1d.weight"].output_shape, (8192, 4))
        self.assertEqual(specs["v.patch_embd.weight.1"].frame, 1)
        self.assertEqual(specs["v.patch_embd.weight.1"].output_shape, (1152, 3, 16, 16))
        self.assertEqual(wall.storage(specs["output.weight"], "q4_k_m"), "q6_k")
        self.assertEqual(
            wall.storage(specs["blk.1.attn_output.weight"], "q4_k_m"), "q4_k"
        )
        self.assertEqual(wall.storage(specs["blk.1.attn_v.weight"], "q4_k_m"), "q6_k")
        self.assertEqual(wall.storage(specs["blk.0.ffn_down.weight"], "q4_k_m"), "q6_k")
        self.assertEqual(wall.storage(specs["blk.0.ffn_gate.weight"], "q4_k_m"), "q4_k")
        for fmt in wall.FORMATS:
            self.assertEqual(
                tensor_type(
                    specs["output_norm.weight"],
                    wall.storage(specs["output_norm.weight"], fmt),
                ),
                0,
            )

    def test_wrong_checkpoint_rejected_before_export(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "config.json").write_text(json.dumps({"model_type": "qwen3_5"}))
            with self.assertRaisesRegex(ValueError, "config.json.*SHA256"):
                wall.convert(root, root / "out", ["bf16"], ["f16"])
            self.assertFalse((root / "out").exists())
