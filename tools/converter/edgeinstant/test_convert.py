import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from tools.converter.edgeinstant.convert import checked, chunks, target, validate_config
from tools.converter.thx02.convert_thx02 import TensorSpec


class Conversion(unittest.TestCase):
    def test_wrong_model(self):
        with self.assertRaisesRegex(ValueError, "edgeinstant"):
            validate_config({"model_type": "qwen3_5"})
        with tempfile.TemporaryDirectory() as root:
            (Path(root) / "config.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "revision"):
                checked(Path(root), "config.json")

    def test_head_layout(self):
        text = {"linear_num_value_heads": 32, "linear_num_key_heads": 16,
                "tie_word_embeddings": True}
        config = {"model_type": "edgeinstant", "thinker_config": {"text_config": text},
                  "audio_special_ids": [248070, 248071, 248076]}
        with self.assertRaisesRegex(ValueError, "1:1"):
            validate_config(config)
        text["linear_num_value_heads"] = 16
        validate_config(config)
        text["tie_word_embeddings"] = False
        with self.assertRaisesRegex(ValueError, "output head"):
            validate_config(config)

    def test_mixed_precision(self):
        def choose(name):
            return target(TensorSpec("source", name, (2048, 2048)), "q4_k_m")

        self.assertEqual(choose("blk.3.attn_v.weight"), "q6_k")
        self.assertEqual(choose("blk.0.ffn_down.weight"), "q6_k")
        self.assertEqual(choose("blk.0.ffn_up.weight"), "q4_k")
        self.assertEqual(choose("token_embd.weight"), "q6_k")
        self.assertEqual(target(TensorSpec("source", "ssm_a", (16,), "float"), "q8_0"), "f32")

    def test_temporal_patch_and_recurrent_transforms(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "data"
            values = np.arange(12, dtype="<f4")
            path.write_bytes((values.view("<u4") >> 16).astype("<u2").tobytes())
            source = SimpleNamespace(path=path, data_offset=0, header={
                "thinker.model.x": {"dtype": "BF16", "data_offsets": (0, 24)}})

            def read(spec):
                return np.frombuffer(b"".join(chunks(source, spec, "f32")), "<f4")

            for i in (0, 1):
                spec = TensorSpec("x", "patch", (2, 3, 2, 1, 1), "patch", frame=i)
                np.testing.assert_array_equal(read(spec), values[i::2])
            norm = TensorSpec("x", "weight", (12,), "float", transform="norm")
            np.testing.assert_allclose(read(norm), values + 1)
            decay = TensorSpec("x", "ssm_a", (12,), "float", transform="a_log")
            np.testing.assert_allclose(read(decay), -np.exp(values), rtol=1e-6)

    def test_voice_temporal_layout(self):
        from tools.converter.edgeinstant.voice import matrix_shape, pack
        # Stride-two transposed convolution. Sample j sees the last two
        # kernel taps of frame j-1 and the first two taps of frame j.
        key = "codec.upsample.0.0.conv.weight"
        w = np.arange(2 * 3 * 4, dtype="f").reshape(2, 3, 4)
        a = pack(key, w)
        self.assertEqual(a.shape, matrix_shape(key, list(w.shape)))
        x = np.array([1., 3., 4., 2.], dtype="f")
        y = np.stack([x[:2] @ w[:, :, i+2] + x[2:] @ w[:, :, i] for i in range(2)])
        np.testing.assert_array_equal((a @ x).reshape(2, 3), y)
        with self.assertRaisesRegex(ValueError, "overlap"):
            matrix_shape(key, [1, 2, 3])
        np.testing.assert_array_equal(pack("conv.weight", w), w.transpose(0, 2, 1).reshape(2, 12))
        self.assertEqual(matrix_shape("state_head.cls", [1, 1, 256]), (256,))
        self.assertEqual(matrix_shape("talker.prefix", [1, 9, 1024]), (1, 9, 1024))
