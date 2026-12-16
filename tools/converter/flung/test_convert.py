import unittest

from tools.converter.flung.convert import (
    GGML_BF16,
    GGML_Q4_0,
    GGML_Q4K,
    expected_tensors,
    target_type,
)


class FlungConvertTest(unittest.TestCase):
    def test_q4_k_mixed_routes_unaligned_mlp_down_to_q4_0(self):
        self.assertEqual(target_type((151936, 3584), "q4_k_mixed"), GGML_Q4K)
        self.assertEqual(target_type((3584, 9600), "q4_k_mixed"), GGML_Q4_0)
        self.assertEqual(target_type((64,), "q4_k_mixed"), GGML_BF16)

    def test_official_inventory_has_287_tensors(self):
        config = {
            "d_model": 3584,
            "depth": 34,
            "vocab_size": 151936,
            "n_heads": 56,
            "time_embed_dim": 256,
            "swiglu_mult": 2.6666666666666665,
        }
        tensors = expected_tensors(config)
        self.assertEqual(len(tensors), 287)
        self.assertEqual(tensors["embed_table.weight"], (151936, 3584))
        self.assertEqual(tensors["blocks.33.mlp.2.weight"], (3584, 9600))
        self.assertEqual(tensors["blocks.33.attn.norm.query_norm.scale"], (64,))


if __name__ == "__main__":
    unittest.main()
