import unittest
from pathlib import Path

from tools.converter.majorana_1.convert import quantize_command


class QuantizeTest(unittest.TestCase):
    def test_q4_k_uses_q8_0_for_incompatible_expert_down_rows(self):
        command = quantize_command(Path("llama-quantize"), Path("base.gguf"), Path("out.gguf"), "q4_k", 4)
        self.assertIn("--pure", command)
        self.assertIn(r"^blk\.[0-9]+\.ffn_down_exps\.weight$=Q8_0", command)
        self.assertEqual(command[-4:], ["base.gguf", "out.gguf", "Q4_K_S", "4"])

    def test_iq4_nl_keeps_byte_aligned_32_value_blocks(self):
        command = quantize_command(Path("llama-quantize"), Path("base.gguf"), Path("out.gguf"), "iq4_nl", 1)
        self.assertIn("--pure", command)
        self.assertEqual(command[-4:], ["base.gguf", "out.gguf", "IQ4_NL", "1"])

    def test_unknown_quant_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Unsupported"):
            quantize_command(Path("quant"), Path("base.gguf"), Path("out.gguf"), "q5_k", 4)
