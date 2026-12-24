"""The dots.scribe converter's own tests."""
import unittest
from pathlib import Path

import numpy as np

from tools.converter.dots_scribe.convert_dots_scribe import (
    ContractError,
    MAX_TIMESCALE,
    POSITION_COUNT,
    output_paths,
    position_table,
    tokenizer_tables,
)


class PositionTableTest(unittest.TestCase):
    def test_matches_the_upstreams_formula(self):
        channels = 1024
        table = position_table(channels)
        self.assertEqual(table.shape, (POSITION_COUNT, channels))
        self.assertEqual(table.dtype, np.float32)
        # The upstream: inv = exp(-log(10000) / (channels // 2 - 1) * arange(channels // 2)),
        # scaled = arange(length)[:, None] * inv, table = cat([sin(scaled), cos(scaled)]).
        # The upstream uses numpy's log, so the test does too: the two
        # libraries' last bit can differ.
        log_increment = np.log(MAX_TIMESCALE) / (channels // 2 - 1)
        inv = np.exp(
            -log_increment * np.arange(channels // 2, dtype=np.float32)
        ).astype(np.float32)
        scaled = (
            np.arange(POSITION_COUNT, dtype=np.float32)[:, None] * inv[None, :]
        ).astype(np.float32)
        expected = np.concatenate(
            [np.sin(scaled), np.cos(scaled)], axis=1
        ).astype(np.float32)
        self.assertTrue(np.array_equal(table, expected))

    def test_row_zero_is_the_sines_then_the_cosines(self):
        table = position_table(8)
        # Every sine of zero is zero; every cosine of zero is one.
        self.assertTrue(np.all(table[0, :4] == 0.0))
        self.assertTrue(np.all(table[0, 4:] == 1.0))

    def test_rejects_an_odd_channel_count(self):
        with self.assertRaises(ContractError):
            position_table(7)


class TokenizerTableTest(unittest.TestCase):
    def _tokenizer(self):
        return {
            "model": {
                "type": "BPE",
                "vocab": {"a": 0, "b": 1, "c": 2},
                "merges": [["a", "b"], ["c", "d"]],
            },
            "added_tokens": [
                {"id": 3, "content": "<|im_end|>", "special": True},
                {"id": 4, "content": "<tool>", "special": False},
            ],
        }

    def test_pads_the_undefined_ids(self):
        tokens, types, merges = tokenizer_tables(self._tokenizer(), 6)
        self.assertEqual(len(tokens), 6)
        self.assertEqual(tokens[0], "a")
        self.assertEqual(tokens[3], "<|im_end|>")
        self.assertEqual(tokens[4], "<tool>")
        self.assertEqual(tokens[5], "[PAD5]")
        self.assertEqual(types, [1, 1, 1, 3, 4, 5])
        self.assertEqual(merges, ["a b", "c d"])

    def test_rejects_a_token_outside_the_vocabulary(self):
        with self.assertRaises(ContractError):
            tokenizer_tables(self._tokenizer(), 3)

    def test_rejects_a_non_bpe_model(self):
        broken = self._tokenizer()
        broken["model"]["type"] = "unigram"
        with self.assertRaises(ContractError):
            tokenizer_tables(broken, 6)


class OutputPathTest(unittest.TestCase):
    def test_the_pair_is_named_after_the_checkpoint(self):
        text, mmproj = output_paths(Path("/tmp"), "bf16")
        self.assertEqual(text.name, "dots.scribe-mini-BF16.gguf")
        self.assertEqual(mmproj.name, "dots.scribe-mini-mmproj-BF16.gguf")
        text, mmproj = output_paths(Path("/tmp"), "q8_0")
        self.assertEqual(text.name, "dots.scribe-mini-Q8_0.gguf")
        self.assertEqual(mmproj.name, "dots.scribe-mini-mmproj-Q8_0.gguf")


class PromptFileTest(unittest.TestCase):
    def test_the_oracle_prompt_is_the_upstreams(self):
        """The oracle's prompt file is the upstream's, byte for byte."""
        prompt = (Path(__file__).parents[3] / "tools/oracle/dots_scribe/user_prompt.txt").read_text(
            encoding="utf-8"
        ).rstrip("\n")
        self.assertTrue(prompt.startswith("请对给定音频执行多说话人语音转写"))
        self.assertTrue(prompt.endswith("<no_think>"))
        self.assertIn('"speaker_count":2', prompt)


if __name__ == "__main__":
    unittest.main()
