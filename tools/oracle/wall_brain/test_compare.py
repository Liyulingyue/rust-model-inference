import unittest
from unittest.mock import Mock

import numpy as np

from tools.oracle.wall_brain.compare import delta, emitted, scores
from tools.oracle.wall_brain.fixtures import DEFAULT_KINDS
from tools.oracle.wall_brain.run import chat


class Comparison(unittest.TestCase):
    def test_long_decode_without_vision_is_opt_in(self):
        self.assertNotIn("count", DEFAULT_KINDS)
        request = chat("count", [])
        self.assertEqual(request["max_tokens"], 128)
        (prompt,) = request["messages"][0]["content"]
        self.assertEqual(prompt["type"], "text")

    def test_video_segmentation_is_a_separate_longer_sample(self):
        clip = Mock()
        clip.read_bytes.return_value = b"clip"
        self.assertEqual(DEFAULT_KINDS, ["text", "image", "pair", "video"])
        brief = chat("video", [clip])
        segment = chat("segment", [clip])
        self.assertEqual((brief["max_tokens"], segment["max_tokens"]), (4, 64))
        video, prompt = segment["messages"][0]["content"]
        self.assertEqual(video, brief["messages"][0]["content"][0])
        self.assertEqual(video["type"], "video_url")
        self.assertIn("start_s, end_s", prompt["text"])

    def test_compare_through_first_mismatch_including_eos(self):
        expected = np.array([[1, 0], [1, 2], [1, 0]])
        actual = np.array([[1, 0], [2, 1], [0, 100]])
        result = delta(actual, expected)
        self.assertEqual(result["rows"], 2)
        self.assertEqual(result["max_abs"], 1)
        self.assertEqual(
            result["first_difference"],
            {"step": 1, "actual": 0, "expected": 1, "margin": 1.0},
        )
        self.assertEqual(emitted([1114, 248046]), [1114])
        with self.assertRaises(ValueError):
            delta(expected[:2], expected)

    def test_lossy_logits_are_compared_numerically(self):
        expected = np.array([[3.0, 4.0]])
        result = delta(expected * 1.01, expected)
        self.assertAlmostEqual(result["max_rl2"], 0.01)
        self.assertAlmostEqual(result["min_cosine"], 1.0)
        self.assertNotIn("first_difference", result)
        with self.assertRaises(ValueError):
            delta(expected, np.array([[np.nan, 4.0]]))
        with self.assertRaises(ValueError):
            delta(expected, np.zeros_like(expected))

    def test_scores_reject_inconsistent_probabilities(self):
        group = {
            "choice": "A",
            "confidence": 0.7,
            "probabilities": {"A": 0.7, "B": 0.3},
        }
        self.assertEqual(scores({"groups": [group]}), [("A", 0.7)])
        for bad in (
            {"confidence": 0.2},
            {"choice": "B"},
            {"probabilities": {"A": 0.7}},
        ):
            with self.assertRaises(ValueError):
                scores(group | bad)
