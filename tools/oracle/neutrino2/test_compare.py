from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from tools.oracle.neutrino2 import compare


class CompareTests(unittest.TestCase):
    def test_metrics_report_tolerance_and_greedy_match(self) -> None:
        reference = np.linspace(-1.0, 1.0, 200_058, dtype=np.float32)
        reference[7] = 3.0
        actual = reference * 1.001
        result = compare.metrics(reference, actual)
        self.assertEqual(result["greedy_reference"], 7)
        self.assertEqual(result["greedy_actual"], 7)
        self.assertGreater(result["cosine"], 0.999)
        self.assertLess(result["relative_l2"], 0.002)
        self.assertLess(result["kl_reference_actual"], 1e-4)

    def test_log_probs_normalize(self) -> None:
        values = np.asarray([1.0, 2.0, 3.0], dtype=np.float32)
        self.assertAlmostEqual(float(np.exp(compare.log_probs(values)).sum()), 1.0)

    def test_quantized_profiles_are_more_permissive_than_f16(self) -> None:
        f16 = compare.PROFILES["f16"]
        q8 = compare.PROFILES["q8_0"]
        q4 = compare.PROFILES["q4_k"]
        self.assertLessEqual(f16[0], q8[0])
        self.assertLessEqual(q8[0], q4[0])
        self.assertLessEqual(f16[1], q8[1])
        self.assertLessEqual(q8[1], q4[1])
        self.assertGreaterEqual(f16[2], q8[2])
        self.assertGreaterEqual(q8[2], q4[2])


if __name__ == "__main__":
    unittest.main()
