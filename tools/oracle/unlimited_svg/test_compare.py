import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from tools.oracle.unlimited_svg.compare import validate


class CompareTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.trace = self.root / "rust.jsonl"
        self.tensors = np.array([1, 2], dtype="<f4")
        self.tensors.tofile(self.root / "tensor.f32")
        for name in ("pixels", "sam", "visual"):
            np.save(self.root / f"{name}.npy", self.tensors)
        np.save(self.root / "logits.npy", np.stack([self.tensors] * 3))
        self.summary = {
            "prompt": [0, 128815, 125430, 28],
            "generated": [85, 86],
            "complete_svg": True,
        }
        tensor = {"binary_path": str(self.root / "tensor.f32"), "shape": [2]}
        self.rows = [
            {"name": "usvg.prompt", "token_ids": self.summary["prompt"]},
            *({"name": f"usvg.{name}", **tensor} for name in ("pixels", "sam", "visual")),
            *({"name": "usvg.logits", **tensor} for _ in range(3)),
            {"name": "usvg.generated", "token_ids": self.summary["generated"]},
        ]

    def compare(self, svg=None):
        self.trace.write_text("".join(json.dumps(row) + "\n" for row in self.rows))
        (self.root / "reference.json").write_text(json.dumps(self.summary))
        return validate(self.trace, self.root, svg, "bf16")

    def test_requires_discrete_pixel_checkpoint(self):
        self.rows = [row for row in self.rows if row["name"] != "usvg.pixels"]
        with self.assertRaisesRegex(ValueError, "usvg.pixels"):
            self.compare()

    def test_rejects_truncated_logits_for_matching_contexts(self):
        self.rows.pop(-2)
        with self.assertRaisesRegex(ValueError, "Rust logits"):
            self.compare()

    def test_teacher_trace_requires_matching_input_tokens(self):
        self.summary["teacher_forced"] = True
        self.summary["generated"] = [85, 90]
        with self.assertRaisesRegex(ValueError, "teacher.*prefix"):
            self.compare()

    def test_first_token_divergence_reports_only_prefill_coverage(self):
        self.summary["generated"] = [90, 86]
        result = self.compare()
        self.assertEqual(result["greedy_prefix"], 0)
        self.assertEqual(result["matched_contexts"], 1)
        self.assertFalse(result["decode_compared"])

    def test_ignores_stale_reference_svg_when_generation_was_incomplete(self):
        self.summary["complete_svg"] = False
        (self.root / "reference.svg").write_text("<svg/>")
        with patch("tools.oracle.unlimited_svg.compare.raster",
                   return_value=np.zeros((1, 1, 3))) as render:
            result = self.compare(self.root / "rust.svg")
        self.assertFalse(result["svg_pass"])
        self.assertTrue(result["numeric_pass"])
        render.assert_not_called()


if __name__ == "__main__":
    unittest.main()
