import tempfile
import unittest
from pathlib import Path

import numpy as np

from tools.oracle.ming_image.compare import check


class CompareTests(unittest.TestCase):
    def test_discrete_coordinates_are_exact_and_float_stages_use_tolerance(self):
        with tempfile.TemporaryDirectory() as temp:
            ref, actual = (Path(temp) / name for name in ("ref", "actual"))
            for root, values in ((ref, [1, 2, 3]), (actual, [1, 2, 3.01])):
                root.mkdir()
                (root / "stage.shape").write_text("3\n")
                np.asarray(values, dtype="<f4").tofile(root / "stage.f32")
            self.assertFalse(check(ref, actual, "stage", exact=True)["passed"])
            self.assertTrue(check(ref, actual, "stage", limits=(0.999, 0.05))["passed"])
            self.assertFalse(check(ref, actual, "stage", max_abs=1e-4)["passed"])
