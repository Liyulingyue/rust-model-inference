import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from tools.oracle.unimerge import verify


class AlignmentTests(unittest.TestCase):
    def test_count_must_be_complete_and_in_order(self):
        for answer in ("One, two, three, four, five.", "1. 2. 3. 4. 5.", "1 One 2 Two 3 Three 4 Four 5 Five"):
            self.assertTrue(verify.complete_count(answer))
        for answer in ("", "One, two,", "2 3 4 5", "1 2 3 5 4", "1 2 3 4 5 6"):
            self.assertFalse(verify.complete_count(answer))

    def test_matching_candidate_probabilities_do_not_hide_logit_drift(self):
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            reference = np.ones(248320, dtype="<f4")
            reference.tofile(work / "video-jev.f32")

            def probe(command, log):
                policy = command[-2]
                device = "Cpu" if policy == "cpu" else "Vulkan"
                log.write_text(f"scope=hybrid_decoder backend={device}")
                logits = reference.copy()
                if policy == "vulkan":
                    logits[100] += 16
                logits.tofile(work / f"{policy}.video-jev.f32")
                return "0" if policy == "cpu" else "1"

            entry = {"cli_probs": {"A": .5}, "http_probs": {"A": .5}}
            runs = {p: {"entries": {"video": entry}} for p in verify.POLICIES}
            with patch.object(verify, "run", probe):
                scores = verify.video_scores("model", "mmproj", work, {"runs": runs})
            self.assertLessEqual(max(row["delta"] for row in scores.values()), 1e-4)
            self.assertEqual([row["within_limits"] for row in scores.values()], [True, True, False])
            self.assertGreater(scores["vulkan"]["reference"]["kl"], verify.LIMITS["kl"])

            # Re-evaluate the saved logits even if an earlier report passed.
            (work / "auto.video-jev.f32").write_bytes((work / "vulkan.video-jev.f32").read_bytes())
            self.assertFalse(verify.assess_video_score(work, "auto", entry, 1)["within_limits"])
            np.zeros_like(reference).tofile(work / "video-jev.f32")
            with self.assertRaisesRegex(AssertionError, "zero reference norm"):
                verify.assess_video_score(work, "auto", entry, 1)
