"""Small contract checks for the offline observation bridge."""

import hashlib
import importlib.util
import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


SCRIPT = Path(__file__).resolve().with_name("observation.py")
OFFICIAL = SCRIPT.parents[3] / "target/motubrain2-contract/official"


@unittest.skipUnless(OFFICIAL.is_dir(), "requires the pinned official checkout")
class ObservationTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.config = dict(video_dim=8, action_dim=6, text_dim=24, width=64, heads=4,
                           depth=2, ffn_dim=128, view_count=1)
        self.write("config.json", self.config)
        self.write("observation.json", {
            "instruction": "the red block",
            "cameras": {"front": ["frame.png"]},
            "state": [10, 20],
        })
        self.profile = {
            "views": [{"name": "front", "size": [32, 32]}],
            "latent_frames": 2,
            "action_steps": 2,
            "action": {
                "fields": [
                    {"name": "relative", "kind": "relative", "model_offset": 2, "width": 1},
                    {"name": "linear", "kind": "linear", "model_offset": 0, "width": 1},
                ],
                "prediction_only_indices": [5],
                "normalization": "stats.json",
            },
        }
        self.write("profile.json", self.profile)
        self.write("stats.json", {"center": [1, 0, 3, 0, 0, 0], "scale": [2, 1, 4, 1, 1, 1]})
        self.write("sampling.json", {"solver": "euler", "io_contract": {
            "schema_version": 1,
            "model_dim": 6,
            "embodiments": {"astribot_s1": {
                "profile": self.asset("profile.json"),
                "action_stats": self.asset("stats.json"),
                "prompt_template": "move {instruction} right",
                "model_action_mask": [True, False, True, False, False, True],
                "wire_state_dim": 2,
                "wire_action_dim": 2,
                "action_steps": 2,
            }},
        }})
        self.write("prediction.json", {"action": [[2, 0, -1, 0, 0, 9], [-1, 0, 2, 0, 0, 8]]})

    def write(self, name, data):
        (self.root / name).write_text(json.dumps(data), encoding="utf-8")

    def asset(self, name):
        digest = hashlib.sha256((self.root / name).read_bytes()).hexdigest()
        return {"path": name, "sha256": digest}

    def run_bridge(self, *args):
        return subprocess.run(
            [sys.executable, str(SCRIPT), *args,
             "--official", str(OFFICIAL), "--bundle", str(self.root)],
            cwd=self.root, capture_output=True, text=True,
        )

    def output(self):
        return json.loads((self.root / "output.json").read_text(encoding="utf-8"))

    def test_decode_uses_stats_model_offsets_and_observed_state(self):
        result = self.run_bridge("decode", "observation.json", "prediction.json", "output.json")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.output(), {
            "decoded_action": [[9.0, 5.0], [21.0, -1.0]],
            "decoded_valid": [[True, True], [True, True]],
        })

    def test_decode_rejects_mismatched_statistics(self):
        self.write("stats.json", {"center": [50] * 6, "scale": [1] * 6})
        result = self.run_bridge("decode", "observation.json", "prediction.json", "output.json")
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("SHA256", result.stderr)
        self.assertFalse((self.root / "output.json").exists())

    def test_decode_rejects_boolean_action_values(self):
        self.write("prediction.json", {"action": [[True, 0, -1, 0, 0, 9], [-1, 0, 2, 0, 0, 8]]})
        result = self.run_bridge("decode", "observation.json", "prediction.json", "output.json")
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("action values", result.stderr)
        self.assertFalse((self.root / "output.json").exists())

    def test_encode_requires_local_weights(self):
        result = self.run_bridge("encode", "observation.json", "output.json",
                                 "--wan", "some/model-id", "--text-encoder", ".")
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("--wan", result.stderr)
        self.assertFalse((self.root / "output.json").exists())

    @unittest.skipUnless(importlib.util.find_spec("diffusers") and importlib.util.find_spec("transformers"),
                         "requires Diffusers and Transformers")
    def test_encode_preserves_positions_and_renders_instruction_for_real_encoders(self):
        from PIL import Image
        import torch
        from tools.oracle.motubrain2.compare import use_official

        use_official(OFFICIAL)
        from motubrain2.model import ModelConfig
        from motubrain2.model.encoders import T5GemmaTextEncoder
        from motubrain2.tools.make_tiny_data import save_encoders

        torch.manual_seed(42)
        torch.set_num_threads(1)
        save_encoders(self.root, ModelConfig(**self.config))
        Image.new("RGB", (32, 32), "red").save(self.root / "frame.png")
        result = self.run_bridge("encode", "observation.json", "output.json",
                                 "--wan", "wan", "--text-encoder", "text", "--seed", "91", "--steps", "2")
        self.assertEqual(result.returncode, 0, result.stderr)
        request = self.output()
        self.assertEqual(set(request), {"video", "video_positions", "observed", "view_ids",
                                       "text", "text_valid", "action_valid", "seed", "steps"})
        self.assertEqual(request["video_positions"], [
            [0, 0, 0], [0, 0, 1], [0, 1, 0], [0, 1, 1],
            [1, 0, 0], [1, 0, 1], [1, 1, 0], [1, 1, 1],
        ])
        self.assertEqual(request["observed"], [True] * 4 + [False] * 4)
        self.assertEqual(request["view_ids"], [0] * 8)
        self.assertEqual(request["video"][4:], [[0.0] * 8] * 4)
        self.assertEqual(request["action_valid"], [[True, False, True, False, False, True]] * 2)
        self.assertEqual((request["seed"], request["steps"]), (91, 2))
        text = T5GemmaTextEncoder.from_pretrained(self.root / "text", device="cpu", dtype=torch.float32)
        expected = text.encode("move the red block right")
        self.assertEqual(request["text_valid"], [True] * 5)
        torch.testing.assert_close(torch.tensor(request["text"]), expected["text"])
        result = self.run_bridge("encode", "observation.json", "output.json",
                                 "--wan", "wan", "--text-encoder", "text", "--noise-seed", "42")
        self.assertEqual(result.returncode, 0, result.stderr)
        request = self.output()
        self.assertNotIn("steps", request)
        self.assertNotIn("seed", request)
        from motubrain2.model.noise import video_noise
        generator = torch.Generator().manual_seed(42)
        video = video_noise(torch.tensor(request["video"]), torch.tensor(request["view_ids"]), generator)
        action = torch.randn(6, 2, generator=generator).T
        torch.testing.assert_close(torch.tensor(request["video_noise"]), video)
        torch.testing.assert_close(torch.tensor(request["action_noise"]), action)


class RequestWriterTests(unittest.TestCase):
    def test_float32_rows_round_trip_without_float64_padding(self):
        import torch
        from tools.oracle.motubrain2 import observation

        floats = torch.tensor([[[0.1, -0.0, 1.401298464324817e-45, torch.finfo(torch.float32).max]]])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "request.json"
            observation.write_request(path, {"features": floats, "features_valid": torch.tensor([True])})
            encoded = path.read_text(encoding="ascii")
        request = json.loads(encoded)
        torch.testing.assert_close(torch.tensor(request["features"]), floats, rtol=0, atol=0)
        self.assertEqual(math.copysign(1, request["features"][0][0][1]), -1)
        self.assertNotIn("0.10000000149011612", encoded)
        self.assertEqual(request["features_valid"], [True])

    def test_rejected_requests_leave_existing_files_in_place(self):
        import torch
        from tools.oracle.motubrain2 import observation

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "request.json"
            path.write_text("previous request", encoding="ascii")
            with patch.object(observation, "MAX_REQUEST_BYTES", 5):
                with self.assertRaisesRegex(ValueError, "request size"):
                    observation.write_request(path, {"text": torch.tensor([[0.1]])})
            with self.assertRaisesRegex(ValueError, "non-finite"):
                observation.write_request(path, {"text": torch.tensor([[float("nan")]])})
            self.assertEqual(path.read_text(encoding="ascii"), "previous request")


if __name__ == "__main__":
    unittest.main()
