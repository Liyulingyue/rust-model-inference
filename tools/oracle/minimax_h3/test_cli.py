"""Exercise video routing with a tiny, deliberately incomplete split export."""

import os
import subprocess
import tempfile
import unittest
from pathlib import Path

from tools.converter.utils import gguf


@unittest.skipUnless(os.getenv("H3_BIN"), "set H3_BIN to the directory containing both Rust executables")
class VideoRouting(unittest.TestCase):
    def test_video_request_rejects_other_task_modes(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "h3.gguf"
            writer = gguf.GgufWriter(path)
            writer.add_meta("general.architecture", "minimax_h3")
            writer.add_tensor("fl2va.probe", 0, (1,), bytes(4))
            writer.write()
            out = Path(tmp) / "out.mp4"
            binary = Path(os.environ["H3_BIN"]) / "rust-model-inference"
            for flags in (["--timestral-request", "-"], ["--image-to-3d"]):
                with self.subTest(flags=flags):
                    result = subprocess.run(
                        [binary, "--model", path, "--compute", "cpu", "--video-request", "-", "--out", out, *flags],
                        input=b"{}",
                        capture_output=True,
                        timeout=20,
                    )
                    self.assertEqual(result.returncode, 1, result.stderr)
                    self.assertIn(b"cannot be combined with other task modes", result.stderr)
                    self.assertFalse(out.exists())

    def test_incomplete_bundle_reports_the_missing_shard(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "h3-00001-of-00027.gguf"
            writer = gguf.GgufWriter(path)
            writer.add_meta("general.architecture", "minimax_h3")
            writer.add_meta("split.no", gguf.MetaScalar(2, 0))
            writer.add_meta("split.count", gguf.MetaScalar(2, 27))
            writer.add_tensor("fl2va.probe", 0, (1,), bytes(4))
            writer.write()
            out = Path(tmp) / "out.mp4"
            for binary, flags in (
                ("rust-model-inference", ["--prompt", "A cat", "--video-frames", "22", "--allow-short-video", "--out", out]),
                ("rust-model-inference", ["--video-request", "-", "--out", out]),
                ("rust-model-server", ["--host", "127.0.0.1", "--port", "0"]),
            ):
                with self.subTest(binary=binary, flags=flags):
                    result = subprocess.run(
                        [Path(os.environ["H3_BIN"]) / binary, "--model", path, "--compute", "cpu", *flags],
                        input=b"{}",
                        capture_output=True,
                        timeout=20,
                    )
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn(b"h3-00002-of-00027.gguf", result.stderr)
                    self.assertFalse(out.exists())
