import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from PIL import Image


class CheckpointTest(unittest.TestCase):
    def test_requires_correct_checkpoint_shapes_for_every_tile(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            png = root / "oracle.png"
            Image.new("RGB", (2, 2)).save(png)
            trace = root / "trace.jsonl"
            records = []
            for name in ("tile", "vae.encoded", "dit.prediction", "latent.corrected"):
                shape = [3, 1024, 1024] if name == "tile" else [16, 128, 128]
                binary = root / f"{name}.0.f32"
                with binary.open("wb") as output:
                    output.truncate(4 * math.prod(shape))
                records.append({"name": f"kandinsky_imagesr.{name}", "shape": shape,
                                "binary_path": str(binary)})
            cmd = [sys.executable, str(Path(__file__).with_name("compare.py")),
                   "--oracle", str(root), "--png", str(png), "--trace", str(trace), "--scale", "2"]
            trace.write_text("".join(json.dumps(record) + "\n" for record in records))
            subprocess.run(cmd, check=True, capture_output=True, text=True)

            records[2]["shape"] = [128, 128, 16]
            trace.write_text("".join(json.dumps(record) + "\n" for record in records))
            mismatch = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(mismatch.returncode, 1)
            self.assertIn("dit.prediction.0 expected shape [16, 128, 128]", mismatch.stderr)

            records[2]["shape"] = [16, 128, 128]
            trace.write_text("".join(json.dumps(record) + "\n" for record in records))
            Image.new("RGB", (1028, 452)).save(png)
            cmd[-1] = "4"
            missing = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(missing.returncode, 1)
            self.assertIn("compared 1 of 2 tiles", missing.stderr)
