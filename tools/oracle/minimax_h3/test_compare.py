import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from .compare import NAMES, compare, measurements, records
from .exercise import inputs


class ComparisonTest(unittest.TestCase):
    def test_discrete_and_lossy_contracts_are_distinct(self):
        x = np.arange(20, dtype=np.float32)
        y = x + 1e-5
        self.assertFalse(compare("tags", x, y)["ok"])
        self.assertTrue(compare("positions", x, y)["ok"])
        self.assertTrue(compare("latents.audio.0", x, y)["ok"])
        self.assertFalse(compare("latents.audio.0", x, x * 1.01)["ok"])
        self.assertTrue(compare("pixels", x * 0, x * 0 + 0.001)["ok"])
        self.assertFalse(compare("pcm", x, -x)["ok"])
        for z in [x[:-1], x * np.nan]:
            with self.assertRaises(ValueError):
                compare("text.50", x, z)

    def test_discrete_checks_serialize_to_json(self):
        x = np.asarray([32, 8251], dtype="<f4")
        for key in ("ids", "tags"):
            for actual in (x, x + 1):
                result = json.loads(json.dumps(compare(key, actual, x), allow_nan=False))
                self.assertIs(result["ok"], actual is x)

    def test_storage_loss_is_reported_separately(self):
        with tempfile.TemporaryDirectory() as directory:
            oracle = Path(directory)
            source = oracle / "source"
            source.mkdir()
            audio = np.linspace(-0.5, 0.5, 8, dtype="<f4")
            audio.tofile(oracle / "pcm.f32")
            (-audio).tofile(source / "pcm.f32")
            result = measurements({"pcm": audio * 0.99}, oracle, source)["pcm"]
            self.assertTrue(result["ok"])
            self.assertGreater(result["storage_delta"]["rel_rmse"], 1.9)
            self.assertNotIn("ok", result["storage_delta"])

    def test_fixture_uses_ordered_media_and_distinct_anchors(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "tokens.json").write_text(json.dumps({"prompt": "A cat"}))
            for name in ("audio.wav", "clip.mkv", "reference.png", "last.png"):
                (root / name).write_text(name)
            case = dict(width=32, height=32, frames=22, steps=2, seed=42)
            req, refs = inputs(root, dict(case, reference="both"))
            self.assertEqual([p.name for p in refs], ["reference.png", "last.png"])
            self.assertNotEqual(req["references"][0]["data"], req["references"][1]["data"])
            req, refs = inputs(root, dict(case, reference="mixed"))
            self.assertEqual([r["kind"] for r in req["references"]], ["audio", "video", "image"])
            self.assertTrue(all(set(r) == {"kind", "data"} for r in req["references"]))

    def test_missing_or_out_of_order_snapshots_are_not_a_pass(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            path = root / "trace.jsonl"
            np.ones(32, dtype="<f4").tofile(root / "v")
            entry = {
                "binary_path": str(root / "v"),
                "name": "h3.ids",
                "occurrence": 0,
                "len": 32,
                "shape": [32],
                "finite": True,
            }
            for rows in [[], [entry], [entry, entry], [{**entry, "occurrence": 1}]]:
                path.write_text("".join(json.dumps(r) + "\n" for r in rows))
                with self.assertRaises(ValueError):
                    records(path, steps=2)

    def test_multiple_steps_and_video_windows_keep_their_order(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            trace = root / "trace.jsonl"
            rows = []

            def sample(name, value, occurrence=0, layer=None, size=1):
                data = root / str(len(rows))
                np.full(size, value, dtype="<f4").tofile(data)
                rows.append(
                    dict(
                        name=name,
                        binary_path=str(data),
                        layer=layer,
                        occurrence=occurrence,
                        finite=True,
                        len=size,
                        shape=[size],
                    )
                )

            for name in list(NAMES)[:7]:
                sample(name, 1)
            for i in range(2):
                sample("h3.latents.video", i, i, i)
                sample("h3.latents.audio", i + 2, i, i)
            sample("h3.video.rgb", 0.25, 0, 0, 17 * 3)
            sample("h3.video.rgb", 0.75, 1, 1, 22 * 3)
            sample("h3.audio.pcm", 0)
            trace.write_text("".join(json.dumps(row) + "\n" for row in rows))
            geometry = dict(width=1, height=1, frames=39)
            arrays = records(trace, 3, **geometry)
            np.testing.assert_allclose(arrays["pixels"], [0.25] * 51 + [0.75] * 66)
            np.testing.assert_allclose(arrays["latents.audio.1"], [3])
            with self.assertRaises(ValueError):
                records(trace, 2, **geometry)
            with self.assertRaisesRegex(ValueError, "video window"):
                records(trace, 3, width=1, height=1, frames=22)
            # The concatenated length still matches, but the cut falls inside a frame.
            for entry, count in zip(rows[-3:-1], (52, 65), strict=True):
                values = np.full(count, 0.75, dtype="<f4")
                values[: 51 if count == 52 else 0] = 0.25
                values.tofile(entry["binary_path"])
                entry.update(len=count, shape=[count])
            trace.write_text("".join(json.dumps(row) + "\n" for row in rows))
            with self.assertRaisesRegex(ValueError, "video window"):
                records(trace, 3, **geometry)
            Path(rows[0]["binary_path"]).write_bytes(bytes(5))
            with self.assertRaisesRegex(ValueError, "length mismatch"):
                records(trace, 3, **geometry)
