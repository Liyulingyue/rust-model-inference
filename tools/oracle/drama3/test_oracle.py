import contextlib
import hashlib
import io
import json
from pathlib import Path
import struct
import tempfile
import unittest
import wave

import numpy as np

import entrypoints
import matrix
import verify


def wav_bytes(samples, *, rate=44100, channels=1, width=2):
    stream = io.BytesIO()
    with wave.open(stream, "wb") as output:
        output.setframerate(rate)
        output.setnchannels(channels)
        output.setsampwidth(width)
        payload = (
            np.asarray(samples, dtype="<i2").tobytes()
            if width == 2
            else bytes(len(samples) * width)
        )
        output.writeframes(payload)
    return stream.getvalue()


class EntrypointChecks(unittest.TestCase):
    def test_pcm_requires_the_drama_wav_shape(self):
        samples = np.arange(4096, dtype="<i2")
        self.assertEqual(entrypoints.pcm(wav_bytes(samples)), samples.tobytes())
        for blob in [
            wav_bytes(samples, rate=48000),
            wav_bytes(np.zeros(8192, dtype="<i2"), channels=2),
            wav_bytes(samples, width=1),
            wav_bytes(samples[:1]),
            wav_bytes([]),
        ]:
            with self.assertRaises(AssertionError):
                entrypoints.pcm(blob)

    def test_compare_samples_passes_exact_and_rejects_drift(self):
        samples = np.array([-100, 0, 100], dtype="<i2")
        reference = samples.astype(np.float64)
        with contextlib.redirect_stdout(io.StringIO()):
            entrypoints.compare_samples(samples.tobytes(), reference)
        with self.assertRaises(AssertionError):
            entrypoints.compare_samples(samples.tobytes(), reference + 10)
        with self.assertRaises(AssertionError):
            entrypoints.compare_samples(samples.tobytes(), reference[:-1])

    def test_matrix_distance_measures_wav_pcm(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            left = root / "left.wav"
            right = root / "right.wav"
            left.write_bytes(wav_bytes(np.zeros(4096, dtype="<i2")))
            right.write_bytes(wav_bytes(np.zeros(4096, dtype="<i2")))
            self.assertEqual(matrix.distance(left, right), (0.0, 0.0))
            changed = np.zeros(4096, dtype="<i2")
            changed[17] = 1
            right.write_bytes(wav_bytes(changed))
            peak, rmse = matrix.distance(left, right)
            self.assertAlmostEqual(peak, 1 / 32767)
            self.assertAlmostEqual(rmse, 1 / (32767 * np.sqrt(4096)))


class VerifyChecks(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        header = json.dumps(
            {"weight": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}},
            separators=(",", ":"),
        ).encode()
        self.tensor = struct.pack("<Q", len(header)) + header + struct.pack("<f", 1.25)
        self.index = json.dumps(
            {
                "metadata": {"total_size": 4},
                "weight_map": {"weight": "model.safetensors"},
            }
        ).encode()
        (self.root / "model.safetensors").write_bytes(self.tensor)
        (self.root / "model.safetensors.index.json").write_bytes(self.index)
        self.manifest = {
            "files": {
                name: {
                    "bytes": len(blob),
                    "sha256": hashlib.sha256(blob).hexdigest(),
                }
                for name, blob in {
                    "model.safetensors": self.tensor,
                    "model.safetensors.index.json": self.index,
                }.items()
            }
        }

    def test_accepts_a_consistent_checkpoint(self):
        tensors = verify.verify(self.root, self.manifest)
        self.assertEqual(
            tensors,
            {"weight": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}},
        )

    def test_rejects_tampering_and_truncation(self):
        path = self.root / "model.safetensors"
        original = path.read_bytes()
        path.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
        with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
            verify.verify(self.root, self.manifest)
        path.write_bytes(original[:-1])
        with self.assertRaisesRegex(ValueError, "size mismatch"):
            verify.verify(self.root, self.manifest)

    def test_rejects_an_inconsistent_index(self):
        index = json.loads(self.index)
        index["weight_map"]["weight"] = "other.safetensors"
        path = self.root / "model.safetensors.index.json"
        changed = json.dumps(index).encode()
        path.write_bytes(changed)
        self.manifest["files"][path.name] = {
            "bytes": len(changed),
            "sha256": hashlib.sha256(changed).hexdigest(),
        }
        with self.assertRaisesRegex(ValueError, "index mismatch"):
            verify.verify(self.root, self.manifest)


if __name__ == "__main__":
    unittest.main()
