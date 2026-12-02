import json
import struct
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from tools.converter.sensenova_u1.convert_sensenova_u1 import (
    _expected_tensors,
    _to_f16,
    _validate_tensors,
)
from tools.converter.utils.gguf import GGML_F16, GGML_F32


def _bf16(value: float) -> bytes:
    bits = np.array(value, dtype=np.float32).view(np.uint32)
    return (bits >> np.uint32(16)).astype("<u2").tobytes()


class SensenovaU1ConverterTest(unittest.TestCase):
    def test_published_tensor_contract_counts(self):
        expected = _expected_tensors()
        self.assertEqual(len(expected), 1116)
        self.assertEqual(sum(1 for _, t in expected.values() if t == GGML_F16), 589)
        self.assertEqual(sum(1 for _, t in expected.values() if t == GGML_F32), 527)
        layer0 = [name for name in expected if "layers.0." in name]
        self.assertEqual(len(layer0), 26)
        # The `f32` export keeps every linear slot F32: all 1116 tensors F32.
        self.assertEqual(
            sum(1 for _, t in _expected_tensors("f32").values() if t == GGML_F32), 1116
        )
        with self.assertRaisesRegex(ValueError, "unknown quant"):
            _expected_tensors("bf16")

    def test_bf16_to_f16_is_lossless_within_range(self):
        raw = b"".join(_bf16(v) for v in (1.0, -0.5, 3.25, 0.0, 256.0, 0.00390625))
        out = np.frombuffer(_to_f16("w", raw, "BF16"), dtype="<f2")
        self.assertEqual([float(v) for v in out], [1.0, -0.5, 3.25, 0.0, 256.0, 0.00390625])

    def test_f16_rejects_overflow_and_nan_but_flushes_tiny_values(self):
        for value, pattern in (
            (1e20, "exceed the F16 range"),
            (float("nan"), "non-finite"),
        ):
            with self.assertRaisesRegex(ValueError, pattern):
                _to_f16("w", _bf16(value), "BF16")
        # |x| < 6e-8 flushes to zero: allowed, absolute loss is under 6e-8.
        out = np.frombuffer(_to_f16("w", _bf16(1e-10), "BF16"), dtype="<f2")
        self.assertEqual(float(out[0]), 0.0)

    def test_validate_tensors_rejects_contract_violations(self):
        expected = {"a": ((2, 3), GGML_F16), "b": ((2,), GGML_F32)}
        header = {
            "a": {"dtype": "BF16", "shape": [2, 3], "data_offsets": [0, 12]},
            "b": {"dtype": "BF16", "shape": [2], "data_offsets": [12, 16]},
        }
        shard = SimpleNamespace(header=header, data_offset=8, file_size=24, path=None)
        weight_map = {"a": "s.bin", "b": "s.bin"}
        _validate_tensors({"s.bin": shard}, weight_map, expected)
        for key, value, pattern in (
            ("dtype", "F16", "dtype must be BF16 or F32"),
            ("shape", [1, 3], "expected shape"),
            ("data_offsets", [2, 14], "overlapping"),
        ):
            old = header["a"][key]
            header["a"][key] = value
            with self.assertRaisesRegex(ValueError, pattern):
                _validate_tensors({"s.bin": shard}, weight_map, expected)
            header["a"][key] = old
        shard.file_size = 23
        with self.assertRaisesRegex(ValueError, "truncated"):
            _validate_tensors({"s.bin": shard}, weight_map, expected)
        weight_map["c"] = "s.bin"
        with self.assertRaisesRegex(ValueError, "contract mismatch"):
            _validate_tensors({"s.bin": shard}, weight_map, expected)

    def test_f32_source_payload_passes_through(self):
        raw = struct.pack("<3f", 1.0, -2.5, 3.25)
        out = np.frombuffer(_to_f16("w", raw, "F32"), dtype="<f2")
        self.assertEqual(list(out), [1.0, -2.5, 3.25])


if __name__ == "__main__":
    unittest.main()
