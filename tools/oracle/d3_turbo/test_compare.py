import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from tools.oracle.d3_turbo import cpu_contract
from tools.oracle.d3_turbo.compare import compare


class TraceAcceptance(unittest.TestCase):
    def test_lossy_embeddings_use_numerical_tolerance(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = [root / "oracle.jsonl", root / "native.jsonl"]
            for path, delta in zip(paths, [0., 1e-6]):
                records = []
                for name in ["embedding", "logits"]:
                    data = path.with_name(path.stem + name + ".f32")
                    np.array([1. + delta, 2.], dtype="<f4").tofile(data)
                    records.append(dict(name="vela3.d3." + name, shape=[2], len=2,
                        binary_path=str(data)))
                path.write_text("\n".join(json.dumps(row) for row in records))
            self.assertTrue(compare(*paths, lossy=True)["passed"])

    def test_incomplete_and_empty_runs_never_pass(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trace.jsonl"
            for text in ["", json.dumps(dict(name="vela3.d3.hidden", shape=[1], len=1))]:
                path.write_text(text)
                with self.assertRaisesRegex(ValueError, "incomplete"):
                    compare(path, path)

    def test_lossy_logits_still_require_the_same_decision(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = [root / "oracle.jsonl", root / "native.jsonl"]
            for path, values in zip(paths, [[1., 1.001], [1.001, 1.]]):
                data = path.with_suffix(".f32")
                np.array(values, dtype="<f4").tofile(data)
                path.write_text(json.dumps(dict(name="vela3.d3.logits", shape=[2], len=2,
                    binary_path=str(data))))
            self.assertFalse(compare(*paths, lossy=True)["passed"])
            paths[1].with_suffix(".f32").write_bytes(paths[0].with_suffix(".f32").read_bytes())
            self.assertTrue(compare(*paths, lossy=True)["passed"])


class CpuContract(unittest.TestCase):
    def test_windows_uses_numpy_runtime_avx2_and_fma(self):
        with patch.object(cpu_contract.platform, "machine", return_value="AMD64"), patch.object(
            cpu_contract.sys, "platform", "win32"
        ), patch.object(
            cpu_contract,
            "_numpy_cpu_features",
            return_value={"AVX2": True, "FMA3": True},
        ):
            self.assertEqual(cpu_contract.default_q8_contract(), "division")

        with patch.object(cpu_contract.platform, "machine", return_value="AMD64"), patch.object(
            cpu_contract.sys, "platform", "win32"
        ), patch.object(
            cpu_contract,
            "_numpy_cpu_features",
            return_value={"AVX2": True, "FMA3": False},
        ):
            self.assertEqual(cpu_contract.default_q8_contract(), "reciprocal")

        with patch.object(cpu_contract.platform, "machine", return_value="arm64"), patch.object(
            cpu_contract,
            "_numpy_cpu_features",
            return_value={"AVX2": True, "FMA3": True},
        ):
            self.assertEqual(cpu_contract.default_q8_contract(), "reciprocal")

    def test_the_contract_follows_the_backend_under_test(self):
        # The independent reference runs on the host CPU, so the host rule
        # stays the default; a device run is not on the host CPU -- the
        # Vulkan quantizer divides -- so the device rows carry the dividing
        # contract instead of the host's.
        self.assertEqual(
            cpu_contract.default_q8_contract("cpu"),
            "division" if cpu_contract.has_avx2_fma() else "reciprocal",
        )
        for backend in ("vulkan", "gpu", "device", "auto"):
            self.assertEqual(cpu_contract.default_q8_contract(backend), "division")


if __name__ == "__main__":
    unittest.main()
