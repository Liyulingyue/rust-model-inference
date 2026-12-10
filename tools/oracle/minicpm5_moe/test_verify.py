"""Small harness regressions plus an opt-in check of the real GGUF probe."""

import json
import os
from pathlib import Path
import struct
import tempfile
import unittest

from tools.converter.minicpm5_moe.convert import probe
from tools.oracle.minicpm5_moe.verify import compare_checkpoints, compare_experts, metrics, read_sse, receipt


class MetricsTests(unittest.TestCase):
    def test_strict_exact_row(self):
        row = metrics([2.0, 1.0, -4.0], [2.0, 1.0, -4.0], lossy=False)
        self.assertTrue(row["pass"])
        self.assertEqual(row["reference_id_rank_in_actual"], 1)
        self.assertEqual(row["max_abs"], 0.0)
        self.assertEqual(row["rmse"], 0.0)

    def test_lossy_gate_has_a_stable_top_five_cutoff(self):
        actual = [1.0] * 6
        reference_inside = [1.0] * 6
        reference_inside[4] += 0.001
        reference_outside = [1.0] * 6
        reference_outside[5] += 0.001
        row = metrics(actual, reference_inside, lossy=True)
        self.assertTrue(row["pass"])
        self.assertFalse(row["greedy_exact"])
        self.assertEqual(row["reference_id_rank_in_actual"], 5)
        self.assertFalse(metrics(actual, reference_outside, lossy=True)["pass"])
        self.assertFalse(metrics(actual, reference_inside, lossy=False)["pass"])

    def test_numeric_gate_remains_required_when_greedy_exact(self):
        row = metrics([7.0, 1.0, -2.0], [1.5, 1.0, -2.0], lossy=True)
        self.assertTrue(row["greedy_exact"])
        self.assertFalse(row["pass"])

    def test_checkpoint_comparison_handles_pruned_final_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            native = directory / "native.f32"
            native.write_bytes(struct.pack("<2f", 15.0, 2.0))
            (directory / "ref.0.l_out-0.f32").write_bytes(struct.pack("<f", 1.0))
            trace = directory / "native.jsonl"
            trace.write_text(json.dumps({"name": "minicpm5_moe.hidden", "step": 0, "layer": 0,
                                         "shape": [2, 1], "len": 2, "binary_path": str(native)}),
                             encoding="utf-8")
            result, = compare_checkpoints(trace, directory / "ref", prompt_count=2, batch_size=2)
            self.assertEqual(result["elements"], 1)
            self.assertEqual(result["max_abs"], 1.0)

    def test_expert_checkpoint_reports_a_different_choice_at_the_cutoff(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            order = directory / "argsort.i32"
            scores = directory / "scores.f32"
            order.write_bytes(struct.pack("<3i", 2, 1, 0))
            scores.write_bytes(struct.pack("<3f", 2.5, 3.0, 3.0))
            row, = compare_experts([0.0, 1.0], [2, 1], order, scores,
                                   [1.0, 2.0, 3.0, 2.5, 3.0, 3.0], 15)
            self.assertEqual(row["position"], 16)
            self.assertEqual(row["reference_cutoff_gap"], 0.0)
            self.assertEqual(row["only_native"], [1])
            self.assertEqual(row["only_reference"], [2])
            self.assertFalse(row["ordered_exact"])

    def test_sse_requires_finish_and_done(self):
        with tempfile.TemporaryDirectory() as tmp:
            trace = Path(tmp) / "response.sse"
            trace.write_bytes(b'data: {"choices":[{"delta":{"content":"Red"},"finish_reason":"length"}]}\n\n')
            with self.assertRaisesRegex(ValueError, "Incomplete SSE"):
                read_sse(trace)
            with trace.open("ab") as file:
                file.write(b"data: [DONE]\n\n")
            self.assertEqual(read_sse(trace), ("Red", "length"))


class ProbeTests(unittest.TestCase):
    @unittest.skipUnless(os.environ.get("MINICPM5_ORACLE_TEST_Q8"), "set the official Q8_0 GGUF path")
    def test_vocab_only_probe_retains_the_gguf_file_type(self):
        work = Path(os.environ.get("MINICPM5_ORACLE_WORK", "target/minicpm5-oracle"))
        model = Path(os.environ["MINICPM5_ORACLE_TEST_Q8"])
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(probe(work, model, Path(tmp)), 7)


class ReceiptTests(unittest.TestCase):
    def test_mixed_auto_requires_completed_cpu_and_vulkan_work(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "auto.log"
            cpu = ("compute requested=Auto scope=minicpm5_moe.routed_experts backend=Cpu rows=8\n"
                   "compute requested=Auto scope=host_linear backend=Cpu rows=8\n")
            log.write_text(cpu, encoding="utf-8")
            with self.assertRaises(ValueError):
                receipt(log, "mixed")
            gpu = "compute requested=Auto scope=host_linear backend=Vulkan rows=8\n"
            log.write_text(cpu + gpu, encoding="utf-8")
            with self.assertRaises(ValueError):
                receipt(log, "mixed")
            log.write_text(cpu + gpu + "compute counters=device_cumulative ComputeStats { submissions: 2 }\n",
                           encoding="utf-8")
            result = receipt(log, "mixed")
            self.assertEqual(result["linear_calls"], {"Cpu": 1, "Vulkan": 1})
            self.assertEqual(result["vulkan_submissions"], 2)


if __name__ == "__main__":
    unittest.main()
