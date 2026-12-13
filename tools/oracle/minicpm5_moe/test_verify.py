"""Small harness regressions plus an opt-in check of the real GGUF probe."""

import json
import os
from pathlib import Path
import struct
import tempfile
import unittest

from tools.converter.minicpm5_moe.convert import probe
from tools.oracle.minicpm5_moe.hf_reference import cpu_reference
from tools.oracle.minicpm5_moe.verify import (
    LLAMA_COMMIT, OFFICIAL, check_reference_ties, compare_checkpoints, compare_experts, compare_native, compare_jev_groups,
    metrics, read_sse, receipt, save, uses_lossy_gate,
)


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

    def test_bf16_activation_rounding_uses_lossy_gate(self):
        self.assertTrue(uses_lossy_gate(32, "f32"))  # BF16 projections round activations.
        self.assertTrue(uses_lossy_gate(0, "f16"))
        self.assertTrue(uses_lossy_gate(15, "f32"))
        self.assertFalse(uses_lossy_gate(0, "f32"))
        self.assertFalse(uses_lossy_gate(1, "f32"))

    def test_cpu_device_comparison_stops_at_different_token_history(self):
        with tempfile.TemporaryDirectory() as tmp:
            prefix = Path(tmp)
            logits = []
            for name, peak in (("cpu", 0), ("device", 1)):
                path = prefix / f"{name}.f32"
                values = [0.0] * 130_560
                values[peak] = 0.01
                path.write_bytes(struct.pack("<130560f", *values))
                logits.append([{"step": step, "shape": [130_560], "binary_path": str(path)}
                               for step in (1, 2)])
            cpu, device = ({"prompt_ids": [3, 4], "generated_ids": [idx, idx], "logits": logits[idx]}
                           for idx in (0, 1))
            result = compare_native(device, cpu, lossy=True)
            self.assertTrue(result["prompt_ids_match"])
            self.assertFalse(result["same_history_complete"])
            self.assertFalse(result["pass"])
            self.assertEqual([row["position"] for row in result["rows"]], [1])
            self.assertTrue(compare_native(cpu, cpu, lossy=False)["pass"])
            with self.assertRaisesRegex(ValueError, "one logit row per generated ID"):
                compare_native({**cpu, "logits": [*cpu["logits"], cpu["logits"][-1]]}, cpu, lossy=True)

    def test_jev_rejects_missing_candidate_labels_and_groups(self):
        ids = {"A": 0, "B": 1}
        logits = [3.0, 1.0]
        with self.assertRaisesRegex(ValueError, "probability labels"):
            compare_jev_groups([{"choice": "A", "probabilities": {"A": 1.0}}], [["A", "B"]],
                               logits, logits, ids)
        with self.assertRaisesRegex(ValueError, "result groups"):
            compare_jev_groups([], [["A", "B"]], logits, logits, ids)

    def test_hf_comparison_requires_same_publisher_bf16_and_cpu_settings(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            settings = {"compute": "cpu", "steps": 2, "threads": 4, "kv": "f32"}
            cases = {"raw": {"llama_cpp": {"file_type": 32}}}
            bf16 = {"llama_commit": LLAMA_COMMIT, "settings": settings,
                    "weights": {"sha256": OFFICIAL["BF16"][2]}, "cases": cases}
            save(directory / "summary.json", bf16)
            self.assertEqual(cpu_reference(directory, ["raw"], 2, 4)["settings"], settings)
            with self.assertRaisesRegex(ValueError, "BF16 CPU"):
                cpu_reference(directory, ["raw"], 3, 4)
            save(directory / "summary.json", {**bf16, "weights": {"sha256": OFFICIAL["Q8_0"][2]}})
            with self.assertRaisesRegex(ValueError, "BF16 CPU"):
                cpu_reference(directory, ["raw"], 2, 4)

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
    def test_chat_tie_diagnostic_cannot_be_reused_as_stock(self):
        chat = {"messages": [{"role": "user", "content": "hi"}]}
        diagnostic = {"router_tie_break": "expert_id"}
        check_reference_ties(dict(chat, stable_router_ties=True), diagnostic, "chat")
        with self.assertRaises(ValueError):
            check_reference_ties(chat, diagnostic, "chat")
        with self.assertRaises(ValueError):
            check_reference_ties(dict(chat, stable_router_ties=True), {}, "chat")

    @unittest.skipUnless(os.environ.get("MINICPM5_ORACLE_TEST_Q8"), "set the official Q8_0 GGUF path")
    def test_vocab_only_probe_retains_the_gguf_file_type(self):
        work = Path(os.environ.get("MINICPM5_ORACLE_WORK", "target/minicpm5-oracle"))
        model = Path(os.environ["MINICPM5_ORACLE_TEST_Q8"])
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(probe(work, model, Path(tmp))["file_type"], 7)


class ReceiptTests(unittest.TestCase):
    def test_resident_receipt_requires_completed_device_stages(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "resident.log"
            linear = "compute requested=Auto scope=device_linear backend=Vulkan rows=8\n"
            stages = ("attention", "kv", "route", "routed_experts", "lm_head")
            resident = linear + "".join(
                f"compute requested=Auto scope=minicpm5_moe.{stage} backend=Vulkan rows=1\n"
                for stage in stages
            )
            path.write_text(resident, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "No Vulkan submissions"):
                receipt(path, "Vulkan", "resident")
            counters = "compute counters=device_cumulative ComputeStats { submissions: 2 }\n"
            path.write_text(resident + counters, encoding="utf-8")
            result = receipt(path, "Vulkan", "resident")
            self.assertEqual(result["execution_graph"], "resident")
            self.assertEqual(result["linear_calls"], {"Vulkan": 1})
            self.assertEqual(result["component_calls"], {stage: {"Vulkan": 1} for stage in stages})
            with self.assertRaisesRegex(ValueError, "Expected host"):
                receipt(path, "Vulkan", "host")
            path.write_text((resident + counters).replace("scope=minicpm5_moe.kv backend=Vulkan",
                                                          "scope=minicpm5_moe.kv backend=Cpu"),
                            encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Missing or inconsistent resident"):
                receipt(path, "Vulkan", "resident")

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
