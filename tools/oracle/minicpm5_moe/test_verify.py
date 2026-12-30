"""Small harness regressions plus an opt-in check of the real GGUF probe."""

import json
import os
from pathlib import Path
import struct
import sys
import tempfile
from types import SimpleNamespace
import unittest

from tools.converter.minicpm5_moe.convert import probe
from tools.oracle.minicpm5_moe.hf_reference import cpu_reference
from tools.oracle.minicpm5_moe.benchmark import (
    check_prompt_lengths, check_reference_prefill, check_scheduler, delta, generation_request, graph_counters,
    macos_usage_reader, request_usage, stream_response, summary, weight_counters,
)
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

    def test_lossy_gate_asks_for_distributional_equivalence(self):
        # The two sides do not run the same arithmetic, so the elementwise
        # difference is dominated by the format. The lossy gate asks for the
        # same decision and a bounded distance instead.
        actual = [10.0, 9.0, 1.0, 0.0, -1.0, -2.0]
        reference = [10.0, 5.0, 1.0, 0.0, -1.0, -2.0]
        row = metrics(actual, reference, lossy=True)
        self.assertTrue(row["greedy_exact"])
        self.assertGreater(row["max_abs"], row["max_abs_limit"])
        self.assertGreater(row["rmse"], row["rmse_limit"])
        self.assertEqual(row["gate"], "lossy-distributional")
        self.assertTrue(row["pass"])
        # The strict gate compares the same weights, so it keeps the
        # elementwise bound.
        self.assertFalse(metrics(actual, reference, lossy=False)["pass"])

    def test_lossy_flip_inside_the_reference_tie_margin_passes(self):
        # The reference did not separate its own top two, so a flip is not a
        # disagreement.
        actual = [9.999, 10.0, 1.0, 0.0, -1.0, -2.0]
        reference = [10.0, 9.999, 1.0, 0.0, -1.0, -2.0]
        row = metrics(actual, reference, lossy=True)
        self.assertFalse(row["greedy_exact"])
        self.assertTrue(row["reference_tied"])
        self.assertEqual(row["reference_id_rank_in_actual"], 2)
        self.assertTrue(row["pass"])

    def test_lossy_flip_with_a_real_margin_fails(self):
        actual = [9.5, 10.0, 1.0, 0.0, -1.0, -2.0]
        reference = [10.0, 9.5, 1.0, 0.0, -1.0, -2.0]
        row = metrics(actual, reference, lossy=True)
        self.assertFalse(row["greedy_exact"])
        self.assertFalse(row["reference_tied"])
        self.assertFalse(row["pass"])

    def test_strict_gate_keeps_the_numeric_bound_when_greedy_exact(self):
        row = metrics([7.0, 1.0, -2.0], [1.5, 1.0, -2.0], lossy=False)
        self.assertTrue(row["greedy_exact"])
        self.assertEqual(row["gate"], "strict-elementwise")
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

    def test_lossy_metrics_require_comparable_finite_rows(self):
        for actual in ([0.0, 1.0, 2.0], [0.0, float("nan")], [float("inf"), 1.0]):
            with self.assertRaises(ValueError):
                metrics(actual, [0.0, 1.0], lossy=True)
            with self.assertRaises(ValueError):
                metrics([0.0, 1.0], actual, lossy=True)

    def test_jev_checks_the_reported_choice_against_native_logits(self):
        ids = {"A": 0, "B": 1}
        reported = {"choice": "A", "probabilities": {"A": 0.119202922, "B": 0.880797078}}
        with self.assertRaisesRegex(ValueError, "choice"):
            compare_jev_groups([reported], [["A", "B"]], [1.0, 3.0], [3.0, 1.0], ids)
        tied = {"choice": "B", "probabilities": {"A": 0.5, "B": 0.5}}
        row, = compare_jev_groups([tied], [["A", "B"]], [1.0, 1.0], [1.0, 1.0], ids)
        self.assertTrue(row["reference_choice_matches"])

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


class BenchmarkTests(unittest.TestCase):
    def test_stream_latency_uses_only_nonempty_text_and_checks_usage(self):
        # Empty role deltas, the finish marker and usage arrive separately.
        def part(content, finish=None):
            value = {"choices": [{"delta": {"content": content}, "finish_reason": finish}]}
            return b"data: " + json.dumps(value).encode() + b"\r\n"

        records = [part(""), part("blue"), b"\n", part(" sky"), part(None, "length"),
                   b'data: {"choices":[],"usage":{"prompt_tokens":20,"completion_tokens":2}}\n',
                   b"data: [DONE]\n"]
        stamps = iter([11.0, 11.125])
        response, timing = stream_response(records, 10.0, clock=lambda: next(stamps))
        self.assertEqual(response["choices"][0]["message"]["content"], "blue sky")
        self.assertEqual(timing["first_text_seconds"], 1.0)
        self.assertEqual(timing["text_deltas"], 2)
        self.assertEqual(timing["post_first_text_tps"], 8.0)
        with self.assertRaisesRegex(ValueError, "usage"):
            stream_response(records[:-2] + records[-1:], 0)
        records.remove(part("blue"))
        _, coalesced = stream_response(records, 0)
        self.assertIsNone(coalesced["post_first_text_tps"])

    def test_server_page_ins_are_request_deltas_and_resident_size_is_a_snapshot(self):
        before = dict(pageins=30, read_bytes=91000, resident=2048, footprint=3000)
        after = dict(pageins=32, read_bytes=95096, resident=1024, footprint=2500)
        self.assertEqual(request_usage(before, after), {
            "pageins": 2, "read_bytes": 4096, "resident": 1024, "footprint": 2500,
        })

    @unittest.skipUnless(sys.platform == "darwin", "uses the macOS libproc interface")
    def test_macos_process_usage_reader(self):
        snapshot = macos_usage_reader(os.getpid())
        result = request_usage(snapshot(), snapshot())
        self.assertGreater(result["resident"], 0)
        self.assertGreaterEqual(result["read_bytes"], 0)
        self.assertGreaterEqual(result["pageins"], 0)

    def test_reference_requests_disable_thinking_and_prefix_reuse(self):
        opts = SimpleNamespace(prompt="hello", temperature=0, top_k=None, top_p=None, seed=None)
        payload = generation_request(opts, 4, reference=True)
        self.assertEqual(payload["chat_template_kwargs"], {"enable_thinking": False})
        self.assertNotIn("enable_thinking", payload)
        self.assertFalse(payload["cache_prompt"])
        check_reference_prefill({"prompt_n": 20, "cache_n": 0}, 20)
        for timing in ({"prompt_n": 19, "cache_n": 1}, {"prompt_n": 19, "cache_n": 0}, {}):
            with self.assertRaisesRegex(ValueError, "prefill"):
                check_reference_prefill(timing, 20)

    def test_request_preserves_model_defaults_and_explicit_sampling_options(self):
        opts = SimpleNamespace(prompt="hello", temperature=0, top_k=None, top_p=None, seed=None)
        request = generation_request(opts, 4)
        self.assertEqual(set(request), {"messages", "temperature", "enable_thinking", "max_tokens"})
        opts.temperature, opts.top_k, opts.top_p, opts.seed = 0.7, 32, 0.9, 0
        self.assertEqual(generation_request(opts, 4),
                         {**request, "temperature": 0.7, "top_k": 32, "top_p": 0.9, "seed": 0})

    def test_resident_trace_keeps_one_snapshot_per_token(self):
        def stage(name, submits, read):
            return (f"compute requested=Vulkan scope=minicpm5_moe.{name} backend=Vulkan rows=1\n"
                    f"compute counters=device_cumulative ComputeStats {{ submissions: {submits}, "
                    f"host_write_bytes: 16, host_read_bytes: {read}, static_upload_bytes: 320 }}\n")
        log = (stage("lm_head", 9, 0) + stage("sample", 9, 8) +
               stage("lm_head", 10, 8) + stage("sample", 10, 16))
        snapshots = graph_counters(log)
        self.assertEqual(len(snapshots), 2)
        self.assertEqual(delta(snapshots[1], snapshots[0]),
                         {"submissions": 1, "host_write_bytes": 0, "host_read_bytes": 8,
                          "static_upload_bytes": 0})
        self.assertEqual(graph_counters(stage("lm_head", 75, 522244))[0]["host_read_bytes"], 522244)
        # Keep a boundary replay in the same sequence, including its full readback.
        replay = stage("lm_head", 11, 16) + stage("sample_readback", 11, 522268)
        self.assertEqual(graph_counters(log + replay)[2]["host_read_bytes"], 522268)
        self.assertEqual(graph_counters(replay)[0]["host_read_bytes"], 522268)

    def test_weight_pages_are_distinct_from_upload_and_session_reuse(self):
        old = "compute requested=Vulkan graph=resident weight_reused=false upload_ms=28.125 init_ms=30.0"
        self.assertEqual(weight_counters(old), {
            "weight_reused": False, "upload_ms": 28.125, "init_ms": 30.0, "mapped_weight_bytes": 0,
        })
        warm = old.replace("false", "true") + " mapped_bytes=8608800768"
        self.assertTrue(weight_counters(warm)["weight_reused"])
        self.assertEqual(weight_counters(warm)["mapped_weight_bytes"], 8608800768)
        self.assertTrue(weight_counters(warm + " expert_window=true")["expert_window"])
        self.assertFalse(weight_counters(warm + " expert_window=false")["expert_window"])
        self.assertEqual(weight_counters("host"), {"weight_reused": False})

    def test_throughput_uses_actual_counts_and_untraced_medians(self):
        pairs = [{"one": {"seconds": one, "prompt_tokens": 20},
                  "full": {"seconds": full, "completion_tokens": 64, "prompt_tokens": 20, "text": "A"}}
                 for one, full in [(1, 4), (2, 6), (0.5, 3)]]
        result = summary(pairs)
        self.assertEqual(result["completion_tps"], 16)
        self.assertEqual(result["estimated_decode_tps"], 21)
        for key in ("one", "full"):
            pairs[1][key]["prompt_tokens"] = 12
        with self.assertRaisesRegex(ValueError, "Inconsistent"):
            summary(pairs)
        for key in ("one", "full"):
            pairs[1][key]["prompt_tokens"] = 20
        pairs[1]["full"]["completion_tokens"] = 10
        with self.assertRaisesRegex(ValueError, "Inconsistent"):
            summary(pairs)

    def test_resident_benchmark_rejects_host_fallback_without_enabling_traces(self):
        startup = "compute requested=Vulkan backend=partial mode=jev\n"
        host = startup + "compute requested=Vulkan backend=partial arch=minicpm5_moe graph=host\n"
        check_scheduler("vulkan", startup)
        check_scheduler("host", host)
        for policy in ("resident", "vulkan"):
            with self.assertRaisesRegex(ValueError, "host scheduler"):
                check_scheduler(policy, host)

    def test_cold_warm_and_traced_runs_compare_the_same_input_size(self):
        def series(length):
            def request():
                return {"prompt_tokens": length}
            return {"cold": request(), "warmup": request(),
                    "samples": [{"one": request(), "full": request()}]}

        cpu = series(20)
        check_prompt_lengths({"cpu": cpu, "vulkan": series(20)})
        for phase in ("cold", "warmup", "one", "full"):
            gpu = series(20)
            row = gpu[phase] if phase in gpu else gpu["samples"][0][phase]
            row["prompt_tokens"] = 17
            with self.assertRaisesRegex(ValueError, "prompt length"):
                check_prompt_lengths({"vulkan": gpu})
        with self.assertRaisesRegex(ValueError, "prompt length"):
            check_prompt_lengths({"cpu": cpu, "vulkan": series(19)})


class ReceiptTests(unittest.TestCase):
    def test_host_routing_can_submit_selected_experts_to_vulkan(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "host.log"
            trace = ("compute requested=Vulkan scope=host_linear backend=Vulkan rows=8\n"
                     "compute requested=Vulkan scope=minicpm5_moe.route backend=Cpu rows=8\n"
                     "compute requested=Vulkan scope=minicpm5_moe.routed_experts backend=Vulkan rows=8\n"
                     "compute counters=device_cumulative ComputeStats { submissions: 4 }\n")
            log.write_text(trace, encoding="utf-8")
            result = receipt(log, "Vulkan", "host")
            self.assertEqual(result["component_calls"]["route"], {"Cpu": 1})
            self.assertEqual(result["component_calls"]["routed_experts"], {"Vulkan": 1})
            log.write_text(trace.replace("routed_experts backend=Vulkan", "routed_experts backend=Cpu"),
                           encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "routed experts"):
                receipt(log, "Vulkan", "host")

    def test_resident_receipt_requires_completed_device_stages(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "resident.log"
            linear = "compute requested=Auto scope=device_linear backend=Vulkan rows=8\n"
            stages = ("embedding_rope", "attention", "kv", "route", "routed_experts", "lm_head")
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
            self.assertFalse(result["expert_window"])
            path.write_text("compute graph=resident expert_window=true\n" + resident + counters,
                            encoding="utf-8")
            self.assertTrue(receipt(path, "Vulkan", "resident")["expert_window"])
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
