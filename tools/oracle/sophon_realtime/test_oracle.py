import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from tools.oracle.sophon_realtime.oracle import metrics, tensor_name, meets_gate
from tools.oracle.sophon_realtime import oracle


class MetricsTests(unittest.TestCase):
    def test_source_fp8_compare_stops_after_a_greedy_divergence(self):
        from tools.oracle.sophon_realtime.source_fp8_oracle import compare_rust_trace

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trace.jsonl"
            reference = np.array([[0, 2], [2, 0]], dtype="<f4")
            records = [{"name": "prompt_ids", "token_ids": [4]}]
            for i, logits in enumerate(reference):
                tensor = path.with_name(f"logits-{i}.f32")
                logits.tofile(tensor)
                records.append({"name": "result_output", "binary_path": str(tensor)})
            records.append({"name": "generated_ids", "token_ids": [1, 0]})
            path.write_text("\n".join(map(json.dumps, records)))
            self.assertTrue(compare_rust_trace(path, [4], [1, 0], reference)["parity_pass"])

            diverged = reference.copy()
            diverged[0] = [2, 0]
            result = compare_rust_trace(path, [4], [0, 1], diverged)
            self.assertFalse(result["parity_pass"])
            self.assertEqual(len(result["records"]), 1)
            self.assertFalse(result["records"][0]["greedy_match"])

    def test_logit_checkpoints_reject_mixed_backend_rows(self):
        prompt = [{"name": "result_output", "row": row} for row in range(3)]
        cpu = [*prompt, {"name": "result_output", "row": 3}]
        resident = [{"name": "qwen3.resident_logits", "step": step} for step in range(2)]
        self.assertEqual(oracle.logit_checkpoints(cpu, 3, 2), cpu[-2:])
        self.assertEqual(oracle.logit_checkpoints(resident, 3, 2), resident)
        for trace in (resident[1:], resident + cpu):
            with self.subTest(trace=trace), self.assertRaisesRegex(ValueError, "resident Vulkan"):
                oracle.logit_checkpoints(trace, 3, 2)

    def test_empty_trace_cannot_run_uncompared(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trace.jsonl"
            path.touch()
            args = SimpleNamespace(
                steps=1, threads=1, rust_trace=path, reference_execution="cached",
                audio_result=None, vision_result=None,
            )
            with self.assertRaisesRegex(ValueError, "Rust trace is empty"):
                oracle.run(args)

    def test_audio_prefix_rejects_changed_projection(self):
        with tempfile.TemporaryDirectory() as directory:
            result_path = Path(directory) / "result.json"
            projection = result_path.with_name("projected.f32")
            values = np.array([[1, 2], [3, 4]], dtype="<f4")
            values.tofile(projection)
            result_path.write_text(json.dumps({
                "pass": True,
                "activation": "f32",
                "source": {
                    "general.architecture": "sophon_realtime_audio",
                    "sophon_realtime.component": "audio",
                    "sophon_realtime.source_revision": "990d6a74bbf15c1765a6f7736fa839f423fd5b59",
                },
                "audio_token_lengths": [2],
                "shapes": {"projected": [2, 2]},
                "projected_sha256": oracle.sha256(projection),
                "rust_trace_sha256": "audio-trace",
            }))
            prefix = oracle.load_audio_prefix(result_path, 2, 7, "audio-trace")
            np.testing.assert_array_equal(prefix.projected.numpy(), values)
            with self.assertRaisesRegex(ValueError, "same Rust trace"):
                oracle.load_audio_prefix(result_path, 2, 7, "another-trace")
            values[0, 0] = 9
            values.tofile(projection)
            with self.assertRaisesRegex(ValueError, "invalid audio reference projection"):
                oracle.load_audio_prefix(result_path, 2, 7, "audio-trace")

    def test_audio_prefix_replaces_prompt_slots_at_linear_positions(self):
        import torch

        class Model:
            def embed_tokens(self, ids):
                return ids[..., None].expand(-1, -1, 2).float().clone()

            def __call__(self, *, inputs_embeds, position_ids, use_cache):
                torch.testing.assert_close(position_ids, torch.arange(4)[None, None].expand(3, 1, -1))
                return SimpleNamespace(last_hidden_state=inputs_embeds)

        audio = SimpleNamespace(token_id=7, projected=torch.tensor([[1., 2.], [3., 4.]]))
        logits, _seconds = oracle.full_prefix_logits(Model(), torch.eye(2), [2, 7, 7], [7], 2, audio=audio)
        np.testing.assert_array_equal(logits, [[3, 4], [7, 7]])

    def test_mixed_prefix_preserves_image_mrope_and_audio_rows(self):
        import torch
        from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLConfig

        audio = SimpleNamespace(token_id=7, projected=torch.tensor([[1., 2.], [3., 4.]]))
        vision = SimpleNamespace(
            config=Qwen3VLConfig(
                vision_config={"spatial_merge_size": 2},
                image_token_id=5, video_token_id=8, vision_start_token_id=4,
            ),
            projected=torch.arange(8, dtype=torch.float32).reshape(4, 2),
            deepstack=[torch.ones(4, 2)],
            grid=torch.tensor([[1, 4, 4]]),
            timestamps=None,
        )

        class Model:
            def embed_tokens(self, ids):
                return ids[..., None].expand(-1, -1, 2).float().clone()

            def __call__(self, *, inputs_embeds, position_ids, use_cache,
                         visual_pos_masks, deepstack_visual_embeds):
                torch.testing.assert_close(inputs_embeds[0, 1:5], vision.projected)
                torch.testing.assert_close(inputs_embeds[0, 6:8], audio.projected)
                self_test = torch.tensor([
                    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
                    [0, 1, 1, 1, 1, 3, 4, 5, 6, 7],
                    [0, 1, 1, 2, 2, 3, 4, 5, 6, 7],
                    [0, 1, 2, 1, 2, 3, 4, 5, 6, 7],
                ])
                torch.testing.assert_close(position_ids[:, 0], self_test)
                assert visual_pos_masks.nonzero()[:, 1].tolist() == [1, 2, 3, 4]
                assert deepstack_visual_embeds is vision.deepstack
                return SimpleNamespace(last_hidden_state=inputs_embeds)

        logits, _ = oracle.full_prefix_logits(
            Model(), torch.eye(2), [4, 5, 5, 5, 5, 6, 7, 7, 2], [9], 2,
            vision=vision, audio=audio,
        )
        np.testing.assert_array_equal(logits, [[2, 2], [9, 9]])

    def test_video_positions_split_each_temporal_patch(self):
        import torch
        from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLConfig

        vision = SimpleNamespace(
            config=Qwen3VLConfig(
                vision_config={"spatial_merge_size": 2},
                image_token_id=5, video_token_id=8, vision_start_token_id=4,
            ),
            grid=torch.tensor([[2, 2, 4]]),
            timestamps=[0.25, 1.25],
        )
        axes = oracle.vision_positions(vision, torch.tensor([[4, 8, 8, 6, 9, 4, 8, 8, 6]]))
        torch.testing.assert_close(axes[:, 0], torch.tensor([
            [0, 1, 1, 3, 4, 5, 6, 6, 8],
            [0, 1, 1, 3, 4, 5, 6, 6, 8],
            [0, 1, 2, 3, 4, 5, 6, 7, 8],
        ]))

    def test_vision_reference_rejects_changed_deepstack_sidecar(self):
        source = {
            "vision_config": {"spatial_merge_size": 2, "deepstack_visual_indexes": [1]},
            "text_config": {"hidden_size": 3},
            "image_token_id": 5, "video_token_id": 6, "vision_start_token_id": 4,
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows = []
            for index, name in enumerate(("deepstack.0", "output")):
                sidecar = root / f"{index:02d}-{name.replace('.', '-')}.f32"
                np.full((4, 3), index + 1, dtype="<f4").tofile(sidecar)
                rows.append({
                    "name": name, "shape": [4, 3], "pass": True,
                    "reference_sha256": oracle.sha256(sidecar),
                })
            result_path = root / "result.json"
            result_path.write_text(json.dumps({
                "status": "PASS",
                "inputs": {
                    "source_config_sha256": "config", "grid_thw": [[1, 4, 4]],
                    "projected_shape": [4, 3], "deepstack_layers": [1],
                },
                "results": rows,
            }))
            prefix = oracle.load_vision_prefix(result_path, source, "config")
            np.testing.assert_array_equal(prefix.projected.numpy(), np.full((4, 3), 2))
            np.testing.assert_array_equal(prefix.deepstack[0].numpy(), np.full((4, 3), 1))
            np.zeros((4, 3), dtype="<f4").tofile(root / "00-deepstack-0.f32")
            with self.assertRaisesRegex(ValueError, "invalid vision reference sidecar"):
                oracle.load_vision_prefix(result_path, source, "config")

    def test_full_prefix_matches_eight_cached_causal_rows(self):
        full_prefix = oracle.full_prefix_logits
        import torch
        from transformers.cache_utils import DynamicCache
        from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLTextConfig
        from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextModel

        torch.manual_seed(97)
        config = Qwen3VLTextConfig(
            vocab_size=64, hidden_size=32, intermediate_size=64,
            num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
            head_dim=8, rope_theta=5_000_000,
            rope_scaling={"rope_type": "default", "mrope_section": [1, 1, 2], "mrope_interleaved": True},
        )
        config._attn_implementation = "eager"
        model = Qwen3VLTextModel(config).eval()
        prompt, teacher = [1, 4, 7], [2, 11, 5, 13, 3, 17, 9, 18]
        head = torch.randn(64, 32)

        def cached_rows():
            cache, position, rows = DynamicCache(config=config), 0, []
            for step in range(8):
                current = torch.tensor([prompt if step == 0 else [teacher[step - 1]]])
                positions = torch.arange(position, position + current.shape[1])[None, None].expand(3, 1, -1)
                output = model(input_ids=current, position_ids=positions, past_key_values=cache, use_cache=True)
                rows.append(torch.nn.functional.linear(output.last_hidden_state[0, -1], head).numpy())
                position += current.shape[1]
            return rows

        with torch.no_grad():
            actual, _seconds = full_prefix(model, head, prompt, teacher, 8)
            rows = cached_rows()
            oracle.configure_reference_attention(config, "f16")
            rounded, _seconds = full_prefix(model, head, prompt, teacher, 8)
            rounded_rows = cached_rows()
        self.assertEqual(actual.shape, (8, 64))
        np.testing.assert_allclose(actual, rows, rtol=3e-6, atol=3e-6)
        for prefix_row, cached_row in zip(rounded, rounded_rows, strict=True):
            self.assertTrue(meets_gate(metrics(prefix_row, cached_row), "f16"))
        self.assertFalse(np.allclose(rounded, actual, rtol=3e-6, atol=3e-6))

        tensors = {
            name: SimpleNamespace(data=weight.detach().numpy(), tensor_type=0, shape=tuple(reversed(weight.shape)))
            for name, weight in model.state_dict().items()
        }
        with torch.device("meta"):
            streamed = Qwen3VLTextModel(config).eval()
        streamed.rotary_emb = type(streamed.rotary_emb)(config=config, device="cpu")
        with torch.no_grad(), oracle.stream_reference_weights(streamed, tensors, lambda data, _kind: data):
            streamed_rows, _seconds = full_prefix(streamed, head, prompt, teacher, 8)
        self.assertTrue(all(parameter.is_meta for parameter in streamed.parameters()))
        np.testing.assert_allclose(streamed_rows, rounded, rtol=3e-6, atol=3e-6)

    def test_f16_attention_rounds_inputs_and_probabilities(self):
        import torch

        query = torch.tensor([[[[1.0003]]]])
        keys = torch.tensor([[[[1.0003], [0.0]]]])
        values = torch.tensor([[[[1.0003], [2.0003]]]])
        output, probabilities = oracle.f16_kv_attention(
            SimpleNamespace(num_key_value_groups=1), query, keys, values, None, scaling=1.0,
        )
        torch.testing.assert_close(probabilities, torch.tensor([[[[0.73095703125, 0.26904296875]]]]))
        torch.testing.assert_close(output, torch.tensor([[[[1.26904296875]]]]))

    def test_thinker_runtime_qdq_maps_linears_and_functional_head(self):
        import torch
        from tools.oracle.sophon_realtime.audio_oracle import runtime_activation_roundtrip

        model = torch.nn.Module()
        model.layers = torch.nn.ModuleList([torch.nn.Module()])
        model.layers[0].self_attn = torch.nn.Module()
        projection = torch.nn.Linear(32, 4, bias=False)
        model.layers[0].self_attn.q_proj = projection
        kinds = {"blk.0.attn_q.weight": 1, "output.weight": 8}
        value = torch.linspace(-1.2345, 1.2345, 64).reshape(2, 32)
        baseline = projection(value).detach()
        activation = oracle.thinker_activations(model, kinds)
        try:
            expected = torch.nn.functional.linear(value.half().float(), projection.weight)
            torch.testing.assert_close(projection(value), expected, rtol=0, atol=0)
            np.testing.assert_array_equal(
                activation.apply(value, "output.weight").numpy(),
                runtime_activation_roundtrip(value.numpy(), 8),
            )
            self.assertEqual(
                {row["tensor"] for row in activation.description}, set(kinds)
            )
        finally:
            activation.close()
        torch.testing.assert_close(projection(value), baseline, rtol=0, atol=0)

        activation = oracle.thinker_activations(model, kinds, weight_only=True)
        try:
            torch.testing.assert_close(projection(value), expected, rtol=0, atol=0)
            torch.testing.assert_close(
                activation.apply(value, "output.weight"), value, rtol=0, atol=0,
            )
        finally:
            activation.close()

    def test_reference_weights_borrow_f32_and_map_decoded_weights(self):
        values = np.arange(12, dtype=np.float32).reshape(3, 4)
        def decode(data, kind):
            return data.astype(np.float32, copy=False)

        with tempfile.TemporaryFile() as scratch:
            f32 = SimpleNamespace(data=values, tensor_type=0, shape=[4, 3])
            borrowed = oracle.reference_weight(f32, decode, scratch)
            self.assertTrue(np.shares_memory(values, borrowed))
            self.assertEqual(scratch.tell(), 0)
            half = SimpleNamespace(data=values.astype(np.float16), tensor_type=1, shape=[4, 3])
            mapped = oracle.reference_weight(half, decode, scratch)
            self.assertIsInstance(mapped, np.memmap)
            np.testing.assert_array_equal(mapped, values)
            self.assertEqual(scratch.tell(), values.nbytes)
            half.data.fill(0)
            again = oracle.reference_weight(half, decode, scratch)
            self.assertEqual(scratch.tell(), 2 * values.nbytes)
            np.testing.assert_array_equal(mapped, values)
            np.testing.assert_array_equal(again, np.zeros_like(values))
        # Mappings keep the anonymous scratch file alive after its writer closes.
        np.testing.assert_array_equal(mapped, values)

    def test_precision_gates_reject_bad_or_missing_metrics(self):
        for precision in ["f32", "f16", "bf16", "q8_0", "q4_k"]:
            self.assertTrue(meets_gate(metrics([1, 2], [1, 2]), precision))
            self.assertFalse(meets_gate(metrics([2, 4], [1, 2]), precision))
            self.assertFalse(meets_gate(metrics([1, 0], [0, 0]), precision))
        self.assertFalse(meets_gate({"relative_rmse": 0.002, "cosine": 0.9999999}, "f32"))
        self.assertTrue(meets_gate({"relative_rmse": 0.002, "cosine": 0.9999999}, "f16"))
        with self.assertRaises(ValueError):
            meets_gate(metrics([1], [1]), "unknown")

    def test_decoder_names_and_unknown_components(self):
        self.assertEqual(tensor_name("blk.63.attn_q.weight"), "layers.63.self_attn.q_proj.weight")
        self.assertEqual(tensor_name("output.weight"), "lm_head.weight")
        for name in ["audio_tower.conv.weight", "blk.0.moe.weight", "blk.x.attn_q.weight"]:
            with self.subTest(name=name), self.assertRaises(ValueError):
                tensor_name(name)

    def test_identical_logits_and_scaled_logits(self):
        identical = metrics([1, 2, 3], [1, 2, 3])
        self.assertEqual(identical["max_abs"], 0)
        self.assertAlmostEqual(identical["cosine"], 1)
        scaled = metrics([2, 4, 6], [1, 2, 3])
        self.assertEqual(scaled["max_abs"], 3)
        self.assertAlmostEqual(scaled["relative_rmse"], 1)
        self.assertAlmostEqual(scaled["cosine"], 1)

    def test_nonfinite_or_mismatched_outputs_cannot_pass(self):
        for actual, expected in [([1], [1, 2]), ([float("nan")], [1]), ([1], [float("inf")]), ([], [])]:
            with self.subTest(actual=actual, expected=expected), self.assertRaises(ValueError):
                metrics(actual, expected)

    def test_zero_reference_has_defined_error(self):
        same = metrics([0, 0], [0, 0])
        self.assertEqual(same["relative_rmse"], 0)
        self.assertEqual(same["cosine"], 1)
        different = metrics([1, 0], [0, 0])
        self.assertIsNone(different["relative_rmse"])
        self.assertEqual(different["cosine"], 0)


if __name__ == "__main__":
    unittest.main()
