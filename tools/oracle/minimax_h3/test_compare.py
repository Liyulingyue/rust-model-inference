import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from tools.converter.utils import gguf

from . import exercise
from .compare import NAMES, check_layout, check_timeline, compare, measurements, records
from .exercise import inputs


class ComparisonTest(unittest.TestCase):
    def test_auto_dispatch_distinguishes_fallback_from_device_execution(self):
        cpu = "compute requested=Auto scope=host_linear backend=Cpu rows=1\n"
        device = "compute requested=Auto scope=host_linear backend=Vulkan rows=20\n"
        submitted = "ComputeStats { submissions: 5, pending: 0 }\n"
        self.assertEqual(exercise.dispatch(cpu, "auto"), ({"Cpu": 1}, 0))
        self.assertEqual(
            exercise.dispatch(cpu + device + submitted, "auto", require_device=True),
            ({"Cpu": 1, "Vulkan": 1}, 5),
        )
        for policy, log, require in [
            ("auto", cpu, True),
            ("auto", device, False),
            ("auto", cpu.replace("Cpu", "Other"), False),
            ("cpu", cpu + submitted, False),
            ("vulkan", cpu + device + submitted, False),
        ]:
            with self.subTest(policy=policy, log=log), self.assertRaisesRegex(RuntimeError, "dispatch"):
                exercise.dispatch(log, policy, require_device=require)

    def test_fixed_step_replay_uses_unmodified_previous_rust_state(self):
        from .replay import step_inputs

        arrays = {
            key: np.array([i], dtype="<f4")
            for i, key in enumerate(
                (
                    "text.50",
                    "positions",
                    "initial.video",
                    "initial.audio",
                    "latents.video.0",
                    "latents.audio.0",
                    "latents.video.1",
                    "latents.audio.1",
                )
            )
        }
        for index, expected in [(0, [0, 1, 2, 3]), (1, [0, 1, 4, 5]), (2, [0, 1, 6, 7])]:
            args = step_inputs(arrays, index)
            np.testing.assert_allclose(np.concatenate(args), expected)
            # The reference scheduler updates its tensors in place.
            for x in args:
                x[:] = -1
        np.testing.assert_allclose(np.concatenate(list(arrays.values())), np.arange(8))

    def test_first_update_control_only_injects_the_two_rust_latents_once(self):
        from .replay import first_update_inputs

        with tempfile.TemporaryDirectory() as tmp:
            oracle = Path(tmp)
            for key, value in (("text.50", 1), ("positions", 2)):
                np.array([value], dtype="<f4").tofile(oracle / f"{key}.f32")
            rust = {"latents.video.0": np.array([3.0]), "latents.audio.0": np.array([4.0])}
            self.assertIsNone(first_update_inputs(rust, oracle, 0))
            injected = first_update_inputs(rust, oracle, 1)
            np.testing.assert_allclose(np.concatenate(injected), [1, 2, 3, 4])
            for x in injected:
                x[:] = -1
            np.testing.assert_allclose(np.concatenate(list(rust.values())), [3, 4])
            self.assertIsNone(first_update_inputs(rust, oracle, 2))

    def test_fixed_step_success_cannot_hide_trajectory_failure(self):
        from .replay import failures

        trajectory = {"latents.audio.0": {"ok": False}, "pixels": {"ok": True}}
        replay = {"latents.audio.0": {"ok": True}, "pixels": {"ok": True}}
        self.assertEqual(failures(trajectory, replay), ["trajectory/latents.audio.0"])
        self.assertEqual(failures(replay, trajectory), ["fixed_input/latents.audio.0"])
        self.assertEqual(failures(replay, trajectory, "carry_first"), ["carry_first/latents.audio.0"])
        self.assertFalse(failures(replay, replay))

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

    def test_peer_traces_use_numeric_tolerances_and_separate_generated_rows(self):
        key = "latents.video.0"
        generated = 7 * 96
        baseline = np.ones(8 * generated, dtype="<f4")
        peer = {key: baseline, "ids": np.array([32, 8251], dtype="<f4")}
        current = {key: baseline * 1.0001, "ids": peer["ids"] + 1}
        scores = measurements(current, peer)
        self.assertTrue(scores[key]["ok"])
        self.assertFalse(scores["ids"]["ok"])
        current[key][-generated:] *= 1.01
        self.assertTrue(compare(key, current[key], baseline)["ok"])
        scores = measurements(current, peer)
        self.assertTrue(scores[key]["conditioning"]["ok"])
        self.assertFalse(scores[key]["generated"]["ok"])
        self.assertFalse(scores[key]["ok"])

    def test_peer_requires_matching_checkpoints_and_is_not_a_storage_reference(self):
        x = {"pcm": np.ones(8, dtype="<f4")}
        with self.assertRaisesRegex(ValueError, "checkpoint"):
            measurements(x, {**x, "pixels": x["pcm"]})
        with self.assertRaisesRegex(ValueError, "storage"):
            measurements(x, x.copy(), Path("source"))

    def test_normalized_rgb_range_is_independent_of_rmse(self):
        expected = np.array([0.0, 0.5, 1.0], dtype="<f4")
        inside = np.array([0.001, 0.5, 0.999], dtype="<f4")
        self.assertTrue(compare("pixels", inside, expected)["ok"])
        for invalid in (expected - 0.001, expected + 0.001):
            for x, y in ((invalid, expected), (expected, invalid)):
                with self.assertRaisesRegex(ValueError, "RGB"):
                    compare("pixels", x, y)

    def test_stream_offsets_and_end_times_must_match_within_one_frame(self):
        video = {"start_time": "0.000000", "duration": "0.916667"}
        # A normal AAC pad and a small start offset are within one frame.
        check_timeline(video, {"start_time": "0.002", "duration": "0.925"}, 22)
        for offset, duration in (
            ("0.218", "0.928"),  # Delayed audio with nearly identical duration.
            ("0.030", "0.940"),  # Start and duration pass separately, end drifts.
            ("nan", "0.925"),
            ("0", "inf"),
        ):
            with self.assertRaisesRegex(ValueError, "timeline"):
                check_timeline(video, {"start_time": offset, "duration": duration}, 22)
        with self.assertRaisesRegex(ValueError, "timeline"):
            check_timeline(video, video, 124)

    def test_one_bad_frame_cannot_hide_in_a_long_clip(self):
        expected = np.full(32 * 32 * 3 * 124, 0.5, dtype="<f4")
        actual = expected.copy()
        actual.reshape(124, -1)[73] += 0.1
        self.assertTrue(compare("pixels", actual, expected)["ok"])
        score = measurements({"pixels": actual}, {"pixels": expected}, frames=124)["pixels"]
        self.assertFalse(score["ok"])
        self.assertEqual(score["worst_frame"], 73)
        self.assertAlmostEqual(score["max_frame_rmse"], 0.1, places=6)
        with self.assertRaisesRegex(ValueError, "frame"):
            measurements({"pixels": actual}, {"pixels": expected}, frames=22)

    def test_stereo_checks_include_the_quieter_channel(self):
        expected = np.tile(np.array([0.8, -0.01], dtype="<f4"), 800)
        actual = expected.copy()
        actual[1::2] *= 0.5
        self.assertTrue(compare("pcm", actual, expected)["ok"])
        score = measurements({"pcm": actual}, {"pcm": expected})["pcm"]
        self.assertFalse(score["ok"])
        np.testing.assert_allclose(score["channel_rel_rmse"], [0.0, 0.5], atol=1e-6)
        with self.assertRaisesRegex(ValueError, "stereo"):
            measurements({"pcm": actual[:-1]}, {"pcm": expected[:-1]})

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

    def test_mismatched_conditioning_cannot_be_counted_as_storage_loss(self):
        with tempfile.TemporaryDirectory() as directory:
            oracle = Path(directory)
            source = oracle / "source"
            source.mkdir()
            for base, items in ((oracle, [32, 8251]), (source, [32, 100])):
                (base / "tokens.json").write_text(json.dumps({"ids": items}))
                np.asarray(items, dtype="<f4").tofile(base / "tags.f32")
            for key in ("ids", "tags"):
                with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                    measurements({key: np.asarray([32, 8251])}, oracle, source)

    def test_source_checks_geometry_and_generated_noise_but_allows_vae_differences(self):
        with tempfile.TemporaryDirectory() as directory:
            oracle = Path(directory)
            source = oracle / "source"
            source.mkdir()
            for key, size in (("initial.audio", 37 * 64), ("initial.video", 7 * 96), ("positions", 3)):
                with self.subTest(key=key):
                    baseline = np.ones(2 * size, dtype="<f4")
                    baseline.tofile(oracle / f"{key}.f32")
                    other = baseline.copy()
                    if key != "positions":
                        other[:size] *= -1  # Frozen conditioning can reflect a different VAE precision.
                    other[-size:] += 1e-6
                    other.tofile(source / f"{key}.f32")
                    self.assertTrue(measurements({key: baseline}, oracle, source)[key]["ok"])
                    other[-size:] *= -1
                    other.tofile(source / f"{key}.f32")
                    with self.assertRaisesRegex(ValueError, key):
                        measurements({key: baseline}, oracle, source)

    def test_generated_storage_loss_is_reported_without_gating_same_weight_parity(self):
        with tempfile.TemporaryDirectory() as directory:
            oracle = Path(directory)
            source = oracle / "source"
            source.mkdir()
            key = "latents.video.0"
            size = 7 * 96
            baseline = np.ones(8 * size, dtype="<f4")
            baseline.tofile(oracle / f"{key}.f32")
            other = baseline.copy()
            other[-size:] *= -1
            other.tofile(source / f"{key}.f32")
            result = measurements({key: baseline}, oracle, source)[key]
            self.assertTrue(result["ok"])
            loss = result["storage_delta"]
            self.assertLess(loss["rel_rmse"], 1)
            self.assertGreater(loss["generated"]["rel_rmse"], 1.99)
            self.assertNotIn("ok", loss["generated"])

    def test_frozen_references_cannot_mask_an_error_in_the_generated_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            oracle = Path(directory)
            # 39 frames, 32 x 64: 12 video latent frames, 65 audio rows per channel.
            for key, size in (("latents.video.0", 12 * 2 * 96), ("latents.audio.0", 65 * 2 * 32)):
                with self.subTest(key=key):
                    baseline = np.ones(8 * size, dtype="<f4")
                    baseline.tofile(oracle / f"{key}.f32")
                    values = baseline.copy()
                    values[-size:] += 0.01
                    self.assertTrue(compare(key, values, baseline)["ok"])
                    result = measurements({key: values}, oracle, width=32, height=64, frames=39)[key]
                    self.assertEqual(result["generated"]["n"], size)
                    self.assertFalse(result["generated"]["ok"])
                    self.assertFalse(result["ok"])
                    values[-size:] = 1.001
                    result = measurements({key: values}, oracle, width=32, height=64, frames=39)[key]
                    self.assertTrue(result["ok"])

    def test_long_outputs_cannot_mask_a_corrupt_reference_prefix(self):
        with tempfile.TemporaryDirectory() as directory:
            oracle = Path(directory)
            source = oracle / "source"
            source.mkdir()
            for key, target, prefix in (("latents.video.0", 7 * 96, 96), ("initial.audio", 37 * 64, 64)):
                with self.subTest(key=key):
                    expected = np.ones(prefix + target, dtype="<f4")
                    expected.tofile(oracle / f"{key}.f32")
                    changed = expected.copy()
                    changed[:prefix] += 0.01
                    self.assertTrue(compare(key, changed, expected)["ok"])
                    result = measurements({key: changed}, oracle)[key]
                    self.assertFalse(result["ok"])
                    self.assertFalse(result["conditioning"]["ok"])
                    self.assertTrue(result["generated"]["ok"])

                    # Storage differences in a reference VAE are measured separately.
                    changed.tofile(source / f"{key}.f32")
                    result = measurements({key: expected}, oracle, source)[key]
                    self.assertTrue(result["ok"])
                    loss = result["storage_delta"]["conditioning"]
                    self.assertNotIn("ok", loss)
                    self.assertGreater(loss["rel_rmse"], 0.005)

    def test_request_label_matches_the_actual_model(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "probe.gguf"
            writer = gguf.GgufWriter(path)
            writer.add_meta("general.architecture", "minimax_h3")
            writer.add_meta("minimax_h3.partition", "ref2va")
            writer.add_meta("minimax_h3.format", "bf16")
            writer.add_meta("split.no", gguf.MetaScalar(2, 0))
            writer.add_meta("split.count", gguf.MetaScalar(2, 27))
            writer.add_tensor("ref2va.probe", 0, (1,), bytes(4))
            writer.write()
            case = dict(variant="ref2va", format="bf16")
            exercise.check_bundle(path, case)
            with self.assertRaisesRegex(ValueError, "sensitivity"):
                exercise.check_bundle(path, {**case, "vision_fp64": True})
            for wrong in (dict(variant="fl2va"), dict(format="q8_0"), dict(format="source")):
                with self.subTest(wrong=wrong), self.assertRaisesRegex(ValueError, "minimax_h3"):
                    exercise.check_bundle(path, {**case, **wrong})

    def test_fixture_uses_ordered_media_and_distinct_anchors(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            prompt = "A quiet room.\n\nA cat blinks.\n音效为轻声呼噜。"
            (root / "tokens.json").write_text(json.dumps({"prompt": prompt}))
            for name in ("audio.wav", "clip.mkv", "reference.png", "last.png"):
                (root / name).write_text(name)
            case = dict(width=32, height=32, frames=22, steps=2, seed=42)
            self.assertEqual(inputs(root, dict(case, reference=None))[0]["prompt"], prompt)
            req, refs = inputs(root, dict(case, reference="both"))
            self.assertEqual(req["prompt"], prompt)
            self.assertTrue(req["allow_short_video"])
            self.assertNotIn("allow_short_video", inputs(root, dict(case, frames=124, reference=None))[0])
            self.assertEqual([p.name for p in refs], ["reference.png", "last.png"])
            self.assertNotEqual(req["references"][0]["data"], req["references"][1]["data"])
            req, refs = inputs(root, dict(case, reference="mixed"))
            self.assertEqual([r["kind"] for r in req["references"]], ["audio", "video", "image"])
            self.assertTrue(all(set(r) == {"kind", "data"} for r in req["references"]))

    def test_custom_shifts_reach_the_request_without_changing_legacy_fixtures(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "tokens.json").write_text(json.dumps({"prompt": "A cat"}))
            case = dict(width=32, height=32, frames=22, steps=12, seed=123, reference=None)
            original, _ = inputs(root, case)
            self.assertNotIn("flow_shift", original)
            self.assertNotIn("audio_flow_shift", original)
            for shifts in (
                dict(flow_shift=4.3),
                dict(audio_flow_shift=1.7),
                dict(flow_shift=4.3, audio_flow_shift=1.7),
            ):
                with self.subTest(shifts=shifts):
                    request, _ = inputs(root, {**case, **shifts})
                    self.assertEqual(request, {**original, **shifts})

    def test_custom_keyframes_cannot_be_swapped_after_encoding(self):
        import hashlib

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "tokens.json").write_text(json.dumps({"prompt": "A cat blinks."}))
            paths = [root / "reference.png", root / "last.png"]
            anchors = [b"open eyes", b"closed eyes"]
            for path, payload in zip(paths, anchors, strict=True):
                path.write_bytes(payload)
            case = dict(
                width=384,
                height=256,
                frames=124,
                steps=30,
                seed=42,
                reference="both",
                keyframe_sha256=[hashlib.sha256(x).hexdigest() for x in anchors],
            )
            request, files = inputs(root, case)
            self.assertEqual(files, paths)
            self.assertEqual([r["kind"] for r in request["references"]], ["first", "last"])
            with self.assertRaisesRegex(ValueError, "keyframe"):
                inputs(root, dict(case, reference="last"))
            for path, payload in zip(paths, reversed(anchors), strict=True):
                path.write_bytes(payload)
            with self.assertRaisesRegex(ValueError, "keyframe"):
                inputs(root, case)

    def test_resized_stills_send_the_original_to_both_entry_points(self):
        import base64

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "tokens.json").write_text(json.dumps({"prompt": "A cat"}))
            (root / "source.png").write_bytes(b"original")
            (root / "reference.png").write_bytes(b"already resized")
            for kind in ("first", "image"):
                with self.subTest(reference=kind):
                    case = dict(width=32, height=32, frames=22, steps=2, seed=42, reference=kind)
                    request, files = inputs(root, dict(case, resize_test=True))
                    self.assertEqual(files, [root / "source.png"])
                    self.assertEqual(request["references"][0]["kind"], kind)
                    self.assertEqual(request["reference_image_short_edge"], 32)
                    self.assertEqual(base64.b64decode(request["references"][0]["data"]), b"original")
                    self.assertEqual(inputs(root, case)[1], [root / "reference.png"])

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

    def test_matching_truncated_traces_still_violate_the_model_layout(self):
        # A 32x32 clip of 22 frames needs 7 video patches, and 37 audio
        # positions per channel. The two input tokens precede the latents.
        lengths = {
            "ids": 2,
            "text.50": 2 * 5120,
            "refined": 2 * 5376,
            "initial.video": 7 * 96,
            "initial.audio": 74 * 32,
            "latents.video.0": 7 * 96,
            "latents.audio.0": 74 * 32,
            "positions": 83 * 3,
            "pcm": 74 * 800,
        }
        arrays = {k: np.ones(n, dtype="<f4") for k, n in lengths.items()}
        arrays["tags"] = np.asarray([1] * 2 + [2] * 74 + [0] * 7, dtype="<f4")
        check_layout(arrays, 32, 32, 22)
        for key, values in arrays.items():
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "layout"):
                check_layout({**arrays, key: values[:-1]}, 32, 32, 22)

    def test_frozen_rows_are_checked_against_initial_state_even_if_peers_agree(self):
        # One reference patch and one stereo pair precede the generated rows.
        arrays = {
            "ids": np.array([42]),
            "tags": np.array([1, 0, 2, 2] + [2] * 74 + [0] * 7),
            "initial.video": np.ones(8 * 96, dtype="<f4"),
            "initial.audio": np.ones(76 * 32, dtype="<f4"),
        }
        for stream, size in (("video", 96), ("audio", 64)):
            values = arrays[f"initial.{stream}"].copy()
            values[:size] += 1e-5
            values[size:] *= -1
            arrays[f"latents.{stream}.0"] = values
        check_layout(arrays, 32, 32, 22)

        for stream, size in (("video", 96), ("audio", 64)):
            with self.subTest(stream=stream):
                drift = arrays[f"latents.{stream}.0"].copy()
                drift[:size] *= 1.01
                key = f"latents.{stream}.1"
                self.assertTrue(compare(key, drift, drift.copy())["ok"])
                with self.assertRaisesRegex(ValueError, "frozen"):
                    check_layout({**arrays, key: drift}, 32, 32, 22)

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

            # One token, 12 video patches and 65 audio positions per channel.
            for name, size in zip(
                list(NAMES)[:7], [1, 5120, 12 * 96, 130 * 32, 143 * 3, 143, 5376], strict=True
            ):
                sample(name, 1, size=size)
            tags = np.asarray([1] + [2] * 130 + [0] * 12, dtype="<f4")
            tags.tofile(rows[5]["binary_path"])
            for i in range(2):
                sample("h3.latents.video", i, i, i, 12 * 96)
                sample("h3.latents.audio", i + 2, i, i, 130 * 32)
            frame_size = 32 * 32 * 3
            sample("h3.video.rgb", 0.25, 0, 0, 17 * frame_size)
            sample("h3.video.rgb", 0.75, 1, 1, 22 * frame_size)
            sample("h3.audio.pcm", 0, size=130 * 800)

            def write():
                trace.write_text("".join(json.dumps(row) + "\n" for row in rows))

            write()
            geometry = dict(width=32, height=32, frames=39)
            arrays = records(trace, 3, **geometry)
            np.testing.assert_allclose(arrays["pixels"][: 17 * frame_size], 0.25)
            np.testing.assert_allclose(arrays["pixels"][17 * frame_size :], 0.75)
            np.testing.assert_allclose(arrays["latents.audio.1"], 3)
            with self.assertRaises(ValueError):
                records(trace, 2, **geometry)
            with self.assertRaisesRegex(ValueError, "video window"):
                records(trace, 3, width=32, height=32, frames=22)
            # Permuting the generated rows preserves the counts but changes
            # which modality is updated by the corresponding diffusion clock.
            tags[[1, -1]] = tags[[-1, 1]]
            tags.tofile(rows[5]["binary_path"])
            with self.assertRaisesRegex(ValueError, "layout"):
                records(trace, 3, **geometry)
            tags[[1, -1]] = tags[[-1, 1]]
            tags.tofile(rows[5]["binary_path"])
            # The concatenated length still matches, but the cut falls inside a frame.
            for entry, count in zip(rows[-3:-1], (17 * frame_size + 1, 22 * frame_size - 1), strict=True):
                values = np.full(count, 0.75, dtype="<f4")
                if count == 17 * frame_size + 1:
                    values[:-1] = 0.25
                values.tofile(entry["binary_path"])
                entry.update(len=count, shape=[count])
            write()
            with self.assertRaisesRegex(ValueError, "video window"):
                records(trace, 3, **geometry)
            Path(rows[0]["binary_path"]).write_bytes(bytes(5))
            with self.assertRaisesRegex(ValueError, "length mismatch"):
                records(trace, 3, **geometry)
