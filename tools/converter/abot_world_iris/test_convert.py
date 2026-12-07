import hashlib
import sys
import tempfile
import unittest
from pathlib import Path

import torch

from tools.converter.abot_world_iris.convert import (
    DIGESTS,
    add_tensor,
    component_tensors,
    map_dit,
    verified,
    write_atomically,
)
from tools.converter.utils.gguf import GgufWriter, read_gguf_directory, read_gguf_tensor_bytes


class ConvertIris(unittest.TestCase):
    def test_patch_matrix_keeps_channel_then_kernel_order(self):
        source = torch.arange(24).reshape(2, 3, 1, 2, 2)
        name, mapped = map_dit("patch_embedding.weight", source)
        self.assertEqual(name, "iris.patch_embedding.weight")
        self.assertTrue(torch.equal(mapped, source.reshape(2, 12)))

    def test_main_export_formats_keep_unaligned_projections_and_biases(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.gguf"
            for fmt, kind in [("bf16", 30), ("f32", 0), ("f16", 1), ("q8_0", 8), ("q4_k", 12)]:
                writer = GgufWriter(path)
                weight = torch.ones((2, 256), dtype=torch.bfloat16)
                add_tensor(writer, "linear.weight", weight, fmt)
                add_tensor(writer, "patch.weight", weight[:, :64], fmt)
                add_tensor(writer, "linear.bias", torch.ones(2, dtype=torch.bfloat16))
                writer.write()
                _, tensors = read_gguf_directory(path)
                self.assertEqual(tensors["linear.weight"][:2], (kind, (256, 2)))
                self.assertEqual(tensors["linear.bias"][:2], (30, (2,)))
                if fmt == "q4_k":
                    self.assertEqual(tensors["patch.weight"][0], 30)
                if sys.byteorder == "little":
                    self.assertEqual(read_gguf_tensor_bytes(path, "linear.bias"), b"\x80\x3f" * 2)

    def test_a_file_that_differs_from_the_release_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "config.json").write_text("{}")
            digest = hashlib.sha256(b"{}").hexdigest()
            self.assertNotEqual(digest, DIGESTS["config.json"])
            with self.assertRaises(ValueError):
                verified(root, "config.json")

    def test_the_pinned_digest_is_accepted(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            payload = b"payload"
            (root / "config.json").write_bytes(payload)
            original = DIGESTS["config.json"]
            try:
                DIGESTS["config.json"] = hashlib.sha256(payload).hexdigest()
                self.assertEqual(verified(root, "config.json").read_bytes(), payload)
            finally:
                DIGESTS["config.json"] = original

    def test_the_tae_bundle_keeps_only_the_decoder_weights(self):
        state = {
            "decoder.1.weight": torch.zeros(1),
            "encoder.1.weight": torch.zeros(1),
        }
        names = [name for name, _ in component_tensors(state, "iris.tae.")]
        self.assertEqual(names, ["iris.tae.decoder.1.weight"])

    def test_the_vae_skip_projection_uses_the_shared_loader_name(self):
        state = {"blocks.0.shortcut.weight": torch.zeros(1)}
        names = [name for name, _ in component_tensors(state, "dreamx.video_vae.")]
        self.assertEqual(names, ["dreamx.video_vae.blocks.0.residual.shortcut.weight"])

    def test_the_fantasy_bundle_unwraps_its_model_entry(self):
        state = {"model": {"backbone.weight": torch.zeros(1)}}
        names = [name for name, _ in component_tensors(state, "iris.fantasy.")]
        self.assertEqual(names, ["iris.fantasy.backbone.weight"])

    def test_a_failed_export_leaves_no_output_and_no_temporary_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            output = root / "iris.gguf"

            def fail(_temporary):
                raise RuntimeError("conversion failed")

            with self.assertRaises(RuntimeError):
                write_atomically(output, fail)
            self.assertFalse(output.exists())
            self.assertEqual([p.name for p in root.iterdir()], [])

    def test_a_successful_export_publishes_the_file_and_removes_the_temporary(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            output = root / "iris.gguf"
            write_atomically(output, lambda temporary: temporary.write_bytes(b"gguf"))
            self.assertEqual(output.read_bytes(), b"gguf")
            self.assertEqual([p.name for p in root.iterdir()], ["iris.gguf"])

    def test_an_existing_output_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "iris.gguf"
            output.write_bytes(b"kept")
            with self.assertRaises(FileExistsError):
                write_atomically(output, lambda temporary: temporary.write_bytes(b"new"))
            self.assertEqual(output.read_bytes(), b"kept")


if __name__ == "__main__":
    unittest.main()
