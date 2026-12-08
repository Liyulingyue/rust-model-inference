import hashlib
import tempfile
import unittest
from pathlib import Path

from tools.converter.abot_world_iris.contract import (
    DIGESTS,
    component_tensors,
    verified,
    write_atomically,
)


class ExportContract(unittest.TestCase):
    def test_a_file_that_differs_from_the_release_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "config.json").write_text("{}")
            self.assertNotEqual(hashlib.sha256(b"{}").hexdigest(), DIGESTS["config.json"])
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
            "decoder.1.weight": object(),
            "encoder.1.weight": object(),
        }
        names = [name for name, _ in component_tensors(state, "iris.tae.")]
        self.assertEqual(names, ["iris.tae.decoder.1.weight"])

    def test_the_vae_skip_projection_uses_the_shared_loader_name(self):
        state = {"blocks.0.shortcut.weight": object()}
        names = [name for name, _ in component_tensors(state, "dreamx.video_vae.")]
        self.assertEqual(names, ["dreamx.video_vae.blocks.0.residual.shortcut.weight"])

    def test_the_fantasy_bundle_unwraps_its_model_entry(self):
        state = {"model": {"backbone.weight": object()}}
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
