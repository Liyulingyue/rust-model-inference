import sys
import tempfile
import unittest
from pathlib import Path

import torch

from tools.converter.abot_world_iris.convert import add_tensor, map_dit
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


if __name__ == "__main__":
    unittest.main()
