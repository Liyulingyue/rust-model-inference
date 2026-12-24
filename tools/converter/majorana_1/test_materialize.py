import json
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors import safe_open

from tools.converter.majorana_1.materialize import ShardWriter, stream_decoder


class MaterializeTest(unittest.TestCase):
    def test_shards_preserve_state_dict_names_shapes_and_storage(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            writer = ShardWriter(root, max_shard_bytes=8)
            expected = {
                "dense": torch.tensor([[1.25, -0.0]], dtype=torch.bfloat16),
                "expert": torch.tensor([[0.5, 1, 2, 4]], dtype=torch.float8_e4m3fn),
                "scale": torch.tensor([[127, 126]], dtype=torch.uint8),
            }
            writer["dense"] = expected["dense"]
            writer.update({key: expected[key] for key in ("expert", "scale")})
            with self.assertRaisesRegex(ValueError, "Duplicate.*dense"):
                writer["dense"] = expected["dense"]
            writer.finish()
            index = json.loads((root / "model.safetensors.index.json").read_text())
            self.assertEqual(index["metadata"]["total_size"], 10)
            self.assertEqual(index["weight_map"], {
                "dense": "model-00001-of-00002.safetensors",
                "expert": "model-00001-of-00002.safetensors",
                "scale": "model-00002-of-00002.safetensors",
            })
            for key, filename in index["weight_map"].items():
                with safe_open(root / filename, framework="pt") as shard:
                    tensor = shard.get_tensor(key)
                self.assertEqual(tensor.shape, expected[key].shape)
                self.assertEqual(tensor.dtype, expected[key].dtype)
                torch.testing.assert_close(tensor.view(torch.uint8), expected[key].view(torch.uint8))

    def test_unknown_publisher_layout_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "publisher decoder layout"):
            stream_decoder("def materialize():\n    pass\n")

    def test_empty_checkpoint_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "no tensors"):
                ShardWriter(Path(directory), max_shard_bytes=8).finish()

    def test_resume_recovers_completed_partial_shards(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = torch.tensor([[1.25, -0.0]], dtype=torch.bfloat16)
            second = torch.tensor([[0.5, 1, 2, 4]], dtype=torch.float8_e4m3fn)
            writer = ShardWriter(root, max_shard_bytes=8)
            writer["first"] = first
            writer.flush()

            resumed = ShardWriter(root, max_shard_bytes=8, resume=True)
            self.assertEqual(resumed.locations, {"first": 1})
            resumed["second"] = second
            resumed.finish()

            index = json.loads((root / "model.safetensors.index.json").read_text())
            self.assertEqual(index["metadata"]["total_size"], 8)
            self.assertEqual(len(index["weight_map"]), 2)
            self.assertFalse(list(root.glob("shard-*.partial")))
