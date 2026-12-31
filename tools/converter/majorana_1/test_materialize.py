import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors import safe_open

from tools.converter.majorana_1.materialize import (
    _EXPERT_SUFFIXES,
    _acquire_lock,
    _prepare_resume,
    ShardWriter,
    stream_decoder,
)


PROVENANCE = {
    "majorana.source_manifest_sha256": "a" * 64,
    "majorana.decoder_sha256": "b" * 64,
}
OTHER_PROVENANCE = {
    "majorana.source_manifest_sha256": "c" * 64,
    "majorana.decoder_sha256": "d" * 64,
}


def expert_name(layer: int, suffix: str) -> str:
    return f"model.llm.layers.{layer}.mlp.experts.{suffix}"


def bf16(value: float) -> torch.Tensor:
    return torch.tensor([value], dtype=torch.bfloat16)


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

    def test_resume_rejects_shards_from_another_source_or_decoder(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            writer = ShardWriter(root, max_shard_bytes=8, provenance=PROVENANCE)
            writer["first"] = bf16(1.0)
            writer.flush()
            with self.assertRaisesRegex(ValueError, "provenance"):
                ShardWriter(
                    root, max_shard_bytes=8, resume=True, provenance=OTHER_PROVENANCE
                )

    def test_resume_rejects_unprovenanced_partial_shards(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            writer = ShardWriter(root, max_shard_bytes=8)
            writer["first"] = bf16(1.0)
            writer.flush()
            with self.assertRaisesRegex(ValueError, "provenance"):
                ShardWriter(root, max_shard_bytes=8, resume=True, provenance=PROVENANCE)

    def test_prepare_resume_discards_an_incomplete_layer(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            writer = ShardWriter(root, max_shard_bytes=8, provenance=PROVENANCE)
            for suffix in _EXPERT_SUFFIXES:
                writer[expert_name(0, suffix)] = bf16(1.0)
            writer[expert_name(1, "w13_weight")] = bf16(1.0)
            writer.flush()

            self.assertEqual(_prepare_resume(root, PROVENANCE), 1)
            self.assertEqual(
                sorted(path.name for path in root.glob("shard-*.partial")),
                ["shard-00001.partial"],
            )
            resumed = ShardWriter(
                root, max_shard_bytes=8, resume=True, provenance=PROVENANCE
            )
            self.assertEqual(resumed.shard, 1)
            self.assertEqual(len(resumed.locations), 4)

    def test_prepare_resume_restarts_the_dense_phase(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            writer = ShardWriter(root, max_shard_bytes=64, provenance=PROVENANCE)
            for layer in range(24):
                for suffix in _EXPERT_SUFFIXES:
                    writer[expert_name(layer, suffix)] = bf16(1.0)
            dense = torch.zeros(32, dtype=torch.bfloat16)
            writer["model.llm.embed.weight"] = dense
            writer.flush()
            stale = root / ".shard-00009.partial.123.tmp"
            stale.write_bytes(b"partial write")

            self.assertEqual(_prepare_resume(root, PROVENANCE), 24)
            self.assertFalse(stale.exists())
            self.assertEqual(len(list(root.glob("shard-*.partial"))), 3)
            resumed = ShardWriter(
                root, max_shard_bytes=64, resume=True, provenance=PROVENANCE
            )
            self.assertEqual(resumed.shard, 3)
            resumed["model.llm.embed.weight"] = dense
            resumed.finish()
            index = json.loads((root / "model.safetensors.index.json").read_text())
            self.assertEqual(len(index["weight_map"]), 97)
            self.assertEqual(index["metadata"]["total_size"], 24 * 8 + 64)

    def test_prepare_resume_restores_shards_from_an_interrupted_finish(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            writer = ShardWriter(root, max_shard_bytes=8, provenance=PROVENANCE)
            for layer in (0, 1):
                for suffix in _EXPERT_SUFFIXES:
                    writer[expert_name(layer, suffix)] = bf16(1.0)
            writer.flush()
            (root / "shard-00001.partial").rename(
                root / "model-00001-of-00002.safetensors"
            )

            self.assertEqual(_prepare_resume(root, PROVENANCE), 2)
            self.assertTrue((root / "shard-00001.partial").is_file())
            self.assertFalse((root / "model-00001-of-00002.safetensors").exists())

    def test_stale_lock_file_does_not_block_acquisition(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / ".materialize.lock").write_text("999999")
            fd = _acquire_lock(root)
            os.close(fd)

    def test_killed_lock_holder_does_not_block_acquisition(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            code = (
                "import fcntl, os, sys, time\n"
                "fd = os.open(sys.argv[1], os.O_CREAT | os.O_RDWR)\n"
                "fcntl.flock(fd, fcntl.LOCK_EX)\n"
                "print('locked', flush=True)\n"
                "time.sleep(60)\n"
            )
            holder = subprocess.Popen(
                [sys.executable, "-c", code, str(root / ".materialize.lock")],
                stdout=subprocess.PIPE,
                text=True,
            )
            self.addCleanup(lambda: holder.poll() is None and holder.kill())
            self.assertEqual(holder.stdout.readline().strip(), "locked")
            with self.assertRaisesRegex(ValueError, "already running"):
                _acquire_lock(root)
            holder.kill()
            holder.wait()
            holder.stdout.close()
            fd = _acquire_lock(root)
            os.close(fd)

    def test_stream_decoder_injects_provenance_and_resume_layer(self):
        source = (
            "def materialize(out_dir):\n"
            "    tensors: dict[str, torch.Tensor] = {}\n"
            "        for L in range(NLAYERS):\n"
            "            for gspec in groups_meta:\n"
            "                chunk = 32\n"
            '    out_st = out_dir / "model-00001-of-00001.safetensors"\n'
            "\n\ndef main() -> None:\n"
        )
        adapted = stream_decoder(source, resume_layers=3, provenance=PROVENANCE)
        self.assertIn("for L in range(3, NLAYERS):", adapted)
        self.assertIn(f"provenance={PROVENANCE!r}", adapted)
        self.assertIn("chunk = 4", adapted)
        self.assertIn("tensors.finish()", adapted)
