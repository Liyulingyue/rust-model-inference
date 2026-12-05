import json
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from safetensors import safe_open

from tools.converter.ming_image import convert_ming_image as ming
from tools.converter.ming_image.test_convert_ming_image import write_shard
from tools.converter.utils import gguf
from tools.oracle.ming_image import same_weights


class SameWeightsTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.model = self.root / "original"
        part = self.model / "mllm"
        part.mkdir(parents=True)
        (part / "tokenizer.json").write_text("{}", encoding="utf-8")
        self.shard = part / "model-00001-of-00001.safetensors"
        self.entries = [
            ("projection.weight", "BF16", [2, 32], bytes(128)),
            ("projection.bias", "F32", [2], bytes(8)),
            ("model.lm_head.weight", "F32", [2], struct.pack("<ff", 7, -9)),
        ]
        write_shard(self.shard, self.entries)
        self.index = part / "model.safetensors.index.json"
        self.index.write_text(json.dumps({
            "metadata": {"total_size": 144},
            "weight_map": {name: self.shard.name for name, _, _, _ in self.entries},
        }), encoding="utf-8")
        self.enterContext(patch.object(ming, "COMPONENTS", (("mllm", "model", 3, True),)))

    def pack(self, dims=(32, 2)):
        path = self.root / "weights.gguf"
        writer = gguf.GgufWriter(path)
        writer.add_meta("general.architecture", "ming_image")
        writer.add_meta("ming_image.contract", gguf.model_metadata_value(1))
        writer.add_meta("ming_image.tokenizer_json", "{}")
        self.codes = np.arange(-16, 16, dtype=np.int8)
        payload = struct.pack("<e", 0.25) + self.codes.tobytes()
        payload += struct.pack("<e", 0.5) + self.codes[::-1].tobytes()
        writer.add_tensor("mllm.projection.weight", gguf.GGML_Q8_0, dims, payload)
        writer.add_tensor("mllm.projection.bias", gguf.GGML_F16, (2,), struct.pack("<ee", 1.5, -2))
        writer.write()
        return path

    def test_the_official_layout_reads_values_from_the_selected_pack(self):
        output = self.root / "reference"
        original = self.shard.read_bytes()
        pack = self.pack()
        with patch.object(same_weights, "CHUNK_BYTES", 128):
            self.assertEqual(same_weights.materialize(self.model, pack, output), output)
        with safe_open(output / "mllm" / self.shard.name, framework="np") as shard:
            weight = shard.get_tensor("projection.weight")
            self.assertEqual(weight.dtype, np.float32)
            self.assertEqual(weight.shape, (2, 32))
            np.testing.assert_array_equal(weight[0], self.codes * 0.25)
            np.testing.assert_array_equal(weight[1], self.codes[::-1] * 0.5)
            bias = shard.get_tensor("projection.bias")
            self.assertEqual(bias.dtype, np.float16)
            np.testing.assert_array_equal(bias, [1.5, -2])
            np.testing.assert_array_equal(shard.get_tensor("model.lm_head.weight"), [7, -9])
        index = json.loads((output / "mllm" / self.index.name).read_text(encoding="utf-8"))
        self.assertEqual(index["metadata"]["total_size"], 268)
        self.assertEqual(index["weight_map"], json.loads(self.index.read_text())["weight_map"])
        self.assertEqual(self.shard.read_bytes(), original)
        with self.assertRaises(FileExistsError):
            same_weights.materialize(self.model, pack, output)

    def test_shape_mismatch_leaves_no_checkpoint(self):
        output = self.root / "invalid"
        with self.assertRaisesRegex(ValueError, "projection.weight.*shape"):
            same_weights.materialize(self.model, self.pack(dims=(64, 1)), output)
        self.assertFalse(output.exists())
