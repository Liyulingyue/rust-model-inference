import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import convert
from .convert import FILE_TYPES, mapping, target, payload
from tools.converter.utils.gguf import GGML_F32, GGML_Q6K, _tensor_nbytes, read_gguf_tensor_bytes


class ConverterTests(unittest.TestCase):
    def test_names_and_mixed_k_blocks(self):
        entries = mapping()
        self.assertEqual((len(entries), len({name for name, _ in entries.values()})), (579, 579))
        self.assertEqual(entries["model.layers.47.self_attn.k_proj.bias"], ("blk.47.attn_k.bias", (1024,)))
        types = [target(name, shape, "q5_k_m") for name, shape in entries.values()]
        self.assertEqual(types.count(GGML_Q6K), 49)
        self.assertEqual(types.count(GGML_F32), 241)

    def test_shared_formats_stream_full_blocks(self):
        values = np.linspace(-3, 3, 512, dtype="<f4").view("<u4")
        raw = (values >> 16).astype("<u2").tobytes()
        for fmt in FILE_TYPES:
            with self.subTest(fmt=fmt):
                dims = (256, 2)
                kind = target("output.weight", dims, fmt)
                encoded = payload("output.weight", raw, dims, fmt)
                self.assertEqual(len(encoded), _tensor_nbytes(kind, dims))
                if fmt == "bf16":
                    self.assertEqual(encoded, raw)
                expected = (values & 0xffff0000).tobytes()
                self.assertEqual(payload("output_norm.weight", raw, (512,), fmt), expected)

    def test_shard_offsets_and_exclusive_output(self):
        tensors = {"a": ("output.weight", (256, 2)), "b": ("output_norm.weight", (2,))}
        with tempfile.TemporaryDirectory() as tmp, patch.object(convert, "mapping", return_value=tensors), \
                patch.object(convert, "metadata", return_value={"general.architecture": "qwen2"}):
            root = Path(tmp)
            shard = root / "model-00001-of-00001.safetensors"
            output = root / "bf16.gguf"
            index = root / "model.safetensors.index.json"
            index.write_text(json.dumps({"weight_map": dict.fromkeys(tensors, shard.name)}))
            info = {"a": dict(shape=[2, 256], dtype="BF16", data_offsets=[0, 1024]),
                    "b": dict(shape=[2], dtype="BF16", data_offsets=[1024, 1028])}
            weights = bytes(range(256)) * 4

            def save():
                header = json.dumps(info).encode()
                shard.write_bytes(len(header).to_bytes(8, "little") + header + weights + b"\x80?\x00@")

            save()
            convert.convert(root, output, "bf16")
            self.assertEqual(read_gguf_tensor_bytes(output, "output.weight"), weights)
            self.assertEqual(read_gguf_tensor_bytes(output, "output_norm.weight"),
                             np.array([1, 2], dtype="<f4").tobytes())
            with self.assertRaises(FileExistsError):
                convert.convert(root, output, "q4_0")
            for override in [dict(data_offsets=[1022, 1026]), dict(shape=[1, 2]), dict(dtype="F16")]:
                with self.subTest(override=override), patch.dict(info["b"], override):
                    save()
                    with self.assertRaisesRegex(ValueError, "invalid dtype, shape or data offsets"):
                        convert.convert(root, root / "bad.gguf", "f16")
                    self.assertFalse((root / "bad.gguf").exists())
