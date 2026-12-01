import json
import math
from pathlib import Path
import struct
import tempfile
import unittest

from tools.converter.unlimited_svg.convert import WEIGHT_FILE, convert
from tools.converter.utils import gguf
from tools.converter.utils.quantize_gguf import BLOCK_FORMATS, FILE_TYPES


class ConverterTest(unittest.TestCase):
    def test_streams_all_formats_and_keeps_sensitive_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data, header = bytearray(), {}
            for name, shape in {
                "model.linear.weight": [2, 256],
                "model.unaligned.weight": [2, 96],
                "model.layers.1.mlp.gate.weight": [2, 256],
                "model.sam_model.pos_embed": [1, 2, 2, 2],
            }.items():
                start = len(data)
                for i in range(math.prod(shape)):
                    data.extend(struct.pack("<H", 0x3f80 + i % 16))
                header[name] = {"dtype": "BF16", "shape": shape, "data_offsets": [start, len(data)]}
            encoded = json.dumps(header).encode()
            (root / WEIGHT_FILE).write_bytes(struct.pack("<Q", len(encoded)) + encoded + data)
            (root / "model.safetensors.index.json").write_text(json.dumps(
                {"weight_map": dict.fromkeys(header, WEIGHT_FILE)}))
            (root / "config.json").write_text(json.dumps(
                {"model_type": "deepseek_vl_v2", "architectures": ["UnlimitedSVGForCausalLM"]}))
            (root / "tokenizer.json").write_text("{}")
            for kind, file_type in FILE_TYPES.items():
                with self.subTest(kind=kind):
                    path = root / (kind + ".gguf")
                    convert(root, path, kind)
                    meta, tensors = gguf._read_gguf(path)
                    self.assertEqual(meta["general.architecture"], "unlimited-svg")
                    self.assertEqual(meta["general.file_type"], file_type)
                    block, code = BLOCK_FORMATS[kind] if kind != "f32" else (1, gguf.GGML_F32)
                    self.assertEqual(tensors["model.linear.weight"][:2], (code, (256, 2)))
                    self.assertEqual(tensors["model.unaligned.weight"][0],
                                     code if 96 % block == 0 else gguf.GGML_BF16)
                    self.assertEqual(tensors["model.layers.1.mlp.gate.weight"][0],
                                     code if block == 1 else gguf.GGML_BF16)
                    with self.assertRaises(FileExistsError):
                        convert(root, path, kind)


if __name__ == "__main__":
    unittest.main()
