import json
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from tools.converter.paddleocr_vl import convert
from tools.converter.utils import gguf


class PaddleOcrVlConversion(unittest.TestCase):
    def test_contract_has_every_source_tensor(self):
        contract = json.loads((convert.MODEL_CONTRACT / "contract.json").read_text())
        shapes = convert.shapes(contract["config"])
        self.assertEqual(len(shapes), 620)
        self.assertEqual(shapes["model.layers.17.self_attn.q_proj.weight"], (2048, 1024))
        self.assertEqual(shapes["model.layers.17.self_attn.k_proj.weight"], (256, 1024))
        self.assertEqual(shapes["visual.vision_model.embeddings.patch_embedding.weight"], (1152, 3, 14, 14))
        self.assertEqual(shapes["mlp_AR.linear_2.weight"], (1024, 4608))

    def test_export_preserves_layout_and_keeps_non_projection_tensors_float(self):
        with tempfile.TemporaryDirectory() as files:
            root = Path(files)
            contract = json.loads((convert.MODEL_CONTRACT / "contract.json").read_text())
            for section, name in (("config", "config"), ("preprocessor", "preprocessor_config"),
                                  ("generation", "generation_config")):
                (root / f"{name}.json").write_text(json.dumps(contract[section]), encoding="utf-8")
            template = (convert.MODEL_CONTRACT / "chat_template.jinja").read_bytes()
            (root / "chat_template.jinja").write_bytes(template)
            (root / "tokenizer.json").write_text("{}", encoding="utf-8")
            shapes = {"lm_head.weight": (2, 256), "position_embedding.weight": (1, 256),
                      "mlp_AR.linear_2.bias": (2,), "unaligned.weight": (2, 17)}
            header = {}
            payload = bytearray()
            for name, shape in shapes.items():
                values = np.linspace(-1.0, 1.0, int(np.prod(shape)), dtype="<f4")
                raw = gguf.f32_to_bf16(values.tobytes())
                header[name] = {"dtype": "BF16", "shape": shape,
                                "data_offsets": [len(payload), len(payload) + len(raw)]}
                payload.extend(raw)
            encoded = json.dumps(header).encode()
            source = root / "model.safetensors"
            source.write_bytes(struct.pack("<Q", len(encoded)) + encoded + payload)
            with patch.object(convert, "shapes", return_value=shapes):
                for kind in convert.FORMATS:
                    with self.subTest(kind=kind):
                        output = root / f"{kind}.gguf"
                        convert.convert(root, output, kind)
                        metadata, tensors = gguf.read_gguf_directory(output)
                        self.assertEqual(metadata["general.architecture"], "paddleocr_vl")
                        self.assertEqual(metadata["general.file_type"], convert.FILE_TYPES[kind])
                        self.assertEqual(tensors["lm_head.weight"][1], (256, 2))
                        main_type = (gguf.GGML_F32 if kind == "f32"
                                     else convert.BLOCK_FORMATS[kind][1])
                        self.assertEqual(tensors["lm_head.weight"][0], main_type)
                        keep_type = main_type if kind in ("f32", "f16", "bf16") else gguf.GGML_BF16
                        for name in ("position_embedding.weight", "mlp_AR.linear_2.bias", "unaligned.weight"):
                            self.assertEqual(tensors[name][0], keep_type)
                        if kind == "bf16":
                            self.assertEqual(gguf.read_gguf_tensor_bytes(output, "lm_head.weight"), payload[:1024])
                        with self.assertRaises(FileExistsError):
                            convert.convert(root, output, kind)
                source.write_bytes(source.read_bytes()[:-1])
                with self.assertRaisesRegex(ValueError, "not contiguous"):
                    convert.convert(root, root / "truncated.gguf", "bf16")
                self.assertFalse((root / "truncated.gguf").exists())


if __name__ == "__main__":
    unittest.main()
