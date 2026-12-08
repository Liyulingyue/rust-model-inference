import json
import struct
import tempfile
import unittest
from pathlib import Path

from tools.converter.kandinsky_imagesr.convert import payload
from tools.converter.utils.gguf import GGML_BF16, GGML_F32, _tensor_nbytes, open_safetensors
from tools.converter.utils.quantize_gguf import BLOCK_FORMATS


class ConverterTest(unittest.TestCase):
    def test_only_repeated_projections_convert(self):
        name = "visual_transformer_blocks.0.self_attention.to_query.weight"
        table = "visual_transformer_blocks.0.visual_modulation_table"
        raw = struct.pack("<H", 0x3F80) * 512
        header = json.dumps({
            k: {"dtype": "BF16", "shape": [2, 256], "data_offsets": [i * len(raw), (i + 1) * len(raw)]}
            for i, k in enumerate((name, table))
        }).encode()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "source.safetensors"
            path.write_bytes(struct.pack("<Q", len(header)) + header + raw + raw)
            source = open_safetensors(path)
            formats = {k: v[1] for k, v in BLOCK_FORMATS.items()}
            for target, expected in {**formats, "f32": GGML_F32}.items():
                with self.subTest(target=target):
                    kind, dims, chunks = payload(source, name, target)
                    data = b"".join(chunks())
                    self.assertEqual((kind, dims, len(data)), (expected, (256, 2), _tensor_nbytes(expected, dims)))
                    if target == "f32":
                        self.assertEqual(data, struct.pack("<f", 1.0) * 512)
                    kind, dims, chunks = payload(source, table, target)
                    self.assertEqual((kind, b"".join(chunks())), (GGML_BF16, raw))
