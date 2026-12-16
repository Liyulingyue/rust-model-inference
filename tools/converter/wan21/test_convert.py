from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from tools.converter.utils.gguf import (
    GGML_BF16,
    GGML_F32,
    GGML_Q8_0,
    GgufWriter,
    read_gguf_directory,
    read_gguf_tensor_bytes,
)
from tools.converter.wan21.convert_wan21 import (
    CONTRACT,
    check_inventory,
    encode_tensor,
    metadata_for,
    target_type,
)


class Wan21ConverterTests(unittest.TestCase):
    def test_layout_and_format_policy(self):
        patch = CONTRACT['schemas']['dit']['tensors']['patch_embedding.weight']
        self.assertEqual(patch['storage_shape'], [1536, 64])
        self.assertEqual(target_type('dit.patch_embedding.weight', (64, 1536), 'q8_0'), GGML_Q8_0)
        self.assertEqual(target_type('dit.patch_embedding.weight', (64, 1536), 'q4_k'), GGML_F32)
        self.assertEqual(
            target_type('text.blocks.0.pos_embedding.embedding.weight', (64, 32), 'q8_0'),
            GGML_F32,
        )
        self.assertEqual(target_type('vae.conv2.weight', (32, 16), 'q8_0'), GGML_F32)

    def test_rejects_changed_inventory(self):
        schema = {'tensors': {'weight': {'shape': [2, 32], 'dtype': 'F32'}}}
        with self.assertRaisesRegex(ValueError, 'inventory'):
            check_inventory('test', {}, schema)
        with self.assertRaisesRegex(ValueError, 'shape/type'):
            check_inventory('test', {'weight': torch.zeros(2, 31)}, schema)
        with self.assertRaisesRegex(ValueError, 'shape/type'):
            check_inventory('test', {'weight': torch.zeros(2, 32, dtype=torch.bfloat16)}, schema)

    def test_gguf_chunk_export(self):
        with TemporaryDirectory() as temp:
            output = Path(temp) / 'model.gguf'
            writer = GgufWriter(output)
            for key, value in metadata_for('q8_0', '{}').items():
                writer.add_meta(key, value)
            encode_tensor(writer, 'dit.patch_embedding.weight', torch.ones(3, 32), 'q8_0', None)
            encode_tensor(writer, 'vae.conv2.bias', torch.zeros(3), 'q8_0', None)
            writer.write()
            metadata, tensors = read_gguf_directory(output)
            self.assertEqual(metadata['general.architecture'], 'wan21')
            self.assertEqual(metadata['general.file_type'], 7)
            self.assertEqual(metadata['wan21.tokenizer_json'], '{}')
            self.assertEqual(tensors['dit.patch_embedding.weight'][:2], (GGML_Q8_0, (32, 3)))
            self.assertEqual(tensors['vae.conv2.bias'][:2], (GGML_F32, (3,)))

    def test_every_matrix_format_writes_a_loadable_payload(self):
        value = torch.linspace(-1, 1, 512).reshape(2, 256)
        expected = {
            'f32': (0, 2048),
            'f16': (1, 1024),
            'bf16': (30, 1024),
            'q8_0': (8, 544),
            'q4_0': (2, 288),
            'q4_1': (3, 320),
            'q4_k': (12, 288),
            'q5_k': (13, 352),
            'q6_k': (14, 420),
        }
        name = 'dit.test.weight'
        with TemporaryDirectory() as temp:
            for fmt in CONTRACT['formats']:
                with self.subTest(fmt=fmt):
                    path = Path(temp) / f'{fmt}.gguf'
                    writer = GgufWriter(path)
                    encode_tensor(writer, name, value, fmt, None)
                    writer.write()
                    _, tensors = read_gguf_directory(path)
                    kind, length = expected[fmt]
                    self.assertEqual(tensors[name][:2], (kind, (256, 2)))
                    self.assertEqual(len(read_gguf_tensor_bytes(path, name)), length)

    def test_bf16_source_round_trips_without_changing_bits(self):
        name = 'text.token_embedding.weight'
        value = torch.tensor([[1.0, -0.5], [0.0, -0.0]], dtype=torch.bfloat16)
        with TemporaryDirectory() as temp:
            output = Path(temp) / 'bf16.gguf'
            writer = GgufWriter(output)
            encode_tensor(writer, name, value, 'bf16', None)
            writer.write()
            _, tensors = read_gguf_directory(output)
            self.assertEqual(tensors[name][0], GGML_BF16)
            actual = np.frombuffer(read_gguf_tensor_bytes(output, name), dtype='<u2')
            self.assertEqual(list(actual), [0x3f80, 0xbf00, 0, 0x8000])


if __name__ == '__main__':
    unittest.main()
