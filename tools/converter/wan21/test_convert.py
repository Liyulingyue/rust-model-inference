import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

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
from tools.converter.wan21 import convert_wan21
from tools.converter.wan21.convert_wan21 import (
    CONTRACT,
    TOKENIZER_FILE,
    check_inventory,
    encode_tensor,
    metadata_for,
    target_type,
    validate_bundle,
)


class Wan21ConverterTests(unittest.TestCase):
    def test_full_contract_matches_rust_matrix_and_file_types(self):
        # Independent of the converter tables. Follow matrix_type and format_type
        # in src/models/diffusion/wan21/weights.rs for every stored shape.
        formats = {
            'f32': (1, 0, 0), 'f16': (1, 1, 1), 'bf16': (1, 30, 32),
            'q8_0': (32, 8, 7), 'q4_0': (32, 2, 2), 'q4_1': (32, 3, 3),
            'q4_k': (256, 12, 14), 'q5_k': (256, 13, 16), 'q6_k': (256, 14, 18),
        }
        self.assertCountEqual(CONTRACT['formats'], formats)
        for fmt, (block, kind, file_type) in formats.items():
            self.assertEqual(metadata_for(fmt, '{}')['general.file_type'].value, file_type)
            for component, schema in CONTRACT['schemas'].items():
                for name, spec in schema['tensors'].items():
                    key = f'{component}.{name}'
                    shape = spec.get('storage_shape', spec['shape'])
                    packed = (len(shape) == 2 and component != 'vae'
                              and '.pos_embedding.' not in name and shape[-1] % block == 0)
                    self.assertEqual(target_type(key, shape[::-1], fmt), kind if packed else 0,
                                     (fmt, key))

    def test_readback_rejects_bad_directory_before_publish(self):
        name = 'dit.patch_embedding.weight'
        spec = {'shape': [3, 8, 1, 2, 2], 'storage_shape': [3, 32]}
        schemas = {'dit': {'tensors': {'patch_embedding.weight': spec}}}
        tokenizer = {'sha256': hashlib.sha256(b'{}').hexdigest()}

        def write(path, shape=(3, 32), fmt='q8_0', extra=False, text='{}'):
            writer = GgufWriter(path)
            for key, value in metadata_for('q8_0', text).items():
                writer.add_meta(key, value)
            if shape:
                encode_tensor(writer, name, torch.ones(shape), fmt, None)
            if extra:
                encode_tensor(writer, 'dit.extra', torch.zeros(1), fmt, None)
            writer.write()

        with TemporaryDirectory() as temp, patch.dict(CONTRACT, schemas=schemas), \
                patch.dict(CONTRACT['source']['files'], {TOKENIZER_FILE: tokenizer}):
            path = Path(temp) / 'model.gguf'
            write(path)
            validate_bundle(path, 'q8_0')
            for reason, changes in [
                ('missing GGUF tensor', {'shape': None}),
                ('unexpected GGUF tensors', {'extra': True}),
                ('type and dims', {'shape': (2, 32)}),
                ('type and dims', {'fmt': 'f32'}),
                ('tokenizer', {'text': 'wrong'}),
            ]:
                with self.subTest(changes=changes):
                    path.unlink()
                    write(path, **changes)
                    with self.assertRaisesRegex(ValueError, reason):
                        validate_bundle(path, 'q8_0')
            path.unlink()
            with patch.object(convert_wan21, 'verify_sources'), \
                    patch.object(convert_wan21, 'write_bundle',
                                 side_effect=lambda _, p, fmt: write(p, fmt='f32')), \
                    self.assertRaisesRegex(ValueError, 'type and dims'):
                convert_wan21.convert(path.parent, path, 'q8_0')
            self.assertEqual(list(path.parent.iterdir()), [])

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
