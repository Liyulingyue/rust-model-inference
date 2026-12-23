"""Convert the pinned Wan2.1-T2V-1.3B checkpoint to a native GGUF bundle."""

from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
import hashlib
import json
import math
import multiprocessing
import os
from pathlib import Path
import tempfile

import numpy as np
import torch
from safetensors import safe_open

from tools.converter.utils.gguf import (
    GGML_BF16,
    GGML_F32,
    GgufWriter,
    _tensor_nbytes,
    gguf_dims,
    model_metadata_value,
    read_gguf_directory,
)
from tools.converter.utils.quantize_gguf import BLOCK_FORMATS, FILE_TYPES, quantize_tensor

CONTRACT_PATH = Path(__file__).resolve().parents[3] / 'src/models/diffusion/wan21/contract.json'
CONTRACT_BYTES = CONTRACT_PATH.read_bytes()
CONTRACT = json.loads(CONTRACT_BYTES)
CONTRACT_SHA256 = hashlib.sha256(CONTRACT_BYTES).hexdigest()
TOKENIZER_FILE = 'google/umt5-xxl/tokenizer.json'
K_FORMATS = {'q4_k', 'q5_k', 'q6_k'}
SOURCE_TYPES = {torch.float32: 'F32', torch.bfloat16: 'BF16'}


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def verify_sources(directory):
    for relative_path, expected in CONTRACT['source']['files'].items():
        path = directory / relative_path
        if path.stat().st_size != expected['size'] or sha256(path) != expected['sha256']:
            raise ValueError(f'source size or SHA256 mismatch: {path}')


def check_inventory(component, state, schema):
    expected = schema['tensors']
    if state.keys() != expected.keys():
        missing = sorted(expected.keys() - state.keys())
        extra = sorted(state.keys() - expected.keys())
        raise ValueError(f'{component} tensor inventory mismatch: missing={missing}, extra={extra}')
    for name, tensor in state.items():
        spec = expected[name]
        if list(tensor.shape) != spec['shape'] or SOURCE_TYPES.get(tensor.dtype) != spec['dtype']:
            raise ValueError(f'{component}.{name}: source shape/type mismatch')


def target_type(name, dims, fmt):
    if fmt == 'f32' or len(dims) != 2 or name.startswith('vae.') or '.pos_embedding.' in name:
        return GGML_F32
    block, ggml_type = BLOCK_FORMATS[fmt]
    return ggml_type if dims[0] % block == 0 else GGML_F32


def encode_tensor(writer, name, value, fmt, pool):
    dims = gguf_dims(value.shape)
    target = target_type(name, dims, fmt)
    rows_per_chunk = max(1, 16 * 1024 * 1024 // (4 * math.prod(value.shape[1:])))

    def chunks():
        pending = deque()
        for start in range(0, value.shape[0], rows_per_chunk):
            rows = value[start:start + rows_per_chunk]
            if target == GGML_BF16 and rows.dtype == torch.bfloat16:
                yield np.ascontiguousarray(rows.view(torch.int16).numpy(), dtype='<i2').tobytes()
                continue
            raw = np.ascontiguousarray(rows.float().numpy(), dtype='<f4').tobytes()
            if target == GGML_F32:
                yield raw
                continue
            args = (name, raw, GGML_F32, (dims[0], len(rows)), fmt)
            if pool is None:
                yield quantize_tensor(*args)[1]
            else:
                pending.append(pool.submit(quantize_tensor, *args))
                if len(pending) >= 2 * min(8, os.cpu_count() or 1):
                    yield pending.popleft().result()[1]
        for future in pending:
            yield future.result()[1]

    writer.add_tensor_chunks(name, target, dims, _tensor_nbytes(target, dims), chunks)


def metadata_for(fmt, tokenizer):
    return {
        'general.architecture': 'wan21',
        'general.name': 'Wan2.1-T2V-1.3B',
        'general.file_type': model_metadata_value(FILE_TYPES[fmt]),
        'wan21.storage_format': fmt,
        'wan21.source_revision': CONTRACT['source']['revision'],
        'wan21.oracle_commit': CONTRACT['oracle']['commit'],
        'wan21.contract_sha256': CONTRACT_SHA256,
        'wan21.tokenizer_json': tokenizer,
    }


def write_bundle(model_dir, output, fmt):
    writer = GgufWriter(output)
    tokenizer = (model_dir / TOKENIZER_FILE).read_bytes().decode('utf-8')
    for key, value in metadata_for(fmt, tokenizer).items():
        writer.add_meta(key, value)
    with ExitStack() as stack:
        pool = None
        if fmt in K_FORMATS:
            pool = stack.enter_context(ProcessPoolExecutor(
                max_workers=min(8, os.cpu_count() or 1),
                mp_context=multiprocessing.get_context('spawn'),
            ))
        for component, schema in CONTRACT['schemas'].items():
            source = model_dir / schema['file']
            if component == 'dit':
                handle = stack.enter_context(safe_open(source, framework='pt', device='cpu'))
                state = {name: handle.get_tensor(name) for name in handle.keys()}
            else:
                state = torch.load(source, map_location='cpu', mmap=True, weights_only=True)
            if component == 'vae':
                state = {
                    name: tensor for name, tensor in state.items()
                    if name.startswith(('decoder.', 'conv2.'))
                }
            check_inventory(component, state, schema)
            for name, spec in schema['tensors'].items():
                value = state[name]
                if 'storage_shape' in spec:
                    value = value.reshape(spec['storage_shape'])
                encode_tensor(writer, f'{component}.{name}', value, fmt, pool)
        writer.write()


def validate_bundle(path, fmt):
    """Check the staged GGUF against the loader contract before publishing it."""
    metadata, tensors = read_gguf_directory(path)
    for key, expected in {
        'general.architecture': CONTRACT['architecture'],
        'general.file_type': FILE_TYPES[fmt],
        'wan21.storage_format': fmt,
        'wan21.source_revision': CONTRACT['source']['revision'],
        'wan21.oracle_commit': CONTRACT['oracle']['commit'],
        'wan21.contract_sha256': CONTRACT_SHA256,
    }.items():
        if metadata.get(key) != expected:
            raise ValueError(f'invalid or missing GGUF metadata: {key}')
    tokenizer = metadata.get('wan21.tokenizer_json')
    digest = CONTRACT['source']['files'][TOKENIZER_FILE]['sha256']
    if not isinstance(tokenizer, str) or hashlib.sha256(tokenizer.encode()).hexdigest() != digest:
        raise ValueError('GGUF tokenizer SHA-256 mismatch')

    for component, schema in CONTRACT['schemas'].items():
        for name, spec in schema['tensors'].items():
            key = f'{component}.{name}'
            dims = tuple(reversed(spec.get('storage_shape', spec['shape'])))
            expected = (target_type(key, dims, fmt), dims)
            actual = tensors.pop(key, None)
            if actual is None:
                raise ValueError(f'missing GGUF tensor: {key}')
            if actual[:2] != expected:
                raise ValueError(f'{key}: expected GGUF type and dims {expected}, got {actual[:2]}')
    if tensors:
        raise ValueError(f'unexpected GGUF tensors: {sorted(tensors)}')


def convert(model_dir, output, fmt):
    if fmt not in CONTRACT['formats']:
        raise ValueError(f'unsupported format: {fmt}')
    output.parent.mkdir(parents=True, exist_ok=True)
    manifest = output.with_suffix(output.suffix + '.json')
    lock = output.with_name('.' + output.name + '.lock')
    lock.mkdir()
    try:
        for path in (output, manifest):
            if os.path.lexists(path):
                raise FileExistsError(path)
        print(f'Verifying pinned sources in {model_dir}', flush=True)
        verify_sources(model_dir)
        with tempfile.TemporaryDirectory(prefix=f'.{output.name}.', dir=output.parent) as temp:
            temporary = Path(temp) / output.name
            print(f'Writing {fmt} GGUF to {output}', flush=True)
            write_bundle(model_dir, temporary, fmt)
            validate_bundle(temporary, fmt)
            result = {
                'format': fmt,
                'size': temporary.stat().st_size,
                'sha256': sha256(temporary),
                'contract_sha256': CONTRACT_SHA256,
            }
            temporary_manifest = Path(temp) / manifest.name
            temporary_manifest.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
            os.rename(temporary, output)
            try:
                os.rename(temporary_manifest, manifest)
            except OSError:
                output.unlink()
                raise
        print(json.dumps(result), flush=True)
    finally:
        lock.rmdir()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--format', choices=CONTRACT['formats'], default='bf16')
    args = parser.parse_args()
    torch.set_num_threads(2)
    convert(args.model_dir, args.output, args.format)


if __name__ == '__main__':
    main()
