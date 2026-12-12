"""Lossless F32 Timestral export; preserves official tensor names and QKV layout.
Supports all official sizes (5M, 28M, 123M, 209M)."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from tools.converter.utils.gguf import GGML_F32, GgufWriter, gguf_dims, open_safetensors

CONFIG = Path(__file__).resolve().parents[3] / 'src/models/timestral/config.json'

# The **shape** fields: the converter reads them, and the official Timestral
# sizes differ in exactly these, so their values are free.
_SHAPE_FIELDS = ('d_model', 'num_heads', 'mlp_hidden_dim', 'block_schedule',
                 'patch_size', 'quantile_knots')

# The **semantic** fields: the upstream config carries them, the converter
# copies the whole config into the GGUF metadata, and the runtime reads only
# the shape fields (`src/models/timestral/mod.rs`). A checkpoint whose config
# says anything else would be exported with behaviour that differs from its
# own config -- silently, because nothing downstream looks at those fields.
# Each value below is the one the implementation assumes:
#
#   * `use_asinh` -- the runtime always uses `asinh` (`forecast.rs`), never
#     `log1p`, so a checkpoint that says `false` would be exported as `true`;
#   * `rope_theta` -- the runtime hardcodes 10000 (`network.rs`);
#   * `norm_eps` -- the runtime hardcodes 1e-6 (`network.rs`);
#   * `block_size` / `context_length` -- the runtime's defaults are 32 and
#     32768 (`forecast.rs`);
#   * `attn_bias` / `mlp_bias` -- the checkpoint carries no attention or MLP
#     bias tensors (only `representation.patch_proj` has one);
#   * the rest -- `rope_partial_factor`, `time_attn_gate`,
#     `variate_attn_gate`, `minimum_scale`, `stabilize_with_global`,
#     `covariate_enabled`, `split_context_horizon_attn`,
#     `attend_missing_patches`, `quantile_width_factor` -- have no
#     implementation at all, so the validated checkpoint's values are the
#     only ones that mean anything here.
#
# `src/models/timestral/config.json` is the copy of the validated
# checkpoint's config, and the test compares it against these pins, so the
# two cannot drift apart unnoticed.
_IMPLEMENTED = {
    'attn_bias': False,
    'attend_missing_patches': True,
    'block_size': 32,
    'context_length': 32768,
    'covariate_enabled': True,
    'mlp_bias': False,
    'minimum_scale': 1e-06,
    'norm_eps': 1e-06,
    'quantile_width_factor': 3.0,
    'rope_partial_factor': 0.5,
    'rope_theta': 10000.0,
    'split_context_horizon_attn': True,
    'stabilize_with_global': False,
    'time_attn_gate': 'sdpa_sigmoid',
    'use_asinh': True,
    'variate_attn_gate': 'sdpa_sigmoid',
}


def validate_config(config):
    """Validate the Timestral config against what this converter implements.

    The shape fields are free (the official sizes differ in them), the
    semantic ones are pinned to `_IMPLEMENTED`, and a field nobody knows
    about is rejected rather than carried into the GGUF unnoticed.
    """
    for key in _SHAPE_FIELDS:
        if key not in config:
            raise ValueError(f'configuration is missing the field {key}')
    unknown = sorted(set(config) - set(_SHAPE_FIELDS) - set(_IMPLEMENTED))
    if unknown:
        raise ValueError(f'unsupported configuration field(s): {", ".join(unknown)}')
    for key, value in _IMPLEMENTED.items():
        if key in config and config[key] != value:
            raise ValueError(
                f'configuration field {key} is {config[key]!r}, but this converter '
                f'implements {value!r}')
    if config['num_heads'] <= 0:
        raise ValueError('configuration: num_heads must be positive')
    if config['d_model'] % config['num_heads'] != 0:
        raise ValueError('configuration: d_model must be divisible by num_heads')


def tensor_contracts(config):
    validate_config(config)
    d, f, ps = config['d_model'], config['mlp_hidden_dim'], config['patch_size']
    shapes = {'representation.forecast_query': (d,), 'transformer.out_norm.scale': (d,)}
    for prefix, inp, out, bias in [('representation.patch_proj', 2*ps, d, True),
                                   ('head.projection', d, ps*len(config['quantile_knots']), False)]:
        for name, n_in, n_out in [('hidden_layer', inp, 4*d), ('output_layer', 4*d, out),
                                  ('residual_layer', inp, out)]:
            shapes[f'{prefix}.{name}.weight'] = (n_out, n_in)
            if bias:
                shapes[f'{prefix}.{name}.bias'] = (n_out,)
    for i, kind in enumerate(config['block_schedule']):
        p = f'transformer.layers.{i}'
        shapes.update({f'{p}.mlp_norm.scale': (d,), f'{p}.mlp.w12.weight': (2*f, d),
                       f'{p}.mlp.w3.weight': (d, f)})
        for j in range(2 if kind == 'time_variate' else 1):
            shapes[f'{p}.attn_norms.{j}.scale'] = (d,)
            for name, n_out in [('wQKV', 3*d), ('wO', d), ('_gate', d)]:
                shapes[f'{p}.attns.{j}.{name}.weight'] = (n_out, d)
    return shapes


def convert(model_dir, output):
    if output.exists():
        raise FileExistsError(output)
    config = json.loads((model_dir / 'config.json').read_text(encoding="utf-8"))
    shapes = tensor_contracts(config)
    source = open_safetensors(model_dir / 'model.safetensors')
    if set(source.header) - {'__metadata__'} != set(shapes):
        raise ValueError('Timestral tensor names do not match the contract')
    spans = []
    for name, shape in shapes.items():
        info = source.header[name]
        start, end = info['data_offsets']
        if (tuple(info['shape']) != shape or info['dtype'] != 'F32' or start < 0
                or end-start != math.prod(shape)*4 or source.data_offset+end > source.file_size):
            raise ValueError(f'Invalid tensor {name}: {info}')
        spans.append((start, end))
    spans.sort()
    if spans[0][0] != 0 or any(a[1] != b[0] for a, b in zip(spans, spans[1:])) or source.data_offset+spans[-1][1] != source.file_size:
        raise ValueError('Non-contiguous or overlapping safetensors data')
    writer = GgufWriter(output)
    writer.add_meta('general.architecture', 'timestral')
    writer.add_meta('general.name', model_dir.name)
    writer.add_meta('timestral.config', json.dumps(config))
    with source.path.open('rb') as stream:
        writer.add_meta('timestral.source_sha256', hashlib.file_digest(stream, 'sha256').hexdigest())

    def chunks(name):
        start, end = source.header[name]['data_offsets']
        with source.path.open('rb') as stream:
            stream.seek(source.data_offset+start)
            remaining = end-start
            while remaining:
                raw = stream.read(min(remaining, 4*1024*1024))
                if not raw or not np.isfinite(np.frombuffer(raw, dtype='<f4')).all():
                    raise ValueError(f'Truncated or non-finite tensor {name}')
                yield raw
                remaining -= len(raw)

    for name, shape in shapes.items():
        writer.add_tensor_chunks(name, GGML_F32, gguf_dims(shape), math.prod(shape)*4,
                                 lambda name=name: chunks(name))
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix+'.tmp')
    if temporary.exists():
        raise FileExistsError(temporary)
    writer.path = temporary
    try:
        writer.write()
        temporary.rename(output)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    print(output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model_dir', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    convert(args.model_dir, args.output)
