"""Inventory GGUF files and verify each unquantized matrix against the source."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
from gguf import GGMLQuantizationType, dequantize

from tools.converter.thx02.convert_thx02 import tensor_specs
from tools.converter.utils.gguf import _read_gguf, open_safetensors


def inventory(root, path):
    meta, tensors = _read_gguf(path)
    types = Counter(GGMLQuantizationType(t[0]).name for t in tensors.values())
    with path.open("rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    checked = 0
    max_error = 0.
    if path.stem in {"edgeinstant-bf16", "edgeinstant-f32", "edgeinstant-f16"}:
        source = open_safetensors(root / "model-lm-0.safetensors")
        config = json.loads((root / "config.json").read_bytes())["thinker_config"]
        for spec in tensor_specs(config, include_readout=False):
            if spec.vision or spec.kind != "matrix":
                continue
            entry = source.header["thinker.model." + spec.source]
            assert entry["dtype"] == "BF16"
            shape = tuple(entry["shape"])
            ref = np.memmap(source.path, mode="r", offset=source.data_offset + entry["data_offsets"][0],
                            dtype="<u2", shape=shape)
            kind, dims, length, offset = tensors[spec.name]
            assert shape == tuple(reversed(dims))
            raw = np.memmap(path, mode="r", offset=offset, dtype=np.uint8, shape=(shape[0], length // shape[0]))
            for i in range(0, shape[0], 1024):
                expected = (ref[i:i+1024].astype("<u4") << 16).view("<f4")
                x = dequantize(raw[i:i+1024], GGMLQuantizationType(kind))
                delta = float(np.max(np.abs(x - expected)))
                max_error = max(max_error, delta)
                if not np.allclose(x, expected, rtol=5e-4, atol=3e-8):
                    raise ValueError(f"{spec.name} row {i}: unexpected float error {delta}")
            checked += 1
    return dict(name=path.name, bytes=path.stat().st_size, sha256=sha, types=types,
                arch=meta["general.architecture"], revision=meta["edgeinstant.revision"],
                checked_float_matrices=checked, matrix_max_abs=max_error)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("gguf", nargs="+", type=Path)
    args = parser.parse_args()
    for model in args.gguf:
        print(json.dumps(inventory(args.root, model)), flush=True)
