"""Convert the pinned ModelScope Fish DAC locally; never unpickle in the server.

Run from the repository root with Python 3.11+, torch, numpy and safetensors:
  .venv/bin/python -m tools.oracle.drama3.convert_codec models/drama-3
  .venv/bin/python -m tools.oracle.drama3.convert_codec models/drama-3 \
    --format q8_0 --out-dir models/drama-3-q8

To run the official model in a separate process (PyTorch 2.8.0):
  .venv/bin/python -m pip install --target .venv/dac-extra --no-deps \
    descript-audio-codec==1.0.0 einops==0.8.2
  PYTHONPATH=.venv/dac-extra .venv/bin/python -B -m tools.oracle.drama3.convert_codec \
    models/drama-3 --fish-speech target/drama3/fish-speech --oracle target/drama3/dac.json
  PYTHONPATH=.venv/dac-extra .venv/bin/python -B -m tools.oracle.drama3.convert_codec \
    models/drama-3 --fish-speech target/drama3/fish-speech \
    --decode-codes target/drama3/tiny/expected.json --oracle target/drama3/tiny-pcm.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch

from tools.converter.arktts.convert_arktts import FORMATS, encode_tensor, materialize_codec
from tools.converter.utils.gguf import GGML_F32, GgufWriter, gguf_dims
from tools.converter.utils.quantize_gguf import FILE_TYPES

SOURCE_SHA = "74fc41c5a7151c6f350af8bd7e5d6e3accfcc7f3dfbfac23afd35af07052bb2f"
SOURCE_KEY = "drama3_codec.source_sha256"


def checkpoint(path):
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != SOURCE_SHA:
        raise ValueError(f"expected ModelScope fishaudio/drama-3 codec.pth SHA256 {SOURCE_SHA}, got {actual}")
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    return state.get("state_dict", state)


def export(weights, output, precision):
    if len(weights) != 455:
        raise ValueError(f"expected 455 materialized Fish DAC tensors, got {len(weights)}")
    if precision == "safetensors":
        from safetensors.torch import save_file

        source_id = torch.from_numpy(np.frombuffer(bytes.fromhex(SOURCE_SHA), dtype="<i8").copy())
        save_file({**weights, SOURCE_KEY: source_id}, output)
        return
    writer = GgufWriter(output)
    writer.add_meta("general.architecture", "drama3_codec")
    writer.add_meta("general.file_type", FILE_TYPES[precision])
    writer.add_meta(SOURCE_KEY, SOURCE_SHA)
    for name, value in sorted(weights.items()):
        dims = gguf_dims(tuple(value.shape))
        # Only aligned transformer matrices are quantized. Convs, embeddings
        # and resampling projections keep their source F32 representation.
        kind, payload = encode_tensor(name, value.numpy().tobytes(), GGML_F32, dims, precision)
        writer.add_tensor(name, kind, dims, payload)
    writer.write()


def convert(state, directory, precision):
    directory.mkdir(parents=True, exist_ok=True)
    output = directory / ("codec.safetensors" if precision == "safetensors" else "codec.gguf")
    if any((directory / name).exists() for name in ("codec.safetensors", "codec.gguf")):
        raise FileExistsError(f"{directory} already has a converted codec; choose another --out-dir")
    # Both published weight_norm layouts need folding. The masks and BF16
    # rotary buffers are reconstructed by the DAC and are not model weights.
    weights = materialize_codec(state)
    with TemporaryDirectory(dir=directory, prefix=".fish-dac-") as work:
        temporary = Path(work) / output.name
        export(weights, temporary, precision)
        os.link(temporary, output)
    print(f"{output}: {len(weights)} tensors, {output.stat().st_size} bytes", flush=True)


def official_modules(root):
    """Load Fish and Descript computation directly, without audio-file dependencies.

    Use a dedicated process. Only the two non-computational base classes and the
    unused audio-file type are replaced. All operators (including Snake1d,
    vector quantization, and weight norm) run from upstream modules.
    """
    import importlib.metadata
    import importlib.util
    import sys
    from types import ModuleType

    package = importlib.metadata.distribution("descript-audio-codec").locate_file("dac")
    for name, path in (("dac", package), ("dac.nn", package / "nn")):
        module = ModuleType(name)
        module.__path__ = [str(path)]
        sys.modules[name] = module
    for name in ("audiotools", "audiotools.ml", "dac.model", "dac.model.base"):
        sys.modules[name] = ModuleType(name)
    sys.modules["audiotools"].AudioSignal = object
    sys.modules["audiotools.ml"].BaseModel = torch.nn.Module
    # The mixin only supplies DAC.delay metadata, unused by encode/from_indices.
    sys.modules["dac.model.base"].CodecMixin = type("CodecMixin", (), {"get_delay": lambda self: 0})

    def load(name, sha):
        path = root / "fish_speech" / "models" / "dac" / (name + ".py")
        if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
            raise ValueError(f"expected fish-speech commit 0f8a12e8a651062fdee9c33a894bdccd3a8513f1: {path}")
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        return module

    return (
        load("modded_dac", "a08407421ee85d8af28377d6a14d989b5a17a985c9719f8b5701cd0a845840c0"),
        load("rvq", "a4d38e529846473c712dd1b2f5eaa889eb0233fd56228799c168060f335c0246"),
    )


def official_model(root, state, positions):
    from functools import partial

    fish, rvq = official_modules(root)
    # fish_speech/configs/modded_dac_vq.yaml. Construct on meta to avoid
    # allocating three 32768² causal masks and a second copy of the weights.
    with torch.device("meta"):
        def transformer():
            return fish.WindowLimitedTransformer(
                fish.ModelArgs(n_layer=8, n_head=16, dim=1024, intermediate_size=3072),
                input_dim=1024, window_size=128, causal=True,
            )

        quantizer = rvq.DownsampleResidualVectorQuantize(
            input_dim=1024, n_codebooks=9, codebook_size=1024, codebook_dim=8,
            semantic_codebook_size=4096, downsample_factor=(2, 2),
            pre_module=transformer(), post_module=transformer(),
        )
        model = fish.DAC(
            sample_rate=44100, encoder_dim=64, encoder_rates=[2, 4, 8, 8],
            decoder_dim=1536, decoder_rates=[8, 8, 4, 2],
            encoder_transformer_layers=[0, 0, 0, 4], decoder_transformer_layers=[4, 0, 0, 0],
            transformer_general_config=partial(fish.ModelArgs, block_size=8192),
            quantizer=quantizer,
        )
    parameters = {k: v for k, v in state.items() if not k.endswith(("freqs_cis", "causal_mask"))}
    model.load_state_dict(parameters, assign=True, strict=True)
    for module in model.modules():
        if isinstance(module, fish.WindowLimitedTransformer):
            # Regenerate the non-persistent buffers only for reachable positions.
            module.freqs_cis = fish.precompute_freqs_cis(positions, 64)
            module.causal_mask = torch.ones(positions, positions, dtype=torch.bool).tril()
    return model.eval()


def read_codes(path):
    data = json.loads(path.read_text())
    frames = data["frames"] if isinstance(data, dict) else data
    codes = torch.tensor(frames)
    if (codes.dtype != torch.long or codes.ndim != 2 or codes.shape[1] != 10
            or not 1 <= len(codes) <= 2048 or (codes < 0).any()
            or (codes[:, 0] >= 4096).any() or (codes[:, 1:] >= 1024).any()):
        raise ValueError("expected 1..2048 frames, each [semantic<4096, 9 residuals<1024]")
    return codes.T[None].contiguous()


def oracle(state, root, path, decode_codes):
    torch.manual_seed(42)
    fixture = {}
    if decode_codes:
        codes = read_codes(decode_codes)
        model = official_model(root, state, codes.shape[-1])
    else:
        # Not a frame multiple: exercise the upstream right-padding boundary.
        t = torch.arange(5000, dtype=torch.float32) / 44100
        audio = 0.12 * (2 * torch.pi * 440 * t).sin() + 0.04 * (2 * torch.pi * 660 * t).sin()
        model = official_model(root, state, 128)
        codes, lengths = model.encode(audio[None])
        assert lengths.item() == 3 and codes.shape == (1, 10, 3)
        fixture["input"] = audio.tolist()
    start = perf_counter()
    waveform = model.from_indices(codes.clone()).flatten()
    print(f"Fish DAC stage=codec_decode frames={codes.shape[-1]} elapsed_s={perf_counter()-start:.6f}")
    assert waveform.numel() == 2048 * codes.shape[-1] and torch.isfinite(waveform).all()
    fixture["codes"] = codes[0].T.tolist()
    fixture["waveform"] = waveform.tolist()
    with path.open("x") as out:
        json.dump(fixture, out, allow_nan=False)
    print(f"{path}: {fixture['codes']}, samples={waveform.numel()}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--format", choices=("safetensors", *FORMATS), default="safetensors")
    parser.add_argument("--oracle", type=Path, help="only generate the real-weight parity fixture")
    parser.add_argument("--decode-codes", type=Path, help="decode frame-major code IDs instead of encoding the test tone")
    parser.add_argument("--fish-speech", type=Path, help="pinned fish-speech checkout for --oracle")
    args = parser.parse_args()
    if args.decode_codes and not args.oracle:
        parser.error("--decode-codes requires --oracle")
    if args.oracle and not args.fish_speech:
        parser.error("--oracle requires --fish-speech")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with torch.no_grad():
        state = checkpoint(args.directory / "codec.pth")
        if args.oracle:
            oracle(state, args.fish_speech, args.oracle, args.decode_codes)
        else:
            convert(state, args.out_dir or args.directory, args.format)


if __name__ == "__main__":
    main()
