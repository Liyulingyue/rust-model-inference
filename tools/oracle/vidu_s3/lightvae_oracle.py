#!/usr/bin/env python3
"""Independent PyTorch oracle for Vidu-S3's streaming LightVAE decoder.

The official model modules are loaded directly without importing DiffSynth's
top-level package (which pulls in the CUDA/Triton DiT kernels).  The two fixed
streaming chunks mirror the ignored Rust trace test.
"""

import argparse
import importlib.util
import json
import sys
import types
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file


def load_official_modules(root: Path):
    for name, path in (("ds", root), ("ds.models", root / "models")):
        module = types.ModuleType(name)
        module.__path__ = [str(path)]
        sys.modules[name] = module

    def load(name: str, file: Path):
        spec = importlib.util.spec_from_file_location(name, file)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        return module

    load("ds.models.wan_video_vae", root / "models" / "wan_video_vae.py")
    return load(
        "ds.models.vidu_s3_light_vae",
        root / "models" / "vidu_s3_light_vae.py",
    )


def fixed_latent(depth: int) -> torch.Tensor:
    values = torch.tensor(
        [((index * 19 % 101) - 50) / 50.0 for index in range(48 * depth * 2 * 2)],
        dtype=torch.float32,
    )
    return values.reshape(1, 48, depth, 2, 2)


def metrics(actual: np.ndarray, expected: np.ndarray) -> dict:
    actual = actual.astype(np.float64)
    expected = expected.astype(np.float64)
    diff = actual - expected
    return {
        "max_abs": float(np.max(np.abs(diff))),
        "rmse": float(np.sqrt(np.mean(diff**2))),
        "rel_rmse": float(
            np.linalg.norm(diff) / max(np.linalg.norm(expected), 1e-12)
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--rust", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument(
        "--diff-synth",
        type=Path,
        default=Path("/tmp/DiffSynth-Studio/diffsynth"),
    )
    args = parser.parse_args()

    torch.set_num_threads(8)
    light = load_official_modules(args.diff_synth).ViduS3LightVAE()
    light = light.to(dtype=torch.float32).eval()
    state = {
        name.removeprefix("ae.student."): tensor.float()
        for name, tensor in load_file(
            str(args.model / "lightvae_decoder.safetensors")
        ).items()
        if name.startswith("ae.student.")
    }
    light.load_state_dict(state, strict=True)
    with torch.no_grad():
        # Production feeds the 1-frame head and 3-frame first body chunk in a
        # single 4-frame call; the Rust trace splits them to exercise streaming.
        frames = light.decode_streaming_chunk(
            torch.cat((fixed_latent(1), fixed_latent(3)), dim=2)
        ).clamp(-1.0, 1.0)
        pixels = ((frames + 1.0) * 127.5).to(torch.uint8)
    expected = pixels.permute(0, 2, 3, 4, 1).reshape(-1).numpy()
    if args.out:
        expected.tofile(args.out)
    actual = np.fromfile(args.rust, dtype=np.uint8)
    assert actual.shape == expected.shape, (actual.shape, expected.shape)
    print(
        json.dumps(
            {
                "frames": int(pixels.shape[2]),
                "width": int(pixels.shape[4]),
                "height": int(pixels.shape[3]),
                "vs_rust": metrics(actual, expected),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
