#!/usr/bin/env python3
"""Independent PyTorch oracle for the Wan2.2 VAE encoder used by Vidu-S3."""

import argparse
import importlib.util
import json
import sys
import types
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file


def load_official_module(root: Path):
    for name, path in (("ds", root), ("ds.models", root / "models")):
        module = types.ModuleType(name)
        module.__path__ = [str(path)]
        sys.modules[name] = module
    spec = importlib.util.spec_from_file_location(
        "ds.models.wan_video_vae", root / "models" / "wan_video_vae.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def fixed_frames() -> torch.Tensor:
    values = []
    for frame in range(13):
        rows = []
        for y in range(16):
            row = []
            for x in range(16):
                row.append(
                    [
                        (x * 13 + y * 7 + frame * 11) % 256,
                        (x * 5 + y * 17 + frame * 3) % 256,
                        (x * 23 + y * 2 + frame * 19) % 256,
                    ]
                )
            rows.append(row)
        values.append(rows)
    frames = torch.tensor(values, dtype=torch.float32) / 127.5 - 1.0
    return frames.permute(3, 0, 1, 2)


def metrics(actual: np.ndarray, expected: np.ndarray) -> dict:
    actual = actual.astype(np.float64)
    expected = expected.astype(np.float64)
    diff = actual - expected
    denom = max(float(np.linalg.norm(expected)), 1e-12)
    return {
        "max_abs": float(np.max(np.abs(diff))),
        "rmse": float(np.sqrt(np.mean(diff**2))),
        "rel_rmse": float(np.linalg.norm(diff) / denom),
        "cosine": float(np.dot(actual, expected) / max(np.linalg.norm(actual) * denom, 1e-12)),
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
    vae = load_official_module(args.diff_synth).WanVideoVAE38()
    vae = vae.to(dtype=torch.float32).eval()
    state = {
        f"model.{name}": tensor.float()
        for name, tensor in load_file(str(args.model / "vae.safetensors")).items()
        if not name.startswith("model_ema.")
    }
    vae.load_state_dict(state, strict=True)
    with torch.no_grad():
        latent = vae.encode([fixed_frames()], device="cpu")
    expected = latent.reshape(-1).numpy().astype(np.float32)
    if args.out:
        expected.astype("<f4").tofile(args.out)
    actual = np.fromfile(args.rust, dtype="<f4")
    assert actual.shape == expected.shape, (actual.shape, expected.shape)
    print(json.dumps({"vs_rust": metrics(actual, expected)}, indent=2))


if __name__ == "__main__":
    main()
