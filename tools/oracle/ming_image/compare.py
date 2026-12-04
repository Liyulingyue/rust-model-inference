#!/usr/bin/env python3
"""Check official Ming Image sidecars and RGBA PNG against a Rust trace."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image


TEXT = (0.999, 0.05)
DIT = {"f32": (0.9995, 0.03), "bf16": (0.997, 0.08)}
VAE = (0.997, 0.08)
NOISE_SIGMA_MAX_ABS = 1e-6
PIXEL_MAE = 6.0
PIXEL_CHANNEL_MAE = 10.0
TEXT_OUTPUT_NAMES = ("text_direct", "text_connector_in", "text_connector_hidden", "text_connector")
DIT_NAMES = (
    "dit_time", "dit_image_embed", "dit_caption_embed",
    "dit_noise_refiner.0", "dit_noise_refiner.1", "dit_context_refiner.0", "dit_context_refiner.1",
    *(f"dit_layer.{layer}" for layer in range(30)), "dit_final_patches", "dit_velocity",
)


def load(directory, name, kind):
    shape = tuple(map(int, (directory / f"{name}.shape").read_text().split()))
    path = directory / f"{name}.{kind}"
    values = math.prod(shape)
    if not shape or any(dimension <= 0 for dimension in shape) or path.stat().st_size != 4 * values:
        raise ValueError(f"Invalid shape or byte count: {path} has shape {shape}")
    return shape, np.memmap(path, dtype={"u32": "<u4", "f32": "<f4"}[kind], mode="r")


def check(reference, actual, name, *, kind="f32", exact=False, max_abs=None, limits=None, actual_name=None):
    expected_shape, expected = load(reference, name, kind)
    actual_shape, observed = load(actual, actual_name or name, kind)
    if expected_shape != actual_shape:
        raise ValueError(f"{name} shape differs: {actual_shape} vs {expected_shape}")
    row = {"name": name, "shape": expected_shape}
    if exact:
        mismatch_count = int(np.count_nonzero(expected != observed))
        return dict(row, mismatch_count=mismatch_count, passed=mismatch_count == 0)

    ref2 = obs2 = err2 = dot = peak = 0.0
    chunk = 1 << 20
    for start in range(0, expected.size, chunk):
        a = expected[start:start + chunk].astype(np.float64)
        b = observed[start:start + chunk].astype(np.float64)
        if not (np.isfinite(a).all() and np.isfinite(b).all()):
            raise ValueError(f"{name} contains NaN or infinity")
        error = b - a
        ref2 += np.sum(a * a)
        obs2 += np.sum(b * b)
        err2 += np.sum(error * error)
        dot += np.sum(a * b)
        peak = max(peak, np.max(np.abs(error)))
    cosine = float(dot / math.sqrt(ref2 * obs2)) if ref2 and obs2 else float(ref2 == obs2)
    cosine = min(1.0, max(-1.0, cosine))
    relative = math.sqrt(err2 / ref2) if ref2 else (None if err2 else 0.0)
    row.update(cosine=cosine, relative_rmse=relative, rmse=math.sqrt(err2 / expected.size), max_abs=float(peak))
    if limits is not None:
        min_cosine, max_relative_rmse = limits
        row.update(min_cosine=min_cosine, max_relative_rmse=max_relative_rmse)
        row["passed"] = relative is not None and relative <= max_relative_rmse and cosine >= min_cosine
    else:
        row.update(max_abs_limit=max_abs, passed=bool(peak <= max_abs))
    return row


def check_image(reference, actual):
    with Image.open(reference) as a, Image.open(actual) as b:
        if a.mode != "RGBA" or b.mode != "RGBA" or a.size != b.size:
            raise ValueError(f"Expected matching RGBA images: {a.mode} {a.size} vs {b.mode} {b.size}")
        error = np.abs(np.asarray(a, dtype=np.int16) - np.asarray(b, dtype=np.int16))
    channels = error.mean(axis=(0, 1)).tolist()
    mae = sum(channels) / len(channels)
    return {
        "name": "output.png", "shape": error.shape, "mae": mae, "channel_mae_rgba": channels,
        "max_abs": int(error.max()), "max_mae": PIXEL_MAE, "max_channel_mae": PIXEL_CHANNEL_MAE,
        "passed": mae <= PIXEL_MAE and max(channels) <= PIXEL_CHANNEL_MAE,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--actual", required=True, type=Path)
    parser.add_argument("--text", type=Path, help="Official text stage directory")
    parser.add_argument("--diffusion", type=Path, help="Official diffusion stage directory")
    parser.add_argument("--image", type=Path, help="Rust PNG, defaults to output.png in the Rust trace directory")
    parser.add_argument("--dit", action="store_true", help="Compare final-step DiT checkpoints in addition to latent trajectory")
    parser.add_argument("--all-text-layers", action="store_true", help="Compare every Bailing text layer")
    args = parser.parse_args()
    if not (args.text or args.diffusion) or ((args.dit or args.image) and not args.diffusion):
        parser.error("Pass --text and/or --diffusion. --dit and --image require --diffusion.")
    if args.all_text_layers and not args.text:
        parser.error("--all-text-layers requires --text.")
    rows = []
    if args.text:
        rows.append(check(args.text, args.actual, "text_token_ids", kind="u32", exact=True))
        rows.append(check(args.text, args.actual, "text_position_ids", exact=True))
        layers = range(1, 21) if args.all_text_layers else (1, 2, 5, 12, 20)
        names = ("text_mllm_embeddings", *(f"text_mllm_h{layer}" for layer in layers), *TEXT_OUTPUT_NAMES)
        rows.extend(check(args.text, args.actual, name, limits=TEXT) for name in names)
        if (args.text / "text_reference_embeddings.shape").is_file():
            rows.append(check(args.text, args.actual, "text_reference_embeddings",
                              actual_name="vision_embeddings", limits=TEXT))
    if args.diffusion:
        manifest = json.loads((args.diffusion / "diffusion.json").read_text())
        dit_limits = DIT[manifest["dtype"]]
        rows.extend(check(args.diffusion, args.actual, name, max_abs=NOISE_SIGMA_MAX_ABS)
                    for name in ("initial_noise", "sigmas"))
        if (args.diffusion / "reference_pixels.shape").is_file():
            rows.extend(check(args.diffusion, args.actual, name, limits=VAE)
                        for name in ("reference_pixels", "vae.encoder.mean"))
        if args.dit:
            rows.extend(check(args.diffusion, args.actual, name, limits=dit_limits) for name in DIT_NAMES)
        rows.extend(check(args.diffusion, args.actual, f"latent_{step}", limits=dit_limits)
                    for step in range(manifest["steps"]))
        rows.extend(check(args.diffusion, args.actual, name, limits=VAE)
                    for name in ("vae.decoder.post_quant", "vae.decoder.output"))
        rows.append(check_image(args.diffusion / "output.png", args.image or args.actual / "output.png"))
    passed = all(row["passed"] for row in rows)
    print(json.dumps({"passed": passed, "checkpoints": rows}, indent=2, allow_nan=False))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
