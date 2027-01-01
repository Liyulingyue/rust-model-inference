#!/usr/bin/env python3
"""Capture the official VoxCPM2 F32 CPU AudioVAE for the Rust codec test."""

import argparse
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np
import torch


UPSTREAM = "300e4260b509066151d623dc9c0aa922cf82232b"
OUT_MODULE = "voxcpm2_reference_audio_vae"


def load_codec(upstream: Path, checkpoint: Path):
    revision = subprocess.check_output(["git", "-C", upstream, "rev-parse", "HEAD"], text=True).strip()
    if revision != UPSTREAM:
        raise ValueError(f"VoxCPM Oracle checkout must be {UPSTREAM}, got {revision}")
    path = upstream / "src/voxcpm/modules/audiovae/audio_vae_v2.py"
    spec = importlib.util.spec_from_file_location(OUT_MODULE, path)
    if spec is None or spec.loader is None:
        raise ValueError(f"cannot import AudioVAE from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[OUT_MODULE] = module
    spec.loader.exec_module(module)
    config = json.loads((checkpoint / "config.json").read_text(encoding="utf-8"))["audio_vae_config"]
    codec = module.AudioVAE(module.AudioVAEConfig.model_validate(config)).eval().float()
    weights = torch.load(checkpoint / "audiovae.pth", map_location="cpu", weights_only=True)
    codec.load_state_dict(weights.get("state_dict", weights), strict=True)
    return codec


@torch.inference_mode()
def capture(upstream: Path, checkpoint: Path, output: Path, threads: int):
    torch.set_num_threads(threads)
    codec = load_codec(upstream, checkpoint)
    # Five patches exercise both sides of the Rust encoder's chunk boundary.
    time = np.arange(12_800, dtype=np.float64) / 16_000
    tone = 0.18 * np.sin(2 * np.pi * (205 + 35 * time) * time)
    tone += 0.04 * np.sin(2 * np.pi * 815 * time)
    pcm = torch.from_numpy(tone.astype("<f4"))[None, None, :]
    start = perf_counter()
    latents = codec.encode(pcm, 16_000)
    encode_seconds = perf_counter() - start
    start = perf_counter()
    buffered = codec.decode(latents)
    buffered_seconds = perf_counter() - start
    start = perf_counter()
    with codec.streaming_decode() as state:
        streamed = torch.cat([state.decode_chunk(patch) for patch in latents.split(4, dim=-1)], dim=-1)
    streaming_seconds = perf_counter() - start
    assert latents.shape == (1, 64, 20)
    assert streamed.shape == buffered.shape == (1, 1, 38_400)
    output.mkdir(parents=True, exist_ok=True)
    for name, value in (
        ("input-pcm", pcm),
        ("latents", latents.transpose(1, 2)),
        ("buffered", buffered),
        ("streamed", streamed),
    ):
        value.contiguous().numpy().astype("<f4", copy=False).tofile(output / f"{name}.f32")
    report = {
        "oracle": UPSTREAM,
        "torch": torch.__version__,
        "threads": threads,
        "input_samples": int(pcm.numel()),
        "latent_frames": int(latents.shape[-1]),
        "output_samples": int(buffered.numel()),
        "encode_seconds": encode_seconds,
        "buffered_seconds": buffered_seconds,
        "streaming_seconds": streaming_seconds,
    }
    (output / "codec.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    capture(args.upstream, args.checkpoint, args.output, args.threads)


if __name__ == "__main__":
    main()
