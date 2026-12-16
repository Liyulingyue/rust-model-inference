"""Deterministic lossless reference files for the mixed Ref2VA diagnostic."""

import argparse
import subprocess
import wave
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from diffusers.modular_pipelines.minimax_h3.references import (
    MiniMaxH3AudioReference,
    MiniMaxH3ImageReference,
    MiniMaxH3VideoReference,
)


def references():
    def stereo(n):
        t = torch.arange(n)
        return torch.stack(((t * 521 % 12000) - 6000, (t * 997 % 7200) - 3600)).float() / 32768.0

    video = (np.arange(25 * 32 * 64 * 3) % 251).astype(np.uint8).reshape(25, 32, 64, 3)
    return [
        MiniMaxH3AudioReference(audio=stereo(2401), sample_rate=32000),
        MiniMaxH3VideoReference(frames=video, fps=24, audio=stereo(1601), sample_rate=32000),
        MiniMaxH3ImageReference(image=Image.new("RGB", (32, 32), (56, 103, 187))),
    ]


def write_wav(path, audio):
    with wave.open(str(path), "wb") as stream:
        stream.setnchannels(2)
        stream.setsampwidth(2)
        stream.setframerate(32000)
        stream.writeframes((audio.T.numpy() * 32768).astype("<i2").tobytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    audio, video, picture = references()
    picture.image.save(out / "reference.png")
    write_wav(out / "audio.wav", audio.audio)
    write_wav(out / "soundtrack.wav", video.audio)
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            "64x32",
            "-r",
            "24",
            "-i",
            "pipe:0",
            "-i",
            str(out / "soundtrack.wav"),
            "-c:v",
            "ffv1",
            "-pix_fmt",
            "bgr0",
            "-c:a",
            "copy",
            str(out / "clip.mkv"),
        ],
        input=video.frames.tobytes(),
        check=True,
    )


if __name__ == "__main__":
    main()
