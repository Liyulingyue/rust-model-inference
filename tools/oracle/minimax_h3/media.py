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


def write_wav(path, audio, rate=32000):
    with wave.open(str(path), "wb") as stream:
        stream.setnchannels(audio.shape[0])
        stream.setsampwidth(2)
        stream.setframerate(rate)
        stream.writeframes((audio.T.numpy() * 32768).astype("<i2").tobytes())


def write_video(path, frames, rate, soundtrack=None):
    audio_input = ["-i", str(soundtrack)] if soundtrack else []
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
            f"{frames.shape[2]}x{frames.shape[1]}",
            "-r",
            rate,
            "-i",
            "pipe:0",
            *audio_input,
            "-c:v",
            "ffv1",
            "-pix_fmt",
            "bgr0",
            "-c:a",
            "copy",
            str(path),
        ],
        input=frames.tobytes(),
        check=True,
    )


def resampling(out):
    from diffusers.modular_pipelines.minimax_h3.before_encoder import MiniMaxH3Ref2VASetupStep

    for rate, channels in [(16000, 1), (22050, 1), (44100, 2), (48000, 2)]:
        t = torch.arange(rate // 5 + 37)
        pcm = torch.stack(((t * 521 % 12000) - 6000, (t * 997 % 7200) - 3600))[:channels].float() / 32768
        write_wav(out / f"ref-{rate}.wav", pcm, rate)
        stereo = MiniMaxH3Ref2VASetupStep._normalize_audio_condition(pcm, rate, 32000, 22 / 24)
        stereo.T.numpy().astype("<f4").tofile(out / f"ref-{rate}.f32")

    # Each lossless frame encodes its source ordinal. A millisecond Matroska
    # time base rounds some 48 fps timestamps across a 24 fps half-frame.
    for name, rate, fps in [("48", "48", 48), ("ntsc", "30000/1001", 30000 / 1001), ("12", "12", 12)]:
        frames = np.broadcast_to(np.arange(61, dtype=np.uint8)[:, None, None, None], (61, 32, 32, 3))
        write_video(out / f"rate-{name}.mkv", frames, rate)
        normalized = MiniMaxH3Ref2VASetupStep._normalize_video_condition(
            frames, fps, 39, 32, 32, 768 * 1344, 24
        )
        normalized[:, 0, 0, 0].tofile(out / f"rate-{name}.indices")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resampling", action="store_true")
    args = parser.parse_args()
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    if args.resampling:
        resampling(out)
    audio, video, picture = references()
    picture.image.save(out / "reference.png")
    write_wav(out / "audio.wav", audio.audio)
    write_wav(out / "soundtrack.wav", video.audio)
    write_video(out / "clip.mkv", video.frames, "24", out / "soundtrack.wav")


if __name__ == "__main__":
    main()
