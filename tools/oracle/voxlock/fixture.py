#!/usr/bin/env python3
"""Generate deterministic 16 kHz mono PCM16 fixtures for VoxLock parity."""

import argparse
import math
import random
import struct
import wave
from pathlib import Path

SR = 16_000


def tone(
    freq: float,
    amp: float,
    seconds: float,
    mod_hz: float,
    noise_amp: float,
    rng: random.Random,
) -> list[float]:
    out = []
    for i in range(int(seconds * SR)):
        t = i / SR
        env = 0.65 + 0.35 * math.sin(2.0 * math.pi * mod_hz * t)
        out.append(
            amp * env * math.sin(2.0 * math.pi * freq * t)
            + noise_amp * (2.0 * rng.random() - 1.0)
        )
    return out


def mix(a: list[float], b: list[float]) -> list[float]:
    return [x + y for x, y in zip(a, b)]


def write_pcm16(path: Path, samples: list[float]) -> None:
    pcm = bytearray()
    for sample in samples:
        value = max(-32768, min(32767, round(sample * 32767.0)))
        pcm.extend(struct.pack("<h", value))
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(SR)
        wav.writeframes(pcm)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", required=True, type=Path)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(42)
    enroll = mix(
        tone(180.0, 0.35, 3.0, 0.5, 0.02, rng),
        tone(540.0, 0.18, 3.0, 0.8, 0.02, rng),
    )
    call = mix(
        tone(220.0, 0.28, 3.0, 0.7, 0.03, rng),
        tone(310.0, 0.18, 3.0, 1.1, 0.03, rng),
    )
    full = enroll + enroll + call

    write_pcm16(args.out_dir / "enroll.wav", enroll)
    write_pcm16(args.out_dir / "mix.wav", call)
    write_pcm16(args.out_dir / "full.wav", full)


if __name__ == "__main__":
    main()
