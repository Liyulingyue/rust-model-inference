#!/usr/bin/env python3
"""Generate deterministic 16 kHz mono PCM16 WAV fixtures for Search-ASR parity.

The fixture is a fixed four-tone chord plus a low-amplitude deterministic
noise floor. 1.00 s and 1.50 s exercise a whole number of 100-frame chunks;
1.01 s adds one valid mel frame to the second chunk and therefore exercises
the tail-token truncation path.
"""

from __future__ import annotations

import argparse
import math
import struct
import wave
from pathlib import Path

SAMPLE_RATE = 16_000
FADE_SAMPLES = 160  # 10 ms


def sample(index: int, total: int) -> float:
    time = index / SAMPLE_RATE
    value = (
        0.30 * math.sin(2.0 * math.pi * 440.0 * time + 0.20)
        + 0.18 * math.sin(2.0 * math.pi * 1165.0 * time + 0.70)
        + 0.12 * math.sin(2.0 * math.pi * 1373.0 * time + 1.30)
        + 0.04 * math.sin(2.0 * math.pi * 231.0 * time + 2.10)
    )
    state = (index * 1_103_515_245 + 12_345) & 0x7FFF_FFFF
    value += 0.01 * (2.0 * state / 0x7FFF_FFFF - 1.0)
    fade = min(1.0, index / FADE_SAMPLES, (total - 1 - index) / FADE_SAMPLES)
    return max(-1.0, min(1.0, value * fade))


def write_wav(path: Path, seconds: float) -> None:
    total = round(seconds * SAMPLE_RATE)
    samples = [round(sample(index, total) * 32767.0) for index in range(total)]
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(SAMPLE_RATE)
        output.writeframes(struct.pack(f"<{total}h", *samples))
    print(f"{path}: {total} samples")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path("models/Search-ASR"))
    args = parser.parse_args()
    for name, seconds in (
        ("parity-1s.wav", 1.00),
        ("parity-1.01s.wav", 1.01),
        ("parity-1.5s.wav", 1.50),
    ):
        write_wav(args.out_dir / name, seconds)


if __name__ == "__main__":
    main()
