"""Build the dots.scribe test recording from two clips.

The recording is a short two-speaker "meeting": the first clip, a short
silence, then the second one.  The clips are plain 16 kHz mono PCM16 WAVs
(the repository's own PiVo TTS makes them, so the fixture needs no
download):

```sh
python -m tools.converter... # no: the engine's TTS route
rust-model-inference --tts --model models/PiVo-1.4M/pivo-F32.gguf \\
    --prompt "..." --voice Pi --out speaker_a.wav
rust-model-inference --tts --model models/PiVo-1.4M/pivo-F32.gguf \\
    --prompt "..." --voice Vo --out speaker_b.wav
python tools/oracle/dots_scribe/make_meeting.py speaker_a.wav speaker_b.wav \\
    --out meeting.wav --gap-ms 400
```
"""
from __future__ import annotations

import argparse
import wave
from pathlib import Path


def read_wav(path: Path) -> tuple[list[int], int, int]:
    with wave.open(str(path), "rb") as source:
        if source.getsampwidth() != 2:
            raise ValueError(f"{path}: expected 16-bit PCM")
        if source.getnchannels() != 1:
            raise ValueError(f"{path}: expected mono")
        frames = source.readframes(source.getnframes())
        rate = source.getframerate()
    samples = [
        int.from_bytes(frames[index : index + 2], "little", signed=True)
        for index in range(0, len(frames), 2)
    ]
    return samples, rate, source.getnchannels()


def write_wav(path: Path, samples: list[int], rate: int) -> None:
    with wave.open(str(path), "wb") as sink:
        sink.setnchannels(1)
        sink.setsampwidth(2)
        sink.setframerate(rate)
        sink.writeframes(b"".join(sample.to_bytes(2, "little", signed=True) for sample in samples))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clips", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--gap-ms", type=int, default=400)
    args = parser.parse_args()

    merged: list[int] = []
    rate = None
    for index, clip in enumerate(args.clips):
        samples, clip_rate, _ = read_wav(clip)
        if rate is None:
            rate = clip_rate
        elif clip_rate != rate:
            raise ValueError(f"{clip}: sample rate {clip_rate} != {rate}")
        if index:
            merged.extend([0] * (rate * args.gap_ms // 1000))
        merged.extend(samples)
    if rate is None:
        raise ValueError("no clips")
    write_wav(args.out, merged, rate)
    print(f"{args.out}: {len(merged)} samples at {rate} Hz ({len(merged) / rate:.2f}s)")


if __name__ == "__main__":
    main()
