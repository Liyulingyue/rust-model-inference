#!/usr/bin/env python3
"""Read a Breeze TTS quantisation tier back with ASR and score it.

The tier verdict for Breeze cannot rest on frame counts or RMS: an AR +
flow-matching model answers quantisation noise with a *different* utterance,
so those numbers are a chaotic read (see COMPLETED_NOTES 4.50/4.52).  This
tool asks a question that is reproducible instead -- "what did the model
say?" -- and reports two machine-checkable numbers per tier:

  * CER       -- character error rate of the ASR transcript against the
                 reference text (content fidelity: the prompt's words);
  * gap       -- the longest silence between two consecutive recognised
                 words (a TTS run-on defect shows up here: the model emits
                 the tail of the sentence seconds after the head).

The ASR is Cohere Transcribe 2 (16 kHz mono PCM16).  Breeze speaks at
24 kHz, so every wav is resampled before it is transcribed.

Traps this tool exists to make impossible to hit by accident:

  * 24 kHz -> 16 kHz is a factor of **1.5** (up 2 / down 3).  Decimating by
    3 and labelling the result 16 kHz plays the audio twice as fast: the
    pitch doubles and the ASR returns nothing at all.  Use resample_poly.
  * The ASR weights must stay unquantised (BF16).  The repository ships
    q4_1 / q5_k / q6_k variants of the same model, and a quantised
    recogniser would measure its own noise instead of the tier's.
  * The engine wants 16 kHz mono PCM16 -- resample, do not hand it 24 kHz.

Example:

    uv run --with numpy --with scipy python tools/oracle/breeze/asr_tier_check.py \
        --dir out/breeze --reference '你好。' \
        --engine target/release-fast/rust-model-inference \
        --asr-model models/cohere-transcribe-2.0-bf16.gguf
"""

from __future__ import annotations

import argparse
import difflib
import json
import re
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

ASR_RATE = 16000
SRT_LINE = re.compile(
    r"(\d\d):(\d\d):(\d\d),(\d\d\d) --> (\d\d):(\d\d):(\d\d),(\d\d\d)\s*\n(.+)"
)


def read_wav(path: Path) -> tuple[int, list[float]]:
    with wave.open(str(path)) as wav:
        rate = wav.getframerate()
        frames = wav.readframes(wav.getnframes())
    if wav.getnchannels() != 1 or wav.getsampwidth() != 2:
        raise ValueError(f"{path}: expected mono PCM16")
    import numpy as np

    samples = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
    return rate, samples


def resample_to_16k(rate: int, samples):
    """Resample to 16 kHz with a proper rational resampler."""
    import numpy as np
    from scipy.signal import resample_poly

    if rate == ASR_RATE:
        return samples
    divisor = np.gcd(rate, ASR_RATE)
    up, down = ASR_RATE // divisor, rate // divisor
    return resample_poly(samples, up, down)


def write_wav(path: Path, samples) -> None:
    import numpy as np

    pcm = np.clip(np.round(samples * 32767.0), -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(ASR_RATE)
        wav.writeframes(pcm.tobytes())


def normalise(text: str) -> str:
    """Drop punctuation and whitespace: CER compares spoken characters."""
    return re.sub(r"[\s，。！？、,.!?；;：:\"'（）()《》…—\-]+", "", text)


def character_error_rate(reference: str, hypothesis: str) -> float:
    reference, hypothesis = normalise(reference), normalise(hypothesis)
    if not reference:
        return 0.0 if not hypothesis else 1.0
    matcher = difflib.SequenceMatcher(a=reference, b=hypothesis)
    distance = sum(max(i2 - i1, j2 - j1) for tag, i1, i2, j1, j2 in matcher.get_opcodes() if tag != "equal")
    return distance / len(reference)


def parse_srt(text: str) -> list[tuple[int, int, str]]:
    spans = []
    for match in SRT_LINE.finditer(text):
        h1, m1, s1, ms1, h2, m2, s2, ms2, word = match.groups()
        start = ((int(h1) * 60 + int(m1)) * 60 + int(s1)) * 1000 + int(ms1)
        end = ((int(h2) * 60 + int(m2)) * 60 + int(s2)) * 1000 + int(ms2)
        spans.append((start, end, word.strip()))
    return spans


def transcribe(engine: Path, asr_model: Path, wav: Path, language: str, threads: int) -> str:
    command = [
        str(engine),
        "--model", str(asr_model),
        "--audio", str(wav),
        "--language", language,
        "--srt",
        "--threads", str(threads),
        "--compute", "cpu",
    ]
    done = subprocess.run(command, capture_output=True, text=True)
    if done.returncode != 0:
        raise RuntimeError(f"{wav}: ASR failed ({done.returncode}): {done.stderr.strip()}")
    return done.stdout


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dir", type=Path, required=True, help="directory of <tier>.wav files")
    parser.add_argument("--reference", required=True, help="reference text (what the model was asked to say)")
    parser.add_argument("--engine", type=Path, default=Path("target/release/rust-model-inference"))
    parser.add_argument("--asr-model", type=Path, default=Path("models/cohere-transcribe-2.0-bf16.gguf"))
    parser.add_argument("--language", default="zh")
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--json", type=Path, help="also write the rows as JSON")
    parser.add_argument("--max-cer", type=float, default=None, help="fail when any tier exceeds this CER")
    parser.add_argument("--max-gap", type=float, default=None, help="fail when any tier exceeds this gap (s)")
    args = parser.parse_args()

    if not args.engine.exists():
        print(f"engine not found: {args.engine}", file=sys.stderr)
        return 2
    if not args.asr_model.exists():
        print(f"ASR model not found: {args.asr_model}", file=sys.stderr)
        return 2

    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for wav_path in sorted(args.dir.glob("*.wav")):
            if wav_path.stem.endswith("_trim"):
                continue
            rate, samples = read_wav(wav_path)
            resampled = resample_to_16k(rate, samples)
            staged = Path(tmp) / wav_path.name
            write_wav(staged, resampled)
            spans = parse_srt(transcribe(args.engine, args.asr_model, staged, args.language, args.threads))
            transcript = "".join(word for _, _, word in spans)
            gap = max(
                ((spans[i + 1][0] - spans[i][1]) / 1000.0 for i in range(len(spans) - 1)),
                default=0.0,
            )
            span = (spans[-1][1] - spans[0][0]) / 1000.0 if spans else 0.0
            rows.append({
                "tier": wav_path.stem,
                "transcript": transcript,
                "cer": character_error_rate(args.reference, transcript),
                "max_gap_s": gap,
                "speech_span_s": span,
                "words": len(spans),
            })

    print(f"{'tier':<12} {'words':>5} {'CER':>6} {'gap':>7} {'span':>7}  transcript")
    for row in rows:
        print(
            f"{row['tier']:<12} {row['words']:>5} {row['cer']:>6.3f} "
            f"{row['max_gap_s']:>6.2f}s {row['speech_span_s']:>6.2f}s  {row['transcript']}"
        )

    if args.json:
        args.json.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")

    failures = []
    for row in rows:
        if args.max_cer is not None and row["cer"] > args.max_cer:
            failures.append(f"{row['tier']}: CER {row['cer']:.3f} > {args.max_cer}")
        if args.max_gap is not None and row["max_gap_s"] > args.max_gap:
            failures.append(f"{row['tier']}: gap {row['max_gap_s']:.2f}s > {args.max_gap}s")
    for failure in failures:
        print(f"FAIL {failure}", file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
