#!/usr/bin/env python3
"""Check the Rust level normalization against the upstream processor's.

The upstream `VibeVoiceASRProcessor` normalizes the audio (the offline
checkpoint falls back to `normalize_audio=True` because it ships no
`preprocessor_config.json`). This script dumps the upstream processor's
normalized speech and compares it with the Rust's own normalization, which
is exposed through the `VIBEVOICE_ASR_DUMP_NORMALIZED` environment variable.

Usage:
  python3 tools/oracle/vibevoice/vibevoice_normalize_oracle.py \
      --model-dir models/VibeVoice-ASR --audio sample.wav \
      --out /tmp/vv-normalize/upstream.f32
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description="upstream audio normalization oracle")
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--tokenizer-dir", default=None)
    parser.add_argument("--audio", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    upstream = Path("/tmp/opencode/microsoft-VibeVoice-16fb2cb")
    if str(upstream) not in sys.path:
        sys.path.insert(0, str(upstream))

    from vibevoice.processor.vibevoice_asr_processor import VibeVoiceASRProcessor

    kwargs = {}
    if args.tokenizer_dir:
        kwargs["language_model_pretrained_name"] = args.tokenizer_dir
    processor = VibeVoiceASRProcessor.from_pretrained(args.model_dir, **kwargs)
    print(f"normalize_audio = {processor.normalize_audio}")

    import soundfile as sf

    audio, rate = sf.read(args.audio)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    audio = audio.astype(np.float32)
    if rate != processor.target_sample_rate:
        import librosa

        audio = librosa.resample(audio, orig_sr=rate, target_sr=processor.target_sample_rate)

    encoded = processor(
        audio=audio,
        sampling_rate=processor.target_sample_rate,
        return_tensors="pt",
        padding=True,
        add_generation_prompt=True,
    )
    speech = encoded["speech_tensors"].numpy()[0][: len(audio)]

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    speech.astype(np.float32).tofile(out)
    print(f"wrote {speech.shape} normalized samples to {out}")


if __name__ == "__main__":
    main()
