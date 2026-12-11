#!/usr/bin/env python3
"""Run the official microsoft/VibeVoice streaming ASR on a WAV file.

This is the upstream half of the VibeVoice ASR oracle: it drives
`VibeVoiceASRForConditionalGeneration.streaming_generate` from a pinned
checkout of https://github.com/microsoft/VibeVoice and prints the same
per-chunk transcript the Rust CLI prints, so the two can be diffed.

The upstream package pins `transformers>=4.51.3,<5.0.0`, so it cannot run in
the repository venv (transformers 5.x). Use the dedicated venv next to this
file:

    python3 -m venv tools/oracle/vibevoice/.venv
    tools/oracle/vibevoice/.venv/bin/pip install \
        "transformers==4.51.3" "tokenizers>=0.21,<0.22" \
        "huggingface_hub>=0.30,<1.0" "diffusers==0.32.2"

and put the repository venv's site-packages on `PYTHONPATH` for torch.

Usage:
  PYTHONPATH=<upstream checkout> tools/oracle/vibevoice/.venv/bin/python \
      tools/oracle/vibevoice/vibevoice_upstream_streaming.py \
      --upstream-dir <checkout> --model-dir models/VibeVoice-ASR-Streaming-7B \
      --audio sample.wav --out /tmp/upstream-transcript.txt
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import wave
from pathlib import Path

import numpy as np


def load_wav_mono(path: Path, target_rate: int) -> np.ndarray:
    """Read a PCM16 WAV and resample it to `target_rate` mono float32."""
    import scipy.signal

    with wave.open(str(path), "rb") as handle:
        channels = handle.getnchannels()
        width = handle.getsampwidth()
        rate = handle.getframerate()
        frames = handle.readframes(handle.getnframes())
    if width != 2:
        raise SystemExit(f"{path}: only PCM16 is supported (got {width * 8}-bit)")
    data = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
    if channels > 1:
        data = data.reshape(-1, channels).mean(axis=1)
    if rate != target_rate:
        divisor = np.gcd(int(rate), target_rate)
        data = scipy.signal.resample_poly(data, target_rate // int(divisor), rate // int(divisor))
    return data.astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description="upstream VibeVoice streaming ASR")
    parser.add_argument("--upstream-dir", required=True, help="pinned VibeVoice checkout")
    parser.add_argument("--model-dir", required=True, help="streaming checkpoint directory")
    parser.add_argument("--audio", required=True, help="PCM16 WAV to transcribe")
    parser.add_argument("--out", default=None, help="write the transcript here")
    parser.add_argument("--context-info", default=None, help="hotwords, comma separated")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", default="bfloat16", choices=["float32", "bfloat16"])
    parser.add_argument(
        "--disable-mkldnn",
        action="store_true",
        help="skip oneDNN (aarch64 oneDNN rejects the bf16 conv1d with "
        "'illegal immediate parameter'); the encoder convs then run the "
        "native implementation",
    )
    args = parser.parse_args()

    upstream = Path(args.upstream_dir).resolve()
    if str(upstream) not in sys.path:
        sys.path.insert(0, str(upstream))

    import torch
    from vibevoice.modular.modeling_vibevoice_asr import VibeVoiceASRForConditionalGeneration
    from vibevoice.processor.vibevoice_asr_processor import VibeVoiceASRProcessor

    if args.disable_mkldnn:
        torch.backends.mkldnn.enabled = False

    model_dir = Path(args.model_dir).resolve()
    preproc = json.loads((model_dir / "preprocessor_config.json").read_text(encoding="utf-8"))
    sample_rate = int(preproc["target_sample_rate"])
    frame_seconds = int(preproc["speech_tok_compress_ratio"]) / sample_rate
    chunk_duration = int(preproc["chunk_frames"]) * frame_seconds
    text_audio_delay = int(preproc["lookahead_frames"]) * frame_seconds

    processor = VibeVoiceASRProcessor.from_pretrained(str(model_dir))
    dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float32
    # transformers 4.51.3 spells the weight dtype `torch_dtype`; passing
    # `dtype=` would land the torch.dtype object in the config, which then
    # fails to serialize (`Object of type dtype is not JSON serializable`).
    model = VibeVoiceASRForConditionalGeneration.from_pretrained(
        str(model_dir),
        torch_dtype=dtype,
        attn_implementation="eager",
    ).to(args.device).eval()

    audio = load_wav_mono(Path(args.audio), sample_rate)
    print(f"audio {len(audio) / sample_rate:.2f}s @ {sample_rate} Hz")
    print(f"chunk {chunk_duration:.4f}s lookahead {text_audio_delay:.4f}s")

    started = time.time()
    chunks: list[str] = []
    for index, total, text in model.streaming_generate(
        audio_tensor=torch.from_numpy(audio),
        tokenizer=processor.tokenizer,
        chunk_duration=chunk_duration,
        text_audio_delay=text_audio_delay,
        sample_rate=sample_rate,
        max_new_tokens_per_chunk=args.max_new_tokens,
        temperature=0.0,
        context_info=args.context_info,
    ):
        chunks.append(text)
        print(f"[{index + 1}/{total}] {text}", flush=True)
    elapsed = time.time() - started
    transcript = "".join(chunks)
    print(f"--- transcript ({elapsed:.1f}s, RTF {elapsed / (len(audio) / sample_rate):.3f}) ---")
    print(transcript)
    if args.out:
        Path(args.out).write_text(transcript + "\n", encoding="utf-8")
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
