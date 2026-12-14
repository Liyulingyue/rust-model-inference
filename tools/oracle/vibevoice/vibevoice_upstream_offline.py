#!/usr/bin/env python3
"""Run the official microsoft/VibeVoice offline (non-streaming) ASR on a WAV.

This is the upstream half of the oracle for the non-streaming
`microsoft/VibeVoice-ASR` checkpoint. That checkpoint does not use the
streaming protocol: the upstream processor builds a chat-template prompt whose
`<|box_start|>` placeholder run is replaced by the projected audio features,
and the model generates with the ordinary `generate()`.

Usage:
  PYTHONPATH=<upstream checkout> tools/oracle/vibevoice/.venv/bin/python \
      tools/oracle/vibevoice/vibevoice_upstream_offline.py \
      --upstream-dir <checkout> --model-dir models/VibeVoice-ASR \
      --audio sample.wav --out /tmp/upstream-offline.txt
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description="upstream VibeVoice offline ASR")
    parser.add_argument("--upstream-dir", required=True, help="pinned VibeVoice checkout")
    parser.add_argument("--model-dir", required=True, help="checkpoint directory")
    parser.add_argument(
        "--tokenizer-dir",
        default=None,
        help="local tokenizer directory (the offline checkpoint ships none, "
        "so the upstream processor would otherwise fetch one from the hub)",
    )
    parser.add_argument("--audio", required=True, help="audio file")
    parser.add_argument("--out", default=None, help="write the transcript here")
    parser.add_argument("--context-info", default=None, help="hotwords, comma separated")
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", default="bfloat16", choices=["float32", "bfloat16"])
    parser.add_argument(
        "--disable-mkldnn",
        action="store_true",
        help="skip oneDNN (aarch64 oneDNN rejects the bf16 conv1d with "
        "'illegal immediate parameter')",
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
    if args.tokenizer_dir:
        # The offline checkpoint ships no tokenizer, so the upstream processor
        # falls back to a hub name. Point it at a local copy instead.
        tokenizer_dir = Path(args.tokenizer_dir).resolve()
        processor = VibeVoiceASRProcessor.from_pretrained(
            str(model_dir),
            language_model_pretrained_name=str(tokenizer_dir),
        )
    else:
        processor = VibeVoiceASRProcessor.from_pretrained(str(model_dir))
    dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float32
    model = VibeVoiceASRForConditionalGeneration.from_pretrained(
        str(model_dir),
        torch_dtype=dtype,
        attn_implementation="eager",
    ).to(args.device).eval()

    inputs = processor(
        audio=str(Path(args.audio).resolve()),
        sampling_rate=None,
        return_tensors="pt",
        padding=True,
        add_generation_prompt=True,
        context_info=args.context_info,
    )
    inputs = {
        key: value.to(args.device) if isinstance(value, torch.Tensor) else value
        for key, value in inputs.items()
    }
    print(f"input_ids {tuple(inputs['input_ids'].shape)}")

    generation_config = {
        "max_new_tokens": args.max_new_tokens,
        "pad_token_id": processor.pad_id,
        "eos_token_id": processor.tokenizer.eos_token_id,
        "do_sample": False,
        "num_beams": 1,
    }
    started = time.time()
    with torch.no_grad():
        output_ids = model.generate(**inputs, **generation_config)
    elapsed = time.time() - started

    input_length = inputs["input_ids"].shape[1]
    generated = output_ids[0, input_length:]
    eos_positions = (generated == processor.tokenizer.eos_token_id).nonzero(as_tuple=True)[0]
    if len(eos_positions) > 0:
        generated = generated[: eos_positions[0] + 1]
    text = processor.decode(generated, skip_special_tokens=True)
    print(f"--- transcript ({elapsed:.1f}s) ---")
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
