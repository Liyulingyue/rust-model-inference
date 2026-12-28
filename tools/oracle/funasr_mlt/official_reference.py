#!/usr/bin/env python3
"""Collect the official FunASR reference transcripts and token ids.

Runs the upstream `funasr` model (QwenAudio/Fun-ASR `model.py`) on the two
bundled samples and records the decoded text plus the prompt/generated token
ids that `verify.py` compares against.  Requires `funasr`, `torchaudio` and
the official `model.py` in the working directory:

    python3 tools/oracle/funasr_mlt/official_reference.py \
        --model-dir FunAudioLLM/Fun-ASR-MLT-Nano-2512 \
        --samples-dir models/Fun-ASR-MLT-Nano-2512 \
        --output tools/oracle/funasr_mlt/official-reference.json
"""

import argparse
import json
import os
import sys

import funasr.frontends.wav_frontend as wf

_ORIGINAL_FORWARD = wf.WavFrontend.forward


def _deterministic_forward(self, *args, **kwargs):
    # funasr's WavFrontend defaults to Kaldi dither=1.0, which adds Gaussian
    # noise to the int16-scaled waveform.  The Rust frontend does not dither,
    # so the reference disables it to compare the deterministic pipeline.
    self.dither = 0.0
    return _ORIGINAL_FORWARD(self, *args, **kwargs)


wf.WavFrontend.forward = _deterministic_forward

from funasr import AutoModel  # noqa: E402

CASES = (("ko", "韩文"), ("en", None))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", default="FunAudioLLM/Fun-ASR-MLT-Nano-2512")
    parser.add_argument("--samples-dir", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    model = AutoModel(
        model=args.model_dir,
        hub="ms",
        trust_remote_code=True,
        remote_code="./model.py",
        device="cpu",
        disable_update=True,
    )
    llm = model.model.llm
    embed = llm.model.get_input_embeddings()
    captured = {}
    embed_forward = embed.forward

    def capture_embed(input_ids):
        sequence = input_ids[0].tolist() if input_ids.dim() > 1 else input_ids.tolist()
        if len(sequence) > len(captured.get("source_ids", [])):
            captured["source_ids"] = sequence
        return embed_forward(input_ids)

    embed.forward = capture_embed
    generate = llm.generate

    def capture_generate(*args_, **kwargs_):
        output = generate(*args_, **kwargs_)
        captured["generated_ids"] = output[0].tolist()
        return output

    llm.generate = capture_generate

    reference = {}
    for sample, language in CASES:
        wav = os.path.join(args.samples_dir, f"{sample}.wav")
        options = dict(
            input=[wav],
            cache={},
            batch_size=1,
            itn=True,
            llm_kwargs={"do_sample": False},
        )
        if language:
            options["language"] = language
        captured.clear()
        result = model.generate(**options)
        reference[sample] = {
            "language": language,
            "text": result[0]["text"],
            "ids": {
                "asr.prompt_ids": captured["source_ids"],
                "asr.generated_ids": captured["generated_ids"],
            },
        }
        print(sample, repr(result[0]["text"]), flush=True)
    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(reference, handle, ensure_ascii=False, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
