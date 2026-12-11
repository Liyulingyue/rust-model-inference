"""Dump the PyTorch golden stages used by the Rust parity trace.

Example:

    ./.venv/bin/python tools/oracle/cohere_transcribe/dump_golden.py \
        /path/to/cohere-transcribe-2.0 \
        --output /private/tmp/cohere_golden_en.npz
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import oracle as reference


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("--sample", default="en_us-1671")
    parser.add_argument("--mode", default="verbatim")
    parser.add_argument("--output", type=Path, default=Path("/private/tmp/cohere_golden_en.npz"))
    args = parser.parse_args()

    torch.set_grad_enabled(False)
    torch.set_num_threads(int(os.environ.get("THREADS", "8")))
    model_dir = args.model_dir
    cfg = json.loads((model_dir / "config.json").read_text())
    proc = json.loads((model_dir / "processor_config.json").read_text())
    tokenizer = json.loads((model_dir / "tokenizer.json").read_text())
    samples = json.loads((model_dir / "tests" / "samples.json").read_text())
    weights = reference.Weights(str(model_dir / "model.safetensors"))
    enc_cfg, dec_cfg = cfg["encoder_config"], cfg["decoder_config"]
    sample = next(item for item in samples["samples"] if args.sample in item["sample_id"])
    audio, rate = sf.read(str(model_dir / "tests" / sample["audio"]), dtype="float32")
    assert rate == 16000
    print("audio", audio.shape, rate)

    mel = reference.log_mel(audio, weights, proc["feature_extractor"])
    print("mel", mel.shape, float(mel.mean()), float(mel.std()))
    pre = reference.pre_encode(mel, weights, torch.nn.functional.silu)
    print("pre", pre.shape, float(pre.abs().max()))
    hooks: dict[int, torch.Tensor] = {}
    captured: dict[str, torch.Tensor] = {}
    encoded = reference.encoder(
        pre,
        weights,
        enc_cfg,
        hooks=hooks,
        cap=lambda name, tensor: captured.__setitem__(name, tensor),
    )
    print("enc", encoded.shape, float(encoded.abs().max()), "hooks", len(hooks))

    output = sample["outputs"][args.mode]
    decoder = reference.Decoder(weights, dec_cfg, encoded)
    logits0 = decoder.step(output["decoder_prompt_ids"])
    print("logits0", logits0.shape, "argmax", int(logits0.argmax()))
    decoder = reference.Decoder(weights, dec_cfg, encoded)
    ids = reference.greedy(
        decoder, output["decoder_prompt_ids"], dec_cfg["eos_token_id"], 512
    )
    tokens = {i: p for p, i in tokenizer["model"]["vocab"].items()}
    tokens |= {item["id"]: item["content"] for item in tokenizer["added_tokens"]}
    text = reference.detok(ids, tokens)
    print("ids", ids)
    print("text", text)
    print("ref ", output["transcript"])

    np.savez_compressed(
        args.output,
        audio=audio,
        mel=mel.numpy(),
        pre=pre.numpy(),
        enc=encoded.numpy(),
        prompt=np.array(output["decoder_prompt_ids"], dtype=np.int32),
        ids=np.array(ids, dtype=np.int32),
        text=np.array(text),
        ref_text=np.array(output["transcript"]),
        logits0=logits0.numpy(),
        **{f"cap_{name}": value.numpy() for name, value in captured.items()},
        **{f"blk_{layer}": value.numpy() for layer, value in hooks.items()},
    )
    print("saved", args.output)


if __name__ == "__main__":
    main()
