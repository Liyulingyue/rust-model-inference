"""Diagnose feedback amplification on the BF16 default-parameter greeting."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from transformers import LlamaTokenizerFast

from compare import check_audio, error, load_reference
from fixtures import CASES, DEFAULTS
from reference import capture, load, official


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, default=Path("target/voxcpm-upstream"))
    parser.add_argument("--checkpoint", type=Path, default=Path("models/VoxCPM2"))
    parser.add_argument("--native", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.gguf = None
    torch.set_num_threads(4)
    directory = args.native / "BF16/cpu"
    execution = json.loads((directory / "report.json").read_text())
    assert execution["model"] == "VoxCPM2-BF16.gguf" and execution["compute"] == "cpu"
    native = dict(np.load(directory / "greeting.npz"))
    ref, stream = load_reference(args.reference, "BF16", "greeting")
    module = official(args.upstream)
    tokenizer = LlamaTokenizerFast.from_pretrained(args.checkpoint, local_files_only=True)
    model = load(args, module, tokenizer)
    predicted = capture(model, DEFAULTS | CASES["greeting"], None, False, None, history=native["latent"])
    count = len(ref["latent"])
    assert native["latent"].shape == ref["latent"].shape == predicted["latent"].shape
    assert count < CASES["greeting"]["max_tokens"] and ref["stop"][-1].argmax() == 1
    for comparison in (ref, predicted):
        np.testing.assert_array_equal(native["prefix"], comparison["prefix"])
        np.testing.assert_array_equal(native["stop"].argmax(-1), comparison["stop"].argmax(-1))

    results = {"patches": count, "independent": {}, "matched_history": {}, "audio": {}}
    for label, comparison in [("independent", ref), ("matched_history", predicted)]:
        for name in ("semantic", "residual", "noise", "latent", "stop"):
            results[label][name] = error(native[name], comparison[name])
        results[label]["latent_rel_by_patch"] = [
            error(a, b)["rel_rmse"] for a, b in zip(native["latent"], comparison["latent"])
        ]
    # Check actual free-running audio in all modes. The matched-history pass
    # is only for numerical attribution and cannot supply a waveform.
    for name, audio, expected in [
        ("float", native["waveform"], ref),
        ("cli", native["pcm"], ref),
        ("wav", np.load(directory / "greeting-wav.npy"), ref),
        ("stream", np.load(directory / "greeting-stream.npy"), stream),
    ]:
        metrics, ok = check_audio(audio, expected["waveform"])
        results["audio"][name] = metrics
        assert audio.size == 7680 * count and ok, (name, metrics)
    args.output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    local = results["matched_history"]
    print("patches", count, "worst matched-history latent", max(local["latent_rel_by_patch"]),
          "max stop error", local["stop"]["max_abs"])
    assert local["noise"]["max_abs"] <= 2e-5
    assert max(local["latent_rel_by_patch"]) <= 0.01 and local["stop"]["max_abs"] <= 0.05


if __name__ == "__main__":
    main()
