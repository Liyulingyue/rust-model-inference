"""Diagnose feedback amplification on independent BF16 speech runs."""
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
    parser.add_argument("--cases", nargs="+", choices=("greeting", "journey"), default=["greeting"])
    parser.add_argument("--backends", nargs="+", choices=("cpu", "auto", "vulkan"), default=["cpu"])
    parser.add_argument("--mmap-lm", action="store_true")
    parser.add_argument("--pcm", action="store_true", help="also compare non-streaming HTTP PCM")
    args = parser.parse_args()
    args.gguf = None
    torch.set_num_threads(4)
    module = official(args.upstream)
    tokenizer = LlamaTokenizerFast.from_pretrained(args.checkpoint, local_files_only=True)
    model = load(args, module, tokenizer)
    reports = {}
    for case in args.cases:
        for backend in args.backends:
            key = f"{case}/{backend}"
            reports[key] = diagnose(model, args, case, backend)
            args.output.write_text(json.dumps(reports, indent=2, allow_nan=False) + "\n")
    failed = [k for k, v in reports.items()
              if not v["matched_history"]["passed"] or not v["independent"]["passed"]]
    if failed:
        raise SystemExit(f"Failed comparisons (see both trajectories in the report): {failed}")


def first_semantic_change(fsq, native, reference):
    # A single FSQ decision adds or subtracts a column of the output
    # projection divided by the scale. The first input is a text position.
    for patch, (a, b) in enumerate(zip(native[1:], reference[1:]), 2):
        delta = a - b
        if abs(delta).max() < 1e-3:
            continue
        steps = fsq.out_proj.weight.detach().numpy() / fsq.scale
        errors = abs(delta[:, None] - np.concatenate([steps, -steps], axis=1)).max(axis=0)
        best, second = np.argsort(errors)[:2]
        return {"patch": patch, "nearest_column": int(best % steps.shape[1]),
                "sign": 1 if best < steps.shape[1] else -1, "residual_max": float(errors[best]),
                "runner_up_max": float(errors[second])}
    return None


def diagnose(model, args, case, backend):
    directory = args.native / "BF16" / backend
    execution = json.loads((directory / "report.json").read_text())
    assert execution["model"] == "VoxCPM2-BF16.gguf" and execution["compute"] == backend
    native = dict(np.load(directory / f"{case}.npz"))
    ref, stream = load_reference(args.reference, "BF16", case)
    count = len(native["latent"])
    assert len(ref["stop"]) < CASES[case]["max_tokens"] and ref["stop"][-1].argmax() == 1
    # When native stops early, the replay cannot condition a later step.
    # A length mismatch always fails the independent run. Never compare a
    # cropped waveform or count the replay as free generation.
    request = DEFAULTS | CASES[case] | {"max_tokens": count}
    predicted = capture(model, request, None, False, None, history=native["latent"])
    assert count and len(native["stop"]) == count == execution[case]["samples"] // 7680
    results = {"patches": count, "audio": {}}
    for label, comparison in [("independent", ref), ("matched_history", predicted)]:
        np.testing.assert_array_equal(native["prefix"], comparison["prefix"])
        other_count = len(comparison["latent"])
        metrics = results[label] = {"reference_patches": other_count, "passed": False}
        overlap = min(count, other_count)
        metrics["shared_steps"] = overlap
        metrics["shared_noise_max"] = float(abs(native["noise"][:overlap] - comparison["noise"][:overlap]).max())
        metrics["first_semantic_change"] = first_semantic_change(
            model.fsq_layer, native["semantic"], comparison["semantic"])
        metrics["latent_rel_by_patch"] = [
            error(a, b)["rel_rmse"] for a, b in zip(native["latent"], comparison["latent"])
        ]
        if count != other_count:
            continue
        for name in ("semantic", "residual", "noise", "latent", "stop"):
            metrics[name] = error(native[name], comparison[name])
        metrics["same_stop"] = bool(np.array_equal(native["stop"].argmax(-1), comparison["stop"].argmax(-1)))
        metrics["passed"] = (metrics["same_stop"] and metrics["noise"]["max_abs"] <= 2e-5
                             and metrics["stop"]["max_abs"] <= 0.05 and metrics["latent"]["rel_rmse"] <= 0.01)

    local = results["matched_history"]
    local["passed"] &= max(local["latent_rel_by_patch"]) <= 0.01
    free = results["independent"]
    outputs = [
        ("float", native["waveform"], ref),
        ("cli", native["pcm"], ref),
        ("wav", np.load(directory / f"{case}-wav.npy"), ref),
        ("stream", np.load(directory / f"{case}-stream.npy"), stream),
    ]
    if args.pcm:
        outputs.append(("pcm", np.load(directory / f"{case}-pcm.npy"), ref))
    for name, audio, expected in outputs:
        if audio.size != expected["waveform"].size or audio.size != 7680 * count:
            results["audio"][name] = {"samples": audio.size, "reference_samples": expected["waveform"].size}
            free["passed"] = False
            continue
        if name == "float":
            metrics = error(audio, expected["waveform"])
            ok = metrics["cos"] >= 0.99 and metrics["rel_rmse"] <= 0.1
        else:
            metrics, ok = check_audio(audio, expected["waveform"])
        results["audio"][name] = metrics
        free["passed"] &= ok
    print(case, backend, "patches", count, "independent", free["passed"],
          "matched history", local["passed"], "worst local latent", max(local["latent_rel_by_patch"]))
    return results


if __name__ == "__main__":
    main()
