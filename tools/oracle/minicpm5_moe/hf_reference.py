#!/usr/bin/env python3
"""Evaluate the publisher's safetensors with Transformers' eager CPU implementation."""

import argparse
import json
from pathlib import Path
import sys
import time

from .verify import LLAMA_COMMIT, OFFICIAL, PROMPTS, VOCAB_SIZE, compare_native, read_traces, save


TRANSFORMERS_VERSION = "5.25.0"
MODELSCOPE_EXPORT_SHA256 = "73ca715f7bf2b702f5bb59fc03983725c61f12ce5a4c8df02b52c1adf4003fc0"


def cpu_reference(directory, cases, steps, threads):
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    settings = summary["settings"]
    matching = {"compute": "cpu", "kv": "f32", "steps": steps, "threads": threads}
    if (summary["llama_commit"] != LLAMA_COMMIT
            or summary["weights"]["sha256"] not in (OFFICIAL["BF16"][2], MODELSCOPE_EXPORT_SHA256)
            or any(settings.get(key) != value for key, value in matching.items())
            or any(summary["cases"].get(case, {}).get("llama_cpp", {}).get("file_type") != 32 for case in cases)):
        raise ValueError("--cpu-dir requires the pinned BF16 CPU weights and matching cases, steps and threads")
    return summary


def prompt_ids(tokenizer, case):
    request = PROMPTS[case]
    if "prompt" in request:
        return tokenizer.encode(request["prompt"], add_special_tokens=True)
    return tokenizer.apply_chat_template(
        request["messages"], enable_thinking=False, add_generation_prompt=True, tokenize=True,
    )["input_ids"]


def evaluate(torch, model, ids, steps, output, case):
    current = torch.tensor([ids], dtype=torch.long)
    cache = None
    generated = []
    rows = []
    with torch.inference_mode():
        for step in range(steps):
            started = time.monotonic()
            result = model(current, cache=cache, use_cache=True, logits_to_keep=1)
            cache = result.cache
            logits = result.logits[0, -1].float()
            if logits.shape != (VOCAB_SIZE,) or not torch.isfinite(logits).all():
                raise ValueError("Unexpected Transformers logits")
            token = int(logits.argmax())
            path = output / f"{case}.{step}.f32"
            path.write_bytes(logits.numpy().astype("<f4", copy=False).tobytes())
            elapsed = time.monotonic() - started
            rows.append({"step": len(ids) - 1 + step, "shape": [VOCAB_SIZE], "binary_path": str(path),
                         "wall_seconds": elapsed})
            generated.append(token)
            print(f"Transformers {case} step {step}: {token} in {elapsed:.3f}s", file=sys.stderr, flush=True)
            if token in model.config.eos_token_id:
                break
            current = torch.tensor([[token]], dtype=torch.long)
    return {"prompt_ids": ids, "generated_ids": generated, "logits": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Verified MiniCPM5-15B-A2.5B safetensors directory")
    parser.add_argument("output", type=Path)
    parser.add_argument("--offload-dir", type=Path, required=True,
                        help="Fresh directory with space for converted expert weights")
    parser.add_argument("--cpu-dir", type=Path, help="Compare with the corresponding Rust BF16 CLI trace")
    parser.add_argument("--case", choices=("chat", "raw"), action="append")
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--threads", type=int, default=4)
    opts = parser.parse_args()
    if min(opts.steps, opts.threads) < 1:
        parser.error("Steps and threads must be positive")
    cases = opts.case or ["chat", "raw"]
    if len(cases) != len(set(cases)):
        parser.error("Duplicate --case")
    comparison = cpu_reference(opts.cpu_dir, cases, opts.steps, opts.threads) if opts.cpu_dir else None

    import torch
    import transformers
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    if transformers.__version__ != TRANSFORMERS_VERSION:
        raise ValueError(f"Use Transformers {TRANSFORMERS_VERSION} for this reference")
    source = opts.source.resolve(strict=True)
    opts.output = opts.output.resolve()
    opts.output.mkdir(parents=True)
    opts.offload_dir.mkdir()
    torch.set_num_threads(opts.threads)
    config = AutoConfig.from_pretrained(source, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
    if (config.model_type, config.vocab_size, len(tokenizer), config.eos_token_id) != (
        "minicpm5_moe", VOCAB_SIZE, VOCAB_SIZE, [1, 130073]
    ):
        raise ValueError("Unexpected MiniCPM5 configuration or vocabulary")
    device_map = {name: "cpu" for name in ("model.embed_tokens", "model.rotary_emb", "model.norm", "lm_head")}
    device_map.update({f"model.layers.{index}": "disk" for index in range(config.num_hidden_layers)})
    started = time.monotonic()
    model, loading = AutoModelForCausalLM.from_pretrained(
        source, config=config, local_files_only=True, dtype=torch.bfloat16, use_safetensors=True,
        attn_implementation="eager", experts_implementation="eager", device_map=device_map,
        offload_folder=opts.offload_dir, offload_buffers=True, output_loading_info=True,
    )
    if any(loading.values()):
        raise ValueError(f"Unexpected publisher checkpoint load diagnostics: {loading}")
    load_seconds = time.monotonic() - started
    print(f"Transformers loaded in {load_seconds:.3f}s", file=sys.stderr, flush=True)
    summary = {"transformers": transformers.__version__, "torch": str(torch.__version__), "source": str(source),
               "dtype": str(model.dtype), "threads": opts.threads, "load_seconds": load_seconds,
               "device_map": model.hf_device_map, "cases": {}}
    if comparison is not None:
        summary["rust_weights"] = comparison["weights"]
        summary["rust_settings"] = comparison["settings"]
    for case in cases:
        entry = evaluate(torch, model, prompt_ids(tokenizer, case), opts.steps, opts.output, case)
        if opts.cpu_dir:
            cpu, = read_traces(opts.cpu_dir / f"{case}-cli.jsonl")
            entry["rust_bf16"] = compare_native(cpu, entry, lossy=True)
        summary["cases"][case] = entry
        save(opts.output / "summary.json", summary)
    if comparison is not None:
        summary["pass"] = all(entry["rust_bf16"]["pass"] for entry in summary["cases"].values())
        save(opts.output / "summary.json", summary)
        return 0 if summary["pass"] else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
