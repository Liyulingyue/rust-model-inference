#!/usr/bin/env python3
"""Compare fixed Qwen4 CPU prompts to a pinned llama.cpp server."""

import argparse
import json
import math
import os
import re
import subprocess
import urllib.request

CASES = (("en", "Hello", 16), ("zh", "你好，请介绍一下你自己。", 32))


def request(url, route, body, timeout):
    req = urllib.request.Request(url + route, json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return json.load(response)


def compare(args, label, text, limit):
    prompt = f"<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    ids = request(args.oracle, "/tokenize", {"content": prompt, "add_special": False}, args.timeout)["tokens"]
    ref = request(args.oracle, "/completion", {
        "prompt": ids, "n_predict": limit, "temperature": 0, "top_k": 1,
        "top_p": 1, "min_p": 0, "cache_prompt": False, "return_tokens": True,
        "n_probs": 10, "post_sampling_probs": False,
    }, args.timeout)
    run = subprocess.run([
        args.rust, "--model", args.model, "--prompt", text, "--max-tokens", str(limit),
        "--temp", "0", "--compute", "cpu", "--max-context", "128", "--threads", str(args.threads),
        "--prefill-batch-size", str(args.prefill_batch_size),
    ], env={**os.environ, "RUST_QWEN35_DEBUG_LOGITS": "1"},
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=True)
    try:
        rust_ids = json.loads(re.search(r"\[RUST_TOKENS\].*?ids=(\[[^\n]*\])", run.stdout)[1])
        rust_top = [
            [(int(k), float(v)) for k, v in re.findall(r"(\d+):(-?[\d.]+)", line)]
            for line in re.findall(r"RUST_LOGITS step=\d+ top10:([^\n]*)", run.stdout)
        ]
    except (TypeError, ValueError) as error:
        raise RuntimeError(run.stdout[-5000:]) from error
    rust_tokens = [row[0][0] for row in rust_top]
    reference_tokens = ref["tokens"]
    exact = ids == rust_ids and rust_tokens == reference_tokens
    errors, overlap = [], []
    # After a token mismatch the two runners are conditioned on different
    # prefixes, so no subsequent score comparison is meaningful.
    for index, (rust_row, ref_row) in enumerate(zip(rust_top, ref["completion_probabilities"])):
        if ids != rust_ids or index >= len(reference_tokens):
            break
        ref_scores = [(x["id"], x["logprob"]) for x in ref_row["top_logprobs"]]
        centered = {k: v - ref_scores[0][1] for k, v in ref_scores}
        errors.extend(v - rust_row[0][1] - centered[k] for k, v in rust_row if k in centered)
        overlap.append(len({k for k, _ in rust_row[:5]} & {k for k, _ in ref_scores[:5]}))
        if rust_tokens[index] != reference_tokens[index]:
            break
    if not errors or not overlap:
        raise RuntimeError(f"{label}: no comparable logits (prompt IDs or trace differ)")
    metrics = {
        "case": label, "prompt_ids": ids, "rust_token_ids": rust_tokens,
        "reference_token_ids": reference_tokens, "exact": exact,
        "compared_steps": len(overlap), "shared_top10_pairs": len(errors),
        "centered_score_rmse": math.sqrt(sum(x * x for x in errors) / len(errors)),
        "centered_score_max_abs": max(map(abs, errors)),
        "mean_shared_top5": sum(overlap) / len(overlap), "min_shared_top5": min(overlap),
        "reference_timing": ref["timings"],
        "rust_timing": [l for l in run.stdout.splitlines() if l.startswith("[pipeline-timing]")],
    }
    print(json.dumps(metrics, ensure_ascii=False), flush=True)
    # This is a quantized short-prompt smoke threshold, not full-logit parity.
    return exact and metrics["centered_score_rmse"] <= 1.6 and metrics["mean_shared_top5"] >= 4


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", help="Qwen4 GGUF path, or first shard of a split set")
    parser.add_argument("--rust", default="./target/release-fast/rust-model-inference")
    parser.add_argument("--oracle", default="http://127.0.0.1:18080")
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--case", choices=("en", "zh"), help="run a single prompt")
    parser.add_argument("--max-tokens", type=int, help="override the case's generation limit")
    parser.add_argument("--prefill-batch-size", type=int, default=64)
    parser.add_argument("--timeout", type=int, default=600, help="oracle request timeout in seconds")
    args = parser.parse_args()
    if args.max_tokens is not None and args.max_tokens < 1:
        parser.error("--max-tokens must be positive")
    results = [compare(args, label, text, args.max_tokens or limit)
               for label, text, limit in CASES if args.case is None or args.case == label]
    raise SystemExit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
