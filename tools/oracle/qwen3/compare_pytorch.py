#!/usr/bin/env python3
"""Compare this repository's greedy output against the official PyTorch
implementation of Qwen3.

The reference for this model is the official implementation, not llama.cpp:
`tools/oracle/qwen3/pytorch_qwen3.py` exists for exactly that reason, and
`docs/develop/GGML_PARITY_BOUNDARY.md` puts the declared reference above
llama.cpp in the authority order. llama.cpp is only the third leg here, and
it is optional.

What is compared is the greedy token sequence, because that is the level at
which a difference is visible to a user. The two sides see the same tokens:
the engine applies the ChatML template itself, and this script renders the
same template with the tokenizer's own `apply_chat_template`, so the prompt
token ids are identical (asserted below).

The engine's token ids come from its parity trace, so the engine has to be
built with the `parity-trace` feature:

    RUSTFLAGS='-C no-vectorize-loops -C no-vectorize-slp' \
        cargo build --profile release-fast --features parity-trace --bin rust-model-inference

The official reference runs on CPU in float32 on the original safetensors
weights, which is the point: the engine reads a *quantized* GGUF, so the
logits cannot be compared bit for bit, only the greedy sequence can.

    ./.venv/bin/python tools/oracle/qwen3/compare_pytorch.py \
        --model models/Qwen3-0.6B \
        --gguf models/Qwen3-0.6B-GGUF/Qwen3-0.6B-Q4_0.gguf \
        --prompt "17 + 25 =" --prompt "The capital of France is" --prompt "你好"

Exit status is 0 when the engine and the official reference agree on every
prompt, 1 otherwise.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

DEFAULT_PROMPTS = [
    "17 + 25 =",
    "The capital of France is",
    "你好",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="directory with config.json and safetensors")
    parser.add_argument("--gguf", required=True, help="GGUF the engine runs")
    parser.add_argument("--prompt", action="append", dest="prompts", help="repeatable")
    parser.add_argument("--max-tokens", type=int, default=8)
    parser.add_argument("--threads", default="1")
    parser.add_argument("--rust-binary", default="target/release-fast/rust-model-inference")
    parser.add_argument(
        "--oracle",
        help="optional llama.cpp oracle binary (a scalar build of the pinned llama.cpp)",
    )
    parser.add_argument("--scalar", action="store_true", help="run the engine with RMI_SCALAR=1")
    parser.add_argument("--keep", action="store_true", help="keep the parity traces")
    return parser.parse_args()


def render(tok, prompt: str) -> str:
    """The ChatML prompt the engine builds, rendered by the tokenizer."""
    return tok.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def render_ids(tok, prompt: str) -> list[int]:
    return tok(render(tok, prompt), add_special_tokens=False)["input_ids"]


def pytorch_greedy(tok, model, prompt: str, max_tokens: int) -> tuple[list[int], list[int]]:
    import torch

    ids = render_ids(tok, prompt)
    current = list(ids)
    generated: list[int] = []
    with torch.no_grad():
        for _ in range(max_tokens):
            logits = model(torch.tensor([current])).logits[0, -1]
            token = int(logits.argmax())
            generated.append(token)
            current.append(token)
    return ids, generated


def engine_greedy(binary: str, gguf: str, prompt: str, max_tokens: int, threads: str, scalar: bool) -> tuple[list[int], list[int]]:
    with tempfile.TemporaryDirectory() as directory:
        trace = Path(directory) / "trace.jsonl"
        env = dict(os.environ)
        env["RMI_PARITY_TRACE"] = str(trace)
        if scalar:
            env["RMI_SCALAR"] = "1"
        else:
            env.pop("RMI_SCALAR", None)
        subprocess.run(
            [
                binary,
                "--model",
                gguf,
                "--prompt",
                prompt,
                "--max-tokens",
                str(max_tokens),
                "--threads",
                threads,
                "--temp",
                "0",
                "--kv-cache",
                "f32",
                "--dump-logits",
            ],
            env=env,
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        prompt_ids: list[int] = []
        generated: list[int] = []
        for line in trace.read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            if record["name"] == "prompt_ids":
                prompt_ids = record["token_ids"]
            elif record["name"] == "generated_ids":
                generated = record["token_ids"]
        if not prompt_ids:
            raise AssertionError("engine trace has no prompt_ids")
        return prompt_ids, generated


def oracle_greedy(oracle: str, gguf: str, prompt_text: str, max_tokens: int) -> list[int]:
    """The same token sequence through llama.cpp, if one was built.

    The oracle's harness tokenizes the prompt text with `parse_special=true`,
    so the templated text can be fed verbatim. llama.cpp's `-f` pops one
    trailing newline, hence the extra one at the end of the file.
    """
    with tempfile.TemporaryDirectory() as directory:
        prompt_file = Path(directory) / "prompt.txt"
        # llama.cpp's `-f` pops one trailing newline, so the file carries one
        # more than the prompt text.
        prompt_file.write_text(prompt_text + "\n", encoding="utf-8")
        trace = Path(directory) / "oracle.jsonl"
        env = dict(os.environ)
        env["RMI_PARITY_TRACE"] = str(trace)
        subprocess.run(
            [oracle, "-m", gguf, "-f", str(prompt_file), "-n", str(max_tokens)],
            env=env,
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        generated: list[int] = []
        for line in trace.read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            if record["name"] == "generated_ids":
                generated = record["token_ids"]
        return generated


def main() -> int:
    args = parse_args()
    prompts = args.prompts or DEFAULT_PROMPTS

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float32).eval()

    failures = 0
    for prompt in prompts:
        ref_ids, ref_generated = pytorch_greedy(tok, model, prompt, args.max_tokens)
        engine_ids, engine_generated = engine_greedy(
            args.rust_binary, args.gguf, prompt, args.max_tokens, args.threads, args.scalar
        )
        if engine_ids != ref_ids:
            raise AssertionError(
                f"prompt {prompt!r}: the engine and the reference see different tokens\n"
                f"  reference: {ref_ids}\n  engine:    {engine_ids}"
            )
        oracle_generated = None
        if args.oracle:
            oracle_generated = oracle_greedy(
                args.oracle, args.gguf, render(tok, prompt), args.max_tokens
            )
        # The engine stops *before* emitting the end-of-text token, the
        # reference reports it. That is a difference in how the two report the
        # end of the answer, not in the arithmetic, so the reference's
        # trailing EOS is not counted as a disagreement.
        eos = tok.eos_token_id
        reference = ref_generated[:-1] if eos is not None and ref_generated and ref_generated[-1] == eos else ref_generated
        agree = engine_generated == reference
        if not agree:
            failures += 1
        print(f"prompt {prompt!r}  ({len(ref_ids)} prompt tokens)")
        print(f"  official PyTorch : {ref_generated}")
        print(f"  this repository   : {engine_generated}   {'match' if agree else 'MISMATCH'}")
        if reference != ref_generated:
            print(f"  (the reference reports the trailing EOS {eos}; the engine stops before it)")
        if oracle_generated is not None:
            state = "match" if oracle_generated == ref_generated else "MISMATCH"
            print(f"  llama.cpp         : {oracle_generated}   {state}")
        print()

    if failures:
        print(f"{failures} prompt(s) disagree with the official implementation")
        return 1
    print("the repository's greedy output matches the official implementation on every prompt")
    return 0


if __name__ == "__main__":
    sys.exit(main())
