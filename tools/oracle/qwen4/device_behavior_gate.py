#!/usr/bin/env python3
"""The Qwen4 device path's behavioural gate.

The device path is not bit for bit the host path: its reduction order is
its own, the sparse attention's block selection moves with the last bits,
and the MoE's top-k boundary can move with them. So a change to the
device path cannot be judged by "the numbers match"; it is judged by
"the answers still agree".

This script runs a fixed set of prompts on the device path and compares
the answers with a golden file. The golden file holds what the last
accepted state of the device path produced, so a change that moves the
numbers shows up here as a changed answer and a change that does not
move them shows up as nothing at all.

The CPU path is the reference: ``--cpu`` runs it too and reports how far
the two agree, which says whether a changed answer is a rounding
difference or a different model.

    # the golden file: what the accepted device path answers
    tools/oracle/qwen4/device_behavior_gate.py --save

    # the gate: the device path against that golden file
    tools/oracle/qwen4/device_behavior_gate.py

    # the gate, with the CPU path as the reference
    tools/oracle/qwen4/device_behavior_gate.py --cpu
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

# The prompts. They are short on purpose: the gate has to run in a
# couple of minutes, and every one of them has an answer that is easy to
# check by eye -- a number, a translation, a piece of code, a short
# explanation. A prompt whose answer cannot be judged at a glance is not
# a gate prompt.
CASES = (
    ("greeting", "你好，请介绍一下你自己。", 32),
    ("history", "请用三点介绍人工智能的发展历史，并说明今天的现状。", 32),
    ("arithmetic", "1+1 等于几？只回答数字。", 8),
    ("translation", "把「今天天气很好」翻译成英文。", 16),
    ("poem", "写一句关于秋天的诗。", 24),
    ("capital", "中国的首都是哪里？顺带说说它的历史。", 32),
    ("code", "用 Python 写一个打印斐波那契数列的函数，只要代码。", 48),
    ("science", "为什么天空是蓝色的？用三句话解释。", 48),
)

GOLDEN = Path(__file__).with_name("device_behavior_gate.json")


def generate(rust, model, prompt, limit, threads, device):
    """Run one prompt and return its answer."""
    env = dict(os.environ)
    if device:
        env["RMI_QWEN4_VULKAN_CHAIN"] = "1"
        command = ["--compute", "auto"]
    else:
        env.pop("RMI_QWEN4_VULKAN_CHAIN", None)
        command = ["--compute", "cpu"]
    run = subprocess.run(
        [
            rust,
            "--model",
            model,
            "--prompt",
            prompt,
            "--max-tokens",
            str(limit),
            "--temp",
            "0",
            *command,
            "--max-context",
            "512",
            "--threads",
            str(threads),
        ],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if run.returncode != 0:
        raise RuntimeError(f"the run failed: {run.stderr[-2000:]}")
    out = run.stdout
    if "--- Generation ---" not in out:
        raise RuntimeError(f"no generation in the output: {out[-2000:]}")
    body = out.split("--- Generation ---", 1)[1].split("--- End ---", 1)[0]
    return body.strip()


def first_difference(left, right):
    """The character index where two answers part company, or None."""
    if left == right:
        return None
    for index, (a, b) in enumerate(zip(left, right)):
        if a != b:
            return index
    return min(len(left), len(right))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", help="Qwen4 GGUF path, or first shard of a split set")
    parser.add_argument("--rust", default="./target/release-fast/rust-model-inference")
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--save", action="store_true", help="write the golden file")
    parser.add_argument("--cpu", action="store_true", help="also run the CPU path")
    parser.add_argument("--golden", type=Path, default=GOLDEN)
    args = parser.parse_args()

    if not Path(args.rust).exists():
        sys.exit(f"{args.rust} does not exist; build it first")

    answers = {}
    for name, prompt, limit in CASES:
        answers[name] = generate(args.rust, args.model, prompt, limit, args.threads, True)
        print(f"[device] {name}: {answers[name][:60]}", flush=True)

    if args.save:
        args.golden.write_text(
            json.dumps(
                {
                    "cases": [
                        {"name": name, "prompt": prompt, "limit": limit}
                        for name, prompt, limit in CASES
                    ],
                    "answers": answers,
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n"
        )
        print(f"wrote {args.golden}")

    failures = 0
    if args.cpu:
        for name, prompt, limit in CASES:
            reference = generate(args.rust, args.model, prompt, limit, args.threads, False)
            where = first_difference(answers[name], reference)
            if where is None:
                print(f"[cpu] {name}: identical")
            else:
                print(f"[cpu] {name}: differs at character {where}")
                print(f"       device: {answers[name][where:where + 40]}")
                print(f"       cpu:    {reference[where:where + 40]}")

    if args.golden.exists() and not args.save:
        golden = json.loads(args.golden.read_text())["answers"]
        for name in golden:
            if golden[name] != answers.get(name):
                failures += 1
                where = first_difference(golden[name], answers.get(name, ""))
                print(f"[gate] {name}: differs from the golden file at character {where}")
        if not failures:
            print(f"[gate] {len(golden)} prompts match the golden file")
    elif not args.save:
        print("[gate] no golden file; run with --save to write one")

    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
