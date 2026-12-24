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

**The thread count decides whether the gate can fail on its own.** The
host's projections split their work over the thread pool, and the order
the partial sums are added in follows the schedule, so the last bits of
a host result move with the load on the machine. The device path reads
those bits: the sparse attention picks its blocks with a threshold, and
a block that moves changes the rest of the answer. So a 16-thread run of
the same prompt can come back with a different answer after the machine
gets busy -- measured on the Nvidia box: 4 distinct answers in 8 runs
while a build was running, 1 distinct answer in 6 runs on an idle machine.
The gate therefore runs the device path on one thread, where the host's
reductions are in a fixed order and the answer does not move.

A golden file holds a *list* of accepted answers per prompt, so a
configuration whose answer is not reproducible can still be gated: the
run passes when its answer is one of the accepted ones. ``--save
--repeats N`` records the answers it saw, so the list covers the
variants that show up.

The CPU path is the reference: ``--cpu`` runs it too and reports how far
the two agree, which says whether a changed answer is a rounding
difference or a different model. The CPU path is far slower than the
device path, so it is a diagnostic and not part of the gate.

    # the golden file: what the accepted device path answers
    tools/oracle/qwen4/device_behavior_gate.py --save

    # the golden file, with the variants of a busy machine in it
    tools/oracle/qwen4/device_behavior_gate.py --save --repeats 8 --threads 16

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


def accepted_answers(entry):
    """The answers the golden file accepts for one prompt.

    The golden file holds a list, because a configuration whose answer is
    not reproducible has more than one accepted answer. A golden file
    written before that was the case holds a single string, and it is
    still read.
    """
    if isinstance(entry, str):
        return [entry]
    return list(entry)


def first_difference(left, right):
    """The character index where two answers part company, or None."""
    if left == right:
        return None
    for index, (a, b) in enumerate(zip(left, right)):
        if a != b:
            return index
    return min(len(left), len(right))


def closest(answer, known):
    """The accepted answer that agrees with this one for the longest."""
    best = None
    best_prefix = -1
    for candidate in known:
        index = 0
        for a, b in zip(answer, candidate):
            if a != b:
                break
            index += 1
        if index > best_prefix:
            best_prefix = index
            best = candidate
    return best


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", help="Qwen4 GGUF path, or first shard of a split set")
    parser.add_argument("--rust", default="./target/release-fast/rust-model-inference")
    parser.add_argument(
        "--threads",
        type=int,
        default=1,
        help="the thread count of the device run (1 keeps the answer reproducible)",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=1,
        help="how many times to run each prompt, for --save",
    )
    parser.add_argument("--save", action="store_true", help="write the golden file")
    parser.add_argument("--cpu", action="store_true", help="also run the CPU path")
    parser.add_argument("--golden", type=Path, default=GOLDEN)
    args = parser.parse_args()

    if not Path(args.rust).exists():
        sys.exit(f"{args.rust} does not exist; build it first")
    if args.repeats < 1:
        sys.exit("--repeats has to be at least 1")

    # The answers of this run, and the variants a repeated run saw.
    answers = {}
    variants = {}
    for name, prompt, limit in CASES:
        counts = {}
        for _ in range(args.repeats):
            answer = generate(args.rust, args.model, prompt, limit, args.threads, True)
            counts[answer] = counts.get(answer, 0) + 1
        # The most frequent answer first: it is the one the model says.
        ordered = sorted(counts, key=lambda text: -counts[text])
        answers[name] = ordered[0]
        variants[name] = ordered
        print(f"[device] {name}: {answers[name][:60]}", flush=True)

    if args.save:
        args.golden.write_text(
            json.dumps(
                {
                    "cases": [
                        {"name": name, "prompt": prompt, "limit": limit}
                        for name, prompt, limit in CASES
                    ],
                    "answers": {
                        name: variants[name] for name, _, _ in CASES
                    },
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
            known = accepted_answers(golden[name])
            if answers.get(name) in known:
                if len(known) == 1:
                    print(f"[gate] {name}: matches the golden file")
                else:
                    print(
                        f"[gate] {name}: matches one of the {len(known)} "
                        "accepted answers"
                    )
                continue
            failures += 1
            nearest = closest(answers.get(name, ""), known)
            where = first_difference(nearest or "", answers.get(name, ""))
            print(
                f"[gate] {name}: differs from every accepted answer "
                f"(closest at character {where})"
            )
        if not failures:
            print(f"[gate] {len(golden)} prompts match the golden file")
    elif not args.save:
        print("[gate] no golden file; run with --save to write one")

    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
