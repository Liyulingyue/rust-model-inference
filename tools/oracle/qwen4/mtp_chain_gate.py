#!/usr/bin/env python3
"""The Qwen4 speculative decode's gate: the tokens must not move.

The MTP path proposes tokens and the target verifies them. A rejection
puts the target's state back where the committed rows leave it, and the
round replays the accepted rows. If the rollback is wrong, the tokens
after the first rejection differ from the greedy ones -- so the gate is
the contract itself: **the speculative decode emits the greedy tokens**.

The comparison is inside one backend. The device path is not bit for bit
the host path (see ``device_behavior_gate.py``), so the device's greedy
tokens are the reference and the device's speculative tokens have to
match *those* -- not the host's.

The gate also insists that the round actually rejected a draft. A run
that accepts every draft never reaches the rollback, so it would pass
without testing it.

The token ids come from the parity trace, so the binary has to be built
with the ``parity-trace`` feature::

    cargo build --profile release-fast --features vulkan,parity-trace

    tools/oracle/qwen4/mtp_chain_gate.py \\
        models/Qwen4-35B-A3B-GGUF/Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf
"""

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

# The prompts. They are short, and they are the ones the device gate
# uses, so a change that moves the answers shows up in both gates.
CASES = (
    ("greeting", "你好，请介绍一下你自己。", 32),
    ("arithmetic", "1+1 等于几？只回答数字。", 8),
    ("translation", "把「今天天气很好」翻译成英文。", 16),
    ("poem", "写一句关于秋天的诗。", 24),
)

# The line the MTP path prints its acceptance on.
MTP_LINE = re.compile(r"\[mtp\] (\d+) rounds, (\d+)/(\d+) drafts accepted")


def token_ids(trace):
    """The generated token ids of a run."""
    rows = [json.loads(line) for line in trace.read_text().splitlines()]
    for row in reversed(rows):
        if row.get("name") == "qwen35.greedy_token_ids":
            return list(row["token_ids"])
    return []


def run(rust, model, prompt, limit, threads, draft, trace):
    """Run one prompt and return its token ids and its acceptance."""
    if trace.exists():
        trace.unlink()
    env = dict(os.environ)
    env["RMI_QWEN4_VULKAN_CHAIN"] = "1"
    env["RMI_PARITY_TRACE"] = str(trace)
    env["RMI_PARITY_FILTER"] = "qwen35.greedy_token_ids"
    command = [
        rust,
        "--model",
        model,
        "--prompt",
        prompt,
        "--max-tokens",
        str(limit),
        "--temp",
        "0",
        "--compute",
        "auto",
        "--threads",
        str(threads),
    ]
    if draft:
        command += ["--mtp-draft", str(draft)]
    done = subprocess.run(
        command,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if done.returncode != 0:
        raise RuntimeError(f"the run failed: {done.stderr[-2000:]}")
    match = MTP_LINE.search(done.stderr)
    accepted = drafted = rounds = 0
    if match:
        rounds, accepted, drafted = (int(part) for part in match.groups())
    return token_ids(trace), (rounds, accepted, drafted)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", help="Qwen4 GGUF path, or first shard of a split set")
    parser.add_argument("--rust", default="./target/release-fast/rust-model-inference")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--draft", type=int, default=2, help="drafts per round")
    args = parser.parse_args()

    if not Path(args.rust).exists():
        sys.exit(f"{args.rust} does not exist; build it first")
    if args.draft < 1:
        sys.exit("--draft has to be at least 1")

    failures = 0
    with tempfile.TemporaryDirectory(prefix="qwen4-mtp-gate-") as work:
        trace = Path(work) / "trace.jsonl"
        for name, prompt, limit in CASES:
            greedy, _ = run(args.rust, args.model, prompt, limit, args.threads, 0, trace)
            if not greedy:
                print(f"[gate] {name}: the greedy run produced no tokens")
                failures += 1
                continue
            speculative, (rounds, accepted, drafted) = run(
                args.rust, args.model, prompt, limit, args.threads, args.draft, trace
            )
            if speculative == greedy:
                print(
                    f"[gate] {name}: the speculative tokens are the greedy ones "
                    f"({len(greedy)} tokens, {accepted}/{drafted} drafts accepted "
                    f"over {rounds} rounds)"
                )
            else:
                failures += 1
                where = next(
                    (i for i, (a, b) in enumerate(zip(greedy, speculative)) if a != b),
                    min(len(greedy), len(speculative)),
                )
                print(f"[gate] {name}: differs from the greedy tokens at {where}")
                print(f"       greedy:      {greedy[where:where + 12]}")
                print(f"       speculative: {speculative[where:where + 12]}")
            # A round that accepts every draft never reaches the rollback,
            # so the gate would pass without testing it.
            if drafted and accepted == drafted:
                print(f"[gate] {name}: no draft was rejected; the rollback was not reached")
                failures += 1

    if failures:
        print(f"[gate] {failures} failures")
    else:
        print(f"[gate] {len(CASES)} prompts keep the greedy tokens")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
