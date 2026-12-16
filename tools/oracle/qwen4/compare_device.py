#!/usr/bin/env python3
"""Qwen4 CPU vs experimental Vulkan head, using full-vocabulary checkpoints."""

import argparse
import array
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import tempfile
import time


# Allow reduced/combined precision in prepared device GEMV, but require close
# scores across the complete vocabulary and exact greedy IDs in the common path.
MAX_REL_RMSE = 0.003
MAX_ABSOLUTE_ERROR = 0.05
CHECKPOINT = "qwen4.output_logits"


def read_trace(path):
    for line in path.read_text().splitlines():
        row = json.loads(line)
        if row["name"] != CHECKPOINT:
            continue
        data = array.array("f")
        data.frombytes(Path(row["binary_path"]).read_bytes())
        if sys.byteorder != "little":
            data.byteswap()
        if len(data) != row["len"] or not row["finite"]:
            raise ValueError(f"incomplete or non-finite logits at step {row['step']}")
        yield row["step"], data


def run(args, directory, backend):
    trace = directory / f"{backend}.jsonl"
    env = os.environ | {
        "RMI_QWEN4_VULKAN_HEAD": "1",
        "RMI_COMPUTE_TRACE": "1",
        "RMI_PARITY_TRACE": str(trace),
        "RMI_PARITY_FILTER": CHECKPOINT,
        "RUST_QWEN35_DEBUG_LOGITS": "1",
    }
    command = [str(args.rust), "--model", str(args.model), "--prompt", args.prompt,
               "--max-tokens", str(args.tokens), "--max-context", "64", "--threads",
               str(args.threads), "--temp", "0", "--compute", backend]
    started = time.monotonic()
    proc = subprocess.run(command, env=env, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True, timeout=600)
    wall = time.monotonic() - started
    log = proc.stdout
    (directory / f"{backend}.log").write_text(log)
    if proc.returncode:
        raise RuntimeError(f"{backend} exited {proc.returncode}: {log[-1500:]}")
    rows = list(read_trace(trace))
    n_vulkan = log.count("scope=qwen4.output backend=Vulkan rows=1")
    requested = len(rows) if backend == "auto" else 0
    if not rows or n_vulkan != requested:
        raise RuntimeError(f"{backend}: accepted Vulkan heads={n_vulkan}, expected={requested}: {log[-1600:]}")
    timings_us = [int(v) for v in re.findall(r"qwen4\.output (?:backend=Cpu )?elapsed_us=(\d+)", log)]
    prompt_match = re.search(r"\[RUST_TOKENS\].*?ids=(\[[^\n]+\])", log)
    if not prompt_match:
        raise ValueError(f"{backend}: missing prompt ID trace")
    return json.loads(prompt_match.group(1)), rows, {
        "process_wall_s": wall,
        "accepted_vulkan_rows": n_vulkan,
        "head_first_ms": timings_us[0] / 1000,
        "head_warm_median_ms": statistics.median(timings_us[1:]) / 1000 if len(timings_us) > 1 else None,
        "generation_timing": next((l for l in log.splitlines() if "generation_total=" in l), None),
    }


def compare(args, directory):
    cp, cpu, cpu_timing = run(args, directory, "cpu")
    ap, auto, auto_timing = run(args, directory, "auto")
    if cp != ap or [r[0] for r in cpu] != [r[0] for r in auto]:
        raise ValueError("prompt ID or output row mismatch")
    rows = []
    for (step, expected), (_, actual) in zip(cpu, auto):
        if len(expected) != len(actual):
            raise ValueError(f"vocabulary length mismatch at {step}")
        denom = sum(a * a for a in expected)
        error = sum((a - b) ** 2 for a, b in zip(expected, actual))
        relative = math.sqrt(error / max(denom, 1e-12))
        max_abs = max(abs(a - b) for a, b in zip(expected, actual))
        cpu_id = max(range(len(expected)), key=expected.__getitem__)
        gpu_id = max(range(len(actual)), key=actual.__getitem__)
        rows.append(dict(step=step, vocab=len(actual), relative_rmse=relative,
                         max_abs=max_abs, cpu_id=cpu_id, vulkan_id=gpu_id))
        if cpu_id != gpu_id or relative > MAX_REL_RMSE or max_abs > MAX_ABSOLUTE_ERROR:
            break  # after this step, the generated prefixes may no longer match
    print(json.dumps(dict(prompt_ids=cp, rows=rows, cpu=cpu_timing, auto=auto_timing), indent=2))
    return 0 if len(rows) == len(cpu) and all(
        r["cpu_id"] == r["vulkan_id"] and r["relative_rmse"] <= MAX_REL_RMSE
        and r["max_abs"] <= MAX_ABSOLUTE_ERROR for r in rows) else 1


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("--rust", type=Path, default=Path("target/release-fast/rust-model-inference"))
    p.add_argument("--prompt", default="你好，请介绍一下你自己。")
    p.add_argument("--tokens", type=int, default=6)
    p.add_argument("--threads", type=int, default=16)
    p.add_argument("--artifacts", type=Path, help="create this directory and retain traces/logs")
    args = p.parse_args()
    if args.artifacts:
        args.artifacts.mkdir()
        return compare(args, args.artifacts.resolve())
    with tempfile.TemporaryDirectory(prefix="qwen4-device-") as tmp:
        return compare(args, Path(tmp))


if __name__ == "__main__":
    raise SystemExit(main())
