#!/usr/bin/env python3
"""End-to-end A/B for the unstaged Q8_0 projection kernel.

`RMI_VULKAN_Q8_COOPERATIVE_DIRECT=1` moves the Q8_0 decode projection off the
staging kernel (`q8_matmul_cooperative_dp4a.comp`, which copies the activation
into shared memory before touching the weights) onto the unstaged one
(`q8_matmul_cooperative_direct.comp`, which reads the activation where it is
used). The arithmetic is unchanged, so the output must stay bitwise identical;
this script checks that while measuring the wall clock and the decode segment.

Runs every model off and on, alternating the two so the GPU clock ramp moves
the same way for both, and reports the median of `--rounds` pairs.

    python3 tools/oracle/vulkan_q8_direct/bench_direct_kernel.py --rounds 5
"""

import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import time

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))

# Only the checkpoints that are already on this machine; every entry needs a
# Q8_0 GGUF because the kernel under test is the Q8_0 projection.
MODELS = [
    {
        "name": "Qwen3-0.6B",
        "model": "models/Qwen3-0.6B-GGUF/Qwen3-0.6B-Q8_0.gguf",
        "args": ["--prompt", "请用三句话介绍 Vulkan 图形管线。", "--max-tokens", "128", "--temp", "0"],
    },
    {
        "name": "Qwen3-4B",
        "model": "models/Qwen3-4B-GGUF/Qwen3-4B-Q8_0.gguf",
        "args": ["--prompt", "请用三句话介绍 Vulkan 图形管线。", "--max-tokens", "128", "--temp", "0"],
    },
    {
        "name": "gemma-4-E2B-It",
        "model": "models/gemma-4-e2b/gemma-4-E2B-it-Q8_0.gguf",
        "args": ["--prompt", "请用三句话介绍 Vulkan 图形管线。", "--max-tokens", "128", "--temp", "0"],
    },
    {
        "name": "Aion-2.3B",
        "model": "models/Aion-1.0-Instruct-2.3B/Aion-2.3B-Q8_0.gguf",
        "args": ["--prompt", "请用三句话介绍 Vulkan 图形管线。", "--max-tokens", "128", "--temp", "0"],
    },
    {
        "name": "Fun-ASR-MLT-Nano-2512",
        "model": "models/Fun-ASR-MLT-Nano-2512/Fun-ASR-MLT-Nano-2512-Q8_0.gguf",
        "args": ["--audio", "models/Fun-ASR-MLT-Nano-2512/ko.wav", "--language", "ko", "--max-tokens", "128"],
    },
    {
        "name": "Breeze-TTS-2",
        "model": "models/Breeze-TTS-2/breeze-tts-2-Q8_0.gguf",
        "args": [
            "--tts",
            "--mmproj", "models/Breeze-TTS-2/breeze-tts-2-mmproj-F32.gguf",
            "--prompt", "今天天气不错。",
            "--seed", "42",
        ],
    },
]

DECODE_LINE = re.compile(r"\[(\d+) output tokens in (\d+)ms\]")
GENERATE_LINE = re.compile(r"Generate: (\d+) tokens, ([0-9.]+)s")


def run(binary, entry, direct, threads):
    """Run one generation and return the wall clock, the decode time and the text."""
    args = list(entry["args"])
    if "--out" in args:
        index = args.index("--out") + 1
        args[index] = f"/tmp/opencode/breeze-{int(direct)}-{time.time_ns()}.wav"
    env = dict(os.environ)
    env["RMI_VULKAN_Q8_COOPERATIVE_DIRECT"] = "1" if direct else "0"
    command = [
        binary,
        "--model", entry["model"],
        "--compute", "vulkan",
        "--threads", str(threads),
        *args,
    ]
    started = time.monotonic()
    result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True, env=env, timeout=3600)
    elapsed = time.monotonic() - started
    if result.returncode:
        return {"error": result.stderr.strip()[-400:]}
    stdout = result.stdout.strip()
    if "\nOutput: " in stdout:
        text = stdout.split("\nOutput: ", 1)[1].strip()
    else:
        text = stdout
    # The trailing "[N output tokens in Xms]" line carries a timing, so it
    # differs between runs; the text itself must not.
    text = re.sub(r"\n*\[\d+ output tokens in \d+ms\]$", "", text).strip()
    decode_ms = None
    tokens = None
    for match in DECODE_LINE.finditer(stdout):
        tokens = int(match.group(1))
        decode_ms = int(match.group(2))
    generate = GENERATE_LINE.search(result.stderr)
    if generate:
        tokens = int(generate.group(1))
        decode_ms = float(generate.group(2)) * 1000.0
    return {"seconds": elapsed, "text": text, "decode_ms": decode_ms, "tokens": tokens}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", default="target/release-fast/rust-model-inference")
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--output", default="target/vulkan_q8_direct/bench.json")
    parser.add_argument("--only", nargs="*", default=None)
    args = parser.parse_args()
    binary = os.path.abspath(args.binary)
    rows = []
    for entry in MODELS:
        if args.only and entry["name"] not in args.only:
            continue
        print(f"=== {entry['name']} ===", flush=True)
        off, on, off_ms, on_ms = [], [], [], []
        texts = set()
        failed = None
        for _ in range(args.rounds):
            for direct, bucket in ((False, off), (True, on)):
                outcome = run(binary, entry, direct, args.threads)
                if outcome.get("error"):
                    failed = outcome["error"]
                    break
                bucket.append(outcome["seconds"])
                if outcome.get("decode_ms"):
                    (off_ms if not direct else on_ms).append(outcome["decode_ms"])
                if outcome["text"]:
                    texts.add(outcome["text"])
            if failed:
                break
        if failed:
            print(f"  ERROR: {failed[:300]}", flush=True)
            continue
        median_off = statistics.median(off)
        median_on = statistics.median(on)
        row = {
            "name": entry["name"],
            "model": entry["model"],
            "off_seconds": [round(value, 3) for value in off],
            "on_seconds": [round(value, 3) for value in on],
            "median_off": round(median_off, 3),
            "median_on": round(median_on, 3),
            "delta_percent": round((median_on - median_off) / median_off * 100, 2),
            "identical_output": len(texts) == 1,
        }
        if off_ms and on_ms:
            row["decode_ms_off"] = statistics.median(off_ms)
            row["decode_ms_on"] = statistics.median(on_ms)
            row["decode_delta_percent"] = round(
                (row["decode_ms_on"] - row["decode_ms_off"]) / row["decode_ms_off"] * 100, 2)
            row["tokens"] = outcome["tokens"]
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(rows, handle, ensure_ascii=False, indent=2)
    print(f"\nwrote {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
