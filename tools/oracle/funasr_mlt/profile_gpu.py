#!/usr/bin/env python3
"""Measure FunASR device execution with Vulkan timestamps from the CLI."""
import argparse
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import time

from verify import FORMATS, THREADS, MAX_TOKENS

COMPUTE_KERNEL_OVERRIDES = (
    "RMI_GPU_F16_TILED", "RMI_GPU_FUSED_ATTENTION", "RMI_GPU_Q8_COMPACT",
)


def profile(log):
    phases = defaultdict(lambda: defaultdict(float))
    counts = defaultdict(Counter)
    setup = {name: float(ms) for name, ms in re.findall(r"\[gpu setup\] (\w+)=([\d.]+)ms", log)}
    for line in log.splitlines():
        if not line.startswith("[gpu time]"):
            continue
        intervals = [(name, float(us)) for name, us in re.findall(r"([\w.]+)=(-?[\d.]+)us", line)]
        labels = {name for name, _ in intervals}
        if "encoder.matmul" in labels or "encoder.layer_norm" in labels:
            phase = "encoder"
        elif "decoder.prefill" in labels:
            phase = "prefill"
        elif "decoder.token" in labels:
            phase = "token"
        else:
            continue
        if any(us < 0 for _, us in intervals):
            raise RuntimeError(f"non-monotonic device timestamps in {phase}")
        counts[phase]["submissions"] += 1
        for name, us in intervals:
            phases[phase][name] += us / 1000
            counts[phase][name] += 1
    if counts["encoder"]["encoder.matmul"] != 294 or counts["encoder"]["encoder.attention"] != 72:
        raise RuntimeError("encoder timestamp coverage is incomplete")
    if not counts["prefill"]["submissions"] or not counts["token"]["submissions"]:
        raise RuntimeError("decoder timestamp coverage is incomplete")
    wall = {}
    for name, pattern in (("encoder", r"Encoder:.*?, ([\d.]+)s"),
                          ("generate", r"Generate:.*?, ([\d.]+)s"),
                          ("total", r"Total: ([\d.]+)s")):
        wall[name] = float(re.search(pattern, log).group(1)) * 1000
    return {"setup_ms": setup, "wall_ms": wall, "device_ms": phases,
            "device_total_ms": {key: sum(values.values()) for key, values in phases.items()},
            "counts": counts}


def profile_env(variant):
    env = dict(os.environ, RMI_GPU_TIMESTAMPS="1", RMI_COMPUTE_TRACE="1",
               RMI_GPU_Q8_TRANSPOSED=str(int(variant == "q8-transposed")))
    env.pop("RMI_GPU_KQUANT_TILED", None)
    if variant not in ("auto", "kernel-control"):
        env["RMI_GPU_KQUANT_TILED"] = str(int(variant == "kquant-tiled"))
    if variant == "kernel-control":
        env.update({key: "0" for key in COMPUTE_KERNEL_OVERRIDES})
    for key in ("RMI_PARITY_TRACE", "RMI_PARITY_FILTER", "RMI_GPU_LINEAR_PROFILE"):
        env.pop(key, None)
    return env


def summarize(selected):
    return {
        "total_device_ms": statistics.median(sum(row["device_total_ms"].values()) for row in selected),
        "device_total_ms": {phase: statistics.median(row["device_total_ms"][phase] for row in selected)
                            for phase in selected[0]["device_total_ms"]},
        "device_ms": {phase: {name: statistics.median(row["device_ms"][phase][name] for row in selected)
                              for name in values}
                      for phase, values in selected[0]["device_ms"].items()},
        "setup_ms": {name: statistics.median(row["setup_ms"][name] for row in selected)
                     for name in selected[0]["setup_ms"]},
        "wall_ms": {name: statistics.median(row["wall_ms"][name] for row in selected)
                    for name in selected[0]["wall_ms"]},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=Path("models/Fun-ASR-MLT-Nano-2512"))
    parser.add_argument("--bin", type=Path, default=Path("target/release-fast/rust-model-inference"))
    parser.add_argument("--formats", nargs="+", choices=FORMATS, default=list(FORMATS))
    parser.add_argument("--variant", choices=("auto", "row", "kquant-tiled", "q8-transposed", "kernel-control"), default="auto")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--control-output", type=Path, help="Alternate automatic and kernel-control runs")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("repeats must be positive")
    outputs = {args.variant: args.output}
    if args.control_output is not None:
        if args.variant != "auto" or args.control_output.resolve() == args.output.resolve():
            parser.error("control comparison requires the auto variant and distinct outputs")
        outputs["kernel-control"] = args.control_output
    envs = {variant: profile_env(variant) for variant in outputs}
    if args.control_output is not None:
        for key in COMPUTE_KERNEL_OVERRIDES:
            envs["auto"].pop(key, None)
    work = args.models.resolve() / f"gpu-profile-{time.time_ns()}"
    work.mkdir()
    reports = {variant: dict(variant=variant,
                             kernel_overrides={key: envs[variant].get(key) for key in COMPUTE_KERNEL_OVERRIDES},
                             runs=[], summary={}) for variant in outputs}
    for quant in args.formats:
        model = args.models / f"Fun-ASR-MLT-Nano-2512-{quant}.gguf"
        command = [str(args.bin.resolve()), "--model", str(model), "--audio", str(args.models / "ko.wav"),
                   "--language", "ko", "--threads", str(THREADS), "--max-tokens", str(MAX_TOKENS),
                   "--compute", "vulkan"]
        for repeat in range(args.repeats):
            order = list(outputs) if repeat % 2 == 0 else list(reversed(outputs))
            for variant in order:
                result = subprocess.run(command, env=envs[variant], capture_output=True, text=True, check=True, timeout=300)
                log = work / f"{variant}-{quant}-{repeat}.log"
                log.write_text(result.stderr)
                row = dict(format=quant, repeat=repeat, text=result.stdout.strip(), log=str(log), **profile(result.stderr))
                reports[variant]["runs"].append(row)
                print(quant, variant, repeat,
                      {key: round(value, 2) for key, value in row["device_total_ms"].items()}, flush=True)
        texts = set()
        for variant, report in reports.items():
            selected = [row for row in report["runs"] if row["format"] == quant]
            texts.update(row["text"] for row in selected)
            report["summary"][quant] = summarize(selected)
        if len(texts) != 1:
            raise RuntimeError(f"transcript mismatch for {quant}")
        for variant, report in reports.items():
            outputs[variant].write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
