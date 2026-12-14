#!/usr/bin/env python3
"""Time MiniCPM5 HTTP generation or audit per-token Vulkan transfers."""

import argparse
import json
import math
import os
from pathlib import Path
import re
from statistics import median
import sys
import time
from types import SimpleNamespace

if __package__:
    from .verify import parse_sse, post, save, server, sha256
else:
    from verify import parse_sse, post, save, server, sha256


PROMPT = "Explain photosynthesis in one short paragraph."
COUNTERS = ("submissions", "static_upload_bytes", "host_write_bytes", "host_read_bytes")


def macos_usage_reader(pid):
    """Read only the benchmark child. Match rusage_info_v2 in sys/resource.h."""
    import ctypes as c

    class Usage(c.Structure):
        _fields_ = [("uuid", c.c_uint8 * 16)] + [(name, c.c_uint64) for name in (
            "user_time", "system_time", "pkg_idle_wkups", "interrupt_wkups", "pageins",
            "wired_size", "resident", "footprint", "proc_start", "proc_exit",
            "child_user", "child_system", "child_idle", "child_interrupts", "child_pageins",
            "child_elapsed", "read_bytes", "written_bytes",
        )]

    proc_pid_rusage = c.CDLL("/usr/lib/libproc.dylib", use_errno=True).proc_pid_rusage
    proc_pid_rusage.argtypes = [c.c_int, c.c_int, c.POINTER(Usage)]
    proc_pid_rusage.restype = c.c_int
    rusage_info_v2 = 2

    def snapshot():
        u = Usage()
        if proc_pid_rusage(pid, rusage_info_v2, c.byref(u)) != 0:
            error = c.get_errno()
            raise OSError(error, os.strerror(error))
        return {name: getattr(u, name) for name in ("pageins", "read_bytes", "resident", "footprint")}

    return snapshot


def request_usage(before, after):
    """I/O counters accumulate across requests. Sizes can shrink between calls."""
    return {**after, **{k: after[k] - before[k] for k in ("pageins", "read_bytes")}}


def stream_response(lines, start, *, clock=time.perf_counter):
    """Observe the client's first and last visible deltas, excluding role and usage events."""
    stamps = []
    text, reason, usage = parse_sse(lines, on_text=lambda: stamps.append(clock() - start))
    if not usage:
        raise ValueError("Missing SSE usage")
    rate = None
    if len(stamps) == usage["completion_tokens"] and len(stamps) > 1 and stamps[-1] > stamps[0]:
        rate = (len(stamps) - 1) / (stamps[-1] - stamps[0])
    timing = {"first_text_seconds": stamps[0] if stamps else None, "text_deltas": len(stamps),
              "last_text_seconds": stamps[-1] if stamps else None, "post_first_text_tps": rate}
    return {"usage": usage, "choices": [{"message": {"content": text}, "finish_reason": reason}]}, timing


def graph_counters(log):
    """Differences between cumulative snapshots at consecutive generated tokens."""
    stages = ("scope=minicpm5_moe.sample ", "scope=minicpm5_moe.sample_readback ")
    if not any(stage in log for stage in stages):
        stages = ("scope=minicpm5_moe.lm_head ",)
    snapshots = []
    capture = False
    for line in log.splitlines():
        if "scope=" in line:
            capture = any(stage in line for stage in stages) and "backend=Vulkan" in line
        elif capture and "device_cumulative" in line:
            fields = dict(re.findall(r"(\w+): (\d+)", line))
            snapshots.append({key: int(fields[key]) for key in COUNTERS})
            capture = False
    return snapshots


def delta(current, previous):
    return {name: value - previous.get(name, 0) for name, value in current.items()}


def weight_counters(log):
    """Count mapped file pages separately from copied weight bytes."""
    counters = {"weight_reused": "weight_reused=true" in log}
    for line in log.splitlines():
        if "graph=resident " in line and "weight_reused=" in line:
            fields = dict(re.findall(r"(\w+)=([\d.]+)", line))
            counters["mapped_weight_bytes"] = int(fields.get("mapped_bytes", 0))
            if "expert_window=" in line:
                counters["expert_window"] = "expert_window=true" in line
            for key in ("upload_ms", "init_ms"):
                if key in fields:
                    counters[key] = float(fields[key])
            break
    return counters


def generation_request(opts, tokens, *, reference=False):
    payload = {"messages": [{"role": "user", "content": opts.prompt}],
               "temperature": opts.temperature, "enable_thinking": False, "max_tokens": tokens}
    if reference:
        payload["chat_template_kwargs"] = {"enable_thinking": payload.pop("enable_thinking")}
        payload["cache_prompt"] = False
    for field in ("top_k", "top_p", "seed"):
        value = getattr(opts, field)
        if value is not None:
            payload[field] = value
    return payload


def check_reference_prefill(timings, tokens):
    if timings.get("cache_n") != 0 or timings.get("prompt_n") != tokens:
        raise ValueError(f"Expected a fresh {tokens}-token llama.cpp prefill, got {timings}")


def check_scheduler(mode, log):
    """Keep a planned fallback out of the resident comparison even without counters."""
    if mode in ("vulkan", "resident") and "arch=minicpm5_moe graph=host" in log:
        raise ValueError("Vulkan used the MiniCPM5 host scheduler. Measure it with --mode host.")


def check_prompt_lengths(policies):
    """Keep the prefill workload identical across phases, traces and backends."""
    lengths = set()
    for series in policies.values():
        lengths.update(series[key]["prompt_tokens"] for key in ("cold", "warmup"))
        for pair in series["samples"]:
            lengths.update(pair[key]["prompt_tokens"] for key in ("one", "full"))
    if len(lengths) != 1:
        raise ValueError(f"Inconsistent prompt lengths across measurements: {sorted(lengths)}")


def summary(samples):
    if not samples:
        raise ValueError("No samples")
    full = median(s["full"]["seconds"] for s in samples)
    one = median(s["one"]["seconds"] for s in samples)
    tokens = samples[0]["full"]["completion_tokens"]
    prompt_tokens = samples[0]["full"]["prompt_tokens"]
    if any(s["full"]["completion_tokens"] != tokens or
           s["one"]["prompt_tokens"] != prompt_tokens or s["full"]["prompt_tokens"] != prompt_tokens
           for s in samples):
        raise ValueError("Inconsistent token counts")
    return {"median_seconds": full, "median_one_seconds": one,
            "completion_tps": tokens / full,
            "estimated_decode_tps": (tokens - 1) / (full - one) if full > one else None,
            "repeatable_text": len({s["full"]["text"] for s in samples}) == 1}


def measure(opts, mode):
    directory = opts.output / mode
    directory.mkdir()
    env = os.environ.copy()
    for name in ("RMI_PARITY_TRACE", "RMI_PARITY_FILTER", "RMI_COMPUTE_TRACE",
                 "RMI_MINICPM5_DEVICE_GRAPH", "RMI_MINICPM5_MAPPED_WEIGHTS", "RMI_MINICPM5_GGML_ORDER"):
        env.pop(name, None)
    if mode in ("resident", "host"):
        env["RMI_MINICPM5_DEVICE_GRAPH"] = "1" if mode == "resident" else "0"
    if opts.resident_weights != "default":
        env["RMI_MINICPM5_MAPPED_WEIGHTS"] = "1" if opts.resident_weights == "mapped" else "0"
    if opts.trace:
        env["RMI_COMPUTE_TRACE"] = "1"
    reference = mode == "llama-cpu"
    args = ["--model", opts.model, "--threads", str(opts.threads)]
    if reference:
        args.extend(["--threads-batch", str(opts.threads), "--ctx-size", str(opts.context),
                     "--batch-size", str(opts.batch), "--ubatch-size", str(opts.batch),
                     "--cache-type-k", opts.kv, "--cache-type-v", opts.kv,
                     "--parallel", "1", "--n-gpu-layers", "0", "--flash-attn", "off",
                     "--no-warmup", "--no-cache-prompt", "--cache-ram", "0", "--no-ui"])
    else:
        args.extend(["--compute", "vulkan" if mode in ("host", "resident") else mode,
                     "--kv-cache", opts.kv, "--prefill-batch-size", str(opts.batch),
                     "--max-context", str(opts.context)])
    runtime = SimpleNamespace(bin_dir=opts.bin_dir, runtime_args=args)
    log = directory / "server.log"
    previous = {}
    with server(runtime, directory, env=env, executable=opts.llama_server) as (base, startup, pid):
        snapshot = macos_usage_reader(pid) if opts.process_io else None

        def request(label, n):
            nonlocal previous
            payload = generation_request(opts, n, reference=reference)
            stream_timing = {}
            if opts.stream:
                payload.update(stream=True, stream_options={"include_usage": True})
            offset = log.stat().st_size
            before = snapshot() if snapshot else None
            start = time.perf_counter()
            with post(base, "/v1/chat/completions", payload) as response:
                if opts.stream:
                    data, stream_timing = stream_response(response, start)
                else:
                    data = json.load(response)
            elapsed = time.perf_counter() - start
            after = snapshot() if snapshot else None
            save(directory / f"{label}.json", data)
            usage = data["usage"]
            if usage["completion_tokens"] != n:
                raise ValueError(f"{mode} {label} ended early: {usage}")
            if reference:
                check_reference_prefill(data.get("timings", {}), usage["prompt_tokens"])
            result = {"seconds": elapsed, "prompt_tokens": usage["prompt_tokens"],
                      "completion_tokens": n, "text": data["choices"][0]["message"]["content"]}
            result.update(stream_timing)
            if snapshot:
                result["process_io"] = request_usage(before, after)
            if opts.trace:
                with log.open("rb") as stream:
                    stream.seek(offset)
                    text = stream.read().decode("utf-8")
                snapshots = graph_counters(text)
                if mode in ("resident", "vulkan") and len(snapshots) != n:
                    raise ValueError(f"Expected {n} device samples, saw {len(snapshots)}")
                if snapshots:
                    result["per_step"] = [delta(cur, prev) for cur, prev in
                                          zip(snapshots, [previous, *snapshots])]
                    previous = snapshots[-1]
                result.update(weight_counters(text))
                result["sampler_boundary_replays"] = text.count("scope=minicpm5_moe.sample_boundary ")
            print(mode, label, round(elapsed, 4), flush=True)
            return result

        cold = request("cold", 1)
        warmup = request("warmup", opts.tokens)
        samples = [{"one": request(f"{i}-one", 1), "full": request(f"{i}-full", opts.tokens)}
                   for i in range(opts.repeat)]
    results = {"startup_seconds": startup, "cold": cold, "warmup": warmup, "samples": samples}
    if opts.process_io:
        results["task_usage_medians"] = {
            phase: {key: median(pair[phase]["process_io"][key] for pair in samples)
                    for key in cold["process_io"]}
            for phase in ("one", "full")
        }
    if mode in ("vulkan", "resident"):
        log_text = log.read_text(encoding="utf-8", errors="replace")
        check_scheduler(mode, log_text)
        results["expert_window"] = "expert_window=true" in log_text
    if not opts.trace:
        results.update(summary(samples))
        if opts.stream:
            for key in ("first_text_seconds", "post_first_text_tps"):
                values = [pair["full"][key] for pair in samples]
                results[f"median_{key}"] = median(values) if None not in values else None
    save(directory / "measurements.json", results)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--bin-dir", type=Path, default=Path("target/release"))
    parser.add_argument("--llama-server", type=Path,
                        help="Run a separate greedy CPU reference series with a pinned llama-server")
    parser.add_argument("--mode", action="append", choices=["cpu", "auto", "vulkan", "host", "resident"])
    parser.add_argument("--resident-weights", choices=["default", "copy", "mapped"], default="default",
                        help="Compare resident weight storage. Check mapped_weight_bytes with --trace.")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--kv", choices=["f16", "f32"], default="f16")
    parser.add_argument("--context", type=int, default=512)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--tokens", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=0)
    parser.add_argument("--top-k", type=int)
    parser.add_argument("--top-p", type=float)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--trace", action="store_true", help="Collect counters separately from timings")
    parser.add_argument("--stream", action="store_true",
                        help="Request Rust SSE with usage and time the first and last visible text deltas")
    parser.add_argument("--process-io", action="store_true",
                        help="On macOS, measure server reads, page-ins and memory outside each timed call")
    parser.add_argument("--prompt", default=PROMPT)
    opts = parser.parse_args()
    if opts.process_io and sys.platform != "darwin":
        parser.error("--process-io requires macOS libproc")
    if min(opts.repeat, opts.batch, opts.context, opts.threads) < 1 or opts.tokens < 2:
        parser.error("positive parameters and at least two generated tokens required")
    if not math.isfinite(opts.temperature) or opts.temperature < 0:
        parser.error("--temperature must be finite and nonnegative")
    if opts.top_k is not None and opts.top_k < 0:
        parser.error("--top-k must be nonnegative")
    if opts.top_p is not None and not 0 < opts.top_p <= 1:
        parser.error("--top-p must be in (0, 1]")
    if opts.seed is not None and not 0 <= opts.seed < 2**64:
        parser.error("--seed must fit in an unsigned 64-bit integer")
    if opts.llama_server and (opts.mode or opts.trace or opts.stream or opts.resident_weights != "default"
                              or opts.temperature != 0 or opts.top_k is not None
                              or opts.top_p is not None or opts.seed is not None):
        parser.error("--llama-server is a separate greedy JSON series without Vulkan flags or traces")
    opts.output.mkdir(parents=True, exist_ok=False)
    results = {"options": {k: str(v) if isinstance(v, Path) else v for k, v in vars(opts).items()},
               "server_sha256": sha256(opts.llama_server or opts.bin_dir / "rust-model-server"), "policies": {}}
    modes = ["llama-cpu"] if opts.llama_server else opts.mode or ["cpu", "vulkan", "host", "auto"]
    for mode in modes:
        results["policies"][mode] = measure(opts, mode)
        check_prompt_lengths(results["policies"])
        save(opts.output / "summary.json", results)
    # Hashing a multi-GB GGUF before an upload would warm the OS page cache.
    results["model_sha256"] = sha256(opts.model)
    save(opts.output / "summary.json", results)


if __name__ == "__main__":
    main()
