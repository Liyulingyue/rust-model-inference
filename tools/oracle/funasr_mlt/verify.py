#!/usr/bin/env python3
"""Compare real bundled FunASR CLI and HTTP requests to the pinned oracle."""

import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import time
import urllib.request


FORMATS = {
    "Q8_0": "419d350b220d5a1d398740ec1511c8ea751517f2157043a73a399b76b60f21e4",
    "Q4_K_M": "38c40bbaaf72f683acc8ac0ca2d37c6d34c5afecd475223b98285a16d1c01a7a",
    "Q5_K_M": "09cdca09adb2297fef0c285205b5437462a4f0ce7c7d4cc338f4783005dfd08e",
    "Q6_K": "0279ca04a597d723d0ddbb90ffc560ad12e9c9e2caf556886a7eec31da5f8f77",
    "F16": "f34f23f58a050a1b5bbc86376cc16adcf68bde9336a9238fd3a9f5a93c7b3829",
    "BF16": "379487163aace1d7d11b82d92571bbf9385f56d68b9723862110d76520e079ca",
}
CASES = (("ko", "ko"), ("en", "auto"))
THREADS = 8
MAX_TOKENS = 128
TRACE_FILTER = "asr.prompt_ids,asr.generated_ids,qwen3.resident_logits"


def trace_env(trace):
    return dict(os.environ, RMI_PARITY_TRACE=str(trace),
                RMI_PARITY_FILTER=TRACE_FILTER, RMI_COMPUTE_TRACE="1")


def run_command(command, stem, env=None):
    started = time.monotonic()
    with stem.with_suffix(".log").open("w") as log:
        result = subprocess.run(command, stdout=subprocess.PIPE, stderr=log,
                                text=True, env=env, timeout=300)
    elapsed = time.monotonic() - started
    stem.with_suffix(".txt").write_text(result.stdout)
    if result.returncode:
        raise RuntimeError(f"exit {result.returncode}: {stem.with_suffix('.log')}")
    return result.stdout.strip(), elapsed


def records(trace):
    if not trace.is_file():
        return {}
    return {value["name"]: value["token_ids"]
            for value in map(json.loads, trace.read_text().splitlines())
            if value["name"] in ("asr.prompt_ids", "asr.generated_ids")}


def reference(oracle, model, wav, hint, stem, backend):
    output = stem.with_suffix(".transcript")
    command = [str(oracle), "-m", str(model), "--backend", backend,
               "--threads", str(THREADS), "--kv-type", "f16", "--itn",
               "--timestamps", "none", "-o", str(output), str(wav)]
    if hint != "auto":
        command += ["-l", hint]
    _, elapsed = run_command(command, stem)
    log = stem.with_suffix(".log").read_text()
    token_ids = {}
    for name in ("prompt", "generated"):
        line = next(line for line in log.splitlines()
                    if line.startswith(f"oracle_{name}_ids:"))
        token_ids[f"asr.{name}_ids"] = list(map(int, line.split(":")[1].split()))
    return {"text": output.read_text().strip(), "ids": token_ids, "seconds": elapsed, "backend": backend}


def outcome(actual_text, trace, log, expected, policy, seconds):
    actual_ids = records(trace)
    counts = {
        scope: log.count(f"scope={scope} backend=Vulkan")
        for scope in ("host_linear", "funasr_attention", "resident_decoder", "funasr_resident_encoder")
    }
    resident = re.findall(r"compute funasr_resident projections=(\d+) attention=(\d+)", log)
    counts["resident_linear"] = sum(int(linear) for linear, _ in resident)
    counts["resident_attention"] = sum(int(attention) for _, attention in resident)
    gpu_linear = counts["host_linear"] + counts["resident_linear"]
    gpu_attention = counts["funasr_attention"] + counts["resident_attention"]
    counters = [dict((key, int(value)) for key, value in re.findall(r"(\w+): (\d+)", match))
                for match in re.findall(r"compute counters=device_cumulative ComputeStats \{([^}]+)\}", log)]
    cpu_decoder = log.count("scope=decoder backend=Cpu")
    cpu_linear = log.count("scope=host_linear backend=Cpu")
    cpu_attention = log.count("scope=funasr_attention backend=Cpu")
    if policy == "cpu":
        device_passed = not any(counts.values()) and cpu_decoder > 0
    elif policy == "vulkan":
        device_passed = (gpu_linear == 294 and gpu_attention == 72 and counts["funasr_resident_encoder"] == 1
                         and counts["resident_decoder"] > 0 and cpu_decoder == 0)
    else:
        device_passed = (gpu_linear > 0 and gpu_attention > 0
                         and (counts["resident_decoder"] > 0 or cpu_decoder > 0))
    device_passed = (device_passed and cpu_linear + gpu_linear == 294
                     and cpu_attention + gpu_attention == 72
                     and len(resident) == counts["funasr_resident_encoder"])
    prompt_equal = actual_ids.get("asr.prompt_ids") == expected["ids"]["asr.prompt_ids"]
    generated_equal = actual_ids.get("asr.generated_ids") == expected["ids"]["asr.generated_ids"]
    text_equal = actual_text == expected["text"]
    return dict(passed=prompt_equal and generated_equal and text_equal and device_passed,
                prompt_equal=prompt_equal, generated_equal=generated_equal,
                text_equal=text_equal, device_passed=device_passed,
                device_dispatches=counts, cpu_decoder_dispatches=cpu_decoder,
                cpu_linear_dispatches=cpu_linear, cpu_attention_dispatches=cpu_attention,
                final_device_counters=counters[-1] if counters else {},
                seconds=round(seconds, 3),
                text=actual_text, ids=actual_ids)


def http_request(port, wav, hint, multipart, max_tokens=MAX_TOKENS):
    fields = {"language": hint, "response_format": "json",
              "temperature": 0, "max_tokens": max_tokens}
    if multipart:
        boundary = "funasr-matrix-boundary"
        chunks = []
        for name, value in fields.items():
            chunks.append(f"--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n".encode())
        chunks.append(f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{wav.name}\"\r\nContent-Type: audio/wav\r\n\r\n".encode())
        chunks.extend([wav.read_bytes(), f"\r\n--{boundary}--\r\n".encode()])
        body, content_type, route = b"".join(chunks), f"multipart/form-data; boundary={boundary}", "transcriptions"
    else:
        fields["input"] = base64.b64encode(wav.read_bytes()).decode()
        body, content_type, route = json.dumps(fields).encode(), "application/json", "transcriptions_json"
    request = urllib.request.Request(f"http://127.0.0.1:{port}/v1/audio/{route}",
                                     data=body, headers={"Content-Type": content_type})
    started = time.monotonic()
    with urllib.request.urlopen(request, timeout=300) as response:
        value = json.load(response)
    return value["text"], time.monotonic() - started


def wait_server(server, port):
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        if server.poll() is not None:
            raise RuntimeError(f"server exited with status {server.returncode}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1):
                return
        except OSError:
            time.sleep(0.2)
    raise RuntimeError("server startup timeout")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=Path("models/Fun-ASR-MLT-Nano-2512"))
    parser.add_argument("--bin-dir", type=Path, default=Path("target/release-fast"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--grow-decoder-cache", action="store_true",
                        help="increase the second strict Vulkan HTTP request's KV capacity")
    parser.add_argument("--formats", nargs="+", choices=FORMATS, default=list(FORMATS))
    parser.add_argument("--policies", nargs="+", choices=("cpu", "auto", "vulkan"),
                        default=["cpu", "auto", "vulkan"])
    parser.add_argument("--official-reference", type=Path, default=None,
                        help="JSON from official_reference.py; replaces the transcribe.cpp oracle")
    args = parser.parse_args()
    models = args.models.resolve()
    binaries = args.bin_dir.resolve()
    work = models / f"matrix-{time.time_ns()}"
    work.mkdir()
    oracle = models / "transcribe.cpp/build/bin/transcribe-cli"
    official = json.loads(args.official_reference.read_text()) if args.official_reference else None
    result = {"work": str(work), "references": {}, "runs": []}
    if args.resume:
        result = json.loads(args.output.read_text())
        for row in result["runs"]:
            row.setdefault("work", result["work"])
        for references in result["references"].values():
            for row in references.values():
                row.setdefault("backend", "cpu")
        result["work"] = str(work)

    def store(quant, policy, entry, sample, row):
        result["runs"] = [old for old in result["runs"]
                          if (old["format"], old["policy"], old["entry"], old["sample"]) != (quant, policy, entry, sample)]
        result["runs"].append(dict(format=quant, policy=policy, entry=entry, sample=sample, work=str(work), **row))
        args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
        print(quant, policy, entry, sample, "PASS" if row["passed"] else "FAIL",
              row.get("seconds", row.get("error")), flush=True)

    def passed(quant, policy, entry, sample):
        return any(row["passed"] and (row["format"], row["policy"], row["entry"], row["sample"])
                   == (quant, policy, entry, sample) for row in result["runs"])

    for quant in args.formats:
        model = models / f"Fun-ASR-MLT-Nano-2512-{quant}.gguf"
        with model.open("rb") as stream:
            assert hashlib.file_digest(stream, "sha256").hexdigest() == FORMATS[quant], model
        expected = result["references"].get(quant)
        if expected is None and official is not None:
            expected = {}
            for sample, hint in CASES:
                entry = official[sample]
                ids = {name: list(values) for name, values in entry["ids"].items()}
                generated = ids.get("asr.generated_ids")
                if generated and generated[-1] == 151645:
                    # The official generate() keeps the trailing EOS; the trace stops before it.
                    ids["asr.generated_ids"] = generated[:-1]
                expected[sample] = {"text": entry["text"], "ids": ids,
                                    "seconds": entry.get("seconds", 0.0), "backend": "official"}
            result["references"][quant] = expected
        if expected is None:
            expected = {}
            # The pinned ggml CPU F16 path returns a repeated token 0 on M3 Max.
            backend = "metal" if quant == "F16" else "cpu"
            for sample, hint in CASES:
                expected[sample] = reference(oracle, model, models / f"{sample}.wav",
                                             hint, work / f"{quant}-oracle-{sample}", backend)
            result["references"][quant] = expected
        for policy in args.policies:
            common = ["--model", str(model), "--compute", policy,
                      "--threads", str(THREADS), "--max-tokens", str(MAX_TOKENS)]
            for sample, hint in CASES:
                if passed(quant, policy, "cli", sample):
                    continue
                stem = work / f"{quant}-{policy}-cli-{sample}"
                trace = stem.with_suffix(".jsonl")
                try:
                    text, elapsed = run_command([str(binaries / "rust-model-inference"), *common,
                                                 "--audio", str(models / f"{sample}.wav"),
                                                 "--language", hint], stem, trace_env(trace))
                    row = outcome(text, trace, stem.with_suffix(".log").read_text(),
                                  expected[sample], policy, elapsed)
                except Exception as error:
                    row = dict(passed=False, error=str(error))
                store(quant, policy, "cli", sample, row)
            if passed(quant, policy, "http-multipart", "ko") and passed(quant, policy, "http-json", "en"):
                continue
            with socket.socket() as listener:
                listener.bind(("127.0.0.1", 0))
                port = listener.getsockname()[1]
            stem = work / f"{quant}-{policy}-http"
            trace = stem.with_suffix(".jsonl")
            log_path = stem.with_suffix(".log")
            with log_path.open("w") as log:
                server = subprocess.Popen([str(binaries / "rust-model-server"), *common,
                                           "--host", "127.0.0.1", "--port", str(port)],
                                          stdout=log, stderr=log, env=trace_env(trace))
                try:
                    wait_server(server, port)
                    previous_row = None
                    for sample, hint in CASES:
                        entry = "http-multipart" if sample == "ko" else "http-json"
                        if passed(quant, policy, entry, sample):
                            continue
                        offset = log_path.stat().st_size
                        try:
                            budget = 1100 if args.grow_decoder_cache and policy == "vulkan" and sample == "en" else MAX_TOKENS
                            text, elapsed = http_request(port, models / f"{sample}.wav", hint, sample == "ko", budget)
                            with log_path.open() as stream:
                                stream.seek(offset)
                                segment_log = stream.read()
                            row = outcome(text, trace, segment_log, expected[sample], policy, elapsed)
                            row["max_tokens"] = budget
                            if previous_row and previous_row.get("device_dispatches", {}).get("funasr_resident_encoder") and row["device_dispatches"]["funasr_resident_encoder"]:
                                before = previous_row["final_device_counters"]
                                after = row["final_device_counters"]
                                row["resident_weight_reuse"] = bool(before and after and before["static_upload_bytes"] == after["static_upload_bytes"])
                                row["passed"] = row["passed"] and row["resident_weight_reuse"]
                                if args.grow_decoder_cache and policy == "vulkan" and sample == "en":
                                    row["decoder_cache_grew"] = bool(before and after and after["live_allocation_bytes"] > before["live_allocation_bytes"])
                                    row["passed"] = row["passed"] and row["decoder_cache_grew"]
                        except Exception as error:
                            row = dict(passed=False, error=str(error))
                        store(quant, policy, entry, sample, row)
                        previous_row = row
                finally:
                    server.terminate()
                    try:
                        server.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        server.kill()
                        server.wait()
    failures = [row for row in result["runs"] if not row["passed"]]
    result["summary"] = {
        "passed": len(result["runs"]) - len(failures),
        "prompt_ids": sum(len(row["ids"]["asr.prompt_ids"]) for row in result["runs"] if row.get("ids")),
        "generated_ids": sum(len(row["ids"]["asr.generated_ids"]) for row in result["runs"] if row.get("ids")),
        "formats": len(result["references"]),
    }
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(f"{len(result['runs']) - len(failures)}/{len(result['runs'])} passed", flush=True)
    return bool(failures)


if __name__ == "__main__":
    raise SystemExit(main())
