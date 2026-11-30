#!/usr/bin/env python3
"""Exercise the same chat turn through the CLI, JSON HTTP and SSE."""
import argparse
import json
import math
import os
from pathlib import Path
import re
import socket
import subprocess
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


def port():
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        return listener.getsockname()[1]


def post(base, endpoint, body):
    request = Request(
        base + endpoint,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    return urlopen(request, timeout=1200)


def generated_text(sse):
    done = False
    chunks = []
    for line in sse:
        if not line.startswith(b"data: "):
            continue
        if line.strip() == b"data: [DONE]":
            done = True
            continue
        payload = json.loads(line[6:])
        if "error" in payload:
            raise ValueError(payload["error"])
        for choice in payload.get("choices", []):
            chunks.append(choice["delta"].get("content") or "")
    if not done:
        raise ValueError("SSE stream did not finish")
    return "".join(chunks)


def jev_matches(cli, http):
    if type(cli) is not type(http):
        return False
    if isinstance(cli, dict):
        return cli.keys() == http.keys() and all(jev_matches(cli[k], http[k]) for k in cli)
    if isinstance(cli, list):
        return len(cli) == len(http) and all(jev_matches(a, b) for a, b in zip(cli, http))
    if isinstance(cli, float):
        # CLI prints shortest f32 decimals, while HTTP can serialize via a JSON f64 value.
        return math.isclose(cli, http, rel_tol=1e-6, abs_tol=1e-12)
    return cli == http


def score_jev(cli_bin, args, base, log_dir, env):
    context = "The sky is blue."
    question = "What color is the sky?"
    choices = ["Blue", "Red"]
    base_args = [cli_bin, *args, "--jev", "--jev-context", context,
                 "--jev-question", question, "--jev-output", "json"]
    option_args = [flag for choice in choices for flag in ("--jev-option", choice)]
    output = {}
    configs = [
        ("score", {"text": question, "options": choices}, {}, option_args),
        (
            "grouped", {"text": question, "groups": [{"label": "Color", "options": choices}]},
            {"mode": "block_choice"}, ["--jev-block", "Color", *option_args],
        ),
    ]
    for endpoint, task, fields, cli_options in configs:
        with post(base, f"/v1/jev/{endpoint}", {"context": context, "questions": [task], **fields}) as response:
            server = json.load(response)["results"][0]
        with (log_dir / f"jev-{endpoint}-cli.log").open("w") as log:
            raw = subprocess.run(
                [*base_args, *cli_options], check=True, text=True, stdout=subprocess.PIPE,
                stderr=log, env=env, timeout=1200,
            ).stdout
        cli = json.loads(raw)
        cli.pop("prefill_ms", None)
        server.pop("prefill_ms", None)
        if not jev_matches(cli, server):
            raise ValueError(f"JEV CLI and HTTP differ: {cli!r}, {server!r}")
        result = server if endpoint == "score" else server["groups"][0]
        if result["choice"] != "A":
            raise ValueError(f"Unexpected JEV choice: {result!r}")
        output[endpoint] = result
    return output


def output_backends(log_dir, policy, expected):
    traces = {}
    for path in (log_dir / "cli.log", log_dir / "server.log"):
        lines = path.read_text().splitlines()
        backends = {
            value.split("=", 1)[1]
            for line in lines if "scope=inkling2.output" in line
            for value in line.split() if value.startswith("backend=")
        }
        if not backends or (expected is not None and backends != {expected}):
            raise ValueError(f"{policy} on {path.name}: expected {expected}, observed {backends}")
        submissions = [
            int(match[1]) for line in lines if "device_cumulative" in line
            if (match := re.search(r"\bsubmissions: (\d+)", line))
        ]
        if "Vulkan" in backends and not any(submissions):
            raise ValueError(f"No Vulkan submissions in {path}")
        traces[path.name] = {
            "used": sorted(backends), "max_vulkan_submissions": max(submissions, default=0),
        }
    return traces


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binaries", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("compute", choices=["cpu", "auto", "vulkan"])
    parser.add_argument("log_dir", type=Path)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--kv-cache", choices=["f32", "f16"], default="f32")
    parser.add_argument("--expect-backend", choices=["Cpu", "Vulkan"])
    parser.add_argument("--jev", action="store_true")
    opts = parser.parse_args()
    opts.log_dir.mkdir(parents=True, exist_ok=True)
    args = [
        "--model", str(opts.model.resolve()), "--compute", opts.compute,
        "--threads", str(opts.threads), "--max-context", "512", "--kv-cache", opts.kv_cache,
    ]
    cli_bin, server_bin = [str((opts.binaries / exe).resolve()) for exe in
                           ("rust-model-inference", "rust-model-server")]
    env = {**os.environ, "RMI_COMPUTE_TRACE": "1"}
    question = "Say blue."
    start = time.monotonic()
    with (opts.log_dir / "cli.log").open("w") as log:
        cli = subprocess.run(
            [cli_bin, *args, "--prompt", question, "--no-thinking", "--temp", "0", "--max-tokens", "8"],
            check=True, text=True, stdout=subprocess.PIPE, stderr=log, env=env, timeout=1200,
        ).stdout.strip()
    cli_seconds = time.monotonic() - start
    local_port = port()
    base = f"http://127.0.0.1:{local_port}"
    with (opts.log_dir / "server.log").open("w") as log, subprocess.Popen(
        [server_bin, *args, "--host", "127.0.0.1", "--port", str(local_port)],
        stdout=log, stderr=subprocess.STDOUT, env=env,
    ) as server:
        try:
            until = time.monotonic() + 120
            while server.poll() is None and time.monotonic() < until:
                try:
                    with urlopen(base + "/v1/models", timeout=3) as ready:
                        json.load(ready)
                    break
                except URLError:
                    time.sleep(1)
            else:
                raise RuntimeError(f"server startup failed, exit={server.poll()}")
            endpoint = "/v1/chat/completions"
            request = {
                "messages": [{"role": "user", "content": question}],
                "temperature": 0, "max_tokens": 8, "enable_thinking": False,
            }
            with post(base, endpoint, request) as response:
                result = json.load(response)
            answer = result["choices"][0]["message"]["content"].strip()
            with post(base, endpoint, dict(request, stream=True)) as response:
                streamed = generated_text(response).strip()
            if not answer or cli != answer or answer != streamed:
                raise ValueError(f"CLI / JSON / SSE mismatch: {cli!r}, {answer!r}, {streamed!r}")
            if cli.casefold().rstrip(".!?") != "blue":
                raise ValueError(f"Expected a direct color answer with thinking disabled: {cli!r}")
            invalid = dict(request, max_tokens=1024, stream=True)
            try:
                with post(base, endpoint, invalid):
                    raise ValueError("context overflow accepted")
            except HTTPError as exc:
                if exc.code != 400:
                    raise
            jev = score_jev(cli_bin, args, base, opts.log_dir, env) if opts.jev else None
        finally:
            server.terminate()
            try:
                server.wait(timeout=10)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()
    expected = opts.expect_backend or {"cpu": "Cpu", "vulkan": "Vulkan"}.get(opts.compute)
    backends = output_backends(opts.log_dir, opts.compute, expected)
    print(json.dumps({
        "model": opts.model.name, "compute": opts.compute, "cli": cli,
        "http": answer, "sse": streamed, "overflow_http_status": 400,
        "kv_cache": opts.kv_cache, "backends": backends,
        "cli_seconds": cli_seconds, "usage": result.get("usage"), "jev": jev,
    }, indent=2))


if __name__ == "__main__":
    main()
