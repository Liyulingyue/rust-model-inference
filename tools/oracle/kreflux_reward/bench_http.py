#!/usr/bin/env python3
"""Measure resident `/v1/rerank` latency for one Kreflux GGUF and compute mode."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import socket
import statistics
import subprocess
import tempfile
import time
import urllib.request


QUERY = "How can I return a sorted copy of a Python list called values without changing the original?"
DOCUMENTS = [
    "Call sorted(values). It returns a new list and leaves values unchanged.",
    "Call values.sort(). It sorts the original list in place.",
]


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def request(port: int, body: bytes, expected_results: int) -> float:
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/rerank",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    start = time.perf_counter()
    with urllib.request.urlopen(req, timeout=600) as response:
        payload = response.read()
    elapsed = (time.perf_counter() - start) * 1000.0
    parsed = json.loads(payload)
    if len(parsed.get("results", [])) != expected_results:
        raise RuntimeError(f"unexpected rerank response: {parsed}")
    return elapsed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--compute", choices=("cpu", "auto", "vulkan"), default="cpu")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--documents", type=int, choices=(1, 2), default=1)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    port = free_port()
    start = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="kreflux-bench-") as temporary:
        log_path = Path(temporary) / "server.log"
        with log_path.open("w", encoding="utf-8") as log:
            process = subprocess.Popen(
                [
                    str(args.server),
                    "--model",
                    str(args.model),
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(port),
                    "--threads",
                    str(args.threads),
                    "--compute",
                    args.compute,
                ],
                stdout=subprocess.DEVNULL,
                stderr=log,
                text=True,
                env={**os.environ, "RMI_COMPUTE_TRACE": "1"},
            )
            try:
                deadline = time.time() + 600
                while time.time() < deadline:
                    if process.poll() is not None:
                        log.flush()
                        tail = log_path.read_text(
                            encoding="utf-8", errors="replace"
                        )[-4000:]
                        raise RuntimeError(
                            f"server exited before becoming ready:\n{tail}"
                        )
                    try:
                        with urllib.request.urlopen(
                            f"http://127.0.0.1:{port}/v1/models", timeout=2
                        ) as response:
                            if response.status == 200:
                                break
                    except OSError:
                        time.sleep(0.25)
                else:
                    raise TimeoutError("server did not become ready")
                startup_ms = (time.perf_counter() - start) * 1000.0
                body = json.dumps(
                    {
                        "query": QUERY,
                        "documents": DOCUMENTS[: args.documents],
                        "top_n": args.documents,
                    }
                ).encode()
                warmups = [
                    request(port, body, args.documents) for _ in range(args.warmups)
                ]
                samples = [
                    request(port, body, args.documents) for _ in range(args.repeats)
                ]
            finally:
                process.terminate()
                try:
                    process.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
        log_lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        trace = [
            line
            for line in log_lines
            if "backend=" in line
            or "compute requested=" in line
            or "compute counters=" in line
        ]
        result = {
            "compute": args.compute,
            "threads": args.threads,
            "documents": args.documents,
            "model": str(args.model),
            "startup_ms": startup_ms,
            "warmup_ms": warmups,
            "samples_ms": samples,
            "median_ms": statistics.median(samples),
            "compute_trace": trace,
        }
        text = json.dumps(result, indent=2) + "\n"
        print(text, end="")
        if args.output:
            args.output.write_text(text, encoding="utf-8")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
