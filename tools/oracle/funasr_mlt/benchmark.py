#!/usr/bin/env python3
"""Matched, untraced CLI and warmed HTTP timings for bundled FunASR."""
import argparse
import json
import os
from pathlib import Path
import re
import socket
import statistics
import subprocess
import tempfile
import time

from verify import FORMATS, THREADS, MAX_TOKENS, http_request, wait_server


def stages(log):
    result = {}
    for name, pattern in (("encoder", r"Encoder:.*?, ([0-9.]+)s"),
                          ("generate", r"Generate:.*?, ([0-9.]+)s"),
                          ("total", r"Total: ([0-9.]+)s")):
        matches = re.findall(pattern, log)
        if matches:
            result[name] = float(matches[-1])
    return result


def cli(binary, common, wav, env):
    started = time.monotonic()
    result = subprocess.run([str(binary), *common, "--audio", str(wav), "--language", "ko"],
                            env=env, capture_output=True, text=True, check=True, timeout=300)
    return dict(seconds=time.monotonic() - started, text=result.stdout.strip(), **stages(result.stderr))


def http(binary, common, wav, env, repeats):
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    with tempfile.NamedTemporaryFile(mode="w+") as log:
        server = subprocess.Popen([str(binary), *common, "--host", "127.0.0.1", "--port", str(port)],
                                  stdout=log, stderr=log, env=env)
        try:
            wait_server(server, port)
            outcomes = []
            for index in range(repeats + 1):
                text, seconds = http_request(port, wav, "ko", True)
                stage = stages(Path(log.name).read_text())
                outcomes.append(dict(seconds=seconds, text=text, warmup=index == 0, **stage))
            return outcomes
        finally:
            server.terminate()
            try:
                server.wait(timeout=10)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before-cli", type=Path, required=True)
    parser.add_argument("--before-server", type=Path, required=True)
    parser.add_argument("--after-bin-dir", type=Path, default=Path("target/release-fast"))
    parser.add_argument("--models", type=Path, default=Path("models/Fun-ASR-MLT-Nano-2512"))
    parser.add_argument("--formats", choices=FORMATS, nargs="+", default=list(FORMATS))
    parser.add_argument("--policies", choices=("cpu", "auto", "vulkan"), nargs="+", default=["cpu", "auto", "vulkan"])
    parser.add_argument("--cli-repeats", type=int, default=2)
    parser.add_argument("--http-repeats", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.cli_repeats < 1 or args.http_repeats < 1:
        parser.error("repeat counts must be positive")
    versions = {"before": (args.before_cli.resolve(), args.before_server.resolve()),
                "after": (args.after_bin_dir.resolve() / "rust-model-inference",
                          args.after_bin_dir.resolve() / "rust-model-server")}
    env = dict(os.environ)
    for key in ("RMI_COMPUTE_TRACE", "RMI_PARITY_TRACE", "RMI_PARITY_FILTER",
                "RMI_GPU_LINEAR_PROFILE", "RMI_GPU_TIMESTAMPS", "RUST_GPU_SUBMIT_TRACE",
                "RUST_GPU_DISPATCH_TRACE"):
        env.pop(key, None)
    rows = []
    summary = []
    wav = args.models / "ko.wav"
    for quant in args.formats:
        model = args.models / f"Fun-ASR-MLT-Nano-2512-{quant}.gguf"
        for policy in args.policies:
            common = ["--model", str(model), "--compute", policy, "--threads", str(THREADS), "--max-tokens", str(MAX_TOKENS)]
            cases = []
            for repeat in range(args.cli_repeats):
                order = ("before", "after") if repeat % 2 == 0 else ("after", "before")
                for version in order:
                    cases.append(dict(version=version, entry="cli", warmup=False, **cli(versions[version][0], common, wav, env)))
            for version in ("before", "after"):
                cases.extend(dict(version=version, entry="http", **result)
                             for result in http(versions[version][1], common, wav, env, args.http_repeats))
            assert len({row["text"] for row in cases}) == 1, (quant, policy)
            rows.extend(dict(format=quant, policy=policy, **row) for row in cases)
            for entry in ("cli", "http"):
                pair = {}
                for version in ("before", "after"):
                    selected = [row for row in cases if row["entry"] == entry and row["version"] == version and not row["warmup"]]
                    pair[version] = {key: round(statistics.median(row[key] for row in selected), 3)
                                     for key in ("seconds", "encoder", "generate", "total") if all(key in row for row in selected)}
                summary.append(dict(format=quant, policy=policy, entry=entry, **pair))
                print(quant, policy, entry, pair, flush=True)
            args.output.write_text(json.dumps(dict(rows=rows, summary=summary), ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
