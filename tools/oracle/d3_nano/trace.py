#!/usr/bin/env python3
"""Run the shared D3 trace/compare harness with the d3.1-nano identity."""
import subprocess
import sys
from pathlib import Path


def main():
    shared = Path(__file__).resolve().parents[1] / "d3_turbo" / "trace.py"
    command = [
        sys.executable,
        str(shared),
        "--model-name",
        "vllm-sr/d3.1-nano",
        "--source-revision",
        "2026-11-12T16:10:00+00:00",
        *sys.argv[1:],
    ]
    raise SystemExit(subprocess.call(command))


if __name__ == "__main__":
    main()
