#!/usr/bin/env python3
"""Compare the repository's parity-trace dumps against the llama.cpp oracle dumps.

Two sides, two formats:

* Repository side -- ``RMI_PARITY_TRACE`` writes a JSONL manifest plus one
  ``<trace>.<checkpoint name>.f32`` sidecar per checkpoint. The sidecar is
  **raw little-endian f32 with no header** (see ``src/parity_trace.rs``
  ``full_f32``).
* Oracle side -- ``RMI_JINA_AUDIO_MEL_DIR`` writes one ``<tag>.bin`` per
  tensor. The mel front-end dumps carry ``int64 rows, int64 cols`` followed by
  ``rows * cols`` f32; the graph dumps carry ``int32 ggml_type`` followed by
  ``int64 ne[4]`` and then the data (see ``mtmd-audio-mel-dump.patch`` and
  ``mtmd-graph-dump.patch``).

Every value is compared by its **raw bits**, not by a tolerance: a bit-level
oracle that allowed a tolerance would not be a bit-level oracle.

Usage::

    python3 tools/oracle/jina_audio/compare.py \
        --trace /tmp/rmi-trace/trace.jsonl \
        --oracle /tmp/rmi-jina-audio-dump
"""

import argparse
import struct
import sys
from pathlib import Path

# (repository checkpoint name, oracle dump tag, oracle dump kind)
PAIRS = [
    ("audio.pcm", "input_samples", "mel"),
    ("audio.hann_window", "hann", "mel"),
    ("audio.mel_filters", "filters", "mel"),
    ("audio.raw_log_mel", "mel_raw_0", "mel"),
    ("audio.normalized_mel", "mel_normalized_0", "mel"),
    ("omni.audio.after_conv1d", "graph_after_conv1d", "graph"),
    ("omni.audio.after_transformer", "graph_after_transformer", "graph"),
    ("omni.audio.projected", "graph_projected", "graph"),
]


def read_repo(trace: Path, name: str):
    path = Path(f"{trace}.{name}.f32")
    if not path.exists():
        return None
    data = path.read_bytes()
    if len(data) % 4:
        raise ValueError(f"{path} is not a whole number of f32")
    return list(struct.unpack(f"<{len(data) // 4}f", data))


def read_oracle(directory: Path, tag: str, kind: str):
    path = directory / f"{tag}.bin"
    if not path.exists():
        return None
    raw = path.read_bytes()
    if kind == "mel":
        rows, cols = struct.unpack_from("<qq", raw, 0)
        count = rows * cols
        offset = 16
    else:
        ne = struct.unpack_from("<qqqq", raw, 4)
        count = ne[0] * ne[1] * ne[2] * ne[3]
        offset = 36
    if len(raw) - offset < 4 * count:
        raise ValueError(f"{path} is shorter than its header claims")
    return list(struct.unpack_from(f"<{count}f", raw, offset))


def bits(value: float) -> bytes:
    return struct.pack("<f", value)


def compare(label: str, ours, theirs) -> bool:
    if ours is None or theirs is None:
        print(f"{label:32s} SKIP (repo={ours is not None}, oracle={theirs is not None})")
        return True
    if len(ours) != len(theirs):
        print(f"{label:32s} LENGTH {len(ours)} vs {len(theirs)}")
        return False
    differing = 0
    first = None
    worst = 0.0
    scale = 0.0
    for index, (a, b) in enumerate(zip(ours, theirs)):
        scale = max(scale, abs(a))
        if bits(a) != bits(b):
            differing += 1
            worst = max(worst, abs(a - b))
            if first is None:
                first = (index, a, b)
    if differing == 0:
        print(f"{label:32s} OK   {len(ours)}/{len(ours)} bit-identical")
        return True
    index, a, b = first
    print(
        f"{label:32s} DIFF {differing}/{len(ours)}; first at {index}: "
        f"repo={a!r} oracle={b!r}; worst |d|={worst:e} scale={scale:e}"
    )
    return False


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", required=True, type=Path,
                        help="the RMI_PARITY_TRACE jsonl path")
    parser.add_argument("--oracle", required=True, type=Path,
                        help="the RMI_JINA_AUDIO_MEL_DIR directory")
    args = parser.parse_args()

    ok = True
    for name, tag, kind in PAIRS:
        ok &= compare(name, read_repo(args.trace, name), read_oracle(args.oracle, tag, kind))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
