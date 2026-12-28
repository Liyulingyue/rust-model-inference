#!/usr/bin/env python3
"""Run the pinned official VoxLock ONNX reference and compare a Rust WAV."""

import argparse
import json
import sys
import time
import wave
from pathlib import Path

import numpy as np
import soundfile as sf

THRESHOLDS = {
    "fp32": {"max_abs": 5e-4, "rmse": 1e-4, "cosine": 0.99999},
    "fp16": {"max_abs": 1e-3, "rmse": 2e-4, "cosine": 0.99999},
    "int8": {"max_abs": 1e-2, "rmse": 2e-3, "cosine": 0.9999},
    "int8-full": {"max_abs": 2e-2, "rmse": 3e-3, "cosine": 0.9995},
}


def read_pcm16(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as wav:
        if wav.getnchannels() != 1 or wav.getsampwidth() != 2:
            raise ValueError(f"{path}: expected mono PCM16")
        data = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2")
    return data.astype(np.float64) / 32768.0


def metrics(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    if a.shape != b.shape:
        raise ValueError(f"length mismatch: rust={len(a)} oracle={len(b)}")
    diff = a - b
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    return {
        "max_abs": float(np.max(np.abs(diff))),
        "rmse": float(np.sqrt(np.mean(diff * diff))),
        "cosine": float(np.dot(a, b) / denom) if denom else 1.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--oracle-repo", required=True, type=Path)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--precision", choices=THRESHOLDS, default="fp32")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--rust-output", type=Path)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()

    sys.path.insert(0, str(args.oracle_repo))
    from voxlock.core import VoxLock, load_audio

    samples = load_audio(args.input)
    started = time.perf_counter()
    model = VoxLock(args.model_dir, precision=args.precision, threads=args.threads)
    load_seconds = time.perf_counter() - started
    started = time.perf_counter()
    output = model.isolate(samples)
    infer_seconds = time.perf_counter() - started
    sf.write(str(args.output), output, 16_000, subtype="PCM_16")

    report = {
        "precision": args.precision,
        "threads": args.threads,
        "input_seconds": len(samples) / 16_000.0,
        "model_load_seconds": load_seconds,
        "inference_seconds": infer_seconds,
        "total_seconds": load_seconds + infer_seconds,
    }
    if args.rust_output is not None:
        values = metrics(read_pcm16(args.rust_output), read_pcm16(args.output))
        limits = THRESHOLDS[args.precision]
        report["metrics"] = values
        report["thresholds"] = limits
        report["pass"] = (
            values["max_abs"] <= limits["max_abs"]
            and values["rmse"] <= limits["rmse"]
            and values["cosine"] >= limits["cosine"]
        )
    text = json.dumps(report, indent=2)
    if args.json is not None:
        args.json.write_text(text + "\n")
    print(text)
    if report.get("pass") is False:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
