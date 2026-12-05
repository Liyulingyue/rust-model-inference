"""Compare a real-weight CLI/HTTP PNG and optional native trace to the official reference."""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

RELATIVE_LIMITS = {
    "vae.encoded": 0.025,
    "dit.prediction": 0.06,
    "latent.corrected": 0.04,
}
CHECKPOINT_SHAPES = {"tile": (3, 1024, 1024), **dict.fromkeys(RELATIVE_LIMITS, (16, 128, 128))}
PSNR_LIMIT = 32.0


def metrics(actual, expected):
    actual, expected = actual.ravel(), expected.ravel()
    peak = error = scale = 0.0
    for start in range(0, actual.size, 1 << 20):
        end = start + (1 << 20)
        oracle = expected[start:end].astype(np.float64)
        delta = actual[start:end] - oracle
        peak = max(peak, float(np.abs(delta).max()))
        error += float(np.square(delta).sum())
        scale += float(np.square(oracle).sum())
    rmse = math.sqrt(error / actual.size)
    rms = math.sqrt(scale / actual.size)
    return peak, rmse, rmse / max(1e-12, rms)


def tile_starts(length):
    end = max(0, length - 1024)
    return list(range(0, end, 768)) + [end]


def overlap_pixels(length, positions):
    overlap = np.zeros(length, dtype=bool)
    for first, second in zip(positions, positions[1:]):
        overlap[second:first + 1024] = True
    return overlap


def pixel_metrics(actual, expected):
    max_abs, rmse, _ = metrics(actual, expected)
    return {"max_abs": max_abs, "rmse": rmse,
            "psnr_db": 20 * math.log10(255 / rmse) if rmse else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--oracle", type=Path, required=True)
    parser.add_argument("--png", type=Path, required=True)
    parser.add_argument("--trace", type=Path)
    parser.add_argument("--scale", type=int, choices=(1, 2, 4), required=True)
    args = parser.parse_args()
    oracle = np.asarray(Image.open(args.oracle / "oracle.png").convert("RGB"))
    png = np.asarray(Image.open(args.png).convert("RGB"))
    if oracle.shape != png.shape:
        raise SystemExit(f"PNG dimensions differ {oracle.shape} != {png.shape}")
    result = {"pixels": pixel_metrics(png, oracle)}
    height, width = png.shape[:2]
    rows, columns = tile_starts(height), tile_starts(width)
    overlap = overlap_pixels(height, rows)[:, None] | overlap_pixels(width, columns)[None, :]
    if overlap.any():
        result["overlap_pixels"] = pixel_metrics(png[overlap], oracle[overlap])
    failed = any(m["psnr_db"] is not None and m["psnr_db"] < PSNR_LIMIT for m in result.values())
    if args.trace:
        indices = defaultdict(int)
        traces = {}
        for line in args.trace.read_text().splitlines():
            record = json.loads(line)
            name = record["name"].removeprefix("kandinsky_imagesr.")
            if record.get("layer") is not None:
                name = f"{name}-{record['layer']}"
            index = indices[name]
            indices[name] += 1
            expected = args.oracle / f"{name}.{index}.f32"
            if not expected.is_file():
                continue
            actual = args.trace.with_name(Path(record["binary_path"]).name)
            v = np.memmap(actual, dtype="<f4", mode="r")
            ref = np.memmap(expected, dtype="<f4", mode="r")
            shape = CHECKPOINT_SHAPES.get(name)
            if shape is not None and (record.get("shape") != list(shape) or ref.size != math.prod(shape)):
                raise SystemExit(f"{name}.{index} expected shape {list(shape)}, got {record.get('shape')} "
                                 f"with {ref.size} reference values")
            if v.size != ref.size or not np.isfinite(v).all() or not np.isfinite(ref).all():
                raise SystemExit(f"Invalid shape or non-finite value in {actual}")
            peak, rms, rel = metrics(v, ref)
            limit = RELATIVE_LIMITS.get(name)
            if name == "tile":
                failed |= peak > (0.0 if args.scale == 1 else 2e-6)
            failed |= limit is not None and rel > limit
            traces[f"{name}.{index}"] = {"max_abs": peak, "rmse": rms, "relative_rmse": rel}
        missing = (set(RELATIVE_LIMITS) | {"tile"}) - {k.rsplit(".", 1)[0] for k in traces}
        if missing:
            raise SystemExit(f"Missing required stage comparisons {sorted(missing)}")
        tile_count = len(rows) * len(columns)
        for name in (*RELATIVE_LIMITS, "tile"):
            expected_count = len(list(args.oracle.glob(f"{name}.*.f32")))
            actual_count = sum(key.rsplit(".", 1)[0] == name for key in traces)
            if (actual_count, expected_count, indices[name]) != (tile_count,) * 3:
                raise SystemExit(f"{name}: compared {actual_count} of {tile_count} tiles "
                                 f"with {expected_count} reference and {indices[name]} native checkpoints")
        result["stages"] = traces
    print(json.dumps(result, indent=2))
    if failed:
        raise SystemExit("ImageSR comparison exceeded the recorded gates")


if __name__ == "__main__":
    main()
