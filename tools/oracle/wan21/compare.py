"""Compare Wan checkpoints plus decoded MP4 pixels, or report format quality drift."""
import argparse
import json
import math
from pathlib import Path

import imageio_ffmpeg
import numpy as np


def records(path):
    rows = {}
    for line in path.read_text().splitlines():
        record = json.loads(line)
        name = record["name"]
        if not name.startswith("wan21."):
            continue
        if name in rows:
            raise ValueError(f"multiple runs in {path}: duplicate {name}")
        rows[name] = record
    return rows


def values(row, trace):
    for field in ("token_ids", "usize_values"):
        if field in row:
            result = np.array(row[field], dtype=np.int64)
            break
    else:
        original = Path(row["binary_path"])
        current = original if original.exists() else trace.parent / original.name
        result = np.fromfile(current, dtype="<f4")
    return result.reshape(row["shape"])


def errors(a, b):
    a, b = a.astype(np.float64).ravel(), b.astype(np.float64).ravel()
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("non-finite comparison input")
    error = a - b
    ref, candidate = np.linalg.norm(a), np.linalg.norm(b)
    rmse = math.sqrt(np.mean(error * error))
    return {
        "relative_rmse": float(np.linalg.norm(error) / max(ref, 1e-30)),
        "cosine": float(np.dot(a, b) / (ref * candidate)) if ref and candidate else float(ref == candidate),
        "rmse": rmse,
        "max_abs": float(np.abs(error).max()),
    }


def frames(path):
    video = imageio_ffmpeg.read_frames(str(path), pix_fmt="rgb24")
    try:
        metadata = next(video)
        w, h = metadata["size"]
        return np.stack([np.frombuffer(frame, np.uint8).reshape(h, w, 3)
                         for frame in video]), metadata["fps"]
    finally:
        video.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference", type=Path)
    p.add_argument("candidate", type=Path)
    p.add_argument("--reference-video", type=Path)
    p.add_argument("--candidate-video", type=Path)
    p.add_argument("--checkpoints-only", action="store_true")
    p.add_argument("--seeded-noise", action="store_true",
                   help="apply floating-point tolerances to noise generated from a seed")
    p.add_argument("--format-drift", action="store_true",
                   help="report source-to-formatted quality separately from implementation parity")
    p.add_argument("--report", type=Path)
    args = p.parse_args()
    ref = records(args.reference)
    cand = records(args.candidate)
    timesteps = ref["wan21.timesteps"]["usize_values"]
    required = {f"wan21.{name}" for name in ("noise", "sigmas", "decoded", "timesteps",
                "token_ids.positive", "token_ids.negative", "text.positive", "text.negative")}
    for step, t in enumerate(timesteps):
        prefix = f"wan21.dit_s{step}_t{t}"
        required.update((f"wan21.flow.{step}", f"wan21.latent.{step}", f"{prefix}_patch"))
        for branch in ("cond", "uncond"):
            required.update(f"{prefix}_{branch}_{suffix}" for suffix in ("block0", "block29", "flow"))
    for label, rows in (("reference", ref), ("candidate", cand)):
        if required.difference(rows):
            raise ValueError(f"{label} missing checkpoints {sorted(required.difference(rows))}")
    checks = {}
    for name, row in ref.items():
        if name not in required:
            continue
        a, b = values(row, args.reference), values(cand[name], args.candidate)
        if a.shape != b.shape:
            raise ValueError(f"{name} expected {a.shape}, got {b.shape}")
        if a.dtype == np.int64 or (name == "wan21.noise" and not args.seeded_noise):
            checks[name] = {"exact": bool(np.array_equal(a, b))}
            checks[name]["passed"] = checks[name]["exact"]
        else:
            m = errors(a, b)
            if name.endswith(".decoded"):
                m["normalized_rmse"] = m["rmse"] / 2
                passed = m["normalized_rmse"] <= 0.015
            else:
                passed = m["relative_rmse"] <= 0.003 and m["cosine"] >= 0.9999
            checks[name] = dict(m, passed=passed)
    if not args.checkpoints_only:
        if args.candidate_video is None:
            p.error("supply --candidate-video or explicitly select --checkpoints-only")
        a, fps_a = frames(args.reference_video or args.reference.parent / "reference.mp4")
        b, fps_b = frames(args.candidate_video)
        shape = ref["wan21.decoded"]["shape"]
        expected = (shape[1], shape[2], shape[3], shape[0])
        if a.shape != expected or b.shape != expected or fps_a != fps_b:
            raise ValueError(f"video metadata mismatch: expected {expected}, got {a.shape}, {b.shape}, fps {fps_a}, {fps_b}")
        m = errors(a, b)
        m["normalized_rmse"] = m["rmse"] / 255
        checks["decoded_mp4"] = dict(m, passed=m["normalized_rmse"] <= 0.03)
    failures = [n for n, v in checks.items() if not v["passed"]]
    report = {"mode": "format quality drift" if args.format_drift else "implementation parity",
              "first_outside_threshold": next(iter(failures), None),
              "checked_mp4": not args.checkpoints_only, "checks": checks}
    text = json.dumps(report, indent=2)
    if args.report:
        args.report.write_text(text + "\n")
    print(text)
    return int(bool(failures) and not args.format_drift)


if __name__ == "__main__":
    raise SystemExit(main())
