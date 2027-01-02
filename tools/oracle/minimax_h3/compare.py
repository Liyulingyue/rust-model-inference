"""Compare a Rust H3 trace with the pinned reference or a second runtime trace."""

import argparse
import json
import math
import subprocess
from collections.abc import Mapping
from pathlib import Path

import numpy as np

RGB_RMSE = 0.02
PCM_REL_RMSE = 0.03

NAMES = {
    "h3.ids": "ids",
    "h3.text": "text.50",
    "h3.initial.video": "initial.video",
    "h3.initial.audio": "initial.audio",
    "h3.positions": "positions",
    "h3.tags": "tags",
    "h3.refined": "refined",
    "h3.latents.video": "latents.video",
    "h3.latents.audio": "latents.audio",
    "h3.video.rgb": "pixels",
    "h3.audio.pcm": "pcm",
}


def generated_sizes(width, height, frames):
    video_size = ((frames - 5) // 17 * 5 + 2) * (height // 32) * (width // 32) * 96
    audio_size = round(frames * 40 / 24) * 2 * 32
    return video_size, audio_size


def check_layout(arrays, width, height, frames):
    """Independently check the joint sequence even when both traces share a bug."""
    video_size, audio_size = generated_sizes(width, height, frames)
    tokens = arrays["ids"].size
    video = arrays["initial.video"].size
    audio = arrays["initial.audio"].size
    if not tokens or video < video_size or video % 96 or audio < audio_size or audio % 64:
        raise ValueError("invalid initial H3 layout")

    # The conditioner contributes one row per text or visual token. Each
    # latent row carries a 2x2 video patch or one channel of stereo audio.
    rows = tokens + video // 96 + audio // 32
    expected = {
        "text.50": tokens * 5120,
        "refined": tokens * 5376,
        "positions": rows * 3,
        "tags": rows,
        "pcm": audio_size // 32 * 800,
    }
    for key, values in arrays.items():
        if key.startswith("latents.video."):
            expected[key] = video
        elif key.startswith("latents.audio."):
            expected[key] = audio
        if key in expected and values.size != expected[key]:
            raise ValueError(f"{key} layout requires {expected[key]} values, got {values.size}")

    tags = arrays["tags"]
    target = rows - audio_size // 32 - video_size // 96
    video_start = rows - video_size // 96
    if (
        not np.isin(tags[:tokens], [0, 1]).all()
        or np.count_nonzero(tags[tokens:] == 0) != video // 96
        or np.count_nonzero(tags[tokens:] == 2) != audio // 32
        or not np.all(tags[target:video_start] == 2)
        or not np.all(tags[video_start:] == 0)
    ):
        raise ValueError("unexpected H3 modality tag layout")

    # Two implementations could both denoise the reference rows. Compare
    # each update with its own initial conditioning, excluding the target.
    for stream, size in (("video", video_size), ("audio", audio_size)):
        frozen = arrays[f"initial.{stream}"][:-size]
        if frozen.size:
            for key, values in arrays.items():
                if key.startswith(f"latents.{stream}.") and not compare(key, values[:-size], frozen)["ok"]:
                    raise ValueError(f"{key} changed the frozen reference rows")


def records(path, steps, *, width=32, height=32, frames=22):
    if steps < 2:
        raise ValueError("the H3 grid includes a terminal sigma")
    if min(width, height) <= 0 or width % 32 or height % 32 or frames < 22 or (frames - 5) % 17:
        raise ValueError("invalid video window geometry")
    # Each overlapping VAE window contributes 17 frames. Only the final
    # window emits its five tail frames. Check the cut before concatenation.
    windows = (frames - 5) // 17
    streams = {n: [] for n in NAMES.values()}
    order = []
    for line in path.read_text().splitlines():
        entry = json.loads(line)
        key = NAMES.get(entry["name"])
        if key is None:
            continue
        number = len(streams[key])
        if entry["occurrence"] != number or not entry["finite"]:
            raise ValueError(f"invalid occurrence or nonfinite {key}")
        if key == "pixels" or key.startswith("latents."):
            if entry["layer"] != number:
                raise ValueError(f"{key} index {entry['layer']} != {number}")
        if key == "pixels":
            count = 22 if number == windows - 1 else 17
            if number >= windows or entry["len"] != count * width * height * 3:
                raise ValueError(f"unexpected size or index for video window {number}")
        binary = Path(entry["binary_path"])
        if binary.stat().st_size != entry["len"] * 4 or entry["shape"] != [entry["len"]]:
            raise ValueError(f"{key} trace length mismatch")
        values = np.fromfile(binary, dtype="<f4")
        streams[key].append(values)
        order.append(key)
    expected = list(streams)[:7] + ["latents.video", "latents.audio"] * (steps - 1)
    expected += ["pixels"] * windows + ["pcm"]
    if order != expected:
        raise ValueError(f"incomplete, repeated or out-of-order trace, expected {expected}, got {order}")
    result = {}
    for key, chunks in streams.items():
        if key.startswith("latents."):
            for i, values in enumerate(chunks):
                result[f"{key}.{i}"] = values
        else:
            result[key] = np.concatenate(chunks)
    check_layout(result, width, height, frames)
    return result


def compare(key, actual, reference):
    if actual.shape != reference.shape or not actual.size:
        raise ValueError(f"{key} mismatched or empty shapes {actual.shape}, {reference.shape}")
    x, y = actual.astype(np.float64), reference.astype(np.float64)
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError(f"{key} contains nonfinite elements")
    if key in ("ids", "tags"):
        different = int(np.count_nonzero(x != y))
        return {"n": x.size, "mismatches": different, "ok": different == 0}
    if key == "pixels" and any(a.min() < 0 or a.max() > 1 for a in (x, y)):
        raise ValueError("expected normalized RGB values in [0, 1]")
    diff = x - y
    norm = np.linalg.norm(y)
    denom = norm * np.linalg.norm(x)
    cosine = float(x.dot(y) / denom) if denom else float(not np.any(x) and not np.any(y))
    rmse = float(np.sqrt(np.mean(diff * diff)))
    relative = float(np.linalg.norm(diff) / max(norm, 1e-12))
    peak = float(np.max(np.abs(diff)))
    if key == "pixels":
        ok = rmse <= RGB_RMSE
    elif key == "pcm":
        ok = relative <= PCM_REL_RMSE
    elif key == "positions":
        ok = peak <= 2e-4
    else:
        ok = relative <= 0.005 and cosine >= 0.9999
    return dict(n=x.size, rmse=rmse, rel_rmse=relative, cosine=cosine, max_abs=peak, ok=ok)


def reference(root, key):
    if key == "ids":
        return np.asarray(json.loads((root / "tokens.json").read_text())["ids"], dtype="<f4")
    return np.fromfile(root / f"{key}.f32", dtype="<f4")


def check_timeline(video, audio, frames):
    # An MP4 edit list can move a track without changing its duration.
    # Raw decoding alone discards the timestamps that expose this offset.
    v0, a0 = float(video["start_time"]), float(audio["start_time"])
    vd, ad = float(video["duration"]), float(audio["duration"])
    errors = (vd - frames / 24, vd - ad, v0 - a0, (v0 + vd) - (a0 + ad))
    if any(not math.isfinite(e) or abs(e) > 1 / 24 for e in errors):
        raise ValueError("invalid MP4 timeline or audio/video skew greater than one frame")


def check_mp4(path, arrays, width, height, frames):
    """Validate the stream contract and report codec loss separately from model parity."""
    path = path.resolve(strict=True)
    data = subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", path]
    )
    probe = json.loads(data)
    streams = probe["streams"]
    by_kind = {s["codec_type"]: s for s in streams}
    if len(streams) != 2 or by_kind.keys() != {"audio", "video"}:
        raise ValueError("expected one video and one audio stream")
    video, audio = by_kind["video"], by_kind["audio"]
    if "mp4" not in probe["format"]["format_name"].split(",") or (
        video["codec_name"],
        audio["codec_name"],
    ) != ("h264", "aac"):
        raise ValueError("expected an MP4 with H.264 video and AAC audio")
    if (video["width"], video["height"], int(video["nb_frames"]), video["avg_frame_rate"]) != (
        width,
        height,
        frames,
        "24/1",
    ):
        raise ValueError("unexpected video geometry, rate or frame count")
    if (audio["sample_rate"], audio["channels"]) != ("32000", 2):
        raise ValueError("expected stereo audio at 32 kHz")
    check_timeline(video, audio, frames)
    deltas = {}
    for key, options, dtype in [
        ("pixels", ["-map", "0:v:0", "-pix_fmt", "rgb24", "-f", "rawvideo"], "u1"),
        ("pcm", ["-map", "0:a:0", "-f", "f32le"], "<f4"),
    ]:
        raw = subprocess.check_output(["ffmpeg", "-v", "error", "-i", path, *options, "pipe:1"])
        x = np.frombuffer(raw, dtype=dtype).astype(np.float32)
        if key == "pixels":
            x /= 255
        y = arrays[key]
        # The AAC encoder can pad the last frame to 1024 samples per channel.
        if abs(x.size - y.size) > (2048 if key == "pcm" else 0):
            raise ValueError(f"unexpected decoded {key} length")
        n = min(x.size, y.size)
        delta = compare(key, x[:n], y[:n])
        del delta["ok"]
        deltas[key] = delta
    return {
        "bytes": path.stat().st_size,
        "video_codec": video["codec_name"],
        "audio_codec": audio["codec_name"],
        "aac_duration": float(audio["duration"]),
        "codec_delta": deltas,
    }


def measurements(arrays, oracle, source=None, *, width=32, height=32, frames=22):
    peer = isinstance(oracle, Mapping)
    if peer:
        if source is not None:
            raise ValueError("storage loss requires an independent reference")
        if not arrays or arrays.keys() != oracle.keys():
            raise ValueError("peer trace checkpoint set mismatch")

    # Each stream packs frozen reference rows before the generated suffix.
    # Check both regions independently so the longer one cannot mask errors.
    video_size, audio_size = generated_sizes(width, height, frames)

    def stream(key, actual, expected):
        score = compare(key, actual, expected)
        # A long clip or a loud channel can conceal a localized regression.
        # Keep compression errors outside these pre-encoding checks.
        if key == "pixels":
            if actual.size != frames * height * width * 3:
                raise ValueError("unexpected RGB frame count or dimensions")
            diff = np.subtract(actual, expected, dtype=np.float64).reshape(frames, -1)
            errors = np.sqrt(np.einsum("ij,ij->i", diff, diff) / diff.shape[1])
            score["worst_frame"] = int(errors.argmax())
            score["max_frame_rmse"] = float(errors.max())
            score["ok"] = score["ok"] and score["max_frame_rmse"] <= RGB_RMSE
        elif key == "pcm":
            if actual.size % 2:
                raise ValueError("incomplete stereo PCM pair")
            channels = [compare(key, actual[i::2], expected[i::2]) for i in range(2)]
            score["channel_rel_rmse"] = [ch["rel_rmse"] for ch in channels]
            score["ok"] = score["ok"] and all(ch["ok"] for ch in channels)
        elif key.startswith(("initial.", "latents.")):
            size = video_size if key.split(".")[1] == "video" else audio_size
            if not 0 < size <= expected.size:
                raise ValueError(f"{key} does not contain the full generated sequence")
            if size < expected.size:
                score["conditioning"] = compare(key, actual[:-size], expected[:-size])
                score["generated"] = compare(key, actual[-size:], expected[-size:])
        return score

    results = {}
    for key, actual in arrays.items():
        expected = oracle[key] if peer else reference(oracle, key)
        score = stream(key, actual, expected)
        if "generated" in score:
            score["ok"] = score["ok"] and score["conditioning"]["ok"] and score["generated"]["ok"]
        if source:
            loss = stream(key, expected, reference(source, key))
            # Geometry and generated noise are independent of weight precision.
            # Initial reference rows may differ because the VAEs use other weights.
            fixed = key in ("ids", "tags", "positions") or key.startswith("initial.")
            if fixed and not loss.get("generated", loss)["ok"]:
                raise ValueError(f"source and GGUF fixtures have different {key}")
            del loss["ok"]
            if "generated" in loss:
                del loss["conditioning"]["ok"]
                del loss["generated"]["ok"]
            score["storage_delta"] = loss
        results[key] = score
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True)
    baseline = parser.add_mutually_exclusive_group(required=True)
    baseline.add_argument("--oracle", type=Path)
    baseline.add_argument("--peer-trace", type=Path, help="compare two executions of the same request")
    parser.add_argument(
        "--source", type=Path, help="measure storage loss separately against original parameters"
    )
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--mp4", type=Path, help="also verify the final MP4 and measure codec error")
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--height", type=int, default=32)
    parser.add_argument("--frames", type=int, default=22)
    args = parser.parse_args()
    geometry = dict(width=args.width, height=args.height, frames=args.frames)
    oracle = args.oracle
    if args.peer_trace is not None:
        if args.source is not None:
            parser.error("--source requires --oracle")
        if args.trace.samefile(args.peer_trace):
            parser.error("--peer-trace must be a different execution")
        oracle = records(args.peer_trace, args.steps, **geometry)
    arrays = records(args.trace, args.steps, **geometry)
    results = measurements(arrays, oracle, args.source, **geometry)
    passed = all(item["ok"] for item in results.values())
    if args.mp4:
        results["media"] = check_mp4(args.mp4, arrays, args.width, args.height, args.frames)
    print(json.dumps(results, indent=2, allow_nan=False))
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
