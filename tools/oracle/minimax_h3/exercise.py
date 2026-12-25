"""Run a joint.py --end-to-end fixture through a real CLI or local HTTP server."""

import argparse
import base64
import collections
import hashlib
import json
import os
import re
import socket
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

import gguf

from .compare import NAMES, check_mp4, measurements, records


def check_bundle(path, case):
    """Keep the measurement labels tied to the split actually passed to Rust."""
    if case.get("vision_fp64"):
        raise ValueError("a vision sensitivity control cannot be used as the FP32 oracle")
    fields = gguf.GGUFReader(path).fields
    expected = {
        "general.architecture": "minimax_h3",
        "minimax_h3.partition": case["variant"],
        "minimax_h3.format": case["format"],
        "split.no": 0,
        "split.count": 27,
    }
    for key, value in expected.items():
        if key not in fields or fields[key].contents() != value:
            raise ValueError(f"expected {key}={value!r} in the first GGUF split")


def inputs(oracle, case):
    """Use the exact media that generated the conditioning sequence."""
    request = {k: case[k] for k in ("width", "height", "frames", "steps", "seed")}
    if case["frames"] <= 107:  # Last 17n + 5 grid point below 124.
        request["allow_short_video"] = True
    for key in ("flow_shift", "audio_flow_shift"):
        if key in case:
            request[key] = case[key]
    request.update(prompt=json.loads((oracle / "tokens.json").read_text())["prompt"], fps=24)
    kind = case["reference"]
    files = []
    if kind == "mixed":
        files = [("audio", "audio.wav"), ("video", "clip.mkv"), ("image", "reference.png")]
    elif kind == "both":
        files = [("first", "reference.png"), ("last", "last.png")]
    elif kind in ("image", "first", "last"):
        files = [(kind, "source.png" if case.get("resize_test") else "reference.png")]
    elif kind is not None:
        raise ValueError(f"unknown reference case {kind}")
    media = [(role, (oracle / name).read_bytes()) for role, name in files]
    if "keyframe_sha256" in case:
        if kind not in ("first", "last", "both") or case["keyframe_sha256"] != [
            hashlib.sha256(data).hexdigest() for _, data in media
        ]:
            raise ValueError("keyframe inputs differ from the encoded reference")
    if files:
        request.update(
            reference_image_short_edge=32,
            canvas_short_edge=32,
            references=[{"kind": k, "data": base64.b64encode(data).decode()} for k, data in media],
        )
    return request, [oracle / name for _, name in files]


def http(command, env, log, request, path, timeout):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def post(payload, expected):
        req = urllib.request.Request(
            f"{base}/v1/videos/generations",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        try:
            response = opener.open(req, timeout=timeout)
        except urllib.error.HTTPError as e:
            response = e
        with response:
            if response.status != expected:
                raise ValueError(f"expected HTTP {expected}, got {response.status}: {response.read(256)!r}")
            if expected == 200:
                if response.headers.get_content_type() != "video/mp4":
                    raise ValueError("server did not return video/mp4")
                return response.read()

    start = time.perf_counter()
    proc = subprocess.Popen(
        command + ["--host", "127.0.0.1", "--port", str(port)],
        env=env,
        stdout=log,
        stderr=subprocess.STDOUT,
    )
    try:
        while time.perf_counter() - start < 180:
            if proc.poll() is not None:
                raise RuntimeError(f"server startup failed, see {log.name}")
            try:
                with opener.open(base + "/health", timeout=1):
                    break
            except (urllib.error.URLError, TimeoutError):
                time.sleep(0.1)
        else:
            raise TimeoutError("server did not become healthy")
        startup = time.perf_counter() - start
        post(dict(request, model="wrong"), 400)
        post(dict(request, width=23), 400)
        post(dict(request, stream=True), 422)
        local = "image" if request.get("references", [{}])[-1].get("kind") == "image" else "first"
        post(dict(request, references=[{"kind": local, "path": "/invalid.png"}]), 400)
        start = time.perf_counter()
        clip = post(request, 200)
        wall = time.perf_counter() - start
        path.write_bytes(clip)
        return dict(startup_s=startup, wall_s=wall, negative_statuses=[400, 400, 422, 400])
    finally:
        if proc.poll() is None:
            proc.terminate()
        try:
            proc.wait(timeout=12)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def dispatch(logs, compute, *, require_device=False):
    """A CPU fallback is valid for Auto, but cannot certify a device run."""
    backends = collections.Counter(re.findall(r"scope=host_linear backend=(\w+)", logs))
    submissions = max(map(int, re.findall(r" submissions: (\d+)", logs)), default=0)
    allowed = {"cpu": {"Cpu"}, "vulkan": {"Vulkan"}, "auto": {"Cpu", "Vulkan"}}
    if (
        not backends
        or not backends.keys() <= allowed[compute]
        or (compute == "cpu" and submissions)
        or ("Vulkan" in backends and not submissions)
        or (require_device and "Vulkan" not in backends)
    ):
        raise RuntimeError(f"unexpected {compute} dispatch: {backends}, {submissions} submissions")
    return backends, submissions


def run(args):
    case = json.loads((args.oracle / "case.json").read_text())
    check_bundle(args.model, case)
    request, files = inputs(args.oracle, case)
    args.out.mkdir(parents=True, exist_ok=False)
    trace = args.out / "trace.jsonl"
    clip = args.out / "clip.mp4"
    env = dict(
        os.environ,
        RMI_COMPUTE_TRACE="1",
        RMI_PARITY_TRACE=str(trace.resolve()),
        RMI_PARITY_FILTER=",".join(NAMES),
    )
    flags = ["--model", args.model, "--compute", args.compute, "--threads", str(args.threads)]
    logfile = args.out / "out.log"
    with logfile.open("wb") as log:
        if args.entry == "http":
            result = http(
                [args.bin_dir / "rust-model-server", *flags], env, log, request, clip, args.timeout
            )
        else:
            command = [args.bin_dir / "rust-model-inference", *flags, "--out", clip]
            payload = None
            # The two scheduler overrides are JSON options on both entry points.
            if case["variant"] == "ref2va" or "flow_shift" in request or "audio_flow_shift" in request:
                command.extend(["--video-request", "-"])
                payload = json.dumps(request).encode()
            else:
                command.extend(
                    ["--prompt", request["prompt"], "--fps", "24", "--video-frames", str(case["frames"])]
                )
                if request.get("allow_short_video"):
                    command.append("--allow-short-video")
                for field in ("width", "height", "steps", "seed"):
                    command.extend(["--" + field, str(case[field])])
                for ref, file in zip(request.get("references", []), files, strict=True):
                    command.extend(["--image" if ref["kind"] == "first" else "--reference", file])
            start = time.perf_counter()
            subprocess.run(
                command,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                input=payload,
                check=True,
                timeout=args.timeout,
            )
            result = {"wall_s": time.perf_counter() - start}
    backends, submissions = dispatch(logfile.read_text(), args.compute, require_device=args.require_device)
    geometry = {k: case[k] for k in ("width", "height", "frames")}
    arrays = records(trace, case["steps"], **geometry)
    result.update(check_mp4(clip, arrays, case["width"], case["height"], case["frames"]))
    result.update(
        compute=args.compute,
        entry=args.entry,
        threads=args.threads,
        linear_backend=backends,
        submissions=submissions,
        **case,
    )
    result["parity"] = measurements(arrays, args.oracle, args.source, **geometry)
    result["accepted"] = all(r["ok"] for r in result["parity"].values())
    (args.out / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    if not result["accepted"]:
        raise ValueError([k for k, m in result["parity"].items() if not m["ok"]])
    print(
        f"{args.entry} {args.compute} passed in {result['wall_s']:.3f}s, "
        f"linear={dict(backends)}, {submissions} submissions"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bin-dir", type=Path, default=Path("target/release-fast"))
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--oracle", type=Path, required=True)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--compute", choices=("cpu", "auto", "vulkan"), required=True)
    parser.add_argument("--require-device", action="store_true", help="reject CPU-only Auto fallback")
    parser.add_argument("--entry", choices=("cli", "http"), required=True)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument(
        "--timeout", type=int, default=5400, help="CLI process or HTTP socket timeout in seconds"
    )
    args = parser.parse_args()
    if args.require_device and args.compute == "cpu":
        parser.error("--require-device needs --compute auto or vulkan")
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    run(args)


if __name__ == "__main__":
    main()
