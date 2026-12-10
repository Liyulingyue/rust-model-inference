"""Compare real CLI and HTTP inference with a saved PaddleOCR-VL reference."""

import argparse
import base64
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import numpy as np

PROMPTS = {
    "ocr": "OCR:", "resize": "OCR:", "table": "Table Recognition:",
    "formula": "Formula Recognition:", "chart": "Chart Recognition:",
    "seal": "Seal Recognition:", "spotting": "Spotting:",
}
TRACE_NAMES = ("prompt_ids", "positions", "pixels", "logits", "generated_ids")
LOGIT_RRMSE = 0.003
LOGIT_COSINE = 0.99999


def trace_arrays(path):
    arrays = {}
    for line in path.read_text().splitlines():
        row = json.loads(line)
        name = row["name"].split(".")[-1]
        if not row["finite"]:
            raise ValueError(f"non-finite {name}")
        array = np.fromfile(row["binary_path"], dtype="<f4").reshape(row["shape"])
        arrays.setdefault(name, []).append(array)
    return arrays


def metrics(actual, expected):
    # If greedy diverges, only logits on the common history are comparable.
    count = 0
    for row, target in zip(actual, expected):
        count += 1
        if row.argmax() != target.argmax():
            break
    a = np.asarray(actual[:count], dtype=np.float64)
    b = np.asarray(expected[:count], dtype=np.float64)
    if a.shape != b.shape or not count:
        raise ValueError(f"logits shapes differ: {a.shape}, {b.shape}")
    error = a - b
    an, bn = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
    return {
        "max_abs": float(np.max(np.abs(error))),
        "max_rrmse": float(np.max(np.linalg.norm(error, axis=1) / bn)),
        "min_cosine": float(np.min((a * b).sum(1) / (an * bn))),
        "matched_top1": int((a.argmax(1) == b.argmax(1)).sum()),
        "compared_steps": count,
    }


def backend_evidence(stderr):
    scopes = {}
    for scope, backend in re.findall(r"scope=(\S+) backend=(Cpu|Vulkan) rows=", stderr):
        tag = f"{scope}/{backend}"
        scopes[tag] = scopes.get(tag, 0) + 1
    decoder = [
        {"phase": phase, "rows": int(rows), "submissions": int(submissions)}
        for phase, rows, submissions in re.findall(
            r"paddleocr_vl\.decoder phase=(prefill|decode) rows=(\d+) submissions=(\d+)", stderr
        )
    ]
    decoder_fallbacks = re.findall(r"scope=paddleocr_vl\.decoder backend=Cpu reason=([^\r\n]*)", stderr)
    return {
        "scopes": scopes,
        "submissions": max(map(int, re.findall(r"submissions: (\d+)", stderr)), default=0),
        "decoder": decoder,
        "decoder_fallbacks": decoder_fallbacks,
    }


def backend_evidence_since(log_path, offset):
    """Read the trace appended during one request using its starting byte offset."""
    with log_path.open("rb") as log:
        log.seek(offset)
        return backend_evidence(log.read().decode("utf-8", errors="replace"))


def check_backend(evidence, policy, *, device=False, fallback=False, image=True,
                  prefill_rows=None, decode_steps=None):
    scopes = evidence["scopes"]
    if device or policy == "vulkan":
        assert not evidence.get("decoder_fallbacks"), evidence
        chunks = evidence["decoder"]
        assert scopes.get("paddleocr_vl.decoder/Vulkan", 0) == len(chunks) > 0, evidence
        assert all(1 <= chunk["submissions"] <= 3 for chunk in chunks), evidence
        prefill = [chunk for chunk in chunks if chunk["phase"] == "prefill"]
        decode = [chunk for chunk in chunks if chunk["phase"] == "decode"]
        assert prefill and chunks == prefill + decode, evidence
        assert all(chunk["rows"] > 0 for chunk in prefill), evidence
        assert all(chunk["rows"] == 1 for chunk in decode), evidence
        if prefill_rows is not None:
            assert sum(chunk["rows"] for chunk in prefill) == prefill_rows, (prefill_rows, evidence)
        if decode_steps is not None:
            assert len(decode) == decode_steps, (decode_steps, evidence)
        if image:
            assert scopes.get("host_linear/Vulkan", 0), evidence
            assert scopes.get("paddleocr_vl.attention/Vulkan", 0), evidence
        assert evidence["submissions"] > 0, evidence
    if policy == "vulkan":
        assert all(name.endswith("/Vulkan") for name in scopes), evidence
    if fallback or policy == "cpu":
        assert scopes.get("host_linear/Cpu", 0) and scopes.get("paddleocr_vl.attention/Cpu", 0), evidence
        assert not evidence["decoder"], evidence
        assert all(name.endswith("/Cpu") for name in scopes), evidence
        assert evidence["submissions"] == 0, evidence


def request(port, path, body):
    return urlopen(Request(f"http://127.0.0.1:{port}{path}", json.dumps(body).encode(),
                           {"Content-Type": "application/json"}), timeout=600)


def parse_stream(raw):
    delta = []
    done = None
    for event in raw.split("\n\n"):
        lines = event.splitlines()
        if not lines:
            continue
        name = lines[0].removeprefix("event: ")
        payload = json.loads(lines[1].removeprefix("data: "))
        if name == "delta":
            delta.append(payload["text"])
        elif name == "done":
            if done is not None:
                raise ValueError("duplicate SSE completion")
            done = payload
        else:
            raise ValueError(f"unexpected SSE event {name}: {payload}")
    if done is None or done["text"] != "".join(delta):
        raise ValueError("SSE deltas differ from final result")
    return done


def run_http(args, env, benchmark):
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    stderr = args.output / "server.stderr"
    with stderr.open("w") as log, subprocess.Popen(
        [str(args.server), "--model", str(args.model), "--compute", args.compute,
         "--threads", str(args.threads), "--host", "127.0.0.1", "--port", str(port)],
        stdout=log, stderr=log, env=env,
    ) as server:
        try:
            for _ in range(1200):
                if server.poll() is not None:
                    raise RuntimeError(f"server exited with {server.returncode}, see {stderr}")
                try:
                    with urlopen(f"http://127.0.0.1:{port}/health", timeout=1) as response:
                        assert response.read() == b"ok"
                    break
                except URLError:
                    time.sleep(0.1)
            else:
                raise TimeoutError("server startup")
            timings = {}
            evidence_by_mode = {}
            raw_image = args.image.read_bytes()
            encoded = "data:image/png;base64," + base64.b64encode(raw_image).decode("ascii")
            body = {"image": encoded, "task": "ocr" if args.sample == "resize" else args.sample,
                    "max_tokens": args.max_tokens}
            for mode in ("json", "sse") if args.stream else ("json",):
                offset = stderr.stat().st_size
                start = time.perf_counter()
                with request(port, "/v1/ocr/elements", dict(body, stream=mode == "sse")) as response:
                    raw = response.read().decode()
                    if mode == "sse":
                        assert response.headers.get_content_type() == "text/event-stream"
                timings[mode] = time.perf_counter() - start
                evidence_by_mode[mode] = backend_evidence_since(stderr, offset)
                (args.output / f"http.{mode}").write_text(raw, encoding="utf-8")
                output = json.loads(raw) if mode == "json" else parse_stream(raw)
                if output != benchmark:
                    raise ValueError(f"CLI and HTTP {mode} differ: {benchmark} vs {output}")
            if args.errors:
                for path, payload, code in [
                    ("/v1/ocr/elements", dict(body, prompt="OCR:"), 400),
                    ("/v1/ocr/elements", dict(body, max_tokens=0, stream=True), 400),
                    ("/v1/ocr/elements", dict(body, max_tokens=8192), 400),
                    ("/v1/ocr/elements", dict(body, image="!!!"), 400),
                    ("/v1/ocr/elements", dict(body, image="https://example.invalid/image"), 400),
                    ("/v1/chat/completions", {}, 404),
                    ("/v1/ocr", {}, 404),
                    ("/v1/jev/image", {"questions": []}, 400),
                ]:
                    try:
                        with request(port, path, payload) as response:
                            raise AssertionError(f"{path} unexpectedly returned {response.status}")
                    except HTTPError as error:
                        assert error.code == code, (path, error.code, error.read())
            return timings, evidence_by_mode
        finally:
            server.terminate()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("image", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cli", type=Path, default=Path("target/release-fast/rust-model-inference"))
    parser.add_argument("--server", type=Path, default=Path("target/release-fast/rust-model-server"))
    parser.add_argument("--compute", choices=("cpu", "auto", "vulkan"), default="cpu")
    parser.add_argument("--cpu-trace", type=Path, help="also compare Vulkan/Auto logits with this CPU trace")
    parser.add_argument("--sample", choices=PROMPTS, default="ocr")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, default=24)
    parser.add_argument("--http", action="store_true")
    parser.add_argument("--stream", action="store_true")
    parser.add_argument("--errors", action="store_true")
    target = parser.add_mutually_exclusive_group()
    target.add_argument("--device", action="store_true", help="require the resident Vulkan decoder and device vision operators")
    target.add_argument("--fallback", action="store_true", help="require Auto to use CPU only")
    parser.add_argument("--stdin", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    trace = args.output.resolve() / "trace.jsonl"
    trace.unlink(missing_ok=True)
    base_env = dict(os.environ, RMI_COMPUTE_TRACE="1")
    env = dict(base_env, RMI_PARITY_TRACE=str(trace),
               RMI_PARITY_FILTER=",".join(f"paddleocr_vl.{name}" for name in TRACE_NAMES))
    start = time.perf_counter()
    process = subprocess.run([str(args.cli), "--model", str(args.model), "--compute", args.compute,
                              "--threads", str(args.threads), "--max-tokens", str(args.max_tokens),
                              "--prompt", PROMPTS[args.sample], "--image", "-" if args.stdin else str(args.image)],
                             input=args.image.read_bytes() if args.stdin else None, env=env, capture_output=True,
                             timeout=600)
    runtime = time.perf_counter() - start
    stdout, stderr = process.stdout.decode().removesuffix("\n"), process.stderr.decode()
    (args.output / "cli.stdout").write_text(stdout, encoding="utf-8")
    (args.output / "cli.stderr").write_text(stderr, encoding="utf-8")
    if process.returncode:
        raise RuntimeError(f"CLI exited {process.returncode}\n{stderr[-1500:]}")
    reference = json.loads((args.reference / "result.json").read_text())
    arrays = trace_arrays(trace)
    ids = arrays["generated_ids"][0].astype(int).tolist()
    logits = np.stack(arrays["logits"])
    nr = metrics(logits, np.load(args.reference / "logits.npy"))
    pixels = arrays["pixels"][0]
    expected_pixels = np.load(args.reference / "pixels.npy")
    assert pixels.shape == expected_pixels.shape
    pixel_max_abs = float(np.max(np.abs(pixels - expected_pixels)))
    with_eos = ids[-1:] == [2]
    output = {"text": stdout, "token_ids": ids[:-1] if with_eos else ids,
              "finish_reason": "stop" if with_eos else "length"}
    report = {
        "compute": args.compute, "seconds": runtime, "sample": args.sample,
        "ids": ids, "text": stdout, "reference_logits": nr, "pixel_max_abs": pixel_max_abs,
        "prompt_ids_exact": bool(np.array_equal(arrays["prompt_ids"][0], reference["prompt_ids"])),
        "positions_exact": bool(np.array_equal(arrays["positions"][0], reference["positions"])),
        "ids_exact": ids == reference["generated_ids"], "text_exact": stdout == reference["text"],
        "cli": backend_evidence(stderr),
    }
    if args.cpu_trace:
        cpu = trace_arrays(args.cpu_trace)
        report["cpu_logits"] = metrics(logits, np.stack(cpu["logits"]))
    if args.http:
        report["http_seconds"], report["http_by_mode"] = run_http(args, base_env, output)
        report["http"] = backend_evidence((args.output / "server.stderr").read_text())
    (args.output / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(report, ensure_ascii=False), flush=True)
    for fields in ("prompt_ids_exact", "positions_exact", "ids_exact", "text_exact"):
        assert report[fields], fields
    for measures in (nr, report.get("cpu_logits", nr)):
        assert measures["max_rrmse"] <= LOGIT_RRMSE and measures["min_cosine"] >= LOGIT_COSINE, measures
    assert pixel_max_abs <= 2.0 / 255 + 1e-6, pixel_max_abs
    # The prefill logits predict the first output ID, including when it is EOS.
    for evidence in (report["cli"], *report.get("http_by_mode", {}).values()):
        check_backend(evidence, args.compute, device=args.device, fallback=args.fallback,
                      prefill_rows=len(reference["prompt_ids"]), decode_steps=len(ids) - 1)


if __name__ == "__main__":
    main()
