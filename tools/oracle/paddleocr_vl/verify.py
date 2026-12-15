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
LOGIT_BYTES = 103_424 * np.dtype(np.float32).itemsize


def trace_arrays(path):
    arrays = {}
    for line in path.read_text().splitlines():
        row = json.loads(line)
        name = row["name"].split(".")[-1]
        if not row["finite"]:
            raise ValueError(f"non-finite {name}")
        array = np.fromfile(row["binary_path"], dtype="<f4").reshape(row["shape"])
        arrays.setdefault(name, []).append((int(row.get("occurrence", 0)), array))
    return {
        name: [array for _, array in sorted(rows, key=lambda item: item[0])]
        for name, rows in arrays.items()
    }


def metrics(actual, expected):
    if actual.ndim != 2 or actual.shape != expected.shape or not actual.size:
        raise ValueError(f"logits shapes differ or are empty: {actual.shape}, {expected.shape}")
    # If greedy diverges, only logits on the common history are comparable.
    count = 0
    for row, target in zip(actual, expected):
        count += 1
        if row.argmax() != target.argmax():
            break
    a = np.asarray(actual[:count], dtype=np.float64)
    b = np.asarray(expected[:count], dtype=np.float64)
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
        {"phase": phase, "rows": int(rows), "submissions": int(submissions),
         "readback": readback, "readback_bytes": int(readback_bytes)}
        for phase, rows, submissions, readback, readback_bytes in re.findall(
            r"paddleocr_vl\.decoder phase=(prefill|decode) rows=(\d+) submissions=(\d+)"
            r"[^\r\n]* readback=(none|logits|top1) readback_bytes=(\d+)", stderr
        )
    ]
    vision = [
        {"rows": int(rows), "merged_rows": int(merged), "batches": int(batches),
         "submissions": int(submissions)}
        for rows, merged, batches, submissions in re.findall(
            r"paddleocr_vl\.vision phase=encode rows=(\d+) merged_rows=(\d+)"
            r" batches=(\d+) submissions=(\d+)", stderr
        )
    ]
    setup = {
        "vision": re.findall(r"paddleocr_vl\.vision phase=init [^\r\n]*", stderr),
        "decoder": [
            {"reused": reused == "true", "capacity": int(capacity), "kv_layout": layout}
            for reused, capacity, layout in re.findall(
                r"paddleocr_vl\.decoder setup reused=(true|false) capacity=(\d+)"
                r" kv_layout=(arena|per_layer)", stderr
            )
        ],
    }
    fallbacks = re.findall(r"scope=paddleocr_vl\.(?:decoder|vision) backend=Cpu reason=([^\r\n]*)", stderr)
    return {
        "scopes": scopes,
        "submissions": max(map(int, re.findall(r"submissions: (\d+)", stderr)), default=0),
        "decoder": decoder,
        "vision": vision,
        "setup": setup,
        "fallbacks": fallbacks,
    }


def backend_evidence_since(log_path, offset):
    """Read the trace appended during one request using its starting byte offset."""
    with log_path.open("rb") as log:
        log.seek(offset)
        return backend_evidence(log.read().decode("utf-8", errors="replace"))


def check_backend(evidence, policy, *, device=False, fallback=False, image=True,
                  prefill_rows=None, decode_steps=None, patch_rows=None, readback="top1",
                  kv_layout=None, min_kv_capacity=None):
    scopes = evidence["scopes"]
    if device or policy == "vulkan":
        assert not evidence["fallbacks"], evidence
        setup, = evidence["setup"]["decoder"]
        if kv_layout is not None:
            assert setup["kv_layout"] == kv_layout, (kv_layout, setup)
        if min_kv_capacity is not None:
            assert setup["capacity"] >= min_kv_capacity, (min_kv_capacity, setup)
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
        size = {"top1": 4, "logits": LOGIT_BYTES}[readback]
        for chunk in prefill[:-1]:
            assert (chunk["readback"], chunk["readback_bytes"]) == ("none", 0), chunk
        for chunk in [prefill[-1], *decode]:
            assert (chunk["readback"], chunk["readback_bytes"]) == (readback, size), chunk
        if image:
            assert scopes.get("paddleocr_vl.vision/Vulkan") == len(evidence["vision"]) == 1, evidence
            encoded, = evidence["vision"]
            assert encoded["rows"] == 4 * encoded["merged_rows"] > 0, encoded
            assert 1 <= encoded["batches"] == encoded["submissions"] <= 27, encoded
            if patch_rows is not None:
                assert encoded["rows"] == patch_rows, (patch_rows, encoded)
        else:
            assert not evidence["vision"], evidence
        assert evidence["submissions"] > 0, evidence
    if policy == "vulkan":
        assert all(name.endswith("/Vulkan") for name in scopes), evidence
    if fallback or policy == "cpu":
        assert scopes.get("host_linear/Cpu", 0) and scopes.get("paddleocr_vl.attention/Cpu", 0), evidence
        assert not evidence["decoder"] and not evidence["vision"], evidence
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
         "--threads", str(args.threads), "--max-context", str(args.max_context),
         "--host", "127.0.0.1", "--port", str(port)],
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
            body = {"image": encoded, "max_tokens": args.max_tokens}
            if args.instruction_file:
                body["prompt"] = args.instruction
            else:
                body["task"] = "ocr" if args.sample == "resize" else args.sample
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
                    ("/v1/ocr/elements", dict(body, task="ocr", prompt="OCR:"), 400),
                    ("/v1/ocr/elements", dict(body, max_tokens=0, stream=True), 400),
                    ("/v1/ocr/elements", dict(body, max_tokens=args.max_context), 400),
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


def run_cli(args, env, name):
    start = time.perf_counter()
    process = subprocess.run(
        [str(args.cli), "--model", str(args.model), "--compute", args.compute,
         "--threads", str(args.threads), "--max-context", str(args.max_context),
         "--max-tokens", str(args.max_tokens), "--prompt", args.instruction,
         "--image", "-" if args.stdin else str(args.image)],
        input=args.image.read_bytes() if args.stdin else None, env=env, capture_output=True,
        timeout=600,
    )
    runtime = time.perf_counter() - start
    stdout, stderr = process.stdout.decode().removesuffix("\n"), process.stderr.decode()
    (args.output / f"{name}.stdout").write_text(stdout, encoding="utf-8")
    (args.output / f"{name}.stderr").write_text(stderr, encoding="utf-8")
    if process.returncode:
        raise RuntimeError(f"CLI exited {process.returncode}\n{stderr[-1500:]}")
    return stdout, backend_evidence(stderr), runtime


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
    parser.add_argument("--max-context", type=int, default=8192)
    parser.add_argument("--instruction-file", type=Path, help="override the task's prompt with UTF-8 text")
    parser.add_argument("--require-kv-layout", choices=("arena", "per_layer"))
    parser.add_argument("--http", action="store_true")
    parser.add_argument("--stream", action="store_true")
    parser.add_argument("--errors", action="store_true")
    target = parser.add_mutually_exclusive_group()
    target.add_argument("--device", action="store_true", help="require resident Vulkan vision and decoding in Auto")
    target.add_argument("--fallback", action="store_true", help="require Auto to use CPU only")
    parser.add_argument("--stdin", action="store_true")
    args = parser.parse_args()
    if args.require_kv_layout and not (args.compute == "vulkan" or args.device):
        parser.error("--require-kv-layout needs --compute vulkan or --device")
    args.instruction = args.instruction_file.read_text(encoding="utf-8") if args.instruction_file else PROMPTS[args.sample]
    args.output.mkdir(parents=True, exist_ok=True)
    trace = args.output.resolve() / "trace.jsonl"
    trace.unlink(missing_ok=True)
    base_env = dict(os.environ, RMI_COMPUTE_TRACE="1")
    for var in ("RMI_PARITY_TRACE", "RMI_PARITY_FILTER"):
        base_env.pop(var, None)
    env = dict(base_env, RMI_PARITY_TRACE=str(trace),
               RMI_PARITY_FILTER=",".join(f"paddleocr_vl.{name}" for name in TRACE_NAMES))
    stdout, cli, runtime = run_cli(args, env, "cli")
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
        "cli": cli,
    }
    if args.cpu_trace:
        cpu = trace_arrays(args.cpu_trace)
        report["cpu_logits"] = metrics(logits, np.stack(cpu["logits"]))
    if args.device or args.compute == "vulkan":
        compact = args.output.resolve() / "compact.jsonl"
        compact.unlink(missing_ok=True)
        compact_env = dict(base_env, RMI_PARITY_TRACE=str(compact),
                           RMI_PARITY_FILTER="paddleocr_vl.generated_ids")
        text, report["cli_compact"], _ = run_cli(args, compact_env, "cli-compact")
        assert text == stdout
        assert trace_arrays(compact)["generated_ids"][0].astype(int).tolist() == ids
    if args.http:
        report["http_seconds"], report["http_by_mode"] = run_http(args, base_env, output)
        report["http"] = backend_evidence((args.output / "server.stderr").read_text())
    (args.output / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(report, ensure_ascii=False), flush=True)
    for fields in ("prompt_ids_exact", "positions_exact", "ids_exact", "text_exact"):
        assert report[fields], fields
    for measures in (nr, report.get("cpu_logits", nr)):
        assert measures["compared_steps"] == measures["matched_top1"] == len(ids), measures
        assert measures["max_rrmse"] <= LOGIT_RRMSE and measures["min_cosine"] >= LOGIT_COSINE, measures
    assert pixel_max_abs <= 2.0 / 255 + 1e-6, pixel_max_abs
    # The prefill logits predict the first output ID, including when it is EOS.
    def check(evidence, readback):
        check_backend(evidence, args.compute, device=args.device, fallback=args.fallback,
                      prefill_rows=len(reference["prompt_ids"]), decode_steps=len(ids) - 1,
                      patch_rows=pixels.shape[0], readback=readback, kv_layout=args.require_kv_layout,
                      min_kv_capacity=len(reference["prompt_ids"]) + args.max_tokens - 1)

    check(report["cli"], "logits")
    if "cli_compact" in report:
        check(report["cli_compact"], "top1")
    for evidence in report.get("http_by_mode", {}).values():
        check(evidence, "top1")
    if "sse" in report.get("http_by_mode", {}) and (args.device or args.compute == "vulkan"):
        assert len(report["http_by_mode"]["json"]["setup"]["vision"]) == 1
        assert not report["http_by_mode"]["sse"]["setup"]["vision"]
        assert report["http_by_mode"]["sse"]["setup"]["decoder"][0]["reused"]


if __name__ == "__main__":
    main()
