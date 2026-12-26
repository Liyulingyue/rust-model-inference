"""Run real CLI and HTTP speech generation and capture backend evidence."""
import argparse
import base64
from contextlib import contextmanager
from http.client import HTTPConnection
import io
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import time
import wave

import numpy as np

from fixtures import CASES, DEFAULTS, write_inputs


def read_audio(data, pcm):
    if not pcm:
        with wave.open(io.BytesIO(data)) as f:
            if (f.getframerate(), f.getnchannels(), f.getsampwidth()) != (48000, 1, 2):
                raise ValueError("Expected 48 kHz mono PCM16")
            data = f.readframes(f.getnframes())
    if not data or len(data) % (7680 * 2):
        raise ValueError("Expected whole output patches")
    return np.frombuffer(data, dtype="<i2").astype(np.float32) / 32767


def device(log, expected, require_resident, samples, case):
    # Only count completed work. The projection announcement precedes prefill.
    stacks = {scope: log.count(f"scope=voxcpm2.{scope} backend=Vulkan")
              for scope in ("base", "residual", "encoder", "dit")}
    heads = log.count("scope=voxcpm2.head backend=Vulkan")
    groups = log.count("scope=host_linear backend=Vulkan")
    vulkan = groups + heads + sum(stacks.values())
    cpu = log.count("scope=host_linear backend=Cpu")
    counters = {}
    for name in ("submissions", "static_upload_bytes", "host_write_bytes", "host_read_bytes"):
        values = [int(s) for s in re.findall(rf"\b{name}: (\d+)", log)]
        counters[f"{name}_total"] = values[-1] if values else 0
        counters[f"{name}_generation"] = values[-1] - values[0] if values else 0
    if expected == "cpu":
        assert cpu and not vulkan, (cpu, vulkan)
    else:
        assert vulkan and counters["submissions_generation"] > 0, (cpu, vulkan, log[-500:])
        if expected == "vulkan":
            assert cpu == 0, (cpu, vulkan)
    if require_resident:
        patches = samples // 7680
        steps = CASES[case].get("steps", DEFAULTS["steps"])
        skipped = max(1, (steps + 1) // 25)
        assert heads and not groups and not cpu, (heads, groups, cpu)
        assert stacks["base"] == stacks["residual"] >= patches, stacks
        assert stacks["encoder"] >= patches - 1, stacks
        assert stacks["dit"] == patches * (steps - skipped), stacks
        assert counters["static_upload_bytes_total"] > 0 and not counters["static_upload_bytes_generation"], counters
    return {"cpu": cpu, "vulkan": vulkan, "stacks": stacks, "heads": heads, **counters}


def trace_values(path):
    items = {}
    for line in path.read_text().splitlines():
        record = json.loads(line)
        name = record["name"].removeprefix("voxcpm2.")
        values = np.fromfile(record["binary_path"], dtype="<f4").reshape(record["shape"])
        assert np.all(np.isfinite(values)), name
        items.setdefault(name, []).append(values)
    return {k: np.stack(v) for k, v in items.items()}


def cli(args, common, inputs, output, case, request):
    wav = output / f"{case}.wav"
    trace = output / f"{case}.jsonl"
    trace.unlink(missing_ok=True)
    command = [str(args.bin_dir / "rust-model-inference"), *common, "--out", str(wav), "--overwrite"]
    stdin = None
    if case == "continuation":
        command.extend(["--input", "-"])
        stdin = request["input"].encode()
    elif case == "reference":
        text = inputs / "text.txt"
        text.write_text(request["input"])
        command.extend(["--input", str(text)])
    else:
        command.extend(["--prompt", request["input"]])
    for field, flag in [("reference", "--reference"), ("prompt", "--ref-audio"),
                        ("prompt_text", "--ref-text"), ("instruction", "--instruction"),
                        ("max_tokens", "--max-tokens"), ("steps", "--steps"),
                        ("cfg_scale", "--cfg-scale"), ("seed", "--seed")]:
        if field in request:
            value = inputs / request[field] if field in ("prompt", "reference") else request[field]
            command.extend([flag, str(value)])
    env = dict(os.environ, RMI_PARITY_TRACE=str(trace), RMI_COMPUTE_TRACE="1")
    start = time.perf_counter()
    proc = subprocess.run(command, input=stdin, capture_output=True, env=env, timeout=900)
    elapsed = time.perf_counter() - start
    log = proc.stderr.decode(errors="replace")
    (output / f"{case}.log").write_text(log)
    if proc.returncode:
        raise RuntimeError(f"CLI status {proc.returncode}: {log[-700:]}")
    pcm = read_audio(wav.read_bytes(), False)
    np.savez(output / f"{case}.npz", pcm=pcm, **trace_values(trace))
    return {"seconds": elapsed, "samples": pcm.size, **device(log, args.expect, args.require_resident, pcm.size, case)}


def native_request(case):
    if case == "greeting":
        # Exercise real CLI and server defaults with no explicit patch cap.
        return {"input": CASES[case]["input"], "seed": DEFAULTS["seed"]}
    return DEFAULTS | CASES[case]


@contextmanager
def server(args, common, log, *, trace=True):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    entry = ([str(args.bin_dir / "rust-model-inference"), "--serve"] if args.serve
             else [str(args.bin_dir / "rust-model-server")])
    command = [*entry, *common, "--host", "127.0.0.1", "--port", str(port)]
    with log.open("wb") as file:
        env = os.environ.copy()
        env.pop("RMI_PARITY_TRACE", None)
        if trace:
            env["RMI_COMPUTE_TRACE"] = "1"
        else:
            env.pop("RMI_COMPUTE_TRACE", None)
        proc = subprocess.Popen(command, stderr=file, stdout=file, env=env)
        try:
            deadline = time.monotonic() + 180
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    raise RuntimeError(log.read_text()[-800:])
                conn = HTTPConnection("127.0.0.1", port, timeout=1)
                try:
                    conn.request("GET", "/health")
                    if conn.getresponse().status == 200:
                        break
                except OSError:
                    time.sleep(0.1)
                finally:
                    conn.close()
            else:
                raise TimeoutError("Server not ready")
            yield port
        finally:
            proc.terminate()
            proc.wait(timeout=30)


def post(port, body, status=200):
    conn = HTTPConnection("127.0.0.1", port, timeout=900)
    try:
        conn.request("POST", "/v1/audio/speech", json.dumps(body).encode(), {"Content-Type": "application/json"})
        response = conn.getresponse()
        data = response.read()
        accepted = status if isinstance(status, tuple) else (status,)
        assert response.status in accepted, (response.status, data[:300])
        if status != 200:
            return response.status
        pcm = body.get("stream", False) or body.get("response_format") == "pcm"
        assert response.getheader("Content-Type") == ("audio/pcm" if pcm else "audio/wav")
        assert response.getheader("x-audio-sample-rate") == "48000"
        assert response.getheader("x-audio-channels") == "1"
        if body.get("stream"):
            assert response.chunked
        else:
            seed = response.getheader("x-audio-seed")
            assert seed is not None and 0 <= int(seed) < 2**32, seed
        return read_audio(data, pcm)
    finally:
        conn.close()


def check_body_limit(port):
    """The route caps the request body at 64 MiB. The server answers 413 and
    closes the connection, so the body is written while the response is read."""
    payload = json.dumps({"input": "x",
                           "reference_audio_base64": "A" * (65 * 1024 * 1024)}).encode()
    conn = HTTPConnection("127.0.0.1", port, timeout=900)
    try:
        conn.putrequest("POST", "/v1/audio/speech")
        conn.putheader("Content-Type", "application/json")
        conn.putheader("Content-Length", str(len(payload)))
        conn.endheaders()
        try:
            conn.send(payload)
        except OSError:
            pass  # The server may close the connection while the body arrives.
        response = conn.getresponse()
        data = response.read()
        assert response.status == 413, (response.status, data[:200])
        return {"status": response.status}
    finally:
        conn.close()


def check_disconnect(port):
    conn = HTTPConnection("127.0.0.1", port, timeout=300)
    try:
        conn.request("GET", "/v1/models")
        models = json.loads(conn.getresponse().read())
        assert len(models["data"]) == 1
        conn.request("POST", "/v1/chat/completions", b"{}")
        response = conn.getresponse()
        assert response.status == 404
        response.read()
        payload = {"model": models["data"][0]["id"], "input": "This is a cancellation test.",
                   "stream": True, "seed": 123, "steps": 5, "max_tokens": 32}
        conn.request("POST", "/v1/audio/speech", json.dumps(payload).encode(),
                     {"Content-Type": "application/json"})
        with conn.getresponse() as response:
            assert response.status == 200 and response.chunked
            assert len(response.read(15360)) == 15360
            post(port, {"input": "Invalid reference", "reference_audio_base64": "?"}, 400)
            post(port, {"input": "Busy?", "max_tokens": 1}, 429)
    finally:
        conn.close()
    start = time.monotonic()
    while time.monotonic() - start < 120:
        probe = {"input": "Ready?", "steps": 1, "max_tokens": 1, "seed": 0}
        if post(port, probe, (200, 429)) == 200:
            return {"recovery_s": time.monotonic() - start, "model": models["data"][0]["id"]}
        time.sleep(0.1)
    raise TimeoutError("Generation slot was not released after disconnect")


def http(args, port, log, inputs, output, case, request, mode):
    body = request.copy()
    for field in ("reference", "prompt"):
        if field in body:
            path = inputs / body.pop(field)
            body[f"{field}_audio_base64"] = base64.b64encode(path.read_bytes()).decode()
    if mode == "stream":
        body["stream"] = True
    else:
        body["response_format"] = mode
    offset = log.stat().st_size
    start = time.perf_counter()
    audio = post(port, body)
    elapsed = time.perf_counter() - start
    np.save(output / f"{case}-{mode}.npy", audio)
    with log.open("rb") as f:
        f.seek(offset)
        execution = device(f.read().decode(errors="replace"), args.expect, args.require_resident, audio.size, case)
    return {"seconds": elapsed, "samples": audio.size, **execution}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bin-dir", type=Path, default=Path("target/release-fast"))
    parser.add_argument("--compute", choices=["cpu", "auto", "vulkan"], required=True)
    parser.add_argument("--expect", choices=["cpu", "auto", "vulkan"])
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--serve", action="store_true", help="use the CLI's --serve entry point")
    parser.add_argument("--disconnect", action="store_true", help="also check backpressure and cancellation")
    parser.add_argument("--require-resident", action="store_true", help="reject host-driven fallback and reuploads")
    parser.add_argument("--cases", nargs="+", choices=CASES, default=["plain", "reference", "continuation", "combined"])
    parser.add_argument("--modes", nargs="+", choices=["cli", "wav", "pcm", "stream"], default=["cli", "wav", "stream"])
    args = parser.parse_args()
    args.expect = args.expect or args.compute
    common = ["--model", str(args.model), "--tts", "--threads", str(args.threads), "--compute", args.compute]
    output = args.output
    inputs = output / "inputs"
    write_inputs(inputs)
    report = {"model": args.model.name, "compute": args.compute, "threads": args.threads}

    def save(key, metrics):
        report[key] = metrics
        print(args.model.stem, args.compute, key, metrics, flush=True)
        (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")

    if "cli" in args.modes:
        for case in args.cases:
            save(case, cli(args, common, inputs, output, case, native_request(case)))
    modes = [mode for mode in args.modes if mode != "cli"]
    if modes:
        log = output / "server.log"
        with server(args, common, log) as port:
            if args.disconnect:
                save("disconnect", check_disconnect(port))
            for bad in [{"input": ""}, {"seed": -1}, {"steps": 0}, {"cfg_scale": -1}, {"model": "wrong"},
                        {"max_tokens": 0}, {"stream": True, "response_format": "wav"},
                        {"stream": True, "response_format": "mp3"}, {"voice": "unknown"},
                        {"prompt_text": "missing audio"}, {"reference_audio_base64": "aGVsbG8="},
                        {"input": "Hi", "prompt_audio_base64": "?"}, {"prompt_text": "", "prompt_audio_base64": "?"},
                        {"input": "<|audio_prompt_start|>"}]:
                post(port, {"input": "Hello", **bad}, 400)
            save("body_limit", check_body_limit(port))
            for case in args.cases:
                for mode in modes:
                    result = http(args, port, log, inputs, output, case, native_request(case), mode)
                    if args.require_resident and "uploaded" in report:
                        assert result["static_upload_bytes_total"] == report["uploaded"]
                    report["uploaded"] = result["static_upload_bytes_total"]
                    save(f"{case}-{mode}", result)


if __name__ == "__main__":
    main()
