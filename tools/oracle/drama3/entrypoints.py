"""Run the real TTS binaries serially on loopback and compare PCM16 with Fish DAC."""
import argparse
import base64
from hashlib import sha256
import io
import json
import math
import os
import re
from pathlib import Path
import socket
import subprocess
import time
import urllib.error
import urllib.request
import wave

import numpy as np


def pcm(blob):
    with wave.open(io.BytesIO(blob), "rb") as wav:
        assert (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) == (44100, 1, 2)
        data = wav.readframes(wav.getnframes())
        assert len(data) == wav.getnframes() * 2 and len(data) % 4096 == 0 and data
        return data


def compare(data, oracle):
    wave_ref = np.asarray(json.loads(oracle.read_text())["waveform"], dtype=np.float64)
    reference = np.trunc(np.clip(wave_ref, -1, 1) * 32767)
    compare_samples(data, reference)


def compare_samples(data, reference):
    actual = np.frombuffer(data, dtype="<i2").astype(np.float64)
    assert actual.shape == reference.shape
    error = (actual - reference) / 32767
    mae = float(np.max(np.abs(error)))
    rmse = math.sqrt(float(np.mean(error * error)))
    print(f"PCM n={actual.size} max_abs={mae:.8g} RMSE={rmse:.8g}", flush=True)
    assert mae < 2e-4 and rmse < 2e-5


def run(args):
    args.out.mkdir(exist_ok=True, parents=True)
    cli = args.bin / "rust-model-inference"
    server = args.bin / "rust-model-server"
    text = args.prompt
    common = ["--tts", "--model", str(args.model), "--threads", "1"]
    options = ["--prompt", text, "--out", str(args.out / "cli.wav"), "--overwrite",
               "--max-tokens", str(args.frames), "--temp", str(args.temperature), "--seed", str(args.seed)]
    request = dict(input=text, temperature=args.temperature, seed=args.seed, max_tokens=args.frames)
    if args.reference:
        # Deliberately use only a generated tone, no microphone or private recording.
        path = args.out / "tone.wav"
        with wave.open(str(path), "wb") as f:
            f.setparams((1, 2, 44100, 0, "NONE", ""))
            t = np.arange(5000) / 44100
            f.writeframes((np.sin(2 * np.pi * 440 * t) * 10000).astype("<i2").tobytes())
        options += ["--ref-audio", str(path), "--ref-text", "tone"]
        request.update(voice="data:audio/wav;base64," + base64.b64encode(path.read_bytes()).decode(),
                       reference_text="tone")
    if args.hybrid:
        os.environ["RMI_COMPUTE_TRACE"] = "1"
    for program, extra in ([] if args.hybrid else [(cli, options), (server, [])]):
        strict = subprocess.run([program, *common, *extra, "--compute", "vulkan"],
                                capture_output=True, timeout=30)
        assert strict.returncode and b"Drama 3" in strict.stderr and b"Vulkan" in strict.stderr, strict
    start = time.monotonic()
    policy, server_policy = ("vulkan" if args.hybrid else "cpu"), "auto"
    if args.swap:
        policy, server_policy = server_policy, policy
    print(f"CLI policy={policy} HTTP policy={server_policy}")
    with (args.out / "cli.log").open("wb") as log:
        run = subprocess.run([cli, *common, *options, "--compute", policy], stderr=log, timeout=1800)
    if run.returncode:
        raise RuntimeError((args.out / "cli.log").read_text()[-1500:])
    audio = (args.out / "cli.wav").read_bytes()
    print(f"CLI {time.monotonic()-start:.3f}s bytes={len(audio)} SHA256={sha256(audio).hexdigest()}", flush=True)
    cli_pcm = pcm(audio)
    if args.oracle:
        compare(cli_pcm, args.oracle)
    if args.baseline:
        baseline = pcm(args.baseline.read_bytes())
        if not args.hybrid:
            assert baseline == cli_pcm
        print("vs CPU", end=" ")
        compare_samples(cli_pcm, np.frombuffer(baseline, dtype="<i2").astype(np.float64))
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    url = f"http://127.0.0.1:{port}/v1/audio/speech"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def post(data):
        obj = urllib.request.Request(url, data=json.dumps(data).encode(), headers={"Content-Type": "application/json"})
        try:
            with opener.open(obj, timeout=1800) as result:
                return result.status, result.read()
        except urllib.error.HTTPError as e:
            return e.code, e.read()

    with (args.out / "server.log").open("wb") as log:
        proc = subprocess.Popen([server, *common, "--compute", server_policy, "--host", "127.0.0.1",
                                 "--port", str(port)], stdout=log, stderr=log)
        try:
            for _ in range(900):
                assert proc.poll() is None, (args.out / "server.log").read_text()
                try:
                    with socket.create_connection(("127.0.0.1", port), timeout=1):
                        break
                except OSError:
                    time.sleep(0.1)
            else:
                raise TimeoutError("server readiness")
            for bad in [dict(input=""), dict(input="<|speaker:16|>"), dict(max_tokens=0),
                        dict(voice="file:///forbidden", reference_text="test"),
                        dict(response_format="mp3"), dict(stream=True)]:
                code, blob = post({**request, **bad})
                assert code == 400, (bad, code, blob[:180])
            start = time.monotonic()
            code, blob = post(request)
            assert code == 200, (code, blob[:300])
            (args.out / "http.wav").write_bytes(blob)
            if args.hybrid and args.oracle:
                compare(pcm(blob), args.oracle)
            assert pcm(blob) == cli_pcm
            print(f"HTTP {time.monotonic()-start:.3f}s bytes={len(blob)} PCM identical, six invalid requests=400", flush=True)
            if args.repeat:
                code, raw = post({**request, "response_format": "pcm"})
                assert code == 200 and raw == cli_pcm
                print("Repeat PCM identical", flush=True)
        finally:
            proc.terminate()
            proc.wait(timeout=30)
    for name in ["server.log", "cli.log"]:
        log = (args.out / name).read_text()
        assert "backend=Cpu" in log, log[-1300:]
        if args.hybrid:
            passes = re.findall(r"arktts-device stage=(\S+) backend=Vulkan graph_ops=([1-9]\d*)", log)
            assert passes and "compute counters=device_cumulative" in log, log[-1300:]
            print(name, "DAC GPU passes", passes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("--bin", type=Path, default=Path("target/release-fast"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--oracle", type=Path)
    parser.add_argument("--frames", type=int, default=2)
    parser.add_argument("--prompt", default="你好。")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--repeat", action="store_true")
    parser.add_argument("--hybrid", action="store_true",
                        help="use Vulkan CLI + Auto HTTP, require real DAC graph operations in both")
    parser.add_argument("--reference", action="store_true")
    parser.add_argument("--swap", action="store_true", help="swap compute policies between CLI and HTTP")
    parser.add_argument("--baseline", type=Path, help="compare to the CPU WAV for this exact checkpoint and input")
    run(parser.parse_args())
