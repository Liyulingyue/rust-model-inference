"""Exercise the shipped CLI and localhost server for one weight, policy and KV type."""
import argparse
import asyncio
import json
import math
import os
import socket
import subprocess
import time
from pathlib import Path

import httpx
from inference.latency import build_logit_bias, resolve_latency_mode
from inference.prompts import build_user_message
from inference.translation import EngineConfig, OpenAICompatibleGenerator, TranslationEngine
from verify import dispatch

TIMEOUT = 1800
TRANSLATIONS = "/v1/translations"
CHAT = "/v1/chat/completions"
SAMPLES = [("zh2en", "你好，世界！", "native"), ("zh2en", "我", "high"), ("en2zh", "Good morning.", "low")]
EXPECTED = {"native": "Hello, world!", "high": "I", "low": "早上好。"}
CHUNKS = ["你好，世界！", "我", "喜欢 Ru", "st。"]


def parse_sse(response):
    return [json.loads(line[6:]) for line in response.text.splitlines()
            if line.startswith("data: ") and line[6:] != "[DONE]"]


async def provider(url, model, direction, mode, chunks):
    settings = resolve_latency_mode(mode)
    client = OpenAICompatibleGenerator(url, model, max_new_tokens=8, timeout_seconds=TIMEOUT,
        logit_bias=build_logit_bias(settings.tau), repetition_penalty=settings.repetition_penalty)
    try:
        engine = TranslationEngine(EngineConfig(direction), client)
        events = []
        for chunk in chunks:
            events.extend(await engine.feed(chunk))
        return events + await engine.flush()
    finally:
        client.close()


def check_score(cli, http):
    differences = []
    for a, b in zip(cli.get("groups", [cli]), http.get("groups", [http]), strict=True):
        assert a["choice"] == b["choice"]
        assert a["probabilities"].keys() == b["probabilities"].keys()
        for label, p in a["probabilities"].items():
            diff = abs(p - b["probabilities"][label])
            assert math.isfinite(diff) and diff <= 1e-5, diff
            differences.append(diff)
    return max(differences)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--bin", type=Path, default=Path("target/release-fast"))
    p.add_argument("--kv", choices=["f16", "f32"], required=True)
    p.add_argument("--compute", choices=["cpu", "auto", "vulkan"], required=True)
    args = p.parse_args()
    out = args.out / args.kv / args.compute / "entries"
    out.mkdir(parents=True, exist_ok=True)
    common = ["--model", args.model, "--compute", args.compute, "--threads", "8",
              "--max-context", "1024", "--prefill-batch-size", "128", "--kv-cache", args.kv]
    env = dict(os.environ, RMI_COMPUTE_TRACE="1")
    results = {}

    def record(key, value):
        results[key] = value
        (out / "entries.json").write_text(json.dumps(results, ensure_ascii=False, indent=2))
        print(key, str(value)[:180], flush=True)

    def cli(name, *options, source=""):
        cmd = [args.bin / "rust-model-inference", *common, *options]
        with (out / f"{name}.log").open("w") as log:
            result = subprocess.run(cmd, input=source, text=True, stdout=subprocess.PIPE, stderr=log,
                                    timeout=TIMEOUT, check=True, env=env)
        return result.stdout.removesuffix("\n")

    for direction, chunk, mode in SAMPLES:
        data = cli(mode, "--translate", direction, "--latency-mode", mode, "--max-tokens", "8",
                   source=chunk + "\n")
        record(mode, [json.loads(line) for line in data.splitlines()])
    data = cli("history", "--translate", "zh2en", "--max-tokens", "8", source="\n".join(CHUNKS) + "\n")
    record("history", [json.loads(line) for line in data.splitlines()])

    user = build_user_message("zh2en", "", SAMPLES[0][1])
    record("chat", cli("chat", "--prompt", user, "--temp", "0", "--max-tokens", "8"))
    record("seeded", cli("seeded", "--prompt", user, "--seed", "42", "--max-tokens", "4"))
    base = ["--jev", "--jev-context", "Hello", "--jev-question", "language?", "--jev-output", "json"]
    opts = ["--jev-option", "English", "--jev-option", "Chinese"]
    record("score", json.loads(cli("score", *base, *opts)))
    record("grouped", json.loads(cli("grouped", *base, "--jev-block", "lang", *opts)))

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    cmd = [args.bin / "rust-model-server", *common, "--host", "127.0.0.1", "--port", str(port)]
    with httpx.Client(base_url=url, timeout=TIMEOUT, trust_env=False) as client, (out / "server.log").open("w") as log:
        server = subprocess.Popen(cmd, stdout=log, stderr=log, env=env)
        try:
            start = time.monotonic()
            while server.poll() is None and time.monotonic() - start < TIMEOUT:
                try:
                    client.get("/health").raise_for_status()
                    break
                except httpx.ConnectError:
                    time.sleep(0.2)
            else:
                raise RuntimeError("server failed to start")
            model = client.get("/v1/models").raise_for_status().json()["data"][0]["id"]

            def post(path, body):
                return client.post(path, json=body).raise_for_status()

            checks = {}
            cases = [(direction, [chunk], mode, mode) for direction, chunk, mode in SAMPLES]
            cases.append(("zh2en", CHUNKS, "native", "history"))
            for direction, chunks, mode, key in cases:
                request = dict(direction=direction, chunks=chunks, latency_mode=mode, max_tokens=8)
                whole = post(TRANSLATIONS, request).json()
                record(f"http-{key}", whole)
                streamed = parse_sse(post(TRANSLATIONS, dict(request, stream=True)))
                assert streamed[-1] == dict(type="done", history=whole["history"], pending=whole["pending"])
                official = asyncio.run(provider(url, model, direction, mode, chunks))
                record(f"provider-{key}", official)
                checks[key] = results[key] == whole["events"] == streamed[:-1] == official
                pairs = [[e["source"], e["text"]] for e in results[key] if e["type"] == "translation"]
                checks[f"state-{key}"] = bool(pairs) and not whole["pending"] and whole["history"] == pairs
                if mode == "high":
                    first = post(TRANSLATIONS, dict(request, flush=False)).json()
                    checks["wait"] = (first["pending"] == chunks[0] and not first["history"]
                                      and first["events"] == [dict(type="wait", source_units=1)])
                    if first["pending"]:
                        resumed = post(TRANSLATIONS, dict(request, history=first["history"],
                                       pending=first["pending"], chunks=[])).json()
                        checks["resume"] = (first["events"] + resumed["events"] == whole["events"]
                                            and resumed["history"] == whole["history"] and not resumed["pending"])
            for extra in [dict(direction="zh2fr"), dict(chunks=[]), dict(chunks=["a"] * 65),
                          dict(max_tokens=0), dict(latency_mode="fast"), dict(temperature=1)]:
                invalid = dict(direction="zh2en", chunks=["你"]) | extra
                assert client.post(TRANSLATIONS, json=invalid).status_code == 400

            messages = [{"role": "user", "content": user}]
            body = dict(model=model, messages=messages, temperature=0, max_tokens=8)
            text = post(CHAT, body).json()["choices"][0]["message"]["content"]
            events = parse_sse(post(CHAT, dict(body, stream=True)))
            delta = "".join(e["choices"][0]["delta"].get("content", "") for e in events if e["choices"])
            checks["chat"] = results["chat"] == text == delta
            record("chat-sse", delta)
            sample = post(CHAT, dict(model=model, messages=messages, seed=42, max_tokens=4)).json()
            record("http-seeded", sample["choices"][0]["message"]["content"])
            checks["seeded"] = results["seeded"] == results["http-seeded"]
            for extra in [{"min_tokens": 9}, {"logit_bias": {"152064": 1}}, {"max_tokens": 1024}]:
                assert client.post(CHAT, json=dict(body, **extra)).status_code == 400

            options = ["English", "Chinese"]
            for mode, q in [("score", dict(options=options)),
                            ("grouped", dict(groups=[dict(label="lang", options=options)]))]:
                body = dict(context="Hello", questions=[dict(text="language?", **q)])
                if mode == "grouped":
                    body["mode"] = "block_choice"
                result = post(f"/v1/jev/{mode}", body).json()["results"][0]
                record(f"{mode}-max-diff", check_score(results[mode], result))
            record("dispatch", {name: dispatch(out / f"{name}.log", args.compute)
                                for name in ("native", "high", "low", "history", "chat", "seeded",
                                             "score", "grouped", "server")})
            record("protocol", checks)
            expected = {m: results[m][-1].get("text") == EXPECTED[m] and results[m][-1].get("source") == src
                        for _, src, m in SAMPLES}
            expected["chat"] = results["chat"] == EXPECTED["native"]
            record("reference", expected)
            record("passed", all(checks.values()) and all(expected.values()))
            if not results["passed"]:
                raise SystemExit(1)
        finally:
            server.terminate()
            server.wait(timeout=30)


if __name__ == "__main__":
    main()
