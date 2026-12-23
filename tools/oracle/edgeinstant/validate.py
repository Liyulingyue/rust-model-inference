"""Exercise the built binaries against reference.py outputs (local fixtures only)."""
import argparse
import base64
import json
import os
import re
import socket
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

FILES = {"text": None, "image": "red.png", "audio": "tone.wav", "video": "red.mp4"}
CONTEXT = "The sky is blue."
QUESTION = "Is the sky blue?"


def cli(args, common, kind, mode, prompt, dest):
    opt = ["--prompt", prompt, "--temp", "0", "--max-tokens", str(args.tokens)]
    env = dict(os.environ, RMI_COMPUTE_TRACE="1")
    trace = dest / (kind + ".jsonl")
    if mode in ("jev", "grouped"):
        opt = ["--jev", "--jev-context", CONTEXT, "--jev-question", QUESTION,
               "--jev-option", "Yes", "--jev-option", "No", "--jev-output", "json"]
        if mode == "grouped":
            opt.append("--jev-multi")
    else:
        trace.unlink(missing_ok=True)
        env.update(RMI_PARITY_TRACE=str(trace.resolve()),
                   RMI_PARITY_FILTER="edgeinstant.input,edgeinstant.logits,edgeinstant.audio")
    if FILES[kind]:
        opt += ["--" + kind, args.fixtures / FILES[kind]]
    start = time.monotonic()
    proc = subprocess.run([args.bin / "rust-model-inference", *common, *opt], env=env,
                          capture_output=True, text=True, timeout=240)
    result = {"seconds": time.monotonic() - start, "output": proc.stdout.strip()}
    (dest / f"cli-{kind}-{mode}.log").write_text(proc.stderr)
    if proc.returncode:
        raise RuntimeError(proc.stderr[-800:])
    result["backend"] = re.findall(r"decoder backend=(\w+)", proc.stderr)
    result["submissions"] = max([0, *map(int, re.findall(r"\bsubmissions: (\d+)", proc.stderr))])
    if mode in ("jev", "grouped"):
        result["output"] = json.loads(result["output"])
    else:
        result.update(ids=[], scores=[])
        for line in trace.read_text().splitlines():
            event = json.loads(line)
            if "token_ids" in event:
                result["input"] = event["token_ids"]
                continue
            if not event["finite"]:
                raise ValueError("non-finite trace")
            v = np.fromfile(event["binary_path"], dtype="<f4")
            if event["name"] == "edgeinstant.logits":
                top = np.argsort(-v)[:3]
                result["ids"].append(int(top[0]))
                result["scores"].append([top.tolist(), v[top].tolist()])
    return result


def http(args, kind, mode, prompt):
    b64 = base64.b64encode((args.fixtures / FILES[kind]).read_bytes()).decode() if FILES[kind] else None
    media = {kind: b64} if kind in ("audio", "video") else {}
    image = "data:image/png;base64," + b64 if kind == "image" else None
    if mode in ("jev", "grouped"):
        api = "jev/" + ("score" if kind == "text" else kind)
        body = dict(context=CONTEXT, questions=[dict(text=QUESTION, options=["Yes", "No"])], **media)
        if mode == "grouped":
            api = "jev/" + ("grouped" if kind == "text" else kind + "_grouped")
            body.update(mode="multi_select", questions=[dict(text=QUESTION,
                        groups=[dict(label="pair_1", options=["Yes", "No"])])])
        if image:
            body["image_url"] = image
    else:
        body = dict(temperature=0, max_tokens=args.tokens, stream=mode == "stream")
        if media:
            api = kind + "/chat"
            body.update(prompt=prompt, **media)
        else:
            api = "chat/completions"
            content = prompt if not image else [dict(type="image_url", image_url=dict(url=image)),
                                                 dict(type="text", text="\n" + prompt)]
            body.update(messages=[dict(role="user", content=content)])
    request = urllib.request.Request(f"http://127.0.0.1:{args.port}/v1/" + api,
                                     json.dumps(body).encode(), {"Content-Type": "application/json"})
    start = time.monotonic()
    try:
        with urllib.request.urlopen(request, timeout=240) as r:
            data = r.read().decode()
    except urllib.error.HTTPError as e:
        raise RuntimeError(str(e) + " " + e.read().decode()[:400]) from e
    result = dict(seconds=time.monotonic() - start)
    if mode == "stream":
        events = [json.loads(line[5:].strip()) for line in data.splitlines()
                  if line.startswith("data:") and "[DONE]" not in line]
        if media:
            assert "event: done" in data, data[:600]
            output = "".join(x["text"] for x in events[:-1])
            assert output == events[-1]["text"]
        else:
            assert "[DONE]" in data, data[:600]
            output = "".join(choice["delta"].get("content") or ""
                             for x in events for choice in x["choices"])
    elif mode in ("jev", "grouped"):
        output = json.loads(data)
    elif media:
        output = json.loads(data)["text"]
    else:
        output = json.loads(data)["choices"][0]["message"]["content"]
    result.update(output=output)
    return result


def exercise(args, model, backend, tasks):
    dest = args.output / (model.stem + "-" + backend)
    dest.mkdir(exist_ok=True, parents=True)
    common = ["--model", model, "--mmproj", model.parent / "edgeinstant-mmproj.gguf",
              "--max-context", "512", "--compute", backend, "--kv-cache", args.kv_cache, "--threads", "4"]
    file = dest / "results.json"
    results = json.loads(file.read_text()) if file.exists() else {}
    if any(r.get("kv_cache", "f32") != args.kv_cache for r in results.values()):
        raise ValueError("Use separate measure directories for each KV format")
    server = None
    failed = False
    with (dest / "http.log").open("a") as log:
        try:
            for route in args.routes:
                for kind in args.kinds:
                    key = route + "-" + kind
                    if not args.force and key in results and "error" not in results[key]:
                        continue
                    try:
                        action, mode = route.split("-")
                        prompt = tasks[kind]["prompt"]
                        if action == "cli":
                            row = cli(args, common, kind, mode, prompt, dest)
                        else:
                            if server is None:
                                server = subprocess.Popen([args.bin / "rust-model-server", *common, "--host",
                                                           "127.0.0.1", "--port", str(args.port)],
                                                          env=dict(os.environ, RMI_COMPUTE_TRACE="1"),
                                                          stdout=log, stderr=log)
                                for _ in range(480):
                                    if server.poll() is not None:
                                        raise RuntimeError("server exited")
                                    try:
                                        with socket.create_connection(("127.0.0.1", args.port), timeout=1):
                                            break
                                    except OSError:
                                        time.sleep(.25)
                            offset = log.tell()
                            row = http(args, kind, mode, prompt)
                            with (dest / "http.log").open() as reader:
                                reader.seek(offset)
                                evidence = reader.read()
                            row["backend"] = sorted(set(re.findall(r"decoder backend=(\w+)", evidence)))
                        if mode in ("chat", "stream"):
                            row["source_text"] = row["output"] == tasks[kind]["text"].replace("<|im_end|>", "")
                            if action == "cli":
                                row["source_input"] = row["input"] == tasks[kind]["input"]
                    except Exception as e:
                        failed = True
                        row = {"error": repr(e)}
                    row["kv_cache"] = args.kv_cache
                    results[key] = row
                    file.write_text(json.dumps(results, indent=2, ensure_ascii=False))
                    print(model.stem, backend, key, round(row.get("seconds", 0), 2),
                          row.get("source_input", ""), str(row.get("output", row.get("error")))[:180], flush=True)
        finally:
            if server:
                server.terminate()
                server.wait()
    return failed


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("bin", type=Path)
    p.add_argument("fixtures", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("reference", type=Path)
    p.add_argument("models", type=Path, nargs="+")
    p.add_argument("--tokens", type=int, default=3)
    p.add_argument("--port", type=int, default=19652)
    p.add_argument("--kv-cache", choices=["f32", "f16"], default="f32")
    p.add_argument("--force", action="store_true")
    p.add_argument("--compute", nargs="+", default=["cpu", "auto", "vulkan"])
    p.add_argument("--kinds", nargs="+", choices=list(FILES), default=list(FILES))
    p.add_argument("--routes", nargs="+", default=["cli-chat", "cli-jev", "http-chat", "http-stream", "http-jev"])
    opts = p.parse_args()
    failed = False
    for weight in opts.models:
        for target in opts.compute:
            failed |= exercise(opts, weight, target, json.loads(opts.reference.read_text()))
    if failed:
        raise SystemExit("one or more requests failed, see results.json")
