"""Exercise both release binaries with the same messages and collect parity traces."""

import argparse
import base64
import json
import os
import socket
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

from .fixtures import DEFAULT_KINDS, PROMPTS, VIDEO_KINDS, fixtures, token_limit

TRACES = (
    "prompt_ids",
    "mrope_positions",
    "logits",
    "greedy_token_ids",
    "video.frame_indices",
    "vulkan.submissions",
    "prefill_limit",
)
CONTEXT = "The robot holds a red square."
QUESTION = "What is the color?"
OPTIONS = ["red", "blue"]


def environment(trace, logits):
    names = [f"wall_brain.{k}" for k in TRACES if k != "logits" or logits]
    return dict(
        os.environ,
        RMI_COMPUTE_TRACE="1",
        RMI_PARITY_TRACE=str(trace),
        RMI_PARITY_FILTER=",".join(names),
    )


def encoded(path):
    return base64.b64encode(path.read_bytes()).decode()


def chat(kind, paths):
    content = []
    for path in paths:
        key, mime = (
            ("video_url", "video/mp4")
            if kind in VIDEO_KINDS
            else ("image_url", "image/png")
        )
        content.append(
            {"type": key, key: {"url": f"data:{mime};base64,{encoded(path)}"}}
        )
    content.append({"type": "text", "text": PROMPTS[kind]})
    return {
        "messages": [{"role": "user", "content": content}],
        "temperature": 0,
        "max_tokens": token_limit(kind),
        "chat_template_kwargs": {"enable_thinking": False},
    }


def jev(kind, paths, grouped):
    question = {"text": QUESTION}
    if grouped:
        question["groups"] = [{"label": "pair_1", "options": OPTIONS}]
    else:
        question["options"] = OPTIONS
    data = {"context": CONTEXT, "questions": [question]}
    if kind == "video":
        data["video"] = encoded(paths[0])
    elif paths:
        data["image_url"] = "data:image/png;base64," + encoded(paths[0])
    route = (
        ("grouped" if grouped else "score")
        if not paths
        else kind + ("_grouped" if grouped else "")
    )
    return f"/v1/jev/{route}", data


def post(port, route, data):
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{route}",
        json.dumps(data).encode(),
        {"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=1200) as response:
        if not data.get("stream"):
            return json.load(response)
        blocks = [
            s[5:].strip()
            for s in response.read().decode().splitlines()
            if s.startswith("data:")
        ]
        if route == "/v1/video/chat":
            result = json.loads(blocks.pop())
            text = "".join(json.loads(s)["text"] for s in blocks)
            if text != result["text"]:
                raise ValueError("native video stream differs from final event")
            return text
        if not blocks or blocks.pop() != "[DONE]":
            raise ValueError("unfinished stream")
        events = [json.loads(s) for s in blocks]
        for event in events:
            if "error" in event:
                raise ValueError(event["error"])
        return "".join(
            choice["delta"].get("content") or ""
            for e in events
            for choice in e["choices"]
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--mmproj", type=Path)
    parser.add_argument("--bin", type=Path, default=Path("target/release-fast"))
    parser.add_argument("--compute", choices=["cpu", "auto", "vulkan"], required=True)
    parser.add_argument("--kv", choices=["f32", "f16"], default="f32")
    parser.add_argument("--prefill-batch-size", type=int, default=64)
    parser.add_argument("--kinds", nargs="+", choices=PROMPTS, default=DEFAULT_KINDS)
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=["chat", "jev", "grouped", "native"],
        default=["chat", "jev", "grouped", "native"],
    )
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    files = fixtures(out / "fixtures")
    common = [
        "--model",
        args.model,
        "--threads",
        "8",
        "--compute",
        args.compute,
        "--max-context",
        "1024",
        "--prefill-batch-size",
        str(args.prefill_batch_size),
        "--kv-cache",
        args.kv,
    ]
    if args.mmproj:
        common.extend(["--mmproj", args.mmproj])
    groups = [
        (mode, kind, files[kind])
        for mode in args.modes
        for kind in args.kinds
        if (
            mode == "chat"
            or (mode == "native" and kind in VIDEO_KINDS)
            or (mode in ("jev", "grouped") and kind in ("text", "image", "video"))
        )
    ]
    if not groups:
        parser.error("no test cases for these kinds and modes")
    results = {}
    http_offset = 0

    def save(key, start, result):
        nonlocal http_offset
        seconds = time.perf_counter() - start
        cli = key.startswith("cli-")
        with (out / (key + ".log" if cli else "http.log")).open("rb") as log:
            if not cli:
                log.seek(http_offset)
            trace = log.read()
            if not cli:
                http_offset = log.tell()
        print(key, round(seconds, 3), str(result)[:240], flush=True)
        results[key] = {
            "seconds": seconds,
            "result": result,
            "prefill_limit": args.prefill_batch_size,
            "vulkan_rows": [
                int(line.rsplit(b"=", 1)[1])
                for line in trace.splitlines()
                if b"scope=resident_hybrid_decoder backend=Vulkan rows=" in line
            ],
            "reused": b"compute decoder_reused=true" in trace,
        }
        (out / "results.json").write_text(
            json.dumps(results, ensure_ascii=False, indent=2)
        )

    for mode, kind, paths in groups:
        if mode == "native":
            if "chat" in args.modes:
                continue
            mode = "chat"
        key = f"cli-{mode}-{kind}"
        cmd = [
            args.bin / "rust-model-inference",
            *common,
            "--no-thinking",
            "--temp",
            "0",
        ]
        for path in paths:
            cmd.extend(["--video" if kind in VIDEO_KINDS else "--image", path])
        if mode == "chat":
            cmd.extend(
                ["--prompt", PROMPTS[kind], "--max-tokens", str(token_limit(kind))]
            )
        else:
            cmd.extend(
                [
                    "--jev",
                    "--jev-output",
                    "json",
                    "--jev-context",
                    CONTEXT,
                    "--jev-question",
                    QUESTION,
                ]
            )
            if mode == "grouped":
                cmd.append("--jev-multi")
            for option in OPTIONS:
                cmd.extend(["--jev-option", option])
        start = time.perf_counter()
        with (out / f"{key}.log").open("w") as log:
            proc = subprocess.run(
                cmd,
                env=environment(out / f"{key}.jsonl", True),
                stderr=log,
                stdout=subprocess.PIPE,
                text=True,
                timeout=1200,
                check=False,
            )
        if proc.returncode:
            raise RuntimeError((out / f"{key}.log").read_text()[-1500:])
        answer = proc.stdout.removesuffix("\n")
        save(
            key,
            start,
            answer if mode == "chat" else json.loads(answer.splitlines()[-1]),
        )
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    with (out / "http.log").open("w") as log:
        proc = subprocess.Popen(
            [
                args.bin / "rust-model-server",
                *common,
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
            ],
            env=environment(out / "http.jsonl", False),
            stdout=log,
            stderr=log,
        )
        try:
            deadline = time.monotonic() + 1200
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    raise RuntimeError((out / "http.log").read_text()[-1500:])
                try:
                    with socket.create_connection(("127.0.0.1", port), 0.5):
                        break
                except OSError:
                    time.sleep(0.2)
            else:
                raise TimeoutError("server did not start")
            for mode, kind, paths in groups:
                if mode == "chat":
                    route, data = (
                        "/v1/chat/completions",
                        dict(chat(kind, paths), model=args.model.stem),
                    )
                elif mode == "native":
                    route, data = (
                        "/v1/video/chat",
                        {
                            "video": encoded(paths[0]),
                            "prompt": PROMPTS[kind],
                            "max_tokens": token_limit(kind),
                            "temperature": 0,
                        },
                    )
                else:
                    route, data = jev(kind, paths, mode == "grouped")
                for stream in [False, True] if mode in ("chat", "native") else [False]:
                    if stream:
                        data["stream"] = True
                    start = time.perf_counter()
                    try:
                        result = post(port, route, data)
                    except urllib.error.HTTPError as error:
                        raise RuntimeError(error.read().decode()[:500]) from error
                    save(f"{'sse' if stream else 'http'}-{mode}-{kind}", start, result)
        finally:
            proc.terminate()
            proc.wait(timeout=30)


if __name__ == "__main__":
    main()
