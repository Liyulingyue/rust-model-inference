#!/usr/bin/env python3
"""Compare rust-model-inference vs the llama.cpp oracle for WorldSeek.

The oracle is a llama-server (port from --port) started with
  --model <text.gguf> --mmproj <mmproj.gguf> --embedding --pooling mean
  --image-max-tokens 280 -c 2048 --flash-attn off

Both sides return the L2-normalized 768-dim embedding for text and image
prompts. Numbers are compared on the normalized vectors (lossy Q3_K/Q4_K
weights: no bitwise claim, cosine + max-abs is the contract).
"""
import argparse
import base64
import json
import math
import subprocess
import sys

PROMPTS = [
    "task: search result | query: a cat lying on a keyboard",
    "title: none | text: the quick brown fox jumps over the lazy dog",
    "task: question answering | query: What is the capital of France?",
    "中文测试：今天天气怎么样？",
]


def parse_raw(text):
    out = text.strip()
    if not out.startswith("embedding_raw:"):
        raise ValueError(f"unexpected CLI output: {out[:80]!r}")
    return [float(v) for v in out[len("embedding_raw:"):].split()]


def l2(a, b):
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def cos(a, b):
    d = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return sum(x * y for x, y in zip(a, b)) / d if d else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="text GGUF")
    ap.add_argument("--mmproj", required=True, help="vision mmproj GGUF")
    ap.add_argument("--image", help="image to embed")
    ap.add_argument(
        "--image-prompt",
        default=PROMPTS[0],
        help="text prompt paired with --image (default: the first text prompt)",
    )
    ap.add_argument("--cli", default="target/release-fast/rust-model-inference")
    ap.add_argument("--port", type=int, default=18080)
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()

    base = f"http://127.0.0.1:{args.port}"

    def oracle(input_value):
        payload = {"input": input_value, "encoding_format": "float"}
        r = subprocess.run(
            ["curl", "-s", f"{base}/v1/embeddings",
             "-H", "Content-Type: application/json",
             "-d", json.dumps(payload)],
            capture_output=True, text=True, check=True,
        )
        return json.loads(r.stdout)["data"][0]["embedding"]

    def rust_text(prompt):
        r = subprocess.run(
            [args.cli, "--model", args.model, "--embedding",
             "--embedding-output", "raw", "--prompt", prompt,
             "--threads", str(args.threads)],
            capture_output=True, text=True,
        )
        if r.returncode != 0:
            raise RuntimeError(f"CLI failed: {r.stderr[-500:]}")
        return parse_raw(r.stdout)

    ok = True
    print("== text ==")
    for p in PROMPTS:
        o = oracle(p)
        r = rust_text(p)
        print(f"cos={cos(o, r):.6f} l2={l2(o, r):.6f} maxabs={max(abs(x - y) for x, y in zip(o, r)):.6f}  {p[:48]!r}")
        ok &= cos(o, r) > 0.999

    if args.image:
        print("== image ==")
        data = base64.b64encode(open(args.image, "rb").read()).decode()
        image_block = {
            "type": "image_url",
            "image_url": {"url": "data:image/png;base64," + data},
        }
        o = oracle([{"content": [image_block]}])
        r = rust_text_img(args, "")
        print(f"cos={cos(o, r):.6f} l2={l2(o, r):.6f} maxabs={max(abs(x - y) for x, y in zip(o, r)):.6f}")
        ok &= cos(o, r) > 0.999

        print("== image + text ==")
        prompt = args.image_prompt
        o = oracle([
            {"content": [image_block, {"type": "text", "text": prompt}]}
        ])
        r = rust_text_img(args, prompt)
        print(
            f"cos={cos(o, r):.6f} l2={l2(o, r):.6f} "
            f"maxabs={max(abs(x - y) for x, y in zip(o, r)):.6f}  "
            f"{prompt[:48]!r}"
        )
        ok &= cos(o, r) > 0.999
    print("RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def rust_text_img(args, prompt):
    r = subprocess.run(
        [args.cli, "--model", args.model, "--mmproj", args.mmproj,
         "--embedding", "--embedding-output", "raw",
         "--image", args.image, "--prompt", prompt,
         "--threads", str(args.threads)],
        capture_output=True, text=True,
    )
    if r.returncode != 0:
        raise RuntimeError(f"CLI failed: {r.stderr[-500:]}")
    return parse_raw(r.stdout)


if __name__ == "__main__":
    sys.exit(main())
