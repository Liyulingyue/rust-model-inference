"""Compare a UniMerge GGUF pair with pinned llama.cpp, the CLI and HTTP."""

import argparse
import base64
from collections import Counter
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request

import numpy as np
from PIL import Image
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from tools.oracle.nariq.fixtures import video as make_video


POLICIES = ("cpu", "auto", "vulkan")
LIMITS = {"rel_l2": .20, "kl": .05}
KINDS = ("text", "image", "video")
TEXT = "Count from one to five in English."
IMAGE = "What color is the image? Answer with one word."
VIDEO = "What color appears last? Answer with one word."
VIDEO_SPANS = "".join(f"<{time:.1f} seconds><|vision_start|>" + "<|video_pad|>" * 9
                      + "<|vision_end|>" for time in (0.25, 1.25))
BIN = Path("target/release-fast")
ENV = {**os.environ, "RMI_COMPUTE_TRACE": "1"}
if not __debug__:
    raise RuntimeError("run the parity checks without Python -O")


def inventory(model, mmproj):
    sys.path.insert(0, "target/uni-llama/gguf-py")
    from gguf import GGUFReader

    text, vision = map(GGUFReader, (model, mmproj))
    name = text.fields["general.name"].contents()
    assert name == vision.fields["general.name"].contents()
    width, layers, visual = {
        "2B": (2048, 24, 1024), "4B": (2560, 32, 1024), "9B": (4096, 32, 1152)
    }[name.split("-")[2]]
    for reader, fields in (
        (text, {
            "general.architecture": "qwen35", "qwen35.embedding_length": width,
            "qwen35.block_count": layers + 1, "qwen35.nextn_predict_layers": 1,
            "tokenizer.ggml.normalizer.nfc": True, "tokenizer.ggml.eos_token_id": 248046,
            "tokenizer.ggml.padding_token_id": 248044,
        }),
        (vision, {
            "general.architecture": "clip", "clip.projector_type": "qwen3vl_merger",
            "clip.vision.projection_dim": width, "clip.vision.embedding_length": visual,
            "clip.vision.patch_size": 16, "clip.vision.spatial_merge_size": 2,
            "clip.vision.block_count": 27 if width == 4096 else 24,
            "clip.vision.image_min_pixels": 65536, "clip.vision.image_max_pixels": 16777216,
            "clip.vision.video_min_pixels": 4096, "clip.vision.video_max_pixels": 25165824,
        }),
    ):
        for key, expected in fields.items():
            assert reader.fields[key].contents() == expected, (key, expected)
    tensors = {t.name: t.shape.tolist() for t in text.tensors}
    assert tensors["token_embd.weight"] == [width, 248320]
    assert ("output.weight" in tensors) == (width == 4096)
    assert tensors[f"blk.{layers}.nextn.eh_proj.weight"] == [width * 2, width]
    assert {t.name: t.shape.tolist() for t in vision.tensors}["mm.2.weight"] == [4 * visual, width]
    result = []
    for reader in (text, vision):
        header = sorted((t.name, t.shape.tolist(), t.tensor_type.name) for t in reader.tensors)
        digest = hashlib.sha256(json.dumps(header).encode()).hexdigest()
        result.append({"layout": digest, "types": Counter(row[2] for row in header)})
    return result


def run(command, log, **env):
    with log.open("w") as errors:
        return subprocess.run(
            command, env=ENV | env, stdout=subprocess.PIPE, stderr=errors,
            check=True, text=True, timeout=1800,
        ).stdout


def reference(model, mmproj, tokenizer, work):
    prompt = f"<|im_start|>user\n{TEXT}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    fixtures = [prompt, "", "hi\n  1\t你好 🐎", "e\u0301 café", "<|vision_start|><|image_pad|><|vision_end|>"]
    tokens = [(t, tokenizer.encode(t, add_special_tokens=False).ids) for t in fixtures]
    (work / "tokens.json").write_text(json.dumps(tokens))
    (work / "prompt").write_text(prompt)
    Image.new("RGB", (64, 64), "red").save(work / "red.png")
    text = run(
        ["target/uni-text", model, work / "prompt", work / "text", "4", "8", "f32"],
        work / "text.log", INKLING_LLAMA_BATCH="1",
    )
    (work / "text.txt").write_text(text)
    first, *steps = text.splitlines()
    ids = list(map(int, first.split()[1:]))
    assert ids == tokens[0][1] and len(steps) == 4
    image = json.loads(run(
        ["target/uni-media", model, mmproj, work / "image.f32"], work / "image.log",
    ))
    chunks = image["chunks"]
    assert [chunk["count"] for chunk in chunks] == [4, 64, 21]
    image_ids = chunks[0]["text"] + [248056] * 64 + chunks[2]["text"]
    make_video(work / "video.mp4", ((255, 0, 0), (0, 0, 255)))
    run(["ffmpeg", "-v", "error", "-y", "-i", work / "video.mp4", "-pix_fmt", "rgb24",
         "-f", "rawvideo", work / "video.rgb"], work / "ffmpeg.log")
    video = json.loads(run(
        ["target/uni-media", model, mmproj, work / "video.f32", work / "video.rgb"],
        work / "video.log",
    ))
    assert [chunk["count"] for chunk in video["chunks"]] == [10, 9, 8, 9, 20]
    video_ids = [token for chunk in video["chunks"] for token in (chunk["text"] or [248057] * 9)]
    expected = prompt.replace(TEXT, VIDEO_SPANS + VIDEO)
    assert video_ids == tokenizer.encode(expected, add_special_tokens=False).ids
    return {
        "prompt": ids, "greedy": [int(s.split()[2]) for s in steps],
        "image_prompt": image_ids, "image": image["top1"],
        "video_prompt": video_ids, "video": video["top1"],
        "prefill_s": float(steps[0].split()[3]),
        "decode_s": sum(float(s.split()[3]) for s in steps[1:]),
    }


def compare(ref, actual):
    def log_probs(x):
        x = x - x.max()
        return x - np.log(np.exp(x).sum())

    a, b = [np.fromfile(p, dtype="<f4").astype(np.float64) for p in (ref, actual)]
    assert a.shape == b.shape == (248320,) and np.isfinite([a, b]).all()
    assert np.any(a), f"zero reference norm in {ref}"
    x, y = log_probs(a), log_probs(b)

    def leading(values):
        top = np.argpartition(-values, 1)[:2]
        return [[int(i), float(values[i])] for i in top[np.argsort(-values[top])]]

    return {
        "ref_best": leading(a), "best": leading(b),
        "top": int(b.argmax()), "max_abs": float(np.max(np.abs(b - a))),
        "rel_l2": float(np.sqrt(np.sum((a - b) ** 2) / np.sum(a ** 2))),
        "kl": float(np.sum(np.exp(x) * (x - y))),
    }


def decoder_devices(log):
    return sorted(set(re.findall(r"scope=\w*hybrid_decoder backend=(\w+)", log)))


def probe(model, mmproj, work, policy, oracle):
    log = work / f"probe-{policy}.log"
    out = run(["target/uni-probe-full", model, mmproj, work, policy], log)
    # A positive submission count can include work discarded by an Auto fallback.
    assert decoder_devices(log.read_text()) == ["Cpu" if policy == "cpu" else "Vulkan"], log
    rows = {line.split()[0]: line.split()[1:] for line in out.splitlines() if line}
    prefill, decode, submissions = rows["text"]

    def measure(name, reference):
        actual = work / f"actual.{name}.f32"
        metrics = compare(work / reference, actual)
        if policy != "vulkan":
            shutil.copyfile(actual, work / f"{policy}.{name}.f32")
        if policy != "cpu":
            diff = compare(work / f"cpu.{name}.f32", actual)
            metrics["cpu_rel_l2"], metrics["cpu_kl"] = diff["rel_l2"], diff["kl"]
        return metrics

    return {
        "prefill_s": float(prefill), "decode_s": float(decode),
        "submissions": [int(submissions), int(rows["image"][0]), int(rows["video"][0])],
        "text": [measure(i, f"text.{i}.f32") for i in range(len(oracle["greedy"]))],
        "image": measure("image", "image.f32"),
        "video": measure("video", "video.f32"),
    }


def request(url, body=None):
    req = urllib.request.Request(
        url, data=json.dumps(body).encode() if body else None,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=600) as response:
        if body and body.get("stream"):
            chunks = [line.decode().strip()[6:] for line in response if line.startswith(b"data: ")]
            if "video" in body:
                done = json.loads(chunks.pop())
                assert done["text"] == "".join(json.loads(c)["text"] for c in chunks)
                return done["text"]
            assert chunks.pop() == "[DONE]"
            return "".join(json.loads(c)["choices"][0]["delta"].get("content", "") for c in chunks)
        return json.load(response)


def backend(work, policy):
    traces = {}
    for name in ("text", "image", "text-jev", "image-jev", "video", "video-jev", "server"):
        log = (work / f"{policy}-{name}.log").read_text()
        counts = list(map(int, re.findall(r"ComputeStats \{ submissions: (\d+)", log)))
        traces[name] = {"decoder": decoder_devices(log), "submissions": max(counts, default=0)}
    return traces


def entries(model, mmproj, work, policy, oracle):
    common = [
        "--model", model, "--compute", policy, "--threads", "8", "--jinja",
        "--kv-cache", "f32", "--max-context", "512", "--prefill-batch-size", "64",
    ]
    image = work / "red.png"
    cli = [BIN / "rust-model-inference", *common, "--no-thinking"]
    result = {}
    prompts = [("text", TEXT), ("image", IMAGE)]
    if "video" in oracle:
        prompts.append(("video", VIDEO))
    for name, prompt in prompts:
        media = []
        if name != "text":
            media = ["--mmproj", mmproj, "--" + name, image if name == "image" else work / "video.mp4"]
        log = work / f"{policy}-{name}.log"
        stdout = run([*cli, *media, "--prompt", prompt, "--max-tokens", "4", "--temp", "0"], log)
        tokens = json.loads(re.search(r"\[RUST_TOKENS\].*ids=(\[.*\])", log.read_text())[1])
        assert tokens == oracle[name + "_prompt" if media else "prompt"]
        reply = stdout.split("--- Generation ---\n")[1].split("\n--- End ---")[0]
        context, question = ("Watch the clip.", "What color appears last?") if name == "video" else ("Red", "Color?")
        score = run([
            *cli, *media, "--jev", "--jev-context", context, "--jev-question", question,
            "--jev-option", "Red", "--jev-option", "Blue", "--jev-positive", "A",
            "--jev-output", "json",
        ], work / f"{policy}-{name}-jev.log")
        result[name] = {"cli": reply, "cli_probs": json.loads(score)["probabilities"]}

    http_entries(common, mmproj, work, policy, oracle, result)
    return result


@contextmanager
def serve(common, mmproj, work, policy):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    base = f"http://127.0.0.1:{port}/v1/"
    with (work / f"{policy}-server.log").open("w") as log:
        server = subprocess.Popen(
            [BIN / "rust-model-server", *common, "--mmproj", mmproj, "--host", "127.0.0.1",
             "--port", str(port)], stdout=log, stderr=log, env=ENV,
        )
        try:
            deadline = time.monotonic() + 300
            while True:
                try:
                    model_id = request(base + "models")["data"][0]["id"]
                    break
                except OSError:
                    if server.poll() is not None or time.monotonic() >= deadline:
                        raise
                    time.sleep(0.25)
            yield base, model_id
        finally:
            server.terminate()
            server.wait(timeout=30)


def http_entries(common, mmproj, work, policy, oracle, result):
    url = "data:image/png;base64," + base64.b64encode((work / "red.png").read_bytes()).decode()
    with serve(common, mmproj, work, policy) as (base, model_id):
        for name, row in result.items():
            content = TEXT if name == "text" else [
                {"type": "image_url", "image_url": {"url": url}},
                {"type": "text", "text": IMAGE},
            ]
            body = {
                "model": model_id, "messages": [{"role": "user", "content": content}],
                "enable_thinking": False, "temperature": 0, "max_tokens": 4,
            }
            route = base + "chat/completions"
            question = {
                "context": "Red", "questions": [{"text": "Color?", "options": ["Red", "Blue"]}],
                "positive": "A",
            }
            if name == "image":
                question["image_url"] = url
            path = "jev/image" if name == "image" else "jev/score"
            if name == "video":
                route = base + "video/chat"
                clip = base64.b64encode((work / "video.mp4").read_bytes()).decode()
                body = {"video": clip, "prompt": VIDEO, "temperature": 0, "max_tokens": 4}
                path = "jev/video"
                question.update(video=clip, context="Watch the clip.")
                question["questions"][0]["text"] = "What color appears last?"
                response = request(route, body)
                row["http"] = response["text"]
                row["ids"] = response["token_ids"]
            else:
                response = request(route, body)
                row["http"] = response["choices"][0]["message"]["content"]
                # The server counts the marker once before visual expansion.
                expected = len(oracle["prompt"]) if name == "text" else len(oracle["image_prompt"]) - 63
                assert response["usage"]["prompt_tokens"] == expected, (name, response["usage"], expected)
            row["sse"] = request(route, body | {"stream": True})
            row["http_probs"] = request(base + path, question)["results"][0]["probabilities"]


def assess(data, tokenizer, policy, kind):
    """Use the same verdict for a single run and the complete matrix."""
    ref = data["oracle"]
    run = data["runs"][policy]
    metrics, entry = run["metrics"], run["entries"][kind]
    backend = [run["backend"][k] for k in (kind, kind + "-jev", "server")]
    device = "Cpu" if policy == "cpu" else "Vulkan"
    submissions = [s["submissions"] for s in backend]
    submissions.append(metrics["submissions"][KINDS.index(kind)])
    assert all(s["decoder"] == [device] for s in backend), (kind, policy, backend)
    assert all((s > 0) == (policy != "cpu") for s in submissions), (kind, policy, submissions)
    steps = metrics["text"] if kind == "text" else [metrics[kind]]
    expected = ref["greedy"] if kind == "text" else [ref[kind]]
    actual = [s["top"] for s in steps]
    assert len(steps) == len(expected) == (4 if kind == "text" else 1)
    assert [s["ref_best"][0][0] for s in steps] == expected
    assert [s["best"][0][0] for s in steps] == actual

    cli, http, sse = [entry[k] for k in ("cli", "http", "sse")]
    jev = [[entry[k + "_probs"][label] for label in "AB"] for k in ("cli", "http")]
    assert all(0 <= v <= 1 for pair in jev for v in pair)
    assert all(abs(sum(pair) - 1) < 1e-5 for pair in jev)
    delta = max(abs(a - b) for a, b in zip(*jev))
    limits = LIMITS.copy()
    if policy != "cpu":
        limits.update({"cpu_" + k: value for k, value in limits.items()})
    keys = ["max_abs", *limits]
    assert all(np.isfinite(s[k]) for s in steps for k in keys)
    peaks = [max(s[k] for s in steps) for k in keys]
    if policy == "cpu":
        peaks.extend([0, 0])
    errors = []
    first_numeric = next((i for i, s in enumerate(steps) if any(s[k] > v for k, v in limits.items())), None)
    if first_numeric is not None:
        errors.append("numeric")
    if actual != expected:
        errors.append("top1")
    decoded = tokenizer.decode(expected)
    matched = cli == decoded if kind == "text" else cli.startswith(decoded)
    if not matched or (kind == "video" and entry["ids"][:1] != expected):
        errors.append("generation")
    if not cli == http == sse:
        errors.append("entry")
    if delta > 1e-4:
        errors.append("jev")
    detail = {}
    if errors:
        detail.update(checks=errors, reference_prefix=decoded, generated=cli)
        if first_numeric is not None:
            detail["numeric"] = {"step": first_numeric, **{k: steps[first_numeric][k] for k in keys}}
        for i, step in enumerate(steps):
            if actual[i] != expected[i]:
                detail.update(step=i, reference=step["ref_best"], actual=step["best"])
                break
    return {
        "device": device, "submissions": submissions, "expected": expected, "actual": actual,
        "responses": [cli, http, sse], "scores": [jev[0][0], jev[1][0], delta, *peaks],
    }, detail


def check(data, tokenizer):
    assert set(data["runs"]) == set(POLICIES)
    for policy in POLICIES:
        for kind in KINDS:
            row, detail = assess(data, tokenizer, policy, kind)
            assert not detail, (policy, kind, detail, row)


def complete_count(reply):
    words = "one two three four five".split()
    digits = list("12345")
    numbered = [item for pair in zip(digits, words) for item in pair]
    return re.findall(r"\w+", reply.casefold()) in (words, digits, numbered)


def diagnose_text(data, model, tokenizer, work):
    """Check the full counting task even if both implementations agree on a bad prefix."""
    expected = data["oracle"]["greedy"]
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        text = run(
            ["target/uni-text", model, work / "prompt", Path(tmp) / "text", "32", "8", "f32"],
            work / "long-ref.log", INKLING_LLAMA_BATCH="1",
        )
    ids = [int(s.split()[2]) for s in text.splitlines()[1:]]
    assert ids[:len(expected)] == expected
    replies = {"reference": tokenizer.decode(ids)}
    for policy in POLICIES:
        log = work / f"long-{policy}.log"
        text = run([
            BIN / "rust-model-inference", "--model", model, "--compute", policy,
            "--threads", "8", "--kv-cache", "f32", "--max-context", "512",
            "--prefill-batch-size", "64", "--no-thinking", "--jinja", "--prompt", TEXT,
            "--max-tokens", "32", "--temp", "0",
        ], log)
        assert decoder_devices(log.read_text()) == ["Cpu" if policy == "cpu" else "Vulkan"], log
        replies[policy] = text.split("--- Generation ---\n")[1].split("\n--- End ---")[0]
    (work / "divergence.json").write_text(json.dumps(replies, ensure_ascii=False, indent=2) + "\n")
    for policy, reply in replies.items():
        assert complete_count(reply), (policy, reply)


def video_choice(model, mmproj, tokenizer, work):
    assert [tokenizer.encode(c, add_special_tokens=False).ids for c in "AB"] == [[32], [33]]
    choice = json.loads(run(
        ["target/uni-media", model, mmproj, work / "video-jev.f32", work / "video.rgb", "--jev"],
        work / "video-jev.log",
    ))
    ids = [t for c in choice["chunks"] for t in (c["text"] or [248057] * c["count"])]
    prompt = (
        "<|im_start|>system\nAnswer the question using the supplied context and candidate answers. "
        "Select the single best answer. Reply with only its letter label.<|im_end|>\n<|im_start|>user\n"
        + VIDEO_SPANS + '{"context": "Watch the clip.", "question": "What color appears last?", '
        '"candidates": {"A": "Red","B": "Blue"}}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
    )
    assert len(ids) == 106 and ids == tokenizer.encode(prompt, add_special_tokens=False).ids
    (work / "video-jev.json").write_text(json.dumps(ids))


def probability_a(path):
    scores = np.fromfile(path, dtype="<f4")
    assert scores.shape == (248320,) and np.isfinite(scores).all()
    a, b = scores[32:34].astype(np.float64)
    return float(np.exp(a - np.logaddexp(a, b)))


def assess_video_score(work, policy, entry, submits):
    log = work / f"probe-{policy}-video-jev.log"
    assert decoder_devices(log.read_text()) == ["Cpu" if policy == "cpu" else "Vulkan"]
    assert (submits == 0 if policy == "cpu" else submits > 0)
    out = work / f"{policy}.video-jev.f32"
    prob = probability_a(out)
    delta = max(abs(prob - entry[key]["A"]) for key in ("cli_probs", "http_probs"))
    vs_ref = compare(work / "video-jev.f32", out)
    vs_cpu = compare(work / "cpu.video-jev.f32", out)
    return {
        "submissions": submits, "A": prob, "delta": delta,
        "reference": vs_ref, "cpu": vs_cpu,
        "within_limits": delta <= 1e-4 and all(
            max(vs_ref[k], vs_cpu[k]) <= limit for k, limit in LIMITS.items()
        ),
    }


def video_scores(model, mmproj, work, data):
    scores = {}
    for policy in POLICIES:
        log = work / f"probe-{policy}-video-jev.log"
        submits = int(run(["target/uni-probe-full", model, mmproj, work, policy, "video-jev"], log))
        scores[policy] = assess_video_score(work, policy, data["runs"][policy]["entries"]["video"], submits)
    (work / "video-scores.json").write_text(json.dumps(scores, indent=2) + "\n")
    return scores


def verify(source, model, mmproj, work):
    work.mkdir(parents=True, exist_ok=True)
    tokenizer = Tokenizer.from_file(str(source / "tokenizer.json"))
    data = {"files": {}, "runs": {}, "tensors": inventory(model, mmproj)}
    for path in (model, mmproj):
        with path.open("rb") as f:
            data["files"][path.name] = [path.stat().st_size, hashlib.file_digest(f, "sha256").hexdigest()]
    oracle = data["oracle"] = reference(model, mmproj, tokenizer, work)
    video_choice(model, mmproj, tokenizer, work)
    for policy in POLICIES:
        print(time.ctime(), model.name, policy, flush=True)
        record = data["runs"][policy] = {}
        try:
            record["metrics"] = probe(model, mmproj, work, policy, oracle)
            record["entries"] = entries(model, mmproj, work, policy, oracle)
            record["backend"] = backend(work, policy)
        finally:
            (work / "report.json").write_text(json.dumps(data, indent=2) + "\n")
    diagnose_text(data, model, tokenizer, work)
    scores = video_scores(model, mmproj, work, data)
    assert all(row["within_limits"] for row in scores.values()), scores
    check(data, tokenizer)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "model", "mmproj", "work"):
        parser.add_argument(key, type=Path)
    verify(**vars(parser.parse_args()))
