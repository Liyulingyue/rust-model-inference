#!/usr/bin/env python3
"""Verify MiniCPM5 prompt IDs, logits, and native entry points with real GGUF weights."""

import argparse
from array import array
from collections import Counter
from contextlib import contextmanager
import hashlib
import json
from math import exp, fsum, isclose, isfinite, log, sqrt
import os
from pathlib import Path
import platform
import re
import socket
import subprocess
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


LLAMA_COMMIT = "e18d1b21505423004e48b85403e3c699407e97c1"
VOCAB_SIZE = 130_560
PREFIX = "minicpm5_moe."
TRACE_NAMES = ["prompt_ids", "logits", "generated_id"]
EARLY_LAYER_POINTS = [
    "Qcur", "Kcur", "Vcur", "attn_norm", "Qcur_rope", "Kcur_rope", "attn_gate_proj",
    "attn_out", "attn_gate_sig", "attn_gated", "attn_o_proj", "ffn_inp", "ffn_norm", "ffn_out",
    "ffn_moe_logits", "ffn_moe_out", "ffn_shexp",
]
ROUTER_POINTS = ["ffn_moe_probs", "ffn_moe_probs_biased", "ffn_moe_topk"]
TIMEOUT = 1_200
PROMPTS = {
    "chat": {"messages": [{"role": "user", "content": "List three primary colors as a comma-separated list."}],
             "enable_thinking": False},
    "raw": {"prompt": "  café\tnaïve 你好\n\n<|im_start|> 2 + 3 =", "add_special": True, "parse_special": True},
    "long": {"prompt": "The access code is CEDAR.\n"
             + "In the garden, a small bird sings each day.\n" * 96
             + "The access code is", "add_special": True, "parse_special": True},
}
OFFICIAL = {
    "Q8_0": ("c77983e631f468f74f91c86e5319289a0d6416eb", 15_971_711_008,
             "ae49af3be3980a40dd8761b9674e73b1324ff1e51afe25044ae3480eb2180f03"),
    "Q4_K_M": ("cb5fd34b5803bb77d23c77276f55d04418d439e9", 9_115_883_936,
               "658e7b698a9ad0a7bd061b9a676a48c5c6acc0cf8bb98e327d6b3c8b306cf523"),
    "BF16": ("c77983e631f468f74f91c86e5319289a0d6416eb", 30_028_199_968,
             "46fafffe4cfa5349e07837399509bcf513628f97df231a13f6815ed9ffceb018"),
}


def save(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def sha256(path):
    hash_ = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(8 * 1024 * 1024), b""):
            hash_.update(chunk)
    return hash_.hexdigest()


def weight_receipt(model):
    file_size = model.stat().st_size
    digest = sha256(model)
    records = {sha: (variant, revision, size) for variant, (revision, size, sha) in OFFICIAL.items()}
    variant, revision, expected_size = records.get(digest, (None, None, file_size))
    if variant is None and any(model.name == f"MiniCPM5-15B-A2.5B-{name}.gguf" for name in OFFICIAL):
        raise ValueError(f"Publisher GGUF SHA-256 does not match the pinned digest: {digest}")
    if file_size != expected_size:
        raise ValueError(f"Unexpected GGUF size {file_size}")
    return {"file": model.name, "bytes": file_size, "sha256": digest,
            "modelscope_revision": revision, "publisher_variant": variant}


def floats(path, count=VOCAB_SIZE):
    values = array("f")
    values.frombytes(path.read_bytes())
    if sys.byteorder != "little":
        values.byteswap()
    if values.itemsize != 4 or len(values) != count or not all(map(isfinite, values)):
        raise ValueError(f"Expected {count} finite little-endian F32 values in {path}")
    return values


def greedy(values):
    # First token ID wins ties, matching the reference max_element call.
    return max(range(len(values)), key=values.__getitem__)


# The two gates measure different things, and the difference is the whole
# point of this file.
#
# * **strict** -- the two sides run the **same arithmetic**: the same file,
#   the same KV format and the same activation path. The elementwise
#   difference is then an implementation difference, so it is bounded element
#   by element, with the scaled tolerances of the SenseNova Loop oracle. The
#   reference has to break an expert tie the way this repository does
#   (`check_reference_ties`), otherwise the difference measures the tie
#   convention and not the implementation.
#
# * **lossy** -- the two sides do **not** run the same arithmetic: packed or
#   BF16 weights round or quantize the activations, F16 KV rounds the cached
#   keys and values, and the native path uses native activation and scale
#   arithmetic where the reference path uses ggml's kernels. The elementwise
#   difference is then dominated by the format and by the two
#   implementations' conventions, so an elementwise bound would measure the
#   format and not the implementation. What has to hold instead is
#   **distributional equivalence**:
#
#   - the same decision, or a flip between two candidates that the reference
#     itself barely separated: the reference's own top-two margin has to sit
#     inside the tolerance the strict gate uses, ten times over, and its
#     winner still has to be a candidate the native side kept. The decision
#     criterion is the one the rest of the repository uses for `Verified`
#     (docs/develop/SUPPORTED_MODELS.md): the greedy token has to be the
#     same.
#   - a bounded distance between the two distributions.
#
# The elementwise numbers stay in the report as diagnostics. They say how far
# apart the two distributions are, which is what the residual RMSE and the
# cosine describe; they are not the gate for a lossy export.
LOSSY_COSINE_MIN = 0.85
# A tie inside the strict tolerance, ten times over: the reference did not
# separate its own top two.
LOSSY_TIE_MARGIN_SCALE = 0.001
# The reference's winner still has to be one of the candidates the native
# side kept.
LOSSY_REFERENCE_RANK_MAX = 5


def metrics(actual, reference, *, lossy):
    """The strict gate bounds the elementwise difference; the lossy gate asks
    for distributional equivalence."""
    if len(actual) != len(reference) or len(actual) < 2:
        raise ValueError("Expected matching logit row widths and at least two candidates")
    if not all(map(isfinite, actual)) or not all(map(isfinite, reference)):
        raise ValueError("Expected finite native and reference logits")
    actual_id = greedy(actual)
    ref_id = greedy(reference)
    actual_max = actual[actual_id]
    ref_max = reference[ref_id]
    diff = [x - y for x, y in zip(actual, reference)]
    peak = max(map(abs, reference))
    rmse = sqrt(fsum(d * d for d in diff) / len(diff))
    norm = sqrt(fsum(y * y for y in reference))
    rms = norm / sqrt(len(reference))
    denom = norm * sqrt(fsum(x * x for x in actual))
    cosine = fsum(x * y for x, y in zip(actual, reference)) / denom if denom else float(actual == reference)
    chosen_logit = actual[ref_id]
    rank = sum(x > chosen_logit or (x == chosen_logit and i < ref_id) for i, x in enumerate(actual))
    max_abs = max(map(abs, diff))
    max_gate, rms_gate = ((0.1 + 0.05 * peak, 0.02 + 0.02 * rms) if lossy
                          else (0.001 + 0.0001 * peak, 0.00001 + 0.0001 * rms))
    # KL(reference || actual) in log space. Both normalizers use F64.
    shifted = [exp(y - ref_max) for y in reference]
    normalizer = fsum(shifted)
    log_ratio = log(fsum(exp(x - actual_max) for x in actual) / normalizer)
    kl = fsum(p * ((y - ref_max) - (x - actual_max) + log_ratio)
              for p, x, y in zip(shifted, actual, reference)) / normalizer
    decision_exact = actual_id == ref_id
    reference_margin = ref_max - max(y for i, y in enumerate(reference) if i != ref_id)
    # The reference's own top-two margin, relative to its peak. A flip
    # between two candidates it barely separated is not a disagreement.
    tied = reference_margin <= LOSSY_TIE_MARGIN_SCALE * peak
    if lossy:
        passed = ((decision_exact or (tied and rank < LOSSY_REFERENCE_RANK_MAX))
                  and cosine >= LOSSY_COSINE_MIN)
        gate = "lossy-distributional"
    else:
        passed = decision_exact and max_abs <= max_gate and rmse <= rms_gate
        gate = "strict-elementwise"
    return {
        "greedy_actual": actual_id, "greedy_reference": ref_id, "greedy_exact": decision_exact,
        "reference_id_rank_in_actual": rank + 1,
        "reference_margin": reference_margin,
        "actual_margin": actual_max - max(x for i, x in enumerate(actual) if i != actual_id),
        "max_abs": max_abs, "rmse": rmse, "relative_l2": rmse / max(rms, 1e-12),
        "cosine": cosine, "kl_reference_actual": max(0.0, kl),
        "max_abs_limit": max_gate, "rmse_limit": rms_gate,
        "reference_tied": tied, "gate": gate,
        "pass": passed,
    }


def uses_lossy_gate(file_type, kv):
    # F16 weights keep F32 activations. BF16 and packed weights round or
    # quantize activations, and F16 KV rounds the cached keys and values.
    return kv == "f16" or file_type not in (0, 1)


def process(command, prefix, **kwargs):
    save(prefix.with_suffix(".command.json"), list(map(str, command)))
    start = time.monotonic()
    with prefix.with_suffix(".log").open("w", encoding="utf-8") as log_file:
        result = subprocess.run(command, stdout=subprocess.PIPE, stderr=log_file,
                                encoding="utf-8", timeout=TIMEOUT, **kwargs)
    prefix.with_suffix(".stdout").write_text(result.stdout, encoding="utf-8")
    if result.returncode:
        raise RuntimeError(f"{command[0]} returned {result.returncode}. See {prefix}.log")
    return result.stdout, time.monotonic() - start


def oracle(opts, prefix, request):
    request_path = prefix.with_suffix(".request.json")
    save(request_path, request)
    stdout, seconds = process([opts.oracle, opts.model, request_path, prefix], prefix)
    result = json.loads(stdout)
    if (result["llama_commit"], result["architecture"], result["vocab_size"]) != (
        LLAMA_COMMIT, "minicpm5_moe", VOCAB_SIZE
    ):
        raise ValueError("Probe did not report the pinned architecture, commit and vocabulary")
    if result["bos"] != 0 or result["eos"] != 1 or result["eog"] != [1, 130_073]:
        raise ValueError(f"Unexpected MiniCPM5 special token contract in {prefix}")
    check_reference_ties(request, result, prefix)
    if request["steps"]:
        ids = sequence(result)
        if not ids or len(ids) > request["steps"] or (len(ids) < request["steps"] and ids[-1] not in result["eog"]):
            raise ValueError(f"Incomplete llama.cpp logit trace in {prefix}")
    result["wall_seconds"] = seconds
    save(prefix.with_suffix(".json"), result)
    return result


def check_reference_ties(request, result, prefix):
    expected = "expert_id" if request.get("stable_router_ties") else None
    if result.get("router_tie_break") != expected:
        raise ValueError(f"Unexpected llama.cpp router tie rule in {prefix}")


def trace_env(prefix, *, hidden=False):
    names = TRACE_NAMES + (["hidden", *EARLY_LAYER_POINTS, *ROUTER_POINTS] if hidden else [])
    return {**os.environ, "RMI_COMPUTE_TRACE": "1", "RMI_PARITY_TRACE": str(prefix),
            "RMI_PARITY_FILTER": ",".join(PREFIX + name for name in names)}


def read_traces(path):
    groups = []
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        name = row["name"].removeprefix(PREFIX)
        if name == "prompt_ids":
            groups.append({"prompt_ids": row["token_ids"], "logits": [], "generated_ids": []})
        elif name == "generated_id":
            token, = row["token_ids"]
            groups[-1]["generated_ids"].append(token)
        elif name == "logits":
            groups[-1]["logits"].append(row)
    return groups


def sequence(reference):
    return [row["greedy_id"] for row in reference["rows"]]


def compare(native, ref, prefix, free_ref, steps, *, lossy):
    if native["prompt_ids"] != ref["prompt_ids"]:
        return {"pass": False, "prompt_ids_match": False, "native_prompt_ids": native["prompt_ids"],
                "reference_prompt_ids": ref["prompt_ids"], "greedy_native": native["generated_ids"],
                "greedy_llama_cpp": sequence(free_ref)}
    ids = native["generated_ids"]
    if (len(ids) != len(ref["rows"]) or len(ids) != len(native["logits"]) or not ids or len(ids) > steps
            or any(token in ref["eog"] for token in ids[:-1])
            or (len(ids) < steps and ids[-1] not in ref["eog"])):
        raise ValueError(f"Unexpected native generation rows or early stop: {ids}")
    rows = []
    for index, (entry, row) in enumerate(zip(native["logits"], ref["rows"])):
        position = len(ref["prompt_ids"]) - 1 + index
        input_id = ids[index - 1] if index else -1
        if (row["step"] != index or row["position"] != position or row["input_id"] != input_id
                or entry["step"] != position or entry["shape"] not in [[VOCAB_SIZE], [1, VOCAB_SIZE]]):
            raise ValueError(f"Unexpected logit trace shape, position or teacher-forced input at row {index}")
        actual = floats(Path(entry["binary_path"]))
        reference = floats(Path(f"{prefix}.{index}.f32"))
        result = metrics(actual, reference, lossy=lossy)
        if result["greedy_reference"] != row["greedy_id"] or result["greedy_actual"] != ids[index]:
            raise ValueError(f"Sampled greedy ID disagrees with its logits at row {index}")
        rows.append({"step": index, "position": position, "input_id": input_id, **result})
    exact = ids == sequence(free_ref)
    return {"pass": (exact or lossy) and all(row["pass"] for row in rows), "prompt_ids_match": True,
            "greedy_sequence_exact": exact, "greedy_native": ids, "greedy_llama_cpp": sequence(free_ref),
            "teacher_forced": ref["teacher_forced"], "reference_logit_prefix": prefix.name, "rows": rows}


def compare_native(actual, cpu, *, lossy):
    prompt_match = actual["prompt_ids"] == cpu["prompt_ids"]
    ids = actual["generated_ids"]
    cpu_ids = cpu["generated_ids"]
    if len(actual["logits"]) != len(ids) or len(cpu["logits"]) != len(cpu_ids):
        raise ValueError("Expected one logit row per generated ID in both traces")
    rows = []
    if prompt_match:
        for index, (a, b) in enumerate(zip(actual["logits"], cpu["logits"])):
            if index and ids[index - 1] != cpu_ids[index - 1]:
                break
            position = len(cpu["prompt_ids"]) - 1 + index
            if (a["step"] != position or b["step"] != position
                    or any(row["shape"] not in [[VOCAB_SIZE], [1, VOCAB_SIZE]] for row in (a, b))):
                raise ValueError(f"Unexpected CPU or device logit trace at position {position}")
            result = metrics(floats(Path(a["binary_path"])), floats(Path(b["binary_path"])), lossy=lossy)
            if result["greedy_actual"] != ids[index] or result["greedy_reference"] != cpu_ids[index]:
                raise ValueError(f"CPU or device greedy ID disagrees with logits at position {position}")
            rows.append({"position": position, **result})
    complete = len(rows) == len(ids) == len(cpu_ids) and bool(rows)
    exact = ids == cpu_ids
    return {"prompt_ids_match": prompt_match, "same_history_complete": complete,
            "greedy_sequence_exact": exact, "greedy_cpu": cpu_ids, "greedy_actual": ids, "rows": rows,
            "pass": complete and (exact or lossy) and all(row["pass"] for row in rows)}


def compare_experts(actual, shape, argsort_path, scores_path, native_scores, first_position):
    rows, selected = shape
    scores = floats(scores_path, scores_path.stat().st_size // 4)
    order = array("i", argsort_path.read_bytes())
    if sys.byteorder != "little":
        order.byteswap()
    experts = len(native_scores) // rows
    if (len(actual) != rows * selected or len(native_scores) != rows * experts
            or not 0 < selected <= experts or order.itemsize != 4 or len(order) != len(scores)
            or len(scores) not in (experts, rows * experts)):
        raise ValueError(f"Unexpected expert selection shape in {argsort_path}")
    reference_rows = len(scores) // experts
    actual = actual[(rows - reference_rows) * selected:]
    choices = []
    for row in range(reference_rows):
        ids = actual[row * selected:(row + 1) * selected]
        if any(value != int(value) or not 0 <= value < experts for value in ids):
            raise ValueError(f"Invalid native expert IDs for {argsort_path}")
        ids = [int(value) for value in ids]
        ranked = order[row * experts:(row + 1) * experts]
        if set(ranked) != set(range(experts)) or len(set(ids)) != len(ids):
            raise ValueError(f"Invalid expert rankings for {argsort_path}")
        expected = list(ranked[:selected])
        native_row = row + rows - reference_rows
        slot = row * experts
        gap = (scores[slot + ranked[selected - 1]] - scores[slot + ranked[selected]]
               if selected < experts else None)
        only_native = sorted(set(ids) - set(expected))
        only_reference = sorted(set(expected) - set(ids))
        choices.append({"position": first_position + native_row, "ordered_exact": ids == expected,
                        "only_native": only_native, "only_reference": only_reference, "reference_cutoff_gap": gap,
                        "changed_scores": [{"id": expert, "native_rounded": native_scores[native_row * experts + expert],
                                            "reference": scores[slot + expert]}
                                           for expert in only_native + only_reference]})
    return choices


def compare_checkpoints(native_path, oracle_prefix, prompt_count, batch_size):
    """Measure each available diagnostic checkpoint without changing the logit gates."""
    rows = []
    scores_by_layer = {}
    prefill_batches = (prompt_count + batch_size - 1) // batch_size
    for line in native_path.read_text(encoding="utf-8").splitlines():
        entry = json.loads(line)
        name = entry["name"].removeprefix(PREFIX)
        if name not in ("hidden", *EARLY_LAYER_POINTS, *ROUTER_POINTS):
            continue
        step = entry["step"]
        layer = entry["layer"]
        batch = step // batch_size if step < prompt_count else prefill_batches + step - prompt_count
        if name == "ffn_moe_topk":
            prefix = f"{oracle_prefix}.{batch}.ffn_moe"
            argsort_path = Path(f"{prefix}_argsort-{layer}.i32")
            if argsort_path.exists():
                actual = floats(Path(entry["binary_path"]), entry["len"])
                choices = compare_experts(actual, entry["shape"], argsort_path,
                                          Path(f"{prefix}_probs_biased-{layer}.f32"),
                                          scores_by_layer.pop((step, layer)), step)
                rows.append({"name": name, "step": step, "layer": layer, "rows": choices})
            continue
        oracle_name = "l_out" if name == "hidden" else name
        ref_path = Path(f"{oracle_prefix}.{batch}.{oracle_name}-{layer}.f32")
        if not ref_path.exists():
            continue  # e.g., llama.cpp omits the last layer for prefill batches with no logits.
        actual = floats(Path(entry["binary_path"]), entry["len"])
        if name == "ffn_moe_probs_biased":
            scores_by_layer[(step, layer)] = actual
        ref = floats(ref_path, ref_path.stat().st_size // 4)
        if (step < prompt_count and step + entry["shape"][0] == prompt_count
                and len(ref) == entry["shape"][-1] and len(actual) > len(ref)):
            # On the final prefill batch llama.cpp prunes the last layer to its last row.
            actual = actual[-len(ref):]
        if len(actual) != len(ref):
            raise ValueError(f"Different checkpoint lengths for {ref_path}: {len(actual)}, {len(ref)}")
        delta = [a - b for a, b in zip(actual, ref)]
        norm = sqrt(fsum(v * v for v in ref))
        rows.append({"name": name, "step": step, "layer": layer, "elements": len(ref),
                     "max_abs": max(map(abs, delta)),
                     "relative_l2": sqrt(fsum(d * d for d in delta)) / max(norm, 1e-12)})
    if not rows:
        raise ValueError(f"No comparable diagnostic checkpoints in {native_path}")
    return rows


def receipt(logfile, expected, expected_graph=None):
    log_text = logfile.read_text(encoding="utf-8")
    scopes = {}
    for scope, backend in re.findall(r"scope=(\S+) backend=(Cpu|Vulkan)\b", log_text):
        scopes.setdefault(scope, Counter())[backend] += 1
    host = scopes.get("host_linear", Counter())
    device = scopes.get("device_linear", Counter())
    backends = host + device
    graph = "mixed" if host and device else "resident" if device else "host"
    expected_backends = {"Cpu", "Vulkan"} if expected == "mixed" else {expected}
    if not backends or (expected is not None and set(backends) != expected_backends):
        raise ValueError(f"Expected {expected or 'a'} linear backend in {logfile}, got {backends}")
    if expected_graph and graph != expected_graph:
        raise ValueError(f"Expected {expected_graph} execution in {logfile}, got {graph}")
    components = {name.removeprefix(PREFIX): dict(counts) for name, counts in scopes.items()
                  if name.startswith(PREFIX)}
    routed = components.get("routed_experts", {})
    if host and not routed:
        raise ValueError(f"No routed experts recorded by the host graph in {logfile}")
    if host and "compute requested=Vulkan " in log_text and set(routed) != {"Vulkan"}:
        raise ValueError(f"Expected Vulkan routed experts in {logfile}, got {routed}")
    if device:
        stages = ("embedding_rope", "attention", "kv", "route", "routed_experts", "lm_head")
        if set(device) != {"Vulkan"} or any(
                "Vulkan" not in components.get(stage, {}) or (not host and "Cpu" in components[stage])
                for stage in stages):
            raise ValueError(f"Missing or inconsistent resident stages in {logfile}: {components}")
    submissions = max((int(count) for count in re.findall(
        r"device_cumulative[^\n]*\bsubmissions: (\d+)", log_text,
    )), default=0)
    if ("Vulkan" in backends or "Vulkan" in routed) and submissions == 0:
        raise ValueError(f"No Vulkan submissions recorded in {logfile}")
    native_inference = re.search(r"minicpm5_moe: \d+ prompt, \d+ generated tokens in ([0-9.]+)s", log_text)
    return {"linear_calls": dict(backends), "execution_graph": graph, "component_calls": components,
            "expert_window": "expert_window=true" in log_text,
            "vulkan_submissions": submissions,
            "cli_inference_seconds": float(native_inference[1]) if native_inference else None}


def cli(opts, directory, kind, request):
    prefix = directory / f"{kind}-cli"
    raw = "prompt" in request
    prompt = request["prompt"] if raw else request["messages"][0]["content"]
    command = [opts.bin_dir / "rust-model-inference", *opts.runtime_args, "--prompt", prompt,
               "--max-tokens", str(opts.steps), "--temp", "0", "--seed", "42", "--profile",
               "--repetition-penalty", "1", "--bench" if raw else "--no-thinking"]
    stdout, seconds = process(command, prefix, env=trace_env(prefix.with_suffix(".jsonl"), hidden=opts.dump_hidden))
    trace, = read_traces(prefix.with_suffix(".jsonl"))
    trace["stdout"] = stdout.removesuffix("\n")
    trace["wall_seconds"] = seconds
    trace["backends"] = receipt(prefix.with_suffix(".log"), opts.expect_backend, opts.expect_graph)
    return trace


def post(base, endpoint, body):
    return urlopen(Request(base + endpoint, data=json.dumps(body).encode("utf-8"),
                           headers={"Content-Type": "application/json"}), timeout=TIMEOUT)


@contextmanager
def server(opts, directory, *, env=None, executable=None):
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    prefix = directory / "server"
    command = [executable or opts.bin_dir / "rust-model-server", *opts.runtime_args,
               "--host", "127.0.0.1", "--port", str(port)]
    save(prefix.with_suffix(".command.json"), list(map(str, command)))
    base = f"http://127.0.0.1:{port}"
    start = time.monotonic()
    with prefix.with_suffix(".log").open("w", encoding="utf-8") as log_file, subprocess.Popen(
        command, stdout=log_file, stderr=subprocess.STDOUT,
        env=trace_env(prefix.with_suffix(".jsonl")) if env is None else env
    ) as child:
        try:
            while child.poll() is None and time.monotonic() - start < 180:
                try:
                    with urlopen(base + "/v1/models", timeout=3) as response:
                        models = json.load(response)
                    save(prefix.with_suffix(".models.json"), models)
                    break
                except (URLError, TimeoutError):
                    time.sleep(0.25)
            else:
                raise RuntimeError(f"{command[0]} failed to start (exit={child.poll()}). See {prefix}.log")
            yield base, time.monotonic() - start, child.pid
        finally:
            if child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()


def parse_sse(lines, on_text=None):
    text = []
    finished = []
    done = False
    usage = None
    for line in lines:
        line = line.rstrip(b"\r\n")
        if not line.startswith(b"data: "):
            continue
        if done:
            raise ValueError("SSE emitted data beyond the terminator")
        if line == b"data: [DONE]":
            done = True
            continue
        value = json.loads(line[6:])
        if "error" in value:
            raise ValueError(value["error"])
        if value.get("usage") is not None:
            if usage is not None:
                raise ValueError("Duplicate SSE usage")
            usage = value["usage"]
        for choice in value["choices"]:
            content = choice["delta"].get("content")
            if content:
                if on_text:
                    on_text()
                text.append(content)
            if reason := choice.get("finish_reason"):
                finished.append(reason)
    if not done or len(finished) != 1:
        raise ValueError("Incomplete SSE completion")
    return "".join(text), finished[0], usage


def read_sse(path):
    with path.open("rb") as lines:
        text, reason, _ = parse_sse(lines)
    return text, reason


def json_equal(a, b):
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(json_equal(value, b[key]) for key, value in a.items())
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(json_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, float) and isinstance(b, float):
        return isclose(a, b, rel_tol=1e-6, abs_tol=1e-12)
    return a == b


def jev_candidates(body, kind):
    question, = body["questions"]
    groups = [question["options"]] if kind == "score" else [group["options"] for group in question["groups"]]
    labels = iter("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
    return [{next(labels): value for value in group} for group in groups]


def jev_reference_request(body, kind, params):
    question, = body["questions"]
    candidates = jev_candidates(body, kind)
    payload = '{"context": ' + json.dumps(body["context"], ensure_ascii=False)
    payload += ', "question": ' + json.dumps(question["text"], ensure_ascii=False)
    if kind == "score":
        payload += ', "candidates": ' + json.dumps(candidates[0], ensure_ascii=False, separators=(",", ": ")) + "}"
        system = ("Answer the question using the supplied context and candidate answers. "
                  "Select the single best answer. Reply with only its letter label.")
    else:
        payload += ', "groups": ' + json.dumps(candidates, ensure_ascii=False) + "}"
        system = "For each group, select the best option. Reply with only a letter label."
    return {**params, "steps": 1, "enable_thinking": False,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": payload}],
            "labels": [label for group in candidates for label in group]}


def candidate_probs(logits, label_ids, labels):
    selected = {label: logits[label_ids[label]] for label in labels}
    peak = max(selected.values())
    unscaled = {label: exp(value - peak) for label, value in selected.items()}
    total = fsum(unscaled.values())
    return {label: value / total for label, value in unscaled.items()}


def compare_jev_groups(choices, groups, actual, reference_logits, label_ids):
    if len(choices) != len(groups):
        raise ValueError("Unexpected JEV result groups")
    reports = []
    for choice, labels in zip(choices, groups):
        native = choice["probabilities"]
        if set(native) != set(labels):
            raise ValueError("Unexpected JEV probability labels")
        computed = candidate_probs(actual, label_ids, labels)
        reference = candidate_probs(reference_logits, label_ids, labels)
        selected = choice["choice"]
        if selected not in computed or computed[selected] < max(computed.values()):
            raise ValueError("Reported JEV choice is inconsistent with native logits")
        reports.append({
            "reference_probabilities": reference, "native_probabilities": native,
            "max_probability_delta": max(abs(native[label] - value) for label, value in reference.items()),
            "reported_candidate_probs_match_trace": json_equal(native, computed),
            "reference_choice_matches": reference[selected] == max(reference.values()),
        })
    return reports


def jev_comparison(opts, directory, results, params):
    for kind, record in results.items():
        prefix = directory / f"jev-{kind}-llama"
        request = jev_reference_request(record["request"], kind, params)
        print(f"Running llama.cpp JEV {kind}", file=sys.stderr, flush=True)
        ref = oracle(opts, prefix, request)
        reference_logits = floats(Path(f"{prefix}.0.f32"))
        candidates = jev_candidates(record["request"], kind)
        for surface in ("cli", "http"):
            trace = record.pop(f"{surface}_trace")
            tokens_match = trace["prompt_ids"] == ref["prompt_ids"]
            logit_trace, = trace["logits"]
            actual = floats(Path(logit_trace["binary_path"]))
            choices = [record[surface]] if kind == "score" else record[surface]["groups"]
            label_groups = compare_jev_groups(choices, candidates, actual, reference_logits, ref["label_ids"])
            lossy = uses_lossy_gate(ref["file_type"], opts.kv)
            score = metrics(actual, reference_logits, lossy=lossy) if tokens_match else None
            label_pass = all(row["reported_candidate_probs_match_trace"] and row["reference_choice_matches"]
                             for row in label_groups)
            record[f"{surface}_reference"] = {
                "prompt_ids_match": tokens_match, "native_prompt_ids": trace["prompt_ids"],
                "reference_prompt_ids": ref["prompt_ids"], "label_ids": ref["label_ids"],
                "full_logits": score, "groups": label_groups,
                "pass": tokens_match and label_pass and score["pass"],
            }


def jev_cli(opts, directory):
    context = "The sky is blue and the grass is green."
    question = "Pick the correct color."
    options = ["Blue", "Red"]
    second = ["Green", "Yellow"]
    common = [opts.bin_dir / "rust-model-inference", *opts.runtime_args, "--jev", "--jev-context", context,
              "--jev-question", question, "--jev-output", "json"]
    flags = [arg for value in options for arg in ("--jev-option", value)]
    second_flags = [arg for value in second for arg in ("--jev-option", value)]
    cases = {
        "score": (flags, {"context": context, "questions": [{"text": question, "options": options}]}),
        "grouped": (["--jev-block", "sky", *flags, "--jev-block", "grass", *second_flags],
                    {"context": context, "mode": "block_choice", "questions": [
            {"text": question, "groups": [{"label": "sky", "options": options},
                                         {"label": "grass", "options": second}]},
        ]}),
    }
    results = {}
    for kind, (args, body) in cases.items():
        prefix = directory / f"jev-{kind}-cli"
        trace_path = prefix.with_suffix(".jsonl")
        stdout, _ = process([*common, *args], prefix, env=trace_env(trace_path))
        trace, = read_traces(trace_path)
        results[kind] = {"request": body, "cli": json.loads(stdout), "cli_trace": trace,
                         "cli_backends": receipt(prefix.with_suffix(".log"), opts.expect_backend, opts.expect_graph)}
    return results


def run_http(opts, directory, jev):
    request = {**PROMPTS["chat"], "temperature": 0, "max_tokens": opts.steps, "seed": 42}
    endpoint = "/v1/chat/completions"
    with server(opts, directory) as (base, startup_seconds, _):
        start = time.monotonic()
        save(directory / "chat-http.request.json", request)
        with post(base, endpoint, request) as response:
            data = json.load(response)
        json_seconds = time.monotonic() - start
        save(directory / "chat-http.response.json", data)
        choice, = data["choices"]
        start = time.monotonic()
        request_sse = {**request, "stream": True}
        save(directory / "chat-sse.request.json", request_sse)
        sse_file = directory / "chat-sse.response.txt"
        with post(base, endpoint, request_sse) as response:
            sse_file.write_bytes(response.read())
        sse_seconds = time.monotonic() - start
        sse_text, sse_finish = read_sse(sse_file)
        http, sse = read_traces(directory / "server.jsonl")
        try:
            with post(base, endpoint, {**request, "max_tokens": opts.context + 1, "stream": True}):
                raise ValueError("Server allowed a request beyond context capacity")
        except HTTPError as error:
            if error.code != 400:
                raise
            overflow = error.code
        for index, (kind, record) in enumerate(jev.items(), start=2):
            with post(base, f"/v1/jev/{kind}", record["request"]) as response:
                data_jev = json.load(response)
            save(directory / f"jev-{kind}-http.response.json", data_jev)
            record["http"], = data_jev["results"]
            record["http_trace"] = read_traces(directory / "server.jsonl")[index]
            a = {key: value for key, value in record["cli"].items() if key != "prefill_ms"}
            b = {key: value for key, value in record["http"].items() if key != "prefill_ms"}
            choices = [b["choice"]] if kind == "score" else [group["choice"] for group in b["groups"]]
            record["transport_pass"] = json_equal(a, b) and choices == (["A"] if kind == "score" else ["A", "C"])

    usage = data["usage"]
    expected = {"prompt_tokens": len(http["prompt_ids"]),
                "completion_tokens": len(http["generated_ids"]) - int(choice["finish_reason"] == "stop")}
    usage_match = all(usage[key] == value for key, value in expected.items())
    evidence = {"startup_seconds": startup_seconds, "wall_seconds": {"json": json_seconds, "sse": sse_seconds},
                "backends": receipt(directory / "server.log", opts.expect_backend, opts.expect_graph), "usage": usage,
                "usage_matches_trace": usage_match, "overflow_status": overflow, "sse_finish": sse_finish,
                "http_finish": choice["finish_reason"], "http_text": choice["message"]["content"], "sse_text": sse_text}
    return {"http": http, "sse": sse}, evidence


def verify(opts):
    opts.output.mkdir(parents=True)
    cases = opts.case or ["chat", "raw"]
    params = {"kv": opts.kv, "threads": opts.threads, "batch_size": opts.batch_size,
              "context": opts.context, "steps": opts.steps}
    requests = {kind: {**PROMPTS[kind], **params, "dump_hidden": opts.dump_hidden} for kind in cases}
    if opts.stable_router_ties:
        for request in requests.values():
            request["stable_router_ties"] = True
    print(f"Hashing {opts.model.name}", file=sys.stderr, flush=True)
    weights = weight_receipt(opts.model)
    summary = {"llama_commit": LLAMA_COMMIT, "weights": weights, "system": platform.platform(),
               "settings": {**params, "compute": opts.compute, "expected_linear_backend": opts.expect_backend,
                            "expected_graph": opts.expect_graph,
                            "reference_stable_router_ties": opts.stable_router_ties},
               "cases": {}}
    if opts.cpu_dir:
        cpu_summary = json.loads((opts.cpu_dir / "summary.json").read_text(encoding="utf-8"))
        if (cpu_summary["weights"]["sha256"] != weights["sha256"] or cpu_summary["settings"]["compute"] != "cpu"
                or any(cpu_summary["settings"][key] != value for key, value in params.items())
                or any(kind not in cpu_summary["cases"] for kind in cases)):
            raise ValueError("--cpu-dir requires a CPU run of the same model, cases and inference settings")
        summary["cpu_comparison_dir"] = str(opts.cpu_dir)
    references = {}
    prior = None if opts.reference_dir is None else json.loads(
        (opts.reference_dir / "summary.json").read_text(encoding="utf-8"),
    )
    for kind in cases:
        request = requests[kind]
        if opts.reference_dir is None:
            prefix = opts.output / f"{kind}-llama"
            print(f"Running llama.cpp {kind}", file=sys.stderr, flush=True)
            reference = oracle(opts, prefix, request)
        else:
            prefix = opts.reference_dir / f"{kind}-llama"
            reference = json.loads(prefix.with_suffix(".json").read_text(encoding="utf-8"))
            if (json.loads(prefix.with_suffix(".request.json").read_text(encoding="utf-8")) != request
                    or prior["weights"]["sha256"] != weights["sha256"] or reference["llama_commit"] != LLAMA_COMMIT):
                raise ValueError(f"Cached probe does not match model, llama.cpp commit or request: {prefix}")
            check_reference_ties(request, reference, prefix)
        references[kind] = (prefix, reference)
        summary["cases"][kind] = {"llama_cpp": reference}

    if opts.oracle_only:
        save(opts.output / "summary.json", summary)
        return summary

    native = {}
    for kind in cases:
        print(f"Running Rust CLI {kind}", file=sys.stderr, flush=True)
        native[kind] = {"cli": cli(opts, opts.output, kind, requests[kind])}
    jev = jev_cli(opts, opts.output) if opts.jev else {}
    if "chat" in cases and not opts.cli_only:
        print("Running Rust HTTP chat", file=sys.stderr, flush=True)
        traces, evidence = run_http(opts, opts.output, jev)
        native["chat"].update(traces)
        cli_trace = native["chat"]["cli"]
        evidence["cli_json_sse_exact"] = (
            cli_trace["stdout"] == evidence["http_text"] == evidence["sse_text"]
            and evidence["http_finish"] == evidence["sse_finish"]
            and all(trace["prompt_ids"] == cli_trace["prompt_ids"] and trace["generated_ids"] == cli_trace["generated_ids"]
                    for trace in traces.values())
        )
        evidence["pass"] = evidence["cli_json_sse_exact"] and evidence["usage_matches_trace"]
        summary["http"] = evidence
    if jev:
        jev_comparison(opts, opts.output, jev, params)
    summary["jev"] = jev

    for kind, surfaces in native.items():
        default_prefix, free_ref = references[kind]
        lossy = uses_lossy_gate(free_ref["file_type"], opts.kv)
        entry = summary["cases"][kind]
        entry["lossy"] = lossy
        entry["native"] = {}
        replays = {}
        for surface, trace in surfaces.items():
            prefix, ref = default_prefix, free_ref
            if trace["prompt_ids"] == ref["prompt_ids"]:
                ids = trace["generated_ids"]
                suffix = tuple(ids[:-1])
                if len(ids) < len(ref["rows"]) and list(suffix) == sequence(ref)[:len(suffix)]:
                    ref = {**ref, "rows": ref["rows"][:len(ids)]}
                elif list(suffix) != sequence(ref)[:len(suffix)] or len(ids) > len(ref["rows"]):
                    if suffix not in replays:
                        prefix = opts.output / f"{kind}-llama-replay-{surface}"
                        print(f"Replaying Rust {surface} continuation in llama.cpp", file=sys.stderr, flush=True)
                        request = {**requests[kind], "steps": len(ids), "replay": list(suffix)}
                        replays[suffix] = (prefix, oracle(opts, prefix, request))
                    prefix, ref = replays[suffix]
            checks = compare(trace, ref, prefix, free_ref, opts.steps, lossy=lossy)
            if surface == "cli":
                checks.update({"stdout": trace["stdout"], "wall_seconds": trace["wall_seconds"],
                               "backends": trace["backends"]})
                if opts.dump_hidden and checks["prompt_ids_match"]:
                    diagnostics = compare_checkpoints(opts.output / f"{kind}-cli.jsonl", prefix,
                                                      len(ref["prompt_ids"]), opts.batch_size)
                    save(opts.output / f"{kind}-checkpoints.json", diagnostics)
            entry["native"][surface] = checks
        if opts.cpu_dir:
            cpu_trace, = read_traces(opts.cpu_dir / f"{kind}-cli.jsonl")
            entry["cpu_comparison"] = compare_native(surfaces["cli"], cpu_trace, lossy=lossy)

    summary["pass"] = (
        all(row["pass"] for case in summary["cases"].values() for row in case["native"].values())
        and all(case.get("cpu_comparison", {"pass": True})["pass"] for case in summary["cases"].values())
        and summary.get("http", {"pass": True})["pass"]
        and all(row["transport_pass"] and row["cli_reference"]["pass"] and row["http_reference"]["pass"]
                for row in jev.values())
    )
    save(opts.output / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("oracle", type=Path)
    parser.add_argument("output", type=Path, help="Fresh directory for traces and summary.json")
    parser.add_argument("--bin-dir", type=Path, default=Path("target/release-fast"))
    parser.add_argument("--compute", choices=["cpu", "auto", "vulkan"], default="cpu")
    parser.add_argument("--expect-backend", choices=["Cpu", "Vulkan", "mixed"],
                        help="Require CPU, Vulkan, or both for linear dispatch")
    parser.add_argument("--expect-graph", choices=["host", "resident"],
                        help="Require the host scheduler or resident Vulkan graph")
    parser.add_argument("--kv", choices=["f16", "f32"], default="f32")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--context", type=int, default=512)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--case", choices=list(PROMPTS), action="append")
    parser.add_argument("--oracle-only", action="store_true")
    parser.add_argument("--reference-dir", type=Path, help="Reuse a prior --oracle-only run with identical settings")
    parser.add_argument("--cpu-dir", type=Path, help="Compare CLI logits with a CPU run of this model and settings")
    parser.add_argument("--cli-only", action="store_true")
    parser.add_argument("--jev", action="store_true", help="Check CLI and HTTP single and grouped decisions")
    parser.add_argument("--dump-hidden", action="store_true", help="Save per-layer llama.cpp and CLI diagnostic data")
    parser.add_argument("--stable-router-ties", action="store_true",
                        help="Diagnostic probe with equal router scores ordered by expert ID")
    opts = parser.parse_args()
    if min(opts.steps, opts.threads, opts.batch_size, opts.context) < 1:
        parser.error("Steps, threads, batch size and context must be positive")
    if opts.case and len(opts.case) != len(set(opts.case)):
        parser.error("Duplicate --case")
    if opts.jev and (opts.oracle_only or opts.cli_only or (opts.case and "chat" not in opts.case)):
        parser.error("--jev requires a chat run with both native entry points")
    if opts.cpu_dir and (opts.oracle_only or opts.compute == "cpu"):
        parser.error("--cpu-dir requires a native Auto or Vulkan run")
    if opts.stable_router_ties and (not opts.dump_hidden or not opts.cli_only):
        parser.error("--stable-router-ties requires --dump-hidden --cli-only")
    opts.model = opts.model.resolve(strict=True)
    opts.oracle = opts.oracle.resolve(strict=True)
    opts.output = opts.output.resolve()
    opts.bin_dir = opts.bin_dir.resolve()
    opts.expect_backend = opts.expect_backend or {"cpu": "Cpu", "vulkan": "Vulkan"}.get(opts.compute)
    opts.runtime_args = ["--model", opts.model, "--compute", opts.compute, "--kv-cache", opts.kv,
                         "--threads", str(opts.threads), "--prefill-batch-size", str(opts.batch_size),
                         "--max-context", str(opts.context)]
    summary = verify(opts)
    print(opts.output / "summary.json")
    return 0 if opts.oracle_only or summary["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
