"""Same-weight teacher forcing. Uses the existing Inkling llama.cpp logits probe."""
import argparse
import hashlib
import json
import os
import re
import subprocess
from pathlib import Path

import numpy as np


def dispatch(log, policy):
    text = log.read_text()
    host = text.count("scope=host_linear backend=Cpu ")
    gpu = text.count("scope=host_linear backend=Vulkan ")
    submits = max(map(int, re.findall(r"ComputeStats \{ submissions: (\d+)", text)), default=0)
    if policy == "cpu" and (gpu or submits or "scope=decoder backend=Cpu " not in text):
        raise ValueError(f"unexpected CPU dispatch in {log}")
    if policy == "vulkan" and (host or not gpu or not submits):
        raise ValueError(f"missing strict Vulkan dispatch in {log}")
    if policy == "auto":
        if bool(gpu) != bool(submits) or not (gpu or host or "scope=decoder backend=Cpu " in text):
            raise ValueError(f"inconsistent Auto dispatch in {log}")
    return dict(cpu_projection_calls=host, vulkan_projection_calls=gpu, submissions=submits)


def run_reference(driver, model, kv, fixtures, out, cases):
    out.mkdir(parents=True, exist_ok=True)
    for case in cases:
        name = case["name"]
        if not case["replay"]:
            continue
        if ((fixtures / f"{name}.txt").read_text() != case["prompt"]
                or list(map(int, (fixtures / f"{name}.ids").read_text().split())) != case["replay"]):
            raise ValueError(f"stale prompt or continuation for {name}")
        cmd = [driver, model, fixtures / f"{name}.txt", out / name,
               str(len(case["replay"])), "8", kv]
        env = {**os.environ, "INKLING_LLAMA_BATCH": "1",
               "INKLING_LLAMA_REPLAY_IDS": str(fixtures / f"{name}.ids")}
        with (out / f"{name}.log").open("w") as log:
            result = subprocess.run(cmd, env=env, text=True, stdout=subprocess.PIPE, stderr=log, check=True)
        prompt, *steps = result.stdout.splitlines()
        if [int(s) for s in prompt.split()[1:]] != case["ids"]:
            raise ValueError(f"llama.cpp prompt mismatch for {name}")
        if len(steps) != len(case["replay"]):
            raise ValueError(f"missing reference logits for {name}")
        (out / f"{name}.json").write_text(json.dumps([float(s.split()[3]) for s in steps]))


def scores(ref, actual):
    def log_probs(x):
        x = x - x.max()
        return x - np.log(np.exp(x).sum())

    if ref.shape != (152064,) or actual.shape != ref.shape or not np.isfinite([ref, actual]).all():
        raise ValueError("unexpected shape or non-finite logits")
    diff = actual - ref
    norm, actual_norm = (ref * ref).sum(), (actual * actual).sum()
    if min(norm, actual_norm) == 0:
        raise ValueError("zero-norm logits")
    p, q = log_probs(ref), log_probs(actual)
    return dict(reference=int(ref.argmax()), actual=int(actual.argmax()),
                max_abs=float(abs(diff).max()), rmse=float(np.sqrt(np.mean(diff ** 2))),
                rel_l2=float(np.sqrt((diff ** 2).sum() / norm)),
                cosine=float((ref * actual).sum() / np.sqrt(norm * actual_norm)),
                kl=float((np.exp(p) * (p - q)).sum()))


def greedy(logits, case, step):
    # Native latency, then a forced retry on the WAIT probe.
    ids = np.unique(case["ids"] + case["replay"][:step])
    logits = logits.astype(np.float32)
    seen = logits[ids]
    logits[ids] = np.where(seen > 0, seen / 1.05, seen * 1.05)
    if case["name"] == "wait" and step == 0:
        logits[[151643, 151645]] = -np.inf
    return int(logits.argmax())


def compare(cases, reference, actual, *, timed=True):
    rows = []
    for case in cases:
        name = case["name"]
        for i, replay in enumerate(case["replay"]):
            def load(folder):
                return np.fromfile(folder / f"{name}.{i}.f32", dtype="<f4").astype(np.float64)
            ref, rust = load(reference), load(actual)
            row = scores(ref, rust)
            row.update(greedy_reference=greedy(ref, case, i), greedy_actual=greedy(rust, case, i), replay=replay)
            if timed:
                for label, folder in [("reference_s", reference), ("rust_s", actual)]:
                    row[label] = json.loads((folder / f"{name}.json").read_text())[i]
            row["pass"] = (row["reference"] == row["actual"] and row["greedy_reference"] == row["greedy_actual"]
                           and row["rel_l2"] <= 0.05
                           and row["cosine"] >= 0.998 and row["kl"] <= 0.01)
            rows.append(dict(name=name, step=i, **row))
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("fixtures", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--kv", choices=["f16", "f32"], required=True)
    p.add_argument("--reference", type=Path, help="run llama_logits first")
    p.add_argument("--rust", type=Path, help="path of the compiled lib test binary")
    p.add_argument("--hf", type=Path, help="separately report drift against hf_reference.py")
    p.add_argument("--compute", choices=["cpu", "auto", "vulkan"], default="cpu")
    args = p.parse_args()
    if not (args.reference or args.rust or args.hf):
        p.error("specify --reference, --rust and/or --hf")
    cases_path = args.fixtures / "cases.json"
    raw = cases_path.read_bytes()
    cases = json.loads(raw)
    if args.hf:
        manifest = args.hf / "hf-cases.json"
        if not manifest.is_file() or manifest.read_bytes() != raw:
            p.error("run hf_reference.py with the same fixtures first")
    root = args.out / args.kv
    reference = root / "llama"
    stamp = reference / "inputs.json"
    with args.model.open("rb") as f:
        identity = dict(model_sha256=hashlib.file_digest(f, "sha256").hexdigest(),
                        cases_sha256=hashlib.sha256(raw).hexdigest(), kv=args.kv)
    if stamp.is_file() and json.loads(stamp.read_text()) != identity:
        p.error("output directory belongs to a different GGUF, KV type or set of fixtures")
    if args.reference:
        stamp.unlink(missing_ok=True)
        run_reference(args.reference, args.model, args.kv, args.fixtures, reference, cases)
        stamp.write_text(json.dumps(identity, indent=2))
    elif not stamp.is_file():
        p.error("run --reference first with this GGUF, KV type and fixtures")
    comparisons = [(reference, root)]
    passed = True
    if args.rust:
        dest = root / args.compute
        comparisons.append((dest, dest))
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "metrics.json").unlink(missing_ok=True)
        env = dict(os.environ, RMI_COMPUTE_TRACE="1", T3PO_COMPUTE=args.compute,
                   T3PO_KV=args.kv, T3PO_MODEL=str(args.model), T3PO_CASES=str(cases_path), T3PO_OUT=str(dest))
        with (dest / "replay.log").open("w") as log:
            subprocess.run([args.rust, "--ignored", "--exact", "--nocapture",
                            "models::confucius4_t3po::tests::replay_reference"],
                           env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        if "1 passed" not in (dest / "replay.log").read_text():
            raise ValueError("the ignored replay test did not run")
        (dest / "dispatch.json").write_text(json.dumps(dispatch(dest / "replay.log", args.compute)))
        rows = compare(cases, reference, dest)
        (dest / "metrics.json").write_text(json.dumps(rows, indent=2))
        print(args.model.name, args.kv, args.compute, sum(row["pass"] for row in rows), "/", len(rows),
              "max relative L2", max(row["rel_l2"] for row in rows), "max KL", max(row["kl"] for row in rows))
        passed = all(row["pass"] for row in rows)
        if args.compute != "cpu" and (root / "cpu/metrics.json").is_file():
            device = compare(cases, root / "cpu", dest, timed=False)
            (dest / "vs_cpu.json").write_text(json.dumps(device, indent=2))
            passed &= all(row["pass"] for row in device)
    if args.hf:
        for folder, output in comparisons:
            quality = compare(cases, args.hf, folder, timed=False)
            for row in quality:
                del row["pass"]  # Cross-precision drift is not an implementation gate.
            (output / "quality.json").write_text(json.dumps(quality, indent=2))
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
