#!/usr/bin/env python3
"""Compare two Qwen4 draft rows with the same committed hidden-state history."""
import argparse
import array
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile

CAPTURES = (
    "qwen35.prompt_ids", "qwen35.greedy_token_ids", "qwen4.mtp_h_input",
    "qwen4.mtp_replay_h_input", "qwen4.mtp_h_norm", "qwen4.mtp_eh_proj",
    "qwen4.mtp_h_nextn", "qwen4.mtp_logits",
)
STAGES = {"hnorm": "h_norm", "eh_proj": "eh_proj", "h_nextn": "h_nextn", "logits": "logits"}


def vector(path):
    return array.array("f", path.read_bytes())


def top(values):
    return max(range(len(values)), key=values.__getitem__)


def run(cmd, env, path, timeout):
    with path.open("w") as log:
        subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=timeout)


def compare(step, name, rust, oracle):
    left, right = vector(rust), vector(oracle)
    assert len(left) == len(right) == (248320 if name == "logits" else 8192), (name, step)
    diff = [x - y for x, y in zip(left, right)]
    sqerr, squared_ref = sum(x * x for x in diff), sum(v * v for v in right)
    row = dict(row=step, stage=name, width=len(left), rmse=math.sqrt(sqerr / len(left)),
               relative_rmse=math.sqrt(sqerr / squared_ref), max_abs=max(map(abs, diff)))
    if name == "logits":
        row["argmax"] = [top(left), top(right)]
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("oracle", type=Path, help="compiled mtp_replay_oracle.cpp")
    parser.add_argument("--rust", type=Path, default=Path("target/release-fast/rust-model-inference"))
    parser.add_argument("--no-repack", action="store_true")
    args = parser.parse_args()
    out = Path(tempfile.mkdtemp(prefix="qwen4-exact-mtp-replay-"))
    print(f"Artifacts: {out}", flush=True)
    trace, prefix = out / "rust.jsonl", out / "prefix"
    prefix.mkdir()
    env = os.environ | {"RMI_PARITY_TRACE": str(trace), "RMI_PARITY_FILTER": ",".join(CAPTURES)}
    cmd = [str(args.rust.resolve(strict=True)), "--model", str(args.model), "--compute", "cpu",
           "--kv-cache", "f32", "--threads", "6", "--max-context", "64", "--prefill-batch-size", "32",
           "--temp", "0", "--mtp-draft", "3", "--max-tokens", "3", "--prompt", "你好，请介绍一下你自己。"]
    run(cmd, env, out / "rust.log", 220)
    rows = [json.loads(line) for line in trace.read_text().splitlines()]
    prompt = next(r["token_ids"] for r in rows if r["name"] == "qwen35.prompt_ids")
    generated = next(r["token_ids"] for r in rows if r["name"] == "qwen35.greedy_token_ids")
    assert len(prompt) == 18 and len(generated) == 3
    lookup = {}
    for r in rows:
        if "binary_path" in r and "step" in r:
            # First proposal chain only. Later verifier rounds can overwrite the physical row.
            lookup.setdefault((r["name"], r["step"]), Path(r["binary_path"]))
    tokens = out / "tokens.txt"
    tokens.write_text(" ".join(map(str, prompt)) + "\n")
    for i in range(len(prompt) + 1):
        stage = "mtp_replay_h_input" if i < len(prompt) else "mtp_h_input"
        data = lookup["qwen4." + stage, i].read_bytes()
        assert len(data) == 8192 * 4, (stage, i, len(data))
        (prefix / f"in{i:02}.h.f32").write_bytes(data)
    # Rust's target picks the bonus token, its first draft picks the second input.
    first, second = generated[0], top(vector(lookup["qwen4.mtp_logits", 18]))
    second_input = lookup["qwen4.mtp_h_input", 19]
    # The line protocol is whitespace-delimited; the generated /tmp artifacts contain no spaces.
    replay = out / "replay.txt"
    replay.write_text(f"first 18 {first} target\nsecond 19 {second} {second_input}\n")
    print(f"Matched committed carries: {len(prompt)}; draft inputs: {first}, {second}", flush=True)
    cmd = [str(args.oracle.resolve(strict=True)), str(args.model), str(out), str(tokens), str(replay)]
    if args.no_repack:
        cmd.append("no-repack")
    run(cmd, os.environ | {"QWEN4_REPLAY_PREFIX": str(prefix)}, out / "oracle.log", 280)
    metrics = [compare(step, stage, lookup["qwen4.mtp_" + rust_name, step], out / f"{label}.{stage}.f32")
               for step, label in ((18, "first"), (19, "second"))
               for stage, rust_name in STAGES.items()]
    (out / "exact_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    for row in metrics:
        print(row)
        # Numerical tolerance, not bitwise equality of lossy operators.
        assert row["relative_rmse"] <= 0.003 and row["max_abs"] <= 0.05, row
        if row["stage"] == "logits":
            assert row["argmax"][0] == row["argmax"][1], row


if __name__ == "__main__":
    main()
