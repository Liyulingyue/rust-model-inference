#!/usr/bin/env python3
"""Run real CLIs and compare canonical checkpoints as little-endian F32 bits."""
import argparse
import hashlib
import json
import os
import platform
from pathlib import Path
import struct
import subprocess

FIXTURES = [
    "What is the capital of France?",
    " \t\n",
    "  Héllo\t世界! Café e\u0301\n🙂  [MASK] [SEP]",
    "The capital of Germany is Berlin.",
    "Photosynthesis converts light into chemical energy.",
    "hello world " * 40,
]

# The checkpoints this harness pins, keyed by the SHA-256 of the GGUF.
#
# `pooling` is the type both sides have to agree on. The repository reads it
# from the GGUF (`<arch>.pooling_type`, mean when the key is missing), so the
# oracle needs the same value on the command line: llama.cpp's own default
# for a `bert` checkpoint without the key is "none", which would leave the
# pooled checkpoint as the full hidden state instead of one row.
#
# `fixed` and `per_layer` count the manifest entries: the token IDs, the
# arch-specific checkpoints that do not belong to a layer, and the ones that
# belong to each layer.
MODELS = {
    "c4743c5cfcf2b1c6fe0bb548b13d8ecf828cfc9a8d2efd48df926f746e2dcd22": {
        "name": "jina-embeddings-v2-base-en-q8_0",
        "arch": "jina-bert-v2",
        "pooling": "mean",
        "layers": 12,
        "fixed": 5,
        "per_layer": 6,
    },
    "d03fa752e9930130ce03358a8e22ecd4f3f1dba4ec37149218ef1e310ce72460": {
        "name": "bert-base-uncased-q8_0",
        "arch": "bert",
        "pooling": "mean",
        "layers": 12,
        "fixed": 5,
        "per_layer": 6,
    },
    "f046db1dc724cf4f6f0a0c5917e922823b73eb1d27b8f9a9c2797f7866974804": {
        "name": "bge-small-en-v1.5-q8_0",
        "arch": "bert",
        "pooling": "cls",
        "layers": 12,
        "fixed": 5,
        "per_layer": 6,
    },
    "b5ce9d77a3fc4b3b39ccb5643c36777911cc4eb46a66962eadfa3f5f60490d63": {
        "name": "embeddinggemma-300m-q8_0",
        "arch": "gemma-embedding",
        "pooling": "mean",
        "layers": 24,
        "fixed": 6,
        "per_layer": 13,
    },
}


def run(command, trace, scalar=False, extra=None):
    env = {**os.environ, "RMI_PARITY_TRACE": str(trace)}
    env.pop("RMI_PARITY_FILTER", None)
    if scalar:
        env["RMI_SCALAR"] = "1"
    if extra:
        env.update(extra)
    with trace.with_suffix(".log").open("w") as log:
        subprocess.run(command, env=env, stdout=log, stderr=log, check=True)
    return [json.loads(line) for line in trace.read_text(encoding="utf-8").splitlines()]


def compare(reference, actual, index):
    """Compare two manifests entry by entry; the first difference stops the run."""
    assert len(reference) == len(actual), (index, "checkpoint count", len(reference), len(actual))
    count = 0
    for expected, observed in zip(reference, actual):
        for field in ("name", "layer", "occurrence"):
            assert expected.get(field) == observed.get(field), (index, field, expected, observed)
        name = expected["name"]
        if "token_ids" in expected:
            assert expected["token_ids"] == observed["token_ids"], (index, "tokens", expected, observed)
            continue
        assert expected["shape"] == observed["shape"], (index, name, "shape", expected, observed)
        left = Path(expected["binary_path"]).read_bytes()
        right = Path(observed["binary_path"]).read_bytes()
        assert len(left) == len(right), (index, name, "length")
        if left != right:
            for offset in range(0, len(left), 4):
                a, b = struct.unpack_from("<I", left, offset)[0], struct.unpack_from("<I", right, offset)[0]
                if a != b:
                    raise AssertionError(f"fixture {index}, {name}, layer {expected.get('layer')}, "
                                         f"value {offset // 4}: oracle=0x{a:08x}, rust=0x{b:08x}")
        count += len(left) // 4
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, action="append", required=True,
                        help="GGUF to compare; repeat for more than one")
    parser.add_argument("--oracle", type=Path, required=True)
    parser.add_argument("--rust", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    oracle, rust = (str(p.resolve()) for p in (args.oracle, args.rust))
    summary = {"oracle_commit": "b96806d96061049a5b574269b049bf6241d63d46",
               "oracle_binary_sha256": hashlib.sha256(Path(oracle).read_bytes()).hexdigest(),
               "rust_binary_sha256": hashlib.sha256(Path(rust).read_bytes()).hexdigest(),
               "platform": platform.platform(), "threads": 1, "models": []}
    for model_path in args.model:
        model = str(model_path.resolve())
        digest = hashlib.sha256(model_path.read_bytes()).hexdigest()
        assert digest in MODELS, f"unexpected model {model_path} ({digest})"
        spec = MODELS[digest]
        out = args.output / spec["name"]
        out.mkdir()
        expected_checkpoints = spec["fixed"] + spec["per_layer"] * spec["layers"]
        fixtures = []
        for index, prompt in enumerate(FIXTURES):
            reference = run([oracle, "-m", model, "-p", prompt, "-t", "1", "-tb", "1",
                             "-ngl", "0", "-fa", "off", "-b", "512", "-ub", "512"],
                            out / f"oracle-{index}.jsonl",
                            extra={"RMI_PARITY_POOLING": spec["pooling"]})
            actual = run([rust, "--model", model, "--prompt", prompt, "--embedding",
                          "--threads", "1", "--embedding-output", "raw"],
                         out / f"rust-{index}.jsonl", scalar=True)
            assert len(reference) == expected_checkpoints, (spec["name"], index, "checkpoint count",
                                                            len(reference), expected_checkpoints)
            count = compare(reference, actual, index)
            fixtures.append({"prompt": prompt, "tokens": reference[0]["token_ids"],
                             "checkpoints": len(reference) - 1, "f32_values": count})
            print(f"{spec['name']} fixture {index}: {len(reference) - 1} checkpoints, "
                  f"{count} F32 values match", flush=True)
        summary["models"].append({"name": spec["name"], "arch": spec["arch"],
                                  "pooling": spec["pooling"], "layers": spec["layers"],
                                  "model_sha256": digest,
                                  "model_bytes": model_path.stat().st_size,
                                  "fixtures": fixtures})
    (args.output / "verification.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
