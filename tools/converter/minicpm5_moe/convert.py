#!/usr/bin/env python3
"""Export MiniCPM5 MoE through the pinned llama.cpp conversion tools."""

import argparse
import errno
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from tools.oracle.minicpm5_moe.verify import LLAMA_COMMIT


# general.file_type values from llama_ftype in the pinned llama.h.
FLOAT_FORMATS = ("F32", "F16", "BF16")
FILE_TYPES = {
    "F32": 0, "F16": 1, "BF16": 32,
    "Q8_0": 7, "Q4_0": 2, "Q4_1": 3, "Q5_0": 8, "Q5_1": 9,
    "Q2_K": 10, "Q2_K_S": 21, "Q3_K_S": 11, "Q3_K_M": 12, "Q3_K_L": 13,
    "Q4_K_S": 14, "Q4_K_M": 15, "Q5_K_S": 16, "Q5_K_M": 17, "Q6_K": 18,
    "Q1_0": 40, "IQ1_S": 24, "IQ1_M": 31, "IQ2_XXS": 19, "IQ2_XS": 20, "IQ2_S": 28, "IQ2_M": 29,
    "IQ3_XXS": 23, "IQ3_XS": 22, "IQ3_S": 26, "IQ3_M": 27, "IQ4_NL": 25, "IQ4_XS": 30,
}
PACKED_FORMATS = tuple(preset for preset in FILE_TYPES if preset not in FLOAT_FORMATS)
HARDLINK_UNSUPPORTED_ERRNOS = frozenset(
    getattr(errno, name)
    for name in ("EOPNOTSUPP", "ENOTSUP", "EPERM", "ENOSYS")
    if hasattr(errno, name)
)


def probe(work, model, directory, *, expected_format=None):
    params = directory / "vocab.json"
    params.write_text(json.dumps({"prompt": "A", "steps": 0, "threads": 1,
                                  "batch_size": 1, "context": 32, "kv": "f32",
                                  "manifest": True}), encoding="utf-8")
    executable = work / "cpu-build/bin/minicpm5-llama-oracle"
    result = subprocess.run([executable, model, params, directory / "vocab"],
                            check=True, stdout=subprocess.PIPE, encoding="utf-8")
    model_info = json.loads(result.stdout)
    if model_info["llama_commit"] != LLAMA_COMMIT or model_info["architecture"] != "minicpm5_moe":
        raise ValueError("Incorrect llama.cpp probe pin or GGUF architecture")
    file_type = model_info["file_type"]
    if expected_format is not None:
        expected_type = FILE_TYPES[expected_format]
        if file_type != expected_type:
            raise ValueError(f"Expected general.file_type {expected_type} ({expected_format}), got {file_type}")
    return model_info


def tensor_manifest(model_info):
    gguf = model_info["gguf"]
    count = gguf["tensor_count"]
    tensors = gguf["tensors"]
    if count == 0:
        raise ValueError("Converted GGUF contains no tensors")
    if len(tensors) != count:
        raise ValueError(f"GGUF tensor count mismatch: header has {count}, manifest has {len(tensors)}")
    manifest = {}
    for name, tensor in tensors.items():
        shape = tensor.get("shape")
        kind = tensor.get("type")
        if (not isinstance(shape, list)
                or not shape
                or any(not isinstance(dim, int) or dim <= 0 for dim in shape)):
            raise ValueError(f"Invalid tensor shape for {name}")
        if not isinstance(kind, str) or not kind:
            raise ValueError(f"Invalid tensor type for {name}")
        manifest[name] = {"shape": tuple(shape), "type": kind}
    return count, manifest


def compare_manifests(source, output):
    source_count, source_tensors = tensor_manifest(source)
    output_count, output_tensors = tensor_manifest(output)
    if source_count != output_count:
        raise ValueError(f"GGUF tensor count mismatch: source has {source_count}, output has {output_count}")
    missing = sorted(source_tensors.keys() - output_tensors.keys())
    unexpected = sorted(output_tensors.keys() - source_tensors.keys())
    if missing:
        raise ValueError(f"Converted GGUF is missing tensors: {', '.join(missing)}")
    if unexpected:
        raise ValueError(f"Converted GGUF has unexpected tensors: {', '.join(unexpected)}")
    for name, source_tensor in source_tensors.items():
        output_tensor = output_tensors[name]
        if source_tensor["shape"] != output_tensor["shape"]:
            raise ValueError(
                f"Tensor shape mismatch for {name}: source {source_tensor['shape']}, "
                f"output {output_tensor['shape']}"
            )
        if (source["file_type"] == output["file_type"]
                and source_tensor["type"] != output_tensor["type"]):
            raise ValueError(
                f"Tensor type mismatch for {name}: source {source_tensor['type']}, "
                f"output {output_tensor['type']}"
            )


def expected_tensor_manifest(config):
    def positive(key, default=None):
        value = config.get(key, default)
        if not isinstance(value, int) or value <= 0:
            raise ValueError(f"config.json requires a positive integer {key}")
        return value

    hidden = positive("hidden_size")
    heads = positive("num_attention_heads")
    kv_heads = positive("num_key_value_heads")
    head_dim = positive("head_dim", hidden // heads)
    layers = positive("num_hidden_layers")
    vocab = positive("vocab_size")
    dense_width = positive("intermediate_size")
    dense_layers = config.get("first_k_dense_replace", 0)
    if not isinstance(dense_layers, int) or not 0 <= dense_layers <= layers:
        raise ValueError("config.json has an invalid first_k_dense_replace")
    tensors = {
        "token_embd.weight": (hidden, vocab),
        "output_norm.weight": (hidden,),
    }
    if not config.get("tie_word_embeddings", False):
        tensors["output.weight"] = (hidden, vocab)
    query_width = heads * head_dim
    kv_width = kv_heads * head_dim
    for layer in range(layers):
        prefix = f"blk.{layer}"
        tensors.update({
            f"{prefix}.attn_norm.weight": (hidden,),
            f"{prefix}.attn_q.weight": (hidden, query_width),
            f"{prefix}.attn_k.weight": (hidden, kv_width),
            f"{prefix}.attn_v.weight": (hidden, kv_width),
            f"{prefix}.attn_output.weight": (query_width, hidden),
            f"{prefix}.ffn_norm.weight": (hidden,),
        })
        if config.get("use_gated_attention", False):
            tensors[f"{prefix}.attn_gate.weight"] = (hidden, query_width)
        if layer < dense_layers:
            tensors.update({
                f"{prefix}.ffn_gate.weight": (hidden, dense_width),
                f"{prefix}.ffn_up.weight": (hidden, dense_width),
                f"{prefix}.ffn_down.weight": (dense_width, hidden),
            })
            continue
        experts = positive("n_routed_experts")
        expert_width = positive("moe_intermediate_size")
        shared_experts = config.get("n_shared_experts", 0)
        if not isinstance(shared_experts, int) or shared_experts < 0:
            raise ValueError("config.json has an invalid n_shared_experts")
        shared_width = expert_width * shared_experts
        tensors.update({
            f"{prefix}.ffn_gate_inp.weight": (hidden, experts),
            f"{prefix}.exp_probs_b.bias": (experts,),
            f"{prefix}.ffn_gate_exps.weight": (hidden, expert_width, experts),
            f"{prefix}.ffn_up_exps.weight": (hidden, expert_width, experts),
            f"{prefix}.ffn_down_exps.weight": (expert_width, hidden, experts),
        })
        if shared_experts:
            tensors.update({
                f"{prefix}.ffn_gate_shexp.weight": (hidden, shared_width),
                f"{prefix}.ffn_up_shexp.weight": (hidden, shared_width),
                f"{prefix}.ffn_down_shexp.weight": (shared_width, hidden),
            })
    return tensors


def compare_expected_manifest(expected, output):
    output_count, output_tensors = tensor_manifest(output)
    if len(expected) != output_count:
        raise ValueError(f"GGUF tensor count mismatch: expected {len(expected)}, output has {output_count}")
    missing = sorted(expected.keys() - output_tensors.keys())
    unexpected = sorted(output_tensors.keys() - expected.keys())
    if missing:
        raise ValueError(f"Converted GGUF is missing tensors: {', '.join(missing)}")
    if unexpected:
        raise ValueError(f"Converted GGUF has unexpected tensors: {', '.join(unexpected)}")
    for name, shape in expected.items():
        if output_tensors[name]["shape"] != shape:
            raise ValueError(
                f"Tensor shape mismatch for {name}: expected {shape}, "
                f"output {output_tensors[name]['shape']}"
            )


def publish_no_replace(source, destination):
    """Publish without replacing a destination that already exists."""
    if source.is_symlink() or not source.is_file():
        raise ValueError(f"Converted output is not a regular file: {source}")
    try:
        os.link(source, destination)
    except OSError as error:
        if error.errno not in HARDLINK_UNSUPPORTED_ERRNOS:
            raise
        # ExFAT has no atomic no-replace primitive and reports hard links as
        # unsupported. Preserve the refusal semantics as closely as possible,
        # accepting that another writer can still win between this check and
        # rename because the filesystem exposes no stronger operation.
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(
                errno.EEXIST, os.strerror(errno.EEXIST), destination
            ) from None
        source.rename(destination)
        return
    source.unlink()


def convert(opts, directory):
    temporary = directory / "output.gguf"
    quantize_input = opts.source
    expected_manifest = None
    if opts.source.is_dir():
        config = json.loads((opts.source / "config.json").read_text(encoding="utf-8"))
        if "MiniCPM5MoEForCausalLM" not in config.get("architectures", []):
            raise ValueError("Expected MiniCPM5MoEForCausalLM in config.json")
        expected_manifest = expected_tensor_manifest(config)
        direct = opts.format in (*FLOAT_FORMATS, "Q8_0")
        quantize_input = temporary if direct else directory / "bf16.gguf"
        converter = opts.work / f"llama.cpp-{LLAMA_COMMIT}" / "convert_hf_to_gguf.py"
        env = {**os.environ, "TMPDIR": str(directory)}
        env.pop("NO_LOCAL_GGUF", None)
        subprocess.run([sys.executable, converter, opts.source, "--use-temp-file",
                        "--outtype", opts.format.lower() if direct else "bf16", "--outfile", quantize_input],
                       check=True, env=env)
        if direct:
            return temporary, None, expected_manifest

    source_info = probe(opts.work, quantize_input, directory)
    if source_info["file_type"] not in {FILE_TYPES[preset] for preset in FLOAT_FORMATS}:
        raise ValueError("Expected an F32, F16 or BF16 GGUF for llama-quantize")
    binary = opts.work / "cpu-build/bin/llama-quantize"
    flags = ["--max-buffer-size", str(opts.max_buffer_mib)]
    if opts.imatrix:
        flags.extend(["--imatrix", opts.imatrix])
    if opts.dry_run:
        flags.append("--dry-run")
    subprocess.run([binary, *flags, quantize_input, temporary, opts.format, str(opts.threads)], check=True)
    return temporary, source_info, expected_manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Local MiniCPM5 HF checkout or dense GGUF")
    parser.add_argument("--outfile", required=True, type=Path)
    parser.add_argument("--format", required=True, type=str.upper, choices=FLOAT_FORMATS + PACKED_FORMATS)
    parser.add_argument("--work", type=Path, default=Path("target/minicpm5-oracle"),
                        help="llama.cpp source and binaries from build_oracle.sh")
    parser.add_argument("--imatrix", type=Path, help="Importance matrix file used by llama-quantize")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--max-buffer-mib", type=int, default=256)
    parser.add_argument("--dry-run", action="store_true", help="Inspect llama-quantize output size from a dense GGUF")
    opts = parser.parse_args()
    if opts.max_buffer_mib < 1 or opts.threads < 1:
        parser.error("Thread count and buffer size must be positive")
    opts.source = opts.source.resolve(strict=True)
    opts.work = opts.work.resolve(strict=True)
    opts.outfile = opts.outfile.absolute()
    if opts.outfile.suffix != ".gguf" or opts.outfile.exists() or opts.outfile.is_symlink():
        parser.error("--outfile must be an unused .gguf path")
    if opts.source.is_dir() and opts.dry_run:
        parser.error("--dry-run requires a dense GGUF source")
    if opts.imatrix and opts.format in (*FLOAT_FORMATS, "Q8_0"):
        parser.error("--imatrix requires a K/IQ or other low-bit export")
    with tempfile.TemporaryDirectory(prefix="minicpm5-convert-", dir=opts.outfile.parent) as temp:
        directory = Path(temp)
        result, source_info, expected_manifest = convert(opts, directory)
        if not opts.dry_run:
            output_info = probe(opts.work, result, directory, expected_format=opts.format)
            if source_info is not None:
                compare_manifests(source_info, output_info)
            if expected_manifest is not None:
                compare_expected_manifest(expected_manifest, output_info)
            publish_no_replace(result, opts.outfile)


if __name__ == "__main__":
    main()
