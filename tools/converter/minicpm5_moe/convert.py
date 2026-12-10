#!/usr/bin/env python3
"""Export MiniCPM5 MoE through the pinned llama.cpp conversion tools."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from tools.oracle.minicpm5_moe.verify import LLAMA_COMMIT


FLOAT_FORMATS = ("F32", "F16", "BF16")
PACKED_FORMATS = (
    "Q8_0", "Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q2_K", "Q2_K_S",
    "Q3_K_S", "Q3_K_M", "Q3_K_L", "Q4_K_S", "Q4_K_M", "Q5_K_S", "Q5_K_M", "Q6_K",
    "IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ2_M",
    "IQ3_XXS", "IQ3_XS", "IQ3_S", "IQ3_M", "IQ4_NL", "IQ4_XS",
)


def probe(work, model, directory):
    params = directory / "vocab.json"
    params.write_text(json.dumps({"prompt": "A", "steps": 0, "threads": 1,
                                  "batch_size": 1, "context": 32, "kv": "f32"}), encoding="utf-8")
    executable = work / "cpu-build/bin/minicpm5-llama-oracle"
    result = subprocess.run([executable, model, params, directory / "vocab"],
                            check=True, stdout=subprocess.PIPE, encoding="utf-8")
    model_info = json.loads(result.stdout)
    if model_info["llama_commit"] != LLAMA_COMMIT or model_info["architecture"] != "minicpm5_moe":
        raise ValueError("Incorrect llama.cpp probe pin or GGUF architecture")
    return model_info["file_type"]


def convert(opts, directory):
    temporary = directory / "output.gguf"
    quantize_input = opts.source
    if opts.source.is_dir():
        config = json.loads((opts.source / "config.json").read_text(encoding="utf-8"))
        if "MiniCPM5MoEForCausalLM" not in config.get("architectures", []):
            raise ValueError("Expected MiniCPM5MoEForCausalLM in config.json")
        direct = opts.format in (*FLOAT_FORMATS, "Q8_0")
        quantize_input = temporary if direct else directory / "bf16.gguf"
        converter = opts.work / f"llama.cpp-{LLAMA_COMMIT}" / "convert_hf_to_gguf.py"
        env = {**os.environ, "TMPDIR": str(directory)}
        env.pop("NO_LOCAL_GGUF", None)
        subprocess.run([sys.executable, converter, opts.source, "--use-temp-file",
                        "--outtype", opts.format.lower() if direct else "bf16", "--outfile", quantize_input],
                       check=True, env=env)
        if direct:
            return temporary

    if probe(opts.work, quantize_input, directory) not in (0, 1, 32):
        raise ValueError("Expected an F32, F16 or BF16 GGUF for llama-quantize")
    binary = opts.work / "cpu-build/bin/llama-quantize"
    flags = ["--max-buffer-size", str(opts.max_buffer_mib)]
    if opts.imatrix:
        flags.extend(["--imatrix", opts.imatrix])
    if opts.dry_run:
        flags.append("--dry-run")
    subprocess.run([binary, *flags, quantize_input, temporary, opts.format, str(opts.threads)], check=True)
    return temporary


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
        result = convert(opts, directory)
        if not opts.dry_run:
            probe(opts.work, result, directory)
            if opts.outfile.exists() or opts.outfile.is_symlink():
                raise FileExistsError(opts.outfile)
            result.rename(opts.outfile)


if __name__ == "__main__":
    main()
