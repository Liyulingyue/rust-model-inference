#!/usr/bin/env python3
"""Export the materialized Majorana 1 text checkpoint as an Inkling 2 GGUF."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from safetensors import safe_open
from tools.converter.utils.gguf import read_gguf_directory


LLAMA_CPP = "e18d1b21505423004e48b85403e3c699407e97c1"
# Key exporter files from the pinned tree. This also accepts a source archive
# of that tree on machines where a Git checkout is impractical.
EXPORTER_FILES = {
    "convert_hf_to_gguf.py": "e816a9d7a0d10433009a2fa594e95e8d942f5ba5a40a57d3747708bd43884133",
    "conversion/inkling2.py": "582e5ccd57e5dd85cdcb6eae2cb0d84e051ad0736ad89e719c1220da41c6d74a",
    "conversion/base.py": "906a8ebc0030a32537a554615cf0bf315fa4de4a27720453872d861bb201def5",
    "gguf-py/gguf/tensor_mapping.py": "2556159a10103798e0eb8ff043a37fed657d2efc188754433e8ce457303fbf6f",
    "gguf-py/gguf/constants.py": "f9d372f33f5d01a80d8c2e4d67e66a7b4b9c3aab7ff94e8fabde745963166b56",
}
# Quantizer CLI, tensor selection, dispatch and the Q4_K / IQ4_NL encoders.
# These hashes accept a locally built binary from the pinned commit instead of
# requiring one platform's exact executable bytes.
QUANTIZER_SOURCES = {
    "tools/quantize/quantize.cpp": "732e06c8e9fe46f0b03e3f2b76a36803153e57e3124bd97f1de9ad984e1eec38",
    "src/llama-quant.cpp": "280584002bfa3a8f665d361d3c68ccdf68aa0d9e96c2b6ad732073a36bce4499",
    "ggml/src/ggml.c": "bc59f22bf588af2f9182de67aa617a2978f97130aa13fd9acbe25850a2062bc1",
    "ggml/src/ggml-quants.c": "1665bffa9c0ef0e692f8799523a729879960a6aa07adaa32f9efb41f7076a3da",
    "ggml/src/ggml-quants.h": "d8ed2c13734cbbc5016011611b6acf14905a54a7d1a3b2c6c3389164dc068418",
    "ggml/src/ggml-common.h": "0061131b615c5721fc88a78feeb22c1f8c450f1c2646a317d80796a653bf595c",
}
SOURCE = Path(__file__).with_name("source.json")
DIRECT = ("f32", "f16", "bf16", "q8_0")
REQUANTIZE = {"q4_k": "Q4_K_S", "iq4_nl": "IQ4_NL"}


def verify_exporter(llama_cpp: Path) -> None:
    for name, expected in EXPORTER_FILES.items():
        path = llama_cpp / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Expected llama.cpp {LLAMA_CPP}: {path} differs from the pinned exporter")


def verify_quantizer_sources(llama_cpp: Path) -> None:
    for name, expected in QUANTIZER_SOURCES.items():
        path = llama_cpp / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(
                f"Expected llama.cpp {LLAMA_CPP} quantizer sources: {path} differs from the pinned source"
            )


def _quantizer_build_commit(binary: Path) -> str:
    try:
        probe = subprocess.run(
            [
                str(binary), "--dry-run",
                "/nonexistent/majorana-probe.gguf",
                "/nonexistent/majorana-probe-out.gguf",
                "Q4_K_S", "1",
            ],
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
    except subprocess.TimeoutExpired as exc:
        raise ValueError(f"Timed out reading the llama.cpp commit embedded in {binary}") from exc
    match = re.search(r"\(build \d+, commit ([0-9a-f]+)\)", f"{probe.stdout}\n{probe.stderr}")
    if match is None:
        raise ValueError(
            f"Could not read the llama.cpp commit embedded in {binary}; "
            f"build llama-quantize from a Git checkout at {LLAMA_CPP}"
        )
    return match.group(1)


def verify_quantizer(binary: Path, llama_cpp: Path) -> None:
    if not binary.is_file() or not os.access(binary, os.X_OK):
        raise ValueError(f"Pinned llama-quantize executable is missing or not executable: {binary}")
    verify_quantizer_sources(llama_cpp)
    commit = _quantizer_build_commit(binary)
    if len(commit) < 7 or not LLAMA_CPP.startswith(commit):
        raise ValueError(
            f"Expected llama-quantize built from llama.cpp {LLAMA_CPP}: {binary} reports commit {commit}"
        )


def _materialized_contract(receipt: dict) -> dict[str, tuple[list[int], str]]:
    raw = receipt.get("tensor_contract")
    if not isinstance(raw, dict) or not raw:
        raise ValueError("Materialized checkpoint receipt has no tensor contract")
    return {name: (list(item["shape"]), item["dtype"]) for name, item in raw.items()}


def verify_checkpoint(source: Path) -> None:
    inputs = json.loads(SOURCE.read_text(encoding="utf-8"))["files"]
    for name in ("config.json", "hf_quant_config.json", "tokenizer.json", "tokenizer_config.json",
                 "special_tokens_map.json", "chat_template.jinja"):
        path = source / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != inputs[name]["sha256"]:
            raise ValueError(f"Expected pinned Majorana 1 checkpoint metadata: {path}")
    receipt_path = source / "materialized.json"
    index_path = source / "model.safetensors.index.json"
    if not receipt_path.is_file() or not index_path.is_file():
        raise ValueError(f"Materialized checkpoint receipt or index is missing in {source}")
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    if receipt.get("format") != "majorana_1_materialized_v1":
        raise ValueError(f"Unsupported materialized checkpoint receipt in {source}")
    if receipt.get("source_revision") != json.loads(SOURCE.read_text(encoding="utf-8"))["revision"]:
        raise ValueError("Materialized checkpoint was decoded from a different ModelScope revision")
    if receipt.get("source_manifest_sha256") != hashlib.sha256(SOURCE.read_bytes()).hexdigest():
        raise ValueError("Materialized checkpoint was decoded from a different source manifest")
    if receipt.get("decoder_sha256") != inputs["decode.py"]["sha256"]:
        raise ValueError("Materialized checkpoint was decoded by an unpinned decoder")
    index = json.loads(index_path.read_text(encoding="utf-8"))
    weight_map = index.get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map:
        raise ValueError(f"Invalid materialized weight map in {index_path}")
    receipt_shards = {item["name"]: item for item in receipt.get("shards", [])}
    if set(receipt_shards) != set(weight_map.values()):
        raise ValueError("Materialized receipt and weight map list different shards")
    actual: dict[str, tuple[list[int], str]] = {}
    for filename, item in receipt_shards.items():
        path = source / filename
        if not path.is_file() or path.stat().st_size != item["size"]:
            raise ValueError(f"Missing or wrong-sized materialized shard: {path}")
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != item["sha256"]:
                raise ValueError(f"SHA-256 mismatch for materialized shard: {path}")
        with safe_open(str(path), framework="pt", device="cpu") as shard:
            for name in shard.keys():
                tensor = shard.get_slice(name)
                if name in actual:
                    raise ValueError(f"Duplicate materialized tensor: {name}")
                actual[name] = (list(tensor.get_shape()), tensor.get_dtype())
    if set(actual) != set(weight_map):
        raise ValueError("Materialized index and shard tensor names differ")
    expected = _materialized_contract(receipt)
    if actual != expected:
        missing = sorted(set(expected) - set(actual))
        extra = sorted(set(actual) - set(expected))
        raise ValueError(f"Materialized tensor contract mismatch, missing={missing[:4]} extra={extra[:4]}")


def quantize_command(
    binary: Path, source: Path, output: Path, outtype: str, threads: int
) -> list[str]:
    if outtype not in REQUANTIZE:
        raise ValueError(f"Unsupported requantization type: {outtype}")
    args = [str(binary), "--pure", "--max-buffer-size", "256"]
    if outtype == "q4_k":
        # 1152-wide expert down rows cannot use 256-value K blocks. The
        # 32-value Q8_0 fallback keeps each expert's row layout intact.
        args += ["--tensor-type", r"^blk\.[0-9]+\.ffn_down_exps\.weight$=Q8_0"]
    return [*args, str(source), str(output), REQUANTIZE[outtype], str(threads)]


def check_export(path: Path, source_template: str, outtype: str, config: dict) -> None:
    meta, tensors = read_gguf_directory(path)
    expected = {
        "general.architecture": "inkling2_loop",
        "general.name": "Majorana 1",
        "inkling2_loop.block_count": 24,
        "inkling2_loop.vocab_size": 201024,
        "inkling2_loop.vocab_size_unpadded": 200058,
        "inkling2_loop.loop.start": 6,
        "inkling2_loop.loop.end": 18,
        "inkling2_loop.loop.count": 3,
        "tokenizer.ggml.pre": "inkling2",
        "tokenizer.ggml.eos_token_id": 200006,
        "tokenizer.chat_template": source_template,
    }
    for name, value in expected.items():
        if meta.get(name) != value:
            raise ValueError(f"{path}: exported {name} disagrees with the Majorana 1 contract")
    if len(meta.get("tokenizer.ggml.tokens", [])) != 200058:
        raise ValueError(f"{path}: invalid tokenizer vocabulary length")
    local_layers = set(config["text_config"]["local_layer_ids"])
    required = {
        "token_embd.weight", "token_embd_norm.weight", "output.weight",
        "output_norm.weight", "output_res_query.weight",
    }
    for layer in range(24):
        prefix = f"blk.{layer}."
        required.update(prefix + suffix for suffix in (
            "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight",
            "attn_gate.weight", "attn_rel.weight", "attn_rel_bias.weight",
            "attn_q_clip.weight", "attn_rel_clip.weight", "attn_sink_proj.weight",
            "attn_k_conv.weight", "attn_v_conv.weight", "attn_post_conv.weight",
            "ffn_norm.weight", "ffn_gate_inp.weight",
            "exp_probs_b.bias", "ffn_gate_up_exps.weight", "ffn_down_exps.weight",
            "ffn_post_conv.weight", "ffn_res_query.weight",
        ))
        # Layer zero has no preceding residual block. The publisher's
        # attn_res.attn_queries.{i} entries feed physical layer i + 1.
        if layer > 0:
            required.add(prefix + "attn_res_query.weight")
        if layer in local_layers:
            required.add(prefix + "attn_norm.weight")
        else:
            required.update(prefix + suffix for suffix in (
                "attn_q_inp_norm.weight", "attn_k_inp_norm.weight", "attn_v_inp_norm.weight",
                "attn_k_conv_proj.weight", "attn_v_conv_proj.weight",
            ))
        if 6 <= layer < 18:
            required.add(prefix + "loop_msg_query.weight")
            for control in ("q", "k", "v", "ffn"):
                required.update(prefix + f"loop_{control}_ctrl_{part}.weight" for part in ("down", "gain", "forget"))
    missing = sorted(required - set(tensors))
    if missing:
        raise ValueError(f"{path}: missing Inkling 2 contract tensors {missing[:8]}")
    unexpected_scale = sorted(name for name in tensors if name.endswith(".scale"))
    if unexpected_scale:
        raise ValueError(f"{path}: unexpected standalone scale tensors {unexpected_scale[:4]}")
    wanted_type = {"f32": 0, "f16": 1, "bf16": 30, "q8_0": 8, "q4_k": 12, "iq4_nl": 20}[outtype]
    for i in range(24):
        for projection, dims in (
            ("ffn_gate_up_exps", (2304, 2304, 128)),
            ("ffn_down_exps", (1152, 2304, 128)),
        ):
            name = f"blk.{i}.{projection}.weight"
            entry = tensors.get(name)
            qtype = 8 if outtype == "q4_k" and projection == "ffn_down_exps" else wanted_type
            if entry is None or entry[:2] != (qtype, dims):
                raise ValueError(f"{path}: expected {name} with dimensions {dims} and GGML type {qtype}")


def _clean_staging(staging: Path) -> None:
    # macOS may remove an AppleDouble sidecar when its payload is unlinked.
    for path in staging.iterdir():
        path.unlink(missing_ok=True)
    staging.rmdir()


def _acquire_lock(output: Path) -> int:
    """Take an advisory lock that the kernel releases even after SIGKILL.

    The lock file stays behind on purpose. Only the advisory lock says that
    an export is running, so an export that was killed leaves no permanent
    block behind, and the file itself is never unlinked while the lock is
    held: removing it would let a second process create a new file and
    lock that one instead.
    """
    lock = output.with_name(f".{output.name}.lock")
    fd = os.open(lock, os.O_CREAT | os.O_RDWR, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        os.close(fd)
        raise ValueError(f"Another export is already publishing {output}") from exc
    os.ftruncate(fd, 0)
    os.write(fd, str(os.getpid()).encode())
    return fd


def export(source: Path, output: Path, llama_cpp: Path, outtype: str, threads: int,
           quantizer: Path | None) -> None:
    if threads < 1:
        raise ValueError("Thread count must be positive")
    if outtype not in DIRECT and outtype not in REQUANTIZE:
        raise ValueError(f"Unsupported export type: {outtype}")
    if outtype in REQUANTIZE and quantizer is None:
        raise ValueError("--llama-quantize is required for q4_k and iq4_nl")
    if quantizer is not None:
        verify_quantizer(quantizer, llama_cpp)
    if output.exists() or output.is_symlink():
        raise ValueError(f"Output already exists: {output}")
    verify_exporter(llama_cpp)
    verify_checkpoint(source)
    template = (source / "chat_template.jinja").read_text(encoding="utf-8")
    config = json.loads((source / "config.json").read_text(encoding="utf-8"))
    output.parent.mkdir(parents=True, exist_ok=True)
    lock_fd = _acquire_lock(output)
    with ExitStack() as cleanup:
        cleanup.callback(os.close, lock_fd)
        if output.exists() or output.is_symlink():
            raise ValueError(f"Output already exists: {output}")
        staging = output.with_name(f".{output.name}.staging")
        try:
            staging.mkdir()
        except FileExistsError as exc:
            raise ValueError(f"Refusing to reuse existing export staging path: {staging}") from exc
        cleanup.callback(_clean_staging, staging)
        candidate = staging / "export.gguf"
        direct = "bf16" if outtype in REQUANTIZE else outtype
        direct_output = staging / "base.gguf" if outtype in REQUANTIZE else candidate
        exporter_env = {
            **os.environ,
            "NO_LOCAL_GGUF": "1",
            "OMP_NUM_THREADS": str(threads),
            "PYTHONPATH": os.pathsep.join((str(llama_cpp / "gguf-py"), str(llama_cpp), os.environ.get("PYTHONPATH", ""))),
        }
        subprocess.run([
            sys.executable, str(llama_cpp / "convert_hf_to_gguf.py"), str(source),
            "--outfile", str(direct_output), "--outtype", direct, "--model-name", "Majorana 1",
        ], check=True, env=exporter_env)
        if outtype in REQUANTIZE:
            check_export(direct_output, template, "bf16", config)
            subprocess.run(quantize_command(quantizer, direct_output, candidate, outtype, threads), check=True)
        check_export(candidate, template, outtype, config)
        # Exclusive creation also protects a file created outside the lock.
        with candidate.open("rb") as source_file:
            destination = output.open("xb")
            try:
                with destination:
                    shutil.copyfileobj(source_file, destination, length=8 * 1024**2)
            except BaseException:
                output.unlink(missing_ok=True)
                raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Materialized Majorana 1 text checkpoint")
    parser.add_argument("output", type=Path, help="New GGUF file")
    parser.add_argument("--llama-cpp", type=Path, required=True, help=f"llama.cpp {LLAMA_CPP} source tree")
    parser.add_argument("--outtype", choices=(*DIRECT, *REQUANTIZE), default="bf16")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument(
        "--llama-quantize", type=Path,
        help=f"llama-quantize built from a Git checkout at llama.cpp {LLAMA_CPP}",
    )
    args = parser.parse_args()
    try:
        export(args.source, args.output, args.llama_cpp, args.outtype, args.threads,
               args.llama_quantize.resolve() if args.llama_quantize else None)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
