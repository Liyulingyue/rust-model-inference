"""Export a pinned inclusionAI UniMerge checkpoint and its Qwen3.5 projector."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile


LLAMA_COMMIT = "b96806d96061049a5b574269b049bf6241d63d46"
DIRECT = ("bf16", "f16", "f32", "q8_0")
QUANTIZED = ("q4_0", "q4_1", "q2_k", "q3_k_m", "q4_k_m", "q5_k_m", "q6_k", "iq4_nl", "iq4_xs")


def quantize_args(fmt, size):
    # Q2_K needs higher precision on attention, SSM and FFN projections.
    args = []
    if fmt == "q2_k":
        ffn = "(ffn_up|ffn_down)=q4_k" if size == "9B" else "ffn_up=q3_k"
        args = ["--tensor-type", "(attn_|ssm_)=q4_k", "--tensor-type", ffn]
    if size == "2B" and fmt == "q4_0":
        args = ["--tensor-type", "attn_qkv=q5_k"]
    if size == "2B" and fmt == "q4_1":
        args = ["--tensor-type", "(ssm_out|ffn_up|ffn_down)=q5_k", "--tensor-type", "attn_qkv=q6_k"]
    # Only 9B has an untied input embedding. See the calibration in validation.md.
    if size == "9B" and fmt in ("q2_k", "q3_k_m", "q4_k_m", "q5_k_m", "q6_k", "iq4_xs"):
        embedding = "q6_k" if fmt in ("q2_k", "iq4_xs") else "q8_0"
        args.extend(["--token-embedding-type", embedding])
        if fmt == "q3_k_m":
            args.extend(["--tensor-type", "(attn_|ssm_)=q5_k"])
        if fmt == "q4_k_m":
            args.extend(["--tensor-type", "(attn_qkv|ssm_)=q5_k"])
        if fmt == "q6_k":
            args.extend(["--tensor-type", "(attn_qkv|ssm_)=q8_0"])
    return args


def load_manifest():
    return json.loads(Path(__file__).with_name("sources.json").read_text())


def digest(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def identify(source, manifest):
    # Both variants of a size share the config, tokenizer and shard layout.
    config = digest(source / "config.json")
    for size, files in manifest["sizes"].items():
        if files["config.json"] == config:
            break
    else:
        raise ValueError("unknown UniMerge config.json")
    # llama.cpp and Transformers also read optional overrides from the source directory.
    expected_files = manifest["common"] | files
    overrides = {
        "processor_config.json", "hf_quant_config.json", "added_tokens.json",
        "special_tokens_map.json", "tokenizer.model", "model.safetensors.index.json",
        "chat_templates", "generation_config.json",
    }
    for name in overrides - expected_files.keys():
        if (source / name).exists():
            raise ValueError(f"unexpected UniMerge override: {name}")
    for name, expected in expected_files.items():
        if digest(source / name) != expected:
            raise ValueError(f"UniMerge {size}: SHA-256 mismatch for {name}")

    shards = {p.name: digest(p) for p in sorted(source.glob("model*.safetensors"))}
    for name, model in manifest["models"].items():
        if model["size"] == size and model["shards"] == shards:
            # llama.cpp copies license and base-model metadata from the model card.
            readme = source / "README.md"
            if readme.exists() and digest(readme) != model["readme"]:
                raise ValueError("UniMerge SHA-256 mismatch for README.md")
            return name
    raise ValueError(f"UniMerge {size}: missing, modified or mixed checkpoint shards")


def export(source, output, llama, fmt):
    if output.exists():
        raise FileExistsError(output)
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=llama, text=True).strip()
    if head != LLAMA_COMMIT:
        raise ValueError(f"expected llama.cpp {LLAMA_COMMIT}, got {head}")
    if subprocess.check_output(["git", "status", "--porcelain"], cwd=llama):
        raise ValueError("expected a clean llama.cpp checkout")
    manifest = load_manifest()
    name = identify(source, manifest)
    size = manifest["models"][name]["size"]
    sys.path[:0] = [str(llama / "gguf-py"), str(llama)]
    import gguf
    import torch
    from conversion.qwen import Qwen3_5TextModel
    from conversion.qwen3vl import Qwen3VLVisionModel

    types = {
        "bf16": gguf.LlamaFileType.MOSTLY_BF16,
        "f16": gguf.LlamaFileType.MOSTLY_F16,
        "f32": gguf.LlamaFileType.ALL_F32,
        "q8_0": gguf.LlamaFileType.MOSTLY_Q8_0,
    }
    base = fmt if fmt in DIRECT else "bf16"
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp, torch.inference_mode():
        stage = Path(tmp)
        weights = stage / f"{name}-{base}.gguf"
        text = Qwen3_5TextModel(source, types[base], weights, model_name=name)
        text.gguf_writer.add_bool("tokenizer.ggml.normalizer.nfc", True)
        text.write()
        if fmt != base:
            subprocess.run(
                [llama / "build/bin/llama-quantize", *quantize_args(fmt, size),
                 weights, stage / f"{name}-{fmt}.gguf", fmt.upper()],
                check=True,
            )
            weights.unlink()

        vision = Qwen3VLVisionModel(
            source, types[base], stage / f"mmproj-{name}-{base}.gguf", model_name=name
        )
        video = json.loads((source / "video_preprocessor_config.json").read_text())["size"]
        image = vision.preprocessor_config["size"]
        vision.gguf_writer.add_vision_min_pixels(image["shortest_edge"])
        vision.gguf_writer.add_vision_max_pixels(image["longest_edge"])
        vision.gguf_writer.add_uint32("clip.vision.video_min_pixels", video["shortest_edge"])
        vision.gguf_writer.add_uint32("clip.vision.video_max_pixels", video["longest_edge"])
        vision.write()
        stage.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--llama-cpp", required=True, type=Path)
    parser.add_argument("--format", choices=DIRECT + QUANTIZED, default="bf16")
    args = parser.parse_args()
    export(args.source, args.out_dir, args.llama_cpp.resolve(), args.format)
