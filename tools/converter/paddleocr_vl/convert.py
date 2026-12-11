"""Export the PaddleOCR-VL recognizer to a self-contained paddleocr_vl GGUF."""

import argparse
import errno
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile

import numpy as np

from tools.converter.utils import gguf
from tools.converter.utils.kquants import quantize_k
from tools.converter.utils.quantize_gguf import BLOCK_FORMATS, FILE_TYPES

MODEL_CONTRACT = Path(__file__).resolve().parents[3] / "src" / "models" / "paddleocr_vl"
FORMATS = ("f32", "f16", "bf16", "q8_0", "q4_0", "q4_1", "q4_k", "q5_k", "q6_k")
SOURCE_TYPES = {"BF16": (gguf.GGML_BF16, 2), "F16": (gguf.GGML_F16, 2), "F32": (gguf.GGML_F32, 4)}


def require_contract(value, expected, name):
    if isinstance(expected, dict):
        if not isinstance(value, dict):
            raise ValueError(f"{name}: expected an object")
        for key, field in expected.items():
            if key not in value:
                raise ValueError(f"missing {name}.{key}")
            require_contract(value[key], field, f"{name}.{key}")
    elif value != expected or isinstance(value, bool) != isinstance(expected, bool):
        raise ValueError(f"{name}: expected {expected!r}, got {value!r}")


def shapes(config):
    """Checkpoint tensor directory in PyTorch (out, in) order."""
    text, vision = config, config["vision_config"]
    width, mlp, vocab = (text[k] for k in ("hidden_size", "intermediate_size", "vocab_size"))
    q_width = text["num_attention_heads"] * text["head_dim"]
    kv_width = text["num_key_value_heads"] * text["head_dim"]
    vision_width, vision_mlp, patch = (vision[k] for k in ("hidden_size", "intermediate_size", "patch_size"))
    positions = (vision["image_size"] // patch) ** 2
    merge_width = vision_width * vision["spatial_merge_size"] ** 2
    prefix = "visual.vision_model"
    tensors = {}

    def linear(name, output, input_width, bias=False):
        tensors[f"{name}.weight"] = (output, input_width)
        if bias:
            tensors[f"{name}.bias"] = (output,)

    def norm(name, width, bias=False):
        tensors[f"{name}.weight"] = (width,)
        if bias:
            tensors[f"{name}.bias"] = (width,)

    linear("lm_head", vocab, width)
    linear("model.embed_tokens", vocab, width)
    norm("model.norm", width)
    for index in range(text["num_hidden_layers"]):
        layer = f"model.layers.{index}"
        for name, output in (("q", q_width), ("k", kv_width), ("v", kv_width)):
            linear(f"{layer}.self_attn.{name}_proj", output, width)
        linear(f"{layer}.self_attn.o_proj", width, q_width)
        linear(f"{layer}.mlp.gate_proj", mlp, width)
        linear(f"{layer}.mlp.up_proj", mlp, width)
        linear(f"{layer}.mlp.down_proj", width, mlp)
        norm(f"{layer}.input_layernorm", width)
        norm(f"{layer}.post_attention_layernorm", width)
    tensors[f"{prefix}.embeddings.patch_embedding.weight"] = (vision_width, 3, patch, patch)
    tensors[f"{prefix}.embeddings.patch_embedding.bias"] = (vision_width,)
    tensors[f"{prefix}.embeddings.position_embedding.weight"] = (positions, vision_width)
    tensors[f"{prefix}.embeddings.packing_position_embedding.weight"] = (32768, vision_width)
    for index in range(vision["num_hidden_layers"]):
        layer = f"{prefix}.encoder.layers.{index}"
        for name in ("q", "k", "v", "out"):
            linear(f"{layer}.self_attn.{name}_proj", vision_width, vision_width, True)
        linear(f"{layer}.mlp.fc1", vision_mlp, vision_width, True)
        linear(f"{layer}.mlp.fc2", vision_width, vision_mlp, True)
        norm(f"{layer}.layer_norm1", vision_width, True)
        norm(f"{layer}.layer_norm2", vision_width, True)
    norm(f"{prefix}.post_layernorm", vision_width, True)
    # These checkpoint tensors belong to unused SigLIP pooling/packing paths.
    head = f"{prefix}.head"
    tensors[f"{head}.probe"] = (1, 1, vision_width)
    tensors[f"{head}.attention.in_proj_weight"] = (3 * vision_width, vision_width)
    tensors[f"{head}.attention.in_proj_bias"] = (3 * vision_width,)
    linear(f"{head}.attention.out_proj", vision_width, vision_width, True)
    linear(f"{head}.mlp.fc1", vision_mlp, vision_width, True)
    linear(f"{head}.mlp.fc2", vision_width, vision_mlp, True)
    norm(f"{head}.layernorm", vision_width, True)
    norm("mlp_AR.pre_norm", vision_width, True)
    linear("mlp_AR.linear_1", merge_width, merge_width, True)
    linear("mlp_AR.linear_2", width, merge_width, True)
    return tensors


def target_type(name, info, kind):
    if kind == "f32":
        return gguf.GGML_F32
    block, target = BLOCK_FORMATS[kind]
    dims = info["shape"]
    if block == 1:
        return target
    # Keep patch convolution, norms/biases and learned positions floating.
    if len(dims) != 2 or "position_embedding" in name or dims[-1] % block:
        return SOURCE_TYPES[info["dtype"]][0]
    return target


def validate_source(source, config):
    expected = shapes(config)
    actual = {name: info for name, info in source.header.items() if name != "__metadata__"}
    if set(expected) != set(actual):
        missing = sorted(expected.keys() - actual.keys())
        extra = sorted(actual.keys() - expected.keys())
        raise ValueError(f"PaddleOCR-VL tensor directory differs: missing {missing}, extra {extra}")
    spans = []
    for name, info in actual.items():
        shape = tuple(info["shape"])
        if shape != expected[name] or info["dtype"] not in SOURCE_TYPES:
            raise ValueError(f"{name}: invalid shape/type {shape} {info['dtype']}, expected {expected[name]} in a floating type")
        start, end = info["data_offsets"]
        if start < 0 or end - start != math.prod(shape) * SOURCE_TYPES[info["dtype"]][1]:
            raise ValueError(f"{name}: invalid safetensors span")
        spans.append((start, end))
    spans.sort()
    if (spans[0][0] != 0 or any(left[1] != right[0] for left, right in zip(spans, spans[1:]))
            or source.data_offset + spans[-1][1] != source.file_size):
        raise ValueError("Safetensors payload is not contiguous")
    return actual


def encode(raw, dtype, target, kind):
    if dtype == "BF16":
        values = (np.frombuffer(raw, dtype="<u2").astype("<u4") << 16).view("<f4")
    else:
        values = np.frombuffer(raw, dtype={"F16": "<f2", "F32": "<f4"}[dtype]).astype("<f4", copy=False)
    if not np.isfinite(values).all():
        raise ValueError("non-finite source values")
    if SOURCE_TYPES[dtype][0] == target:
        return raw
    if target == gguf.GGML_F32:
        return values.tobytes()
    if target == gguf.GGML_BF16:
        return gguf.f32_to_bf16(values.tobytes())
    if target == gguf.GGML_F16:
        with np.errstate(over="raise"):
            return values.astype("<f2").tobytes()
    if target == gguf.GGML_Q8_0:
        return gguf.quantize_q8_0(values)
    if target == gguf.GGML_Q4_0:
        return gguf.quantize_q4_0(values)
    if target == gguf.GGML_Q4_1:
        return gguf.quantize_q4_1(values)
    return quantize_k(kind, values)


def chunks(source, name, info, target, kind):
    start, end = info["data_offsets"]
    row_bytes = info["shape"][-1] * SOURCE_TYPES[info["dtype"]][1]
    chunk_bytes = max(1, (1024 * 1024) // row_bytes) * row_bytes
    with source.path.open("rb") as stream:
        stream.seek(source.data_offset + start)
        while start < end:
            count = min(end - start, chunk_bytes)
            raw = stream.read(count)
            if len(raw) != count:
                raise ValueError(f"{name}: truncated source")
            try:
                yield encode(raw, info["dtype"], target, kind)
            except (ValueError, FloatingPointError) as error:
                raise ValueError(f"{name}: {error}") from error
            start += count


def publish(temporary, output):
    try:
        os.link(temporary, output)
    except OSError as error:
        if error.errno not in (errno.ENOTSUP, errno.EPERM, errno.ENOSYS):
            raise
        # exFAT cannot hard-link. Reserve the name exclusively once the
        # completed file is ready, then atomically move it into place.
        with output.open("xb"):
            pass
        try:
            os.replace(temporary, output)
        except BaseException:
            output.unlink(missing_ok=True)
            raise


def convert(root, output, kind):
    if kind not in FORMATS:
        raise ValueError(f"unsupported output type: {kind}")
    if output.exists():
        raise FileExistsError(output)
    contract = json.loads((MODEL_CONTRACT / "contract.json").read_text(encoding="utf-8"))
    metadata = {}
    for name, filename in (("config", "config.json"), ("preprocessor", "preprocessor_config.json"),
                           ("generation", "generation_config.json")):
        text = (root / filename).read_text(encoding="utf-8")
        require_contract(json.loads(text), contract[name], name)
        metadata[f"paddleocr_vl.{name}"] = text
    template = (root / "chat_template.jinja").read_text(encoding="utf-8")
    if template.rstrip() != (MODEL_CONTRACT / "chat_template.jinja").read_text(encoding="utf-8").rstrip():
        raise ValueError("unsupported PaddleOCR-VL chat template")
    tokenizer = (root / "tokenizer.json").read_text(encoding="utf-8")
    json.loads(tokenizer)
    source = gguf.open_safetensors(root / "model.safetensors")
    tensors = validate_source(source, contract["config"])
    with source.path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    output.parent.mkdir(parents=True, exist_ok=True)
    fd, path = tempfile.mkstemp(prefix=output.name + ".", suffix=".tmp", dir=output.parent)
    os.close(fd)
    temporary = Path(path)
    try:
        writer = gguf.GgufWriter(temporary)
        writer.add_meta("general.architecture", "paddleocr_vl")
        writer.add_meta("general.name", "PaddleOCR-VL-1.8")
        writer.add_meta("general.file_type", gguf.model_metadata_value(FILE_TYPES[kind]))
        writer.add_meta("paddleocr_vl.source_sha256", digest)
        writer.add_meta("tokenizer.huggingface.json", tokenizer)
        writer.add_meta("tokenizer.chat_template", template)
        for key, text in metadata.items():
            writer.add_meta(key, text)
        for name, info in tensors.items():
            dims = gguf.gguf_dims(tuple(info["shape"]))
            target = target_type(name, info, kind)
            writer.add_tensor_chunks(name, target, dims, gguf._tensor_nbytes(target, dims),
                                     lambda n=name, i=info, t=target: chunks(source, n, i, t, kind))
        writer.write()
        publish(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)
    print(output, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--type", choices=FORMATS, default="bf16")
    args = parser.parse_args()
    convert(args.model, args.output, args.type)


if __name__ == "__main__":
    main()
