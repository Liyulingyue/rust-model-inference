"""Convert the pinned EdgeIn-Omni-2B Thinker and its two media towers.

Only data files are read. Run as python -m tools.converter.edgeinstant.convert.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

# Reuse the dense Qwen3.5 name/shape table. Its THX-specific 16:32 head
# permutation and LoRA merge do not apply (EdgeInstant has 16:16 heads).
from tools.converter.thx02.convert_thx02 import tensor_specs
from tools.converter.utils.gguf import (
    GGML_F32, GgufWriter, _tensor_nbytes, gguf_dims, model_metadata_value,
    open_safetensors,
)
from tools.converter.utils.quantize_gguf import BLOCK_FORMATS, FILE_TYPES, quantize_tensor

REVISION = "927510e582bdaf975425fb592f0262249a60af41"
PINS = {
    "model-duplex.safetensors": "558ee0c1281cdec40f2b892812597e19a342ad55a15dfb554cf16a0b5f71dbae",
    "decision.safetensors": "29d78f9161d9b743bbc88de7dc35938e30b7b40e88f9697d99dbbe9fe1fc5580",
    "config.json": "df1c1f9a5a41eb49b504cd206620a005a50cb32730c1765db0743a0b3376e076",
    "chat_template.jinja": "d8049d990798cba612d7e388c5df52648bcb752b54bdb340aa549e967b6ac473",
    "tokenizer.json": "06b9509352d2af50381ab2247e083b80d32d5c0aba91c272ca9ff729b6a0e523",
    "model-lm-0.safetensors": "23c577aaecb9c9631bd241aeb58b2869a9e2e9813572ccbf55b89efae79e4041",
    "model-v2m-audio.safetensors": "08cff746747fd92b114cb191dbbf00584c4f4c190ef22545e4868085ec3352b7",
}
FORMATS = {**FILE_TYPES, "q4_k_m": 15}


def checked(root, name):
    path = root / name
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for data in iter(lambda: stream.read(8 << 20), b""):
            digest.update(data)
    if digest.hexdigest() != PINS[name]:
        raise ValueError(f"{name}: expected EdgeIn-Omni-2B revision {REVISION}")
    return path


def validate_config(config):
    if config.get("model_type") != "edgeinstant":
        raise ValueError("expected edgeinstant")
    text = config["thinker_config"]["text_config"]
    if text["linear_num_value_heads"] != text["linear_num_key_heads"]:
        raise ValueError("expected 1:1 GDN heads")
    if not text["tie_word_embeddings"] or config["audio_special_ids"] != [248070, 248071, 248076]:
        raise ValueError("incompatible output head or audio special IDs")


def target(spec, fmt):
    if spec.kind == "float":
        return "f32"
    if fmt == "q4_k_m":
        return "q6_k" if spec.name.endswith(
            ("attn_v.weight", "ffn_down.weight", "token_embd.weight")
        ) else "q4_k"
    return fmt


def chunks(source, spec, fmt):
    entry = source.header["thinker.model." + spec.source]
    is_bf16 = entry["dtype"] == "BF16"
    row = math.prod(spec.shape[1:]) * (2 if is_bf16 else 4)
    block = row * max(1, (8 << 20) // row)
    first, end = entry["data_offsets"]
    with source.path.open("rb") as f:
        f.seek(source.data_offset + first)
        for start in range(first, end, block):
            data = f.read(min(end - start, block))
            if fmt == "bf16" and is_bf16:
                yield data
                continue
            if is_bf16:
                values = (np.frombuffer(data, "<u2").astype("<u4") << 16).view("<f4")
            else:
                values = np.frombuffer(data, "<f4")
            if spec.frame is not None:
                values = values.reshape(-1, *spec.shape[1:])[:, :, spec.frame]
            if spec.transform == "norm":
                values = values + np.float32(1)
            elif spec.transform == "a_log":
                values = -np.exp(values)
            if fmt == "f32":
                yield values.tobytes()
            else:
                width = math.prod(spec.output_shape[1:])
                yield quantize_tensor(spec.name, values.tobytes(), GGML_F32,
                                      (width, values.size // width), fmt)[1]


def add_tensor(writer, source, spec, fmt):
    fmt = target(spec, fmt)
    kind = GGML_F32 if fmt == "f32" else BLOCK_FORMATS[fmt][1]
    dims = gguf_dims(spec.output_shape)
    writer.add_tensor_chunks(spec.name, kind, dims, _tensor_nbytes(kind, dims),
                             lambda: chunks(source, spec, fmt))


def text_metadata(root, text):
    tokenizer = json.loads(checked(root, "tokenizer.json").read_bytes())
    tokens = [f"[PAD{i}]" for i in range(text["vocab_size"])]
    types = [5] * len(tokens)
    for token, index in tokenizer["model"]["vocab"].items():
        tokens[index], types[index] = token, 1
    for item in tokenizer["added_tokens"]:
        index = item["id"]
        tokens[index], types[index] = item["content"], 3 if item["special"] else 4
    meta = {
        "general.architecture": "edgeinstant",
        "tokenizer.ggml.model": "gpt2", "tokenizer.ggml.pre": "qwen2",
        "tokenizer.ggml.tokens": tokens, "tokenizer.ggml.token_type": types,
        "tokenizer.ggml.merges": [" ".join(pair) if isinstance(pair, list) else pair
                                  for pair in tokenizer["model"]["merges"]],
        "tokenizer.ggml.normalizer.nfc": True, "tokenizer.ggml.add_bos_token": False,
        "tokenizer.ggml.add_eos_token": False, "tokenizer.ggml.eos_token_id": 248046,
        "tokenizer.ggml.padding_token_id": 248044,
        "tokenizer.chat_template": checked(root, "chat_template.jinja").read_text(),
    }
    fields = {
        "embedding_length": text["hidden_size"], "block_count": text["num_hidden_layers"],
        "feed_forward_length": text["intermediate_size"], "vocab_size": text["vocab_size"],
        "context_length": text["max_position_embeddings"], "attention.head_count": 8,
        "attention.head_count_kv": 2, "attention.key_length": 256, "attention.value_length": 256,
        "attention.layer_norm_rms_epsilon": text["rms_norm_eps"],
        "rope.freq_base": float(text["rope_parameters"]["rope_theta"]),
        "rope.dimension_count": 64, "rope.dimension_sections": [11, 11, 10, 0],
        "ssm.conv_kernel": 4, "ssm.inner_size": 2048, "ssm.state_size": 128,
        "ssm.time_step_rank": 16, "ssm.group_count": 16, "full_attention_interval": 4,
    }
    return {**meta, **{"edgeinstant." + k: v for k, v in fields.items()}}


def media_metadata():
    return {
        "general.architecture": "clip", "clip.has_vision_encoder": True,
        "clip.has_audio_encoder": True, "clip.audio.projector_type": "edgeinstant",
        "clip.projector_type": "qwen3vl_merger", "clip.vision.embedding_length": 1024,
        "clip.vision.feed_forward_length": 4096, "clip.vision.block_count": 24,
        "clip.vision.attention.head_count": 16, "clip.vision.patch_size": 16,
        "clip.vision.image_size": 768, "clip.vision.image_min_pixels": 65536,
        "clip.vision.image_max_pixels": 400000, "clip.vision.projection_dim": 2048,
        "clip.vision.spatial_merge_size": 2, "clip.vision.attention.layer_norm_epsilon": 1e-6,
        "clip.vision.image_mean": [0.5] * 3, "clip.vision.image_std": [0.5] * 3,
        "clip.vision.is_deepstack_layers": [False] * 24, "clip.use_gelu": True,
    }


def add_audio(writer, source):
    # The pinned tower and aligner are FP32 even in the BF16 checkpoint.
    for name, info in sorted(source.header.items()):
        if name == "__metadata__":
            continue
        if info["dtype"] != "F32":
            raise ValueError(f"{name}: expected F32")
        dims = gguf_dims(tuple(info["shape"]) or (1,))
        writer.add_tensor_chunks(name, GGML_F32, dims, _tensor_nbytes(GGML_F32, dims),
                                 lambda name=name: iter_audio(source, name))


def iter_audio(source, name):
    yield source.get(name).raw


def convert(root, out, formats, media):
    config = json.loads(checked(root, "config.json").read_bytes())
    validate_config(config)
    source = open_safetensors(checked(root, "model-lm-0.safetensors"))
    specs = tensor_specs(config["thinker_config"], include_readout=False)
    expected = {"thinker.model." + s.source: s.shape for s in specs}
    if expected.keys() != source.header.keys() - {"__metadata__"}:
        raise ValueError("unexpected Thinker tensor set")
    for key, shape in expected.items():
        if tuple(source.header[key]["shape"]) != shape:
            raise ValueError(f"bad shape for {key}")
    out.mkdir(exist_ok=True, parents=True)
    meta = text_metadata(root, config["thinker_config"]["text_config"])
    for fmt in (["mmproj"] if media else []) + formats:
        is_media = fmt == "mmproj"
        output = out / f"edgeinstant-{fmt}.gguf"
        if output.exists():
            raise FileExistsError(output)
        with NamedTemporaryFile(dir=out, delete=False) as f:
            temp = Path(f.name)
        try:
            writer = GgufWriter(temp)
            writer.add_meta("general.name", "EdgeIn-Omni-2B")
            writer.add_meta("edgeinstant.revision", REVISION)
            writer.add_meta("general.file_type", model_metadata_value(1 if is_media else FORMATS[fmt]))
            for key, value in (media_metadata() if is_media else meta).items():
                writer.add_meta(key, model_metadata_value(value))
            for spec in specs:
                if is_media == spec.vision:
                    add_tensor(writer, source, spec, "f16" if is_media else fmt)
            if is_media:
                add_audio(writer, open_safetensors(checked(root, "model-v2m-audio.safetensors")))
            writer.write()
            temp.replace(output)
            print(output, flush=True)
        finally:
            temp.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--format", nargs="+", choices=FORMATS, default=["bf16"])
    parser.add_argument("--no-mmproj", action="store_true")
    args = parser.parse_args()
    convert(args.model, args.output, args.format, not args.no_mmproj)
