"""Run Baidu's pinned encoder/decoder with the released 2048px SVG recipe."""

import argparse
from hashlib import file_digest
import json
import os
from pathlib import Path
import re
from time import perf_counter
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image, ImageDraw, ImageOps

PIN = {
    "config.json": "3e2add1fd92fdb163f02be3af1ae9b765f3e1bf3cd018ea0b6fbce9207ca3f7f",
    "configuration_deepseek_v2.py": "6ab21f29a4722e26fa28c8e0d4277591689a598df17cf6c712330e8f62b3fc7c",
    "conversation.py": "ec7b6ce89bcda643de1f43269ffa66a7b2e65dc3ed30e427958f776546b4ba03",
    "deepencoder.py": "0ae2fb6d1e5ae8cf100fc32f854830acd08c821a0a1f23a94a76588c222ddcf2",
    "modeling_deepseekv2.py": "fb290a754c1d7723114597a1b8f3401f5c10e07e0d8cfe590a91b707dd576597",
    "modeling_unlimitedsvg.py": "70441ac5ab818a2f0f20b310f82b928939e26dc32d0d2c3a4d1a7c1b8b3f2911",
    "model-00001-of-000001.safetensors": "50b172bc0f6537cb5c941f3fd0e449e0a96758f2dafde79d42799c648f818cdc",
    "model.safetensors.index.json": "7176cc8c588a0f1e0bd4736f6dc0f507520adf197f0380d13a2aea3e4fcd2695",
    "special_tokens_map.json": "ab4bd57ce17d62e39e0a39e739de1e407484f090f0b2c7e391312bca7a5b061a",
    "tokenizer.json": "1c48b414abc79b697aeda45882188988393557ac349850e684fa1cd5c47304ad",
    "tokenizer_config.json": "6c0effa3f079bc97fb363e3813c0d272adde38d6c8645a06e0e1d554fef87f94",
}


def fixture(path, case):
    image = Image.new("RGBA", (128, 96))
    draw = ImageDraw.Draw(image)
    if case == "shapes":
        draw.rectangle((16, 24, 51, 72), fill="#e62e2e")
        draw.ellipse((72, 22, 116, 66), fill="#174bd4")
    else:
        draw.polygon(((15, 75), (64, 15), (113, 75)), fill="#156737")
        draw.rectangle((59, 45, 68, 67), fill="#ffffff")
        draw.ellipse((59, 70, 68, 79), fill="#ffffff")
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)


def read_ids(trace, name):
    return next(row["token_ids"] for line in trace.read_text().splitlines()
                if (row := json.loads(line))["name"] == name)


def load_export(model, path):
    import gguf
    import torch

    reader = gguf.GGUFReader(path)
    assert reader.get_field("general.architecture").contents() == "unlimited-svg"
    assert reader.get_field("unlimited_svg.source_sha256").contents() == PIN["model-00001-of-000001.safetensors"]
    weights = {entry.name: entry for entry in reader.tensors}
    with torch.no_grad():
        for name, tensor in model.named_parameters():
            entry = weights[name]
            array = gguf.quants.dequantize(entry.data, entry.tensor_type)
            tensor.copy_(torch.from_numpy(np.array(array, copy=True).reshape(tuple(tensor.shape))))


def chunk_global_attention(torch):
    original = torch.nn.functional.scaled_dot_product_attention

    def sdpa(q, k, v, attn_mask=None, **kwargs):
        if attn_mask is None or q.shape[-2] != 16384:
            return original(q, k, v, attn_mask, **kwargs)
        # These SAM queries are independent. Limit ROCm's temporary score storage.
        return torch.cat([
            original(q[..., start:start + 256, :], k, v,
                     attn_mask[..., start:start + 256, :], **kwargs)
            for start in range(0, q.shape[-2], 256)
        ], dim=-2)

    torch.nn.functional.scaled_dot_product_attention = sdpa


def run(args):
    args.out.mkdir(parents=True, exist_ok=True)
    summary_path = args.out / "reference.json"
    summary_path.unlink(missing_ok=True)
    if not args.pixels:
        (args.out / "pixels.npy").unlink(missing_ok=True)
    if args.trace_steps <= 0:
        (args.out / "logits.npy").unlink(missing_ok=True)
    os.environ.setdefault("HF_MODULES_CACHE", str(args.out.resolve().parent / "hf_modules"))
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    import torch
    from safetensors.torch import load_file
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    from transformers.modeling_utils import no_init_weights

    for name, expected in PIN.items():
        with (args.checkpoint / name).open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"pinned source hash mismatch: {name}")
    if args.fixture:
        fixture(args.image, args.fixture)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(args.threads)
    chunk_global_attention(torch)
    dtype = torch.float32 if args.dtype == "f32" else torch.bfloat16
    options = {"local_files_only": True, "trust_remote_code": True}
    started = perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, **options)
    config = AutoConfig.from_pretrained(args.checkpoint, **options)
    with no_init_weights():
        model = AutoModelForCausalLM.from_config(
            config, torch_dtype=dtype, attn_implementation="eager", trust_remote_code=True).eval()
    # The released shard has no safetensors framework metadata. Load its unchanged payload.
    missing, extra = model.load_state_dict(
        load_file(args.checkpoint / "model-00001-of-000001.safetensors"), strict=False)
    if set(missing) - {"model.vision_model.embeddings.position_ids"} or extra:
        raise ValueError(f"unexpected state dict: missing={missing}, extra={extra}")
    if args.gguf:
        load_export(model, args.gguf)
    model.to(args.device)
    sync = torch.cuda.synchronize if args.device == "cuda" else lambda: None
    sync()
    load_seconds = perf_counter() - started
    trunk = model.get_model()
    with Image.open(args.image) as image:
        rgba = ImageOps.exif_transpose(image).convert("RGBA")
        flattened = Image.alpha_composite(Image.new("RGBA", rgba.size, "white"), rgba).convert("RGB")
        prepared = ImageOps.pad(flattened, (2048, 2048), Image.Resampling.BICUBIC, color=(127,) * 3)
    pixels = ((torch.from_numpy(np.array(prepared)).float() / 255 - 0.5) / 0.5).to(torch.bfloat16)
    if args.pixels:
        np.save(args.out / "pixels.npy", pixels.float().numpy())
    pixels = pixels.permute(2, 0, 1).unsqueeze(0).to(device=args.device, dtype=dtype)
    suffix = tokenizer.encode(" SVG:", add_special_tokens=False)
    prompt = [tokenizer.bos_token_id] + [tokenizer.convert_tokens_to_ids("<image>")] * 1057 + suffix
    assert (prompt[0], prompt[1], prompt[-2:], tokenizer.eos_token_id) == (0, 128815, [125430, 28], 1)
    teacher = read_ids(args.teacher_trace, "usvg.generated") if args.teacher_trace else []
    ids = torch.tensor([prompt], device=args.device)
    predicted, generated, logits_trace = [], [], []
    with torch.inference_mode():
        started = perf_counter()
        sam = trunk.sam_model(pixels)
        clip = trunk.vision_model(pixels, sam)
        projected = trunk.projector(torch.cat((clip[:, 1:], sam.flatten(2).transpose(1, 2)), dim=-1))
        visual = torch.cat((torch.cat((projected.view(32, 32, 1280),
                                     trunk.image_newline.view(1, 1, 1280).expand(32, 1, 1280)), dim=1)
                            .reshape(-1, 1280), trunk.view_seperator[None]), dim=0)
        sync()
        vision_seconds = perf_counter() - started
        np.save(args.out / "sam.npy", sam[0].permute(1, 2, 0).float().cpu().numpy())
        np.save(args.out / "visual.npy", visual.float().cpu().numpy())
        hidden = trunk.embed_tokens(ids)
        hidden[0, 1:1058] = visual
        cache = None
        started = perf_counter()
        steps = min(args.max_tokens, len(teacher) + 1) if args.teacher_trace else args.max_tokens
        for step in range(steps):
            # Bypass the wrapper's CUDA-only image scatter. Vision tensors inserted above
            # match the official masked_scatter, and all decoder operators remain upstream.
            result = super(type(trunk), trunk).forward(
                inputs_embeds=hidden, past_key_values=cache, use_cache=True, return_dict=True)
            logits = model.lm_head(result.last_hidden_state[:, -1, :]).float()[0]
            cache = result.past_key_values
            winner = logits.argmax().item()
            predicted.append(winner)
            if step < args.trace_steps:
                logits_trace.append(logits.cpu().numpy())
            if args.teacher_trace and step == len(teacher):
                break
            chosen = teacher[step] if args.teacher_trace else winner
            if chosen == tokenizer.eos_token_id:
                break
            generated.append(chosen)
            hidden = trunk.embed_tokens(torch.tensor([[chosen]], device=args.device))
        sync()
        decoder_seconds = perf_counter() - started
    if logits_trace:
        np.save(args.out / "logits.npy", np.stack(logits_trace))
    raw = tokenizer.decode(generated, skip_special_tokens=False)
    xml = re.search(r"<svg\b.*?</svg>", raw, re.DOTALL)
    svg = None
    if xml:
        try:
            ET.fromstring(xml[0])
        except ET.ParseError:
            pass
        else:
            svg = xml[0]
            if not args.teacher_trace:
                (args.out / "reference.svg").write_text(svg, encoding="utf-8")
    summary = {
        "prompt": prompt, "generated": generated, "predicted": predicted, "complete_svg": svg is not None,
        "teacher_forced": bool(args.teacher_trace),
        "torch": torch.__version__, "device": str(args.device), "dtype": args.dtype,
        "load_seconds": load_seconds, "vision_seconds": vision_seconds, "decoder_seconds": decoder_seconds,
    }
    pending_summary = summary_path.with_suffix(".json.tmp")
    pending_summary.write_text(json.dumps(summary) + "\n", encoding="utf-8")
    pending_summary.replace(summary_path)
    print(f"{len(generated)} tokens, SVG={svg is not None}; "
          f"load={load_seconds:.2f}s vision={vision_seconds:.2f}s decoder={decoder_seconds:.2f}s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--dtype", choices=("f32", "bf16"), default="f32")
    parser.add_argument("--gguf", type=Path)
    parser.add_argument("--fixture", choices=("shapes", "triangle"))
    parser.add_argument("--pixels", action="store_true")
    parser.add_argument("--teacher-trace", type=Path)
    parser.add_argument("--max-tokens", type=int, default=384)
    parser.add_argument("--trace-steps", type=int, default=16)
    parser.add_argument("--threads", type=int, default=8)
    run(parser.parse_args())
