"""Separate source activation rounding from the Q8_0 Thinker export error."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from safetensors import safe_open
from transformers import AutoTokenizer, __version__ as transformers_version
from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLTextConfig
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextModel

from .oracle import configure_reference_attention, metrics, sha256


PROMPT = "你好，请简短介绍自己。"
QUANTIZER_REFERENCE = "ced6857afa0ea7b2e3f0846a62e1394e90f15607"


def quantize_dequantize(values):
    maximum = torch.finfo(torch.float8_e4m3fn).max
    # The vLLM minimum scale also keeps an all-zero row well defined.
    scale = (values.abs().amax(dim=-1, keepdim=True) / maximum).clamp_min(1 / (maximum * 512))
    return (values / scale).clamp(-maximum, maximum).to(torch.float8_e4m3fn).float() * scale


@torch.inference_mode()
def run(model_dir, gguf_reference, output):
    if transformers_version != "4.57.6":
        raise ValueError("source comparison requires Transformers 4.57.6")
    torch.set_num_threads(4)
    manifest = json.loads(Path(__file__).with_name("modelscope-files.json").read_text())
    pins = {row["path"]: row for row in manifest["files"]}
    verified = {}

    def check(name):
        relative = f"thinker/{name}"
        pin = pins[relative]
        path = model_dir / relative
        if path.stat().st_size != pin["size"] or sha256(path) != pin["sha256"]:
            raise ValueError(f"source SHA-256 or size mismatch: {relative}")
        verified[relative] = pin["sha256"]
        return path

    thinker = model_dir / "thinker"
    config = json.loads(check("config.json").read_text())
    weight_map = json.loads(check("model.safetensors.index.json").read_text())["weight_map"]
    for name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
        check(name)
    tokenizer = AutoTokenizer.from_pretrained(thinker, local_files_only=True)
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": PROMPT}], tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )
    ids = tokenizer.encode(prompt, add_special_tokens=False)
    gguf = json.loads(gguf_reference.read_text())
    teacher = gguf["teacher_tokens"]
    if (not gguf["parity_pass"] or gguf["precision"] != "q8_0" or gguf["kv"] != "f32"
            or gguf["activation"] != "weight-only" or gguf["reference_execution"] != "full-prefix"
            or len(teacher) != 8 or gguf["prompt"] != prompt or gguf["prompt_ids"] != ids):
        raise ValueError("expected the passing Q8_0 weight-only full-prefix comparison with F32 KV")

    text = dict(config["text_config"])
    rope = text.pop("rope_parameters")
    text["rope_theta"] = rope["rope_theta"]
    text["rope_scaling"] = {"rope_type": "default", "mrope_section": rope["mrope_section"], "mrope_interleaved": True}
    text_config = Qwen3VLTextConfig(**text)
    configure_reference_attention(text_config, "f32")
    with torch.device("meta"):
        model = Qwen3VLTextModel(text_config).eval()
    model.rotary_emb = type(model.rotary_emb)(config=text_config, device="cpu")

    prefix = "language_model.model."
    head_name = "language_model.lm_head.weight"
    names = {prefix + name for name in model.state_dict()} | {head_name}
    scaled = {name for name in names if name + "_scale" in weight_map}
    if len(scaled) != len(model.layers) * 7 or head_name in scaled:
        raise ValueError("unexpected source FP8 tensor inventory")
    files = sorted({weight_map[name] for name in names | {name + "_scale" for name in scaled}})
    paths = {name: check(name) for name in files}

    with ExitStack() as stack:
        shards = {name: stack.enter_context(safe_open(path, framework="pt", device="cpu"))
                  for name, path in paths.items()}

        def load(name):
            value = shards[weight_map[name]].get_tensor(name)
            if name not in scaled:
                return value.float()
            scale_name = name + "_scale"
            scale = shards[weight_map[scale_name]].get_tensor(scale_name).float()
            if (value.dtype != torch.float8_e4m3fn or scale.shape != (value.shape[0], 1)
                    or not torch.isfinite(scale).all() or not (scale > 0).all()):
                raise ValueError(f"invalid source FP8 tensor: {name}")
            return value.float().mul_(scale)

        def populate(name):
            def hook(module, _inputs):
                state = {key: load(f"{prefix}{name}.{key}") for key in module.state_dict()}
                module.load_state_dict(state, strict=True, assign=True)
            return hook

        def release(module, _inputs, _output):
            module.to("meta")

        def round_second_batch_row(_module, inputs):
            values, = inputs
            return (torch.cat((values[:1], quantize_dequantize(values[1:])), dim=0),)

        head = load(head_name)
        modules = {model.embed_tokens: "embed_tokens", model.norm: "norm"}
        modules.update({layer: f"layers.{index}" for index, layer in enumerate(model.layers)})
        for module, name in modules.items():
            stack.callback(module.register_forward_pre_hook(populate(name)).remove)
            stack.callback(module.register_forward_hook(release, always_call=True).remove)
        for name in sorted(scaled):
            module = model.get_submodule(name.removeprefix(prefix).removesuffix(".weight"))
            stack.callback(module.register_forward_pre_hook(round_second_batch_row).remove)

        inputs = torch.tensor([ids + teacher[:-1]] * 2, dtype=torch.long)
        positions = torch.arange(inputs.shape[1]).reshape(1, 1, -1).expand(3, 2, -1)
        started = monotonic()
        hidden = model(input_ids=inputs, position_ids=positions, use_cache=False).last_hidden_state
        raw, dynamic = torch.nn.functional.linear(hidden[:, len(ids) - 1:], head).numpy()
        seconds = monotonic() - started

    records = []
    for step, (base, rounded) in enumerate(zip(raw, dynamic, strict=True)):
        exported = np.fromfile(gguf_reference.with_name(f"logits-{step}.f32"), dtype="<f4")
        if exported.shape != base.shape or not all(np.isfinite(row).all() for row in (base, rounded, exported)):
            raise ValueError(f"invalid logits at step {step}")
        if int(np.argmax(exported)) != gguf["greedy_ids"][step]:
            raise ValueError(f"GGUF reference logits disagree with the report at step {step}")
        records.append({
            "step": step,
            "source_f32_id": int(np.argmax(base)),
            "source_dynamic_fp8_id": int(np.argmax(rounded)),
            "q8_0_gguf_id": int(np.argmax(exported)),
            "fp8_activations_vs_source_f32": metrics(rounded, base),
            "q8_0_gguf_vs_source_f32": metrics(exported, base),
            "q8_0_gguf_vs_source_dynamic_fp8": metrics(exported, rounded),
        })
    output.mkdir(parents=True, exist_ok=False)
    raw.tofile(output / "source-f32-logits.f32")
    dynamic.tofile(output / "source-dynamic-fp8-logits.f32")
    result = {
        "modelscope_revision": manifest["revision"],
        "source_sha256": verified,
        "quantizer_reference": QUANTIZER_REFERENCE,
        "torch": torch.__version__,
        "transformers": transformers_version,
        "prompt_ids": ids,
        "teacher_tokens": teacher,
        "forward_seconds": seconds,
        "fp8_linears": len(scaled),
        "gguf_reference_sha256": sha256(gguf_reference),
        "records": records,
    }
    (output / "result.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--gguf-reference", type=Path, required=True, help="Q8_0 full-prefix Oracle result.json")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.model_dir, args.gguf_reference, args.output)
