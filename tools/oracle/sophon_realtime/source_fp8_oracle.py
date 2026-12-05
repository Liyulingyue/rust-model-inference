"""Compare F32 Thinker arithmetic with and without E4M3FN activation rounding."""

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

from .oracle import (
    GATES, configure_reference_attention, logit_checkpoints, meets_gate, metrics, sha256,
)


PROMPT = "你好，请简短介绍自己。"
QUANTIZER_REFERENCE = "ced6857afa0ea7b2e3f0846a62e1394e90f15607"


def quantize_dequantize(values):
    maximum = torch.finfo(torch.float8_e4m3fn).max
    # The vLLM minimum scale also keeps an all-zero row well defined.
    scale = (values.abs().amax(dim=-1, keepdim=True) / maximum).clamp_min(1 / (maximum * 512))
    return (values / scale).clamp(-maximum, maximum).to(torch.float8_e4m3fn).float() * scale


def source_logits(model, head, ids, teacher, steps, execution):
    if execution == "full-prefix":
        inputs = torch.tensor([ids + teacher[:steps - 1]] * 2, dtype=torch.long)
        positions = torch.arange(inputs.shape[1]).reshape(1, 1, -1).expand(3, 2, -1)
        hidden = model(input_ids=inputs, position_ids=positions, use_cache=False).last_hidden_state
        start = len(ids) - 1
        return torch.nn.functional.linear(hidden[:, start:start + steps], head)

    from transformers.cache_utils import DynamicCache

    cache = DynamicCache(config=model.config)
    rows = []
    for step in range(steps):
        current = ids if step == 0 else [teacher[step - 1]]
        start = 0 if step == 0 else len(ids) + step - 1
        inputs = torch.tensor([current] * 2, dtype=torch.long)
        positions = torch.arange(start, start + len(current)).reshape(1, 1, -1).expand(3, 2, -1)
        hidden = model(input_ids=inputs, position_ids=positions, past_key_values=cache,
                       use_cache=True).last_hidden_state
        rows.append(torch.nn.functional.linear(hidden[:, -1], head))
    return torch.stack(rows, dim=1)


def compare_rust_trace(path, ids, teacher, dynamic):
    trace = [json.loads(line) for line in path.read_text().splitlines()]
    prompt, = (row["token_ids"] for row in trace if row["name"] == "prompt_ids")
    generated, = (row["token_ids"] for row in trace if row["name"] == "generated_ids")
    if prompt != ids:
        raise ValueError("Rust and source FP8 prompt IDs differ")
    checkpoints = logit_checkpoints(trace, len(ids), len(dynamic))
    records = []
    for step, (row, expected) in enumerate(zip(checkpoints, dynamic, strict=True)):
        if generated[:step] != teacher[:step]:
            break
        actual = np.fromfile(row["binary_path"], dtype="<f4")
        values = metrics(actual, expected)
        actual_id, expected_id = int(np.argmax(actual)), int(np.argmax(expected))
        generated_id = generated[step] if step < len(generated) else None
        records.append({
            "step": step, "rust_greedy_id": actual_id, "reference_greedy_id": expected_id,
            "metrics": values, "numerical_gate_pass": bool(meets_gate(values, "q8_0")),
            "greedy_match": generated_id == actual_id == expected_id,
        })
    return {
        "trace_sha256": sha256(path), "generation_ids": generated,
        "gate": dict(zip(("maximum_relative_rmse", "minimum_cosine"), GATES["q8_0"])),
        "records": records, "parity_pass": (
            len(records) == len(dynamic)
            and all(r["greedy_match"] and r["numerical_gate_pass"] for r in records)
        ),
    }


@torch.inference_mode()
def run(model_dir, gguf_reference, output, *, kv="f32", execution="full-prefix", steps=8, rust_trace=None):
    if transformers_version != "4.57.6":
        raise ValueError("source comparison requires Transformers 4.57.6")
    if not 1 <= steps <= 8 or execution not in ("full-prefix", "cached"):
        raise ValueError("use 1 to 8 steps and a full-prefix or cached reference")
    if kv not in ("f32", "f16"):
        raise ValueError("use f32 or f16 KV")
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
    if (not gguf["parity_pass"] or gguf["precision"] != "q8_0" or gguf["kv"] not in ("f32", kv)
            or gguf["activation"] != "weight-only" or gguf["reference_execution"] != "full-prefix"
            or len(teacher) != 8 or gguf["prompt"] != prompt or gguf["prompt_ids"] != ids):
        raise ValueError("expected a passing Q8_0 weight-only full-prefix comparison with eight teacher tokens and matching or F32 KV")

    text = dict(config["text_config"])
    rope = text.pop("rope_parameters")
    text["rope_theta"] = rope["rope_theta"]
    text["rope_scaling"] = {"rope_type": "default", "mrope_section": rope["mrope_section"], "mrope_interleaved": True}
    text_config = Qwen3VLTextConfig(**text)
    configure_reference_attention(text_config, kv)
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

        started = monotonic()
        raw, dynamic = source_logits(model, head, ids, teacher, steps, execution).numpy()
        seconds = monotonic() - started

    records = []
    for step, (base, rounded) in enumerate(zip(raw, dynamic, strict=True)):
        exported = np.fromfile(gguf_reference.with_name(f"logits-{step}.f32"), dtype="<f4")
        if exported.shape != base.shape or not all(np.isfinite(row).all() for row in (base, rounded, exported)):
            raise ValueError(f"invalid logits at step {step}")
        if int(np.argmax(exported)) != gguf["greedy_ids"][step]:
            raise ValueError(f"GGUF reference logits disagree with the report at step {step}")
        record = {
            "step": step,
            "source_f32_id": int(np.argmax(base)),
            "source_dynamic_fp8_id": int(np.argmax(rounded)),
            "fp8_activations_vs_source_f32": metrics(rounded, base),
        }
        if kv == gguf["kv"]:
            record.update({
                "q8_0_gguf_id": int(np.argmax(exported)),
                "q8_0_gguf_vs_source_f32": metrics(exported, base),
                "q8_0_gguf_vs_source_dynamic_fp8": metrics(exported, rounded),
            })
        records.append(record)
    output.mkdir(parents=True, exist_ok=False)
    raw.tofile(output / "source-f32-logits.f32")
    dynamic.tofile(output / "source-dynamic-fp8-logits.f32")
    result = {
        "modelscope_revision": manifest["revision"],
        "source_sha256": verified,
        "quantizer_reference": QUANTIZER_REFERENCE,
        "arithmetic": "PyTorch F32 with simulated E4M3FN activation rounding",
        "torch": torch.__version__,
        "transformers": transformers_version,
        "kv": kv,
        "reference_execution": execution,
        "prompt_ids": ids,
        "teacher_tokens": teacher,
        "forward_seconds": seconds,
        "fp8_linears": len(scaled),
        "gguf_reference_sha256": sha256(gguf_reference),
        "records": records,
    }
    if rust_trace is not None:
        result["rust_comparison"] = compare_rust_trace(rust_trace, ids, teacher, dynamic)
    (output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    if rust_trace is not None and not result["rust_comparison"]["parity_pass"]:
        raise SystemExit("source FP8 comparison failed; see the recorded logits and metrics")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--gguf-reference", type=Path, required=True, help="Q8_0 full-prefix Oracle result.json")
    parser.add_argument("--kv", choices=("f32", "f16"), default="f32")
    parser.add_argument("--reference-execution", choices=("full-prefix", "cached"), default="full-prefix")
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--rust-trace", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.model_dir, args.gguf_reference, args.output, kv=args.kv,
        execution=args.reference_execution, steps=args.steps, rust_trace=args.rust_trace)
