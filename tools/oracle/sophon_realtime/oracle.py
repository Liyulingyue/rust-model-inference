"""Independent Transformers reference for the Sophon Qwen3-VL thinker GGUF.

GGUF parsing/dequantization uses upstream gguf-py, not this repo's converter.
This evaluates weight-only exports; it does not emulate native dynamic FP8.
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import tempfile
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path
from types import SimpleNamespace

import numpy as np


# Declared before real inference in validation.md; implementation error only.
GATES = {
    "f32": (0.001, 0.999999), "f16": (0.005, 0.99998), "bf16": (0.005, 0.99998),
    **{name: (0.03, 0.999) for name in ("q8_0", "q4_0", "q4_1", "q4_k", "q5_k", "q6_k")},
}


def meets_gate(result, precision):
    if precision not in GATES:
        raise ValueError(f"unknown precision: {precision}")
    relative, cosine = result["relative_rmse"], result["cosine"]
    maximum, minimum = GATES[precision]
    return relative is not None and np.isfinite(relative) and np.isfinite(cosine) and relative <= maximum and cosine >= minimum


def metrics(actual, expected):
    actual = np.asarray(actual, dtype=np.float64)
    expected = np.asarray(expected, dtype=np.float64)
    if actual.shape != expected.shape or not actual.size or not np.isfinite(actual).all() or not np.isfinite(expected).all():
        raise ValueError("outputs must have identical nonempty shapes and finite values")
    error = actual - expected
    rmse = float(np.sqrt(np.mean(error * error)))
    reference = float(np.sqrt(np.mean(expected * expected)))
    denominator = float(np.linalg.norm(actual) * np.linalg.norm(expected))
    return {
        "max_abs": float(np.max(np.abs(error))), "rmse": rmse,
        "relative_rmse": rmse / reference if reference else (0.0 if not rmse else None),
        "cosine": float(np.dot(actual.ravel(), expected.ravel()) / denominator) if denominator else float(np.array_equal(actual, expected)),
    }


def tensor_name(name):
    top = {"token_embd.weight": "embed_tokens.weight", "output_norm.weight": "norm.weight", "output.weight": "lm_head.weight"}
    if name in top:
        return top[name]
    parts = name.split(".")
    if len(parts) != 4 or parts[0] != "blk" or parts[3] != "weight":
        raise ValueError(f"unexpected thinker tensor: {name}")
    suffix = {
        "attn_norm": "input_layernorm", "ffn_norm": "post_attention_layernorm",
        "attn_q_norm": "self_attn.q_norm", "attn_k_norm": "self_attn.k_norm",
        "attn_q": "self_attn.q_proj", "attn_k": "self_attn.k_proj", "attn_v": "self_attn.v_proj",
        "attn_output": "self_attn.o_proj", "ffn_gate": "mlp.gate_proj",
        "ffn_up": "mlp.up_proj", "ffn_down": "mlp.down_proj",
    }.get(parts[2])
    if suffix is None:
        raise ValueError(f"unexpected thinker tensor: {name}")
    return f"layers.{int(parts[1])}.{suffix}.weight"


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def decoded_weight(tensor, dequantize):
    shape = tuple(reversed(tensor.shape))
    return np.asarray(dequantize(tensor.data, tensor.tensor_type), dtype=np.float32).reshape(shape)


def reference_weight(tensor, dequantize, scratch):
    values = decoded_weight(tensor, dequantize)
    if int(tensor.tensor_type) == 0:  # F32 already borrows the GGUF mmap.
        return values
    # A widened 32B model exceeds the host's memory limit; retain decoded weights on remote disk.
    offset = scratch.seek(0, 2)
    values.tofile(scratch)
    scratch.flush()
    mapped = np.memmap(scratch, dtype=np.float32, mode="r+", shape=values.shape, offset=offset)
    scratch.seek(offset + values.nbytes)
    return mapped


@contextmanager
def stream_reference_weights(model, tensors, dequantize):
    """Decode each full-prefix decoder layer on demand and release it after use."""
    import torch

    expected = set(model.state_dict())
    if tensors.keys() != expected:
        raise ValueError("GGUF tensor inventory does not match the reference decoder")
    modules = {
        model.embed_tokens: "embed_tokens",
        **{layer: f"layers.{index}" for index, layer in enumerate(model.layers)},
        model.norm: "norm",
    }

    def load(module, _inputs):
        prefix = modules[module]
        module.load_state_dict({
            name: torch.from_numpy(decoded_weight(tensors[f"{prefix}.{name}"], dequantize))
            for name in module.state_dict()
        }, strict=True, assign=True)

    def release(module, _inputs, _output):
        module.to("meta")

    with ExitStack() as hooks:
        for module in modules:
            hooks.callback(module.register_forward_pre_hook(load).remove)
            hooks.callback(module.register_forward_hook(release, always_call=True).remove)
        yield


def thinker_activations(model, kinds, *, weight_only=False):
    """Reuse independent PreparedRows QDQ with the thinker's GGUF name map."""
    from .code2wav_oracle import RuntimeActivations

    names = {tensor_name(name): name for name in kinds if name != "output.weight"}
    if weight_only:
        # Packed projections retain F32 activations and F16 projections keep their rounding.
        kinds = {name: 0 if kind in (2, 3, 8, 12, 13, 14) else kind for name, kind in kinds.items()}
    return RuntimeActivations(model, kinds, names)


def f16_kv_attention(module, query, key, value, attention_mask, *, scaling, **_kwargs):
    from transformers.models.qwen3_vl.modeling_qwen3_vl import repeat_kv

    # The runtime reads F16 Q/K/V and rounds the softmax probabilities before the V product.
    keys = repeat_kv(key.half().float(), module.num_key_value_groups)
    values = repeat_kv(value.half().float(), module.num_key_value_groups)
    scores = (query.half().float() @ keys.transpose(-2, -1)) * scaling
    if attention_mask is not None:
        scores = scores + attention_mask[..., :keys.shape[-2]]
    probabilities = scores.softmax(dim=-1).half().float()
    return (probabilities @ values).transpose(1, 2).contiguous(), probabilities


def configure_reference_attention(config, kv):
    config._attn_implementation = "eager"
    if kv == "f16":
        from transformers.masking_utils import AttentionMaskInterface, eager_mask
        from transformers.modeling_utils import AttentionInterface

        name = "sophon_f16_kv"
        AttentionInterface.register(name, f16_kv_attention)
        AttentionMaskInterface.register(name, eager_mask)
        config._attn_implementation = name


def load_vision_prefix(result_path, source_config, config_hash):
    """Read the projected rows and DeepStack planes from a passed vision oracle."""
    import torch
    from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLConfig

    report = json.loads(result_path.read_text())
    inputs = report["inputs"]
    if report["status"] != "PASS" or inputs["source_config_sha256"] != config_hash:
        raise ValueError("vision result must pass with the same pinned thinker config")
    grid = torch.tensor(inputs["grid_thw"], dtype=torch.long)
    merge = source_config["vision_config"]["spatial_merge_size"]
    if tuple(grid.shape) != (1, 3) or not (grid > 0).all() or not (grid[:, 1:] % merge == 0).all():
        raise ValueError("expected one valid vision patch grid")
    t, h, w = grid[0].tolist()
    timestamps = inputs.get("timestamps") if inputs.get("media_kind") == "video" else None
    if inputs.get("media_kind") == "video":
        if not isinstance(timestamps, list) or len(timestamps) != t or not np.isfinite(timestamps).all():
            raise ValueError("video reference must have one timestamp per temporal patch")
    elif t != 1:
        raise ValueError("image reference must have one temporal patch")
    rows = t * (h // merge) * (w // merge)
    shape = [rows, source_config["text_config"]["hidden_size"]]
    depth = len(inputs["deepstack_layers"])
    names = ["output", *(f"deepstack.{index}" for index in range(depth))]
    expected_layers = source_config["vision_config"]["deepstack_visual_indexes"]
    if inputs["projected_shape"] != shape or inputs["deepstack_layers"] != expected_layers:
        raise ValueError("vision result has incompatible projection dimensions or DeepStack layers")
    arrays = {}
    for index, record in enumerate(report["results"]):
        name = record["name"]
        if name not in names:
            continue
        sidecar = result_path.parent / f"{index:02d}-{name.replace('.', '-')}.f32"
        if name in arrays or not record["pass"] or record["shape"] != shape or sha256(sidecar) != record["reference_sha256"]:
            raise ValueError(f"invalid vision reference sidecar: {name}")
        arrays[name] = torch.from_numpy(np.fromfile(sidecar, dtype="<f4").reshape(shape))
    if arrays.keys() != set(names):
        raise ValueError("vision result is missing the projected rows or a DeepStack plane")
    vl_config = Qwen3VLConfig(
        vision_config={"spatial_merge_size": merge},
        **{name: source_config[name] for name in ("image_token_id", "video_token_id", "vision_start_token_id")},
    )
    return SimpleNamespace(
        config=vl_config, grid=grid, projected=arrays["output"],
        deepstack=[arrays[name] for name in names[1:]], timestamps=timestamps,
    )


def vision_positions(vision, ids):
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLModel

    key = "video_grid_thw" if vision.timestamps is not None else "image_grid_thw"
    return Qwen3VLModel.get_rope_index(vision, ids, **{key: vision.grid})[0]


def load_audio_prefix(result_path, hidden_size, token_id, trace_hash):
    """Read projected embeddings from an independent comparison of the same input."""
    import torch

    report = json.loads(result_path.read_text())
    if report.get("pass") is not True or report.get("activation") != "f32" or report.get("source") != {
        "general.architecture": "sophon_realtime_audio",
        "sophon_realtime.component": "audio",
        "sophon_realtime.source_revision": "990d6a74bbf15c1765a6f7736fa839f423fd5b59",
    }:
        raise ValueError("audio reference must pass the pinned Sophon F32-activation comparison")
    if report.get("rust_trace_sha256") != trace_hash:
        raise ValueError("audio reference must use the same Rust trace")
    lengths = report["audio_token_lengths"]
    if not lengths or any(type(length) is not int or length <= 0 for length in lengths):
        raise ValueError("invalid audio reference token lengths")
    shape = [sum(lengths), hidden_size]
    projection = result_path.with_name("projected.f32")
    if (report["shapes"]["projected"] != shape
            or projection.stat().st_size != shape[0] * shape[1] * 4
            or sha256(projection) != report.get("projected_sha256")):
        raise ValueError("invalid audio reference projection")
    values = np.fromfile(projection, dtype="<f4").reshape(shape)
    if not np.isfinite(values).all():
        raise ValueError("invalid audio reference projection")
    return SimpleNamespace(token_id=token_id, projected=torch.from_numpy(values))


def full_prefix_logits(model, head, prompt_ids, teacher, steps, activation=None, vision=None, audio=None):
    """Evaluate the same causal rows once, retaining the Rust teacher history."""
    import torch

    if not prompt_ids or steps < 1 or len(teacher) < steps - 1:
        raise ValueError("full-prefix requires a prompt and sufficient teacher tokens")
    prefix = torch.tensor([list(prompt_ids) + list(teacher[:steps - 1])], dtype=torch.long)
    text_positions = torch.arange(prefix.shape[1])[None, None]
    started = time.perf_counter()
    embeddings = model.embed_tokens(prefix) if audio is not None or vision is not None else None
    if audio is not None:
        audio_slots = prefix == audio.token_id
        audio_slots[:, len(prompt_ids):] = False
        if int(audio_slots.sum()) != audio.projected.shape[0]:
            raise ValueError("audio placeholder count does not match projected rows")
        embeddings[audio_slots] = audio.projected
    if vision is not None:
        token_id = vision.config.video_token_id if vision.timestamps is not None else vision.config.image_token_id
        visual = prefix == token_id
        if int(visual.sum()) != vision.projected.shape[0]:
            raise ValueError("vision placeholder count does not match projected rows")
        positions = vision_positions(vision, prefix)
        # The first lane carries the physical token order for the causal mask.
        positions = torch.cat((text_positions, positions), dim=0)
        embeddings[visual] = vision.projected
        output = model(
            inputs_embeds=embeddings, position_ids=positions, use_cache=False,
            visual_pos_masks=visual, deepstack_visual_embeds=vision.deepstack,
        )
    elif embeddings is not None:
        output = model(inputs_embeds=embeddings, position_ids=text_positions.expand(3, 1, -1), use_cache=False)
    else:
        output = model(input_ids=prefix, position_ids=text_positions.expand(3, 1, -1), use_cache=False)
    hidden = output.last_hidden_state[0, len(prompt_ids) - 1:len(prompt_ids) - 1 + steps]
    if activation is not None:
        hidden = activation.apply(hidden, "output.weight")
    logits = torch.nn.functional.linear(hidden, head).detach().float().numpy()
    return logits, time.perf_counter() - started


def logit_checkpoints(trace, prompt_count, steps):
    resident = [row for row in trace if row["name"] == "qwen3.resident_logits"]
    cpu = [row for row in trace if row["name"] == "result_output"]
    if resident:
        if cpu or len(resident) != steps:
            raise ValueError("expected one resident Vulkan logit row per prediction and no CPU rows")
        return resident
    # Token-major CPU traces include earlier prompt rows.
    start = prompt_count - 1
    if len(cpu) >= start + steps:
        return cpu[start:start + steps]
    if len(cpu) != steps:
        raise ValueError("unexpected result_output checkpoint count")
    return cpu


def run(args):
    if args.steps < 1 or args.threads < 1:
        raise ValueError("steps and threads must be positive")
    if (args.vision_result or args.audio_result) and (args.reference_execution != "full-prefix" or not args.rust_trace):
        raise ValueError("media comparison requires a Rust trace and full-prefix execution")
    trace_bytes = args.rust_trace.read_bytes() if args.rust_trace else b""
    if args.rust_trace and not trace_bytes:
        raise ValueError("Rust trace is empty")
    if args.reference_execution == "full-prefix" and not trace_bytes:
        raise ValueError("full-prefix comparison requires a Rust trace")
    trace = [json.loads(line) for line in trace_bytes.splitlines()]

    import torch
    import transformers
    import gguf
    from gguf.quants import dequantize
    from transformers import AutoTokenizer
    from transformers.cache_utils import DynamicCache
    from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLTextConfig
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextModel

    torch.set_num_threads(args.threads)
    torch.set_grad_enabled(False)
    # Source rope_parameters is the Transformers 5 spelling of this same contract.
    config_path = args.model_dir / "thinker/config.json"
    expected_hash = "b48dc9247bf75aa54ba2af1109ae9e2e5414db54ce0331dba8169ccd6f4405ba"
    if sha256(config_path) != expected_hash:
        raise ValueError("source thinker config does not match the pinned release")
    source_config = json.loads(config_path.read_text())
    text = dict(source_config["text_config"])
    rope = text.pop("rope_parameters")
    text["rope_theta"] = rope["rope_theta"]
    text["rope_scaling"] = {"rope_type": "default", "mrope_section": rope["mrope_section"], "mrope_interleaved": True}
    config = Qwen3VLTextConfig(**text)
    configure_reference_attention(config, args.kv)
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir / "thinker", local_files_only=True)
    vision = load_vision_prefix(args.vision_result, source_config, expected_hash) if args.vision_result else None
    audio = None
    content = args.prompt
    if args.audio_result:
        audio_marker = "<|audio|>"
        audio = load_audio_prefix(
            args.audio_result, config.hidden_size, tokenizer.get_vocab()[audio_marker],
            hashlib.sha256(trace_bytes).hexdigest(),
        )
        if audio_marker not in content:
            content = f"{audio_marker}\n{content}"
    if vision is not None:
        media = "video" if vision.timestamps is not None else "image"
        pad = tokenizer.convert_ids_to_tokens(
            vision.config.video_token_id if media == "video" else vision.config.image_token_id
        )
        if pad not in content:
            content = [{"type": media}, {"type": "text", "text": content}]
    prompt = tokenizer.apply_chat_template([{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    if vision is not None:
        if prompt.count(pad) != 1:
            raise ValueError("official template must emit one vision placeholder")
        if vision.timestamps is None:
            prompt = prompt.replace(pad, pad * vision.projected.shape[0])
        else:
            start, end = "<|vision_start|>", "<|vision_end|>"
            tokens = pad * (vision.projected.shape[0] // len(vision.timestamps))
            spans = "".join(f"<{time:.1f} seconds>{start}{tokens}{end}" for time in vision.timestamps)
            slot = f"{start}{pad}{end}"
            prompt = prompt.replace(slot if slot in prompt else pad, spans, 1)
    ids = tokenizer.encode(prompt, add_special_tokens=False)
    if audio is not None:
        if ids.count(audio.token_id) != 1:
            raise ValueError("official template must emit a single audio placeholder")
        index = ids.index(audio.token_id)
        ids[index:index + 1] = [audio.token_id] * audio.projected.shape[0]
    teacher = next((r["token_ids"] for r in trace if r["name"] == "generated_ids"), [])
    checkpoints = []
    if trace:
        rust_ids = next(record["token_ids"] for record in trace if record["name"] == "prompt_ids")
        if rust_ids != ids:
            raise ValueError("Rust and official tokenizer/template prompt IDs differ")
        if vision is not None and vision.timestamps is not None:
            rust_positions, = (row for row in trace if row["name"] == "sophon.video.positions")
            axes = vision_positions(vision, torch.tensor([ids]))[:, 0].T.numpy()
            values = np.column_stack((axes, np.zeros(len(ids), dtype=np.int64)))
            if rust_positions["shape"] != list(values.shape) or rust_positions["usize_values"] != values.ravel().tolist():
                raise ValueError("Rust and official video rotary positions differ")
        if len(teacher) < args.steps - 1:
            raise ValueError("Rust trace has insufficient context for the requested prediction rows")
        checkpoints = logit_checkpoints(trace, len(ids), args.steps)

    args.output.mkdir(parents=True, exist_ok=False)
    reader = gguf.GGUFReader(str(args.gguf))
    def field_string(key):
        field = reader.fields.get(key)
        return bytes(field.parts[field.data[0]]).decode("utf-8") if field else None
    if field_string("general.architecture") != "sophon_realtime" or field_string("sophon_realtime.component") != "thinker" or field_string("sophon_realtime.source_revision") != "990d6a74bbf15c1765a6f7736fa839f423fd5b59":
        raise ValueError("GGUF is not the pinned Sophon thinker")
    with torch.device("meta"):
        model = Qwen3VLTextModel(config).eval()
    if any(buffer.is_meta for buffer in model.rotary_emb.buffers()):
        model.rotary_emb = type(model.rotary_emb)(config=config, device="cpu")
    tensors = {tensor_name(tensor.name): tensor for tensor in reader.tensors}
    head_tensor = tensors.pop("lm_head.weight")
    kinds = {tensor.name: int(tensor.tensor_type) for tensor in reader.tensors}
    activation = (
        thinker_activations(model, kinds, weight_only=args.activation == "weight-only")
        if args.activation != "f32"
        else None
    )

    prefix_logits, forward_seconds = None, 0.0
    if args.reference_execution == "full-prefix":
        scratch_bytes = 0
        print(json.dumps({"reference_scratch_bytes": scratch_bytes}), flush=True)
        head = torch.from_numpy(decoded_weight(head_tensor, dequantize))
        with stream_reference_weights(model, tensors, dequantize):
            prefix_logits, forward_seconds = full_prefix_logits(
                model, head, ids, teacher, args.steps, activation, vision=vision, audio=audio,
            )
    else:
        with tempfile.TemporaryFile(prefix="reference-weights-", dir=args.output) as scratch:
            state = {
                name: torch.from_numpy(reference_weight(tensor, dequantize, scratch))
                for name, tensor in tensors.items()
            }
            head = torch.from_numpy(reference_weight(head_tensor, dequantize, scratch))
            scratch_bytes = scratch.tell()
        print(json.dumps({"reference_scratch_bytes": scratch_bytes}), flush=True)
        model.load_state_dict(state, strict=True, assign=True)
        del state
        cache = DynamicCache(config=config)

    current = torch.tensor([ids], dtype=torch.long)
    next_position = 0
    records = []
    generated = []
    for step in range(args.steps):
        if prefix_logits is None:
            positions = torch.arange(next_position, next_position + current.shape[1])[None, None, :].expand(3, 1, -1)
            started = time.perf_counter()
            output = model(input_ids=current, position_ids=positions, past_key_values=cache, use_cache=True)
            head_input = output.last_hidden_state[:, -1, :]
            if activation is not None:
                head_input = activation.apply(head_input, "output.weight")
            logits = torch.nn.functional.linear(head_input, head)[0].float().numpy()
            elapsed = time.perf_counter() - started
            forward_seconds += elapsed
        else:
            logits, elapsed = prefix_logits[step], None
        logits.tofile(args.output / f"logits-{step}.f32")
        selected = int(np.argmax(logits))
        generated.append(selected)
        top = np.sort(logits)[-2:]
        record = {"step": step, "greedy_id": selected, "greedy_margin": float(top[-1] - top[-2]), "seconds": elapsed}
        if checkpoints:
            actual = np.fromfile(checkpoints[step]["binary_path"], dtype="<f4")
            record["rust_metrics"] = metrics(actual, logits)
            record["rust_greedy_id"] = int(np.argmax(actual))
            record["numerical_gate_pass"] = bool(meets_gate(record["rust_metrics"], args.precision))
            record["greedy_match"] = record["rust_greedy_id"] == selected
        records.append(record)
        print(json.dumps(record), flush=True)
        if prefix_logits is None and step + 1 < args.steps:
            next_position += current.shape[1]
            current = torch.tensor([[teacher[step] if trace else selected]], dtype=torch.long)
    result = {
        "torch": torch.__version__, "transformers": transformers.__version__,
        "transformers_source_sha256": sha256(Path(inspect.getfile(Qwen3VLTextModel))),
        "gguf_sha256": sha256(args.gguf), "kv": args.kv, "threads": args.threads,
        "attention_rounding": ["query", "key", "value", "probabilities"] if args.kv == "f16" else [],
        "gguf_file_type": int(reader.fields["general.file_type"].parts[reader.fields["general.file_type"].data[0]][0]),
        "reference_scratch_bytes": scratch_bytes,
        "reference_execution": args.reference_execution,
        "reference_forward_seconds": forward_seconds,
        "source_config_sha256": expected_hash, "semantics": "F32 compute of independently dequantized weight-only GGUF",
        "prompt": prompt, "prompt_ids": ids, "greedy_ids": generated, "records": records,
        "teacher_tokens": teacher[:args.steps] if trace else None,
        "comparison_history": "Rust teacher-forced history" if trace else "autonomous reference greedy",
        "tokenizer_samples": [{"text": sample, "ids": tokenizer.encode(sample, add_special_tokens=False)} for sample in ["", "你好\n\t  世界", "café 👩‍💻 １２３", "<|audio|>[laughter]<strong>你好</strong>"]],
        "precision": args.precision, "gate": dict(zip(("maximum_relative_rmse", "minimum_cosine"), GATES[args.precision])),
        "activation": args.activation,
        "activation_projections": activation.description if activation is not None else [],
        "tensor_types": {name: sum(t.tensor_type.name == name for t in reader.tensors) for name in sorted({t.tensor_type.name for t in reader.tensors})},
        "parity_pass": all(r["numerical_gate_pass"] and r["greedy_match"] for r in records) if trace else None,
    }
    if args.vision_result:
        result["vision_result_sha256"] = sha256(args.vision_result)
        if vision.timestamps is not None:
            result["video_rotary_positions_match"] = True
    if args.audio_result:
        result["audio_result_sha256"] = sha256(args.audio_result)
    (args.output / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2))
    if activation is not None:
        activation.close()
    if result["parity_pass"] is False:
        raise SystemExit("numerical or greedy parity gate failed; inspect result.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--gguf", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rust-trace", type=Path)
    parser.add_argument("--vision-result", type=Path, help="Passed vision oracle result.json with reference sidecars")
    parser.add_argument("--audio-result", type=Path, help="Passed audio oracle result.json for the same Rust trace")
    parser.add_argument("--prompt", default="你好，请简短介绍自己。")
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--kv", choices=["f16", "f32"], default="f32")
    parser.add_argument("--precision", choices=list(GATES), default="f32")
    parser.add_argument("--activation", choices=["f32", "runtime", "weight-only"], default="f32")
    parser.add_argument("--reference-execution", choices=["cached", "full-prefix"], default="cached")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
