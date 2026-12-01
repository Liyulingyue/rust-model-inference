#!/usr/bin/env python3
"""Run the official Ming-Image-0.2-Design stages or replay a Bailing block."""

import argparse
import hashlib
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch
from PIL import Image


def dump(directory, name, values, kind="f32"):
    dtype = torch.int64 if kind == "u32" else torch.float32
    encoding = "<u4" if kind == "u32" else "<f4"
    array = values.detach().to(device="cpu", dtype=dtype).numpy()
    array.astype(encoding, copy=False).tofile(directory / f"{name}.{kind}")
    shape = " ".join(map(str, array.shape))
    (directory / f"{name}.shape").write_text(shape + "\n")


def cpu_bf16_gate(gate, hidden_states):
    hidden = hidden_states.reshape(-1, hidden_states.shape[-1])
    with torch.autocast("cpu", dtype=torch.bfloat16):
        logits = torch.nn.functional.linear(hidden.float(), gate.weight.float())
    scores = logits.sigmoid()
    _, indices = gate.group_limited_topk(scores + gate.expert_bias)
    selected = scores.gather(1, indices).float()
    weights = selected / (selected.sum(dim=-1, keepdim=True) + 1e-20)
    return indices, weights * gate.routed_scaling_factor, logits


def trace_bailing_router(out, block, index, stable, dtypes=None, *, cpu_autocast=False):
    mlp = block.mlp
    if stable:
        from tools.oracle.ming_image.router_probe import stable_experts

        config = mlp.config

        def stable_topk(scores):
            groups = scores.view(len(scores), config.n_group, -1).topk(2, dim=-1)[0]
            groups = groups.sum(dim=-1, dtype=torch.float32)
            ids, _ = stable_experts(groups, scores, config)
            return scores.gather(-1, ids), ids

        for gate in (mlp.gate, mlp.image_gate, mlp.audio_gate):
            gate.group_limited_topk = stable_topk
            if cpu_autocast:
                # The published CUDA autocast path uses BF16 logits and F32 weight normalization.
                gate.forward = lambda hidden_states, gate=gate: cpu_bf16_gate(gate, hidden_states)

    def capture(gate, inputs, result, name):
        indices, weights, logits = result
        prefix = f"text_mllm_layer{index}.{name}"
        dump(out, f"{prefix}_logits", logits)
        dump(out, f"{prefix}_indices", indices, "u32")
        dump(out, f"{prefix}_weights", weights)
        if name == "image_gate":
            dump(out, f"text_mllm_layer{index}.router_input", inputs[0][0])
        if dtypes is not None:
            scores = logits.sigmoid()
            adjusted = scores + gate.expert_bias
            top_scores = adjusted.view(len(logits), gate.n_group, -1).topk(2, dim=-1)[0]
            group_scores = top_scores.sum(dim=-1, dtype=torch.float32 if stable else None)
            dtypes[name] = {
                "input": str(inputs[0].dtype), "bias": str(gate.expert_bias.dtype), "logits": str(logits.dtype),
                "scores": str(scores.dtype), "adjusted": str(adjusted.dtype), "group_scores": str(group_scores.dtype),
                "weights": str(weights.dtype),
            }

    for name, gate in (("gate", mlp.gate), ("image_gate", mlp.image_gate)):
        gate.register_forward_hook(
            lambda module, inputs, result, name=name: capture(module, inputs, result, name)
        )


class WeightOnlyLinear(torch.nn.Linear):
    def forward(self, inputs):
        bias = None if self.bias is None else self.bias.float()
        # Outer BF16 autocast would round the decoded packed weights again.
        with torch.autocast(inputs.device.type, enabled=False):
            return torch.nn.functional.linear(inputs.float(), self.weight, bias).to(inputs.dtype)


def load_bailing_pack(module, prefix, packed, device):
    import numpy as np
    from gguf.quants import dequantize

    from tools.oracle.ming_image.same_weights import BLOCK_TYPES, FLOAT_DTYPES

    weights = {}
    for name, parameter in module.state_dict().items():
        full_name = f"mllm.{prefix}{name}"
        tensor = packed.get(full_name)
        if tensor is None and name.startswith("mlp.audio_gate."):
            # The official block evaluates this gate even when audio_mask is None.
            weights[name] = torch.zeros(parameter.shape, dtype=torch.bfloat16, device=device)
            continue
        if tensor is None or tuple(reversed(tensor.shape)) != tuple(parameter.shape):
            raise ValueError(f"{full_name}: missing tensor or incompatible shape")
        kind = int(tensor.tensor_type)
        dtype = torch.bfloat16
        if kind not in FLOAT_DTYPES:
            path, _, field = name.rpartition(".")
            linear = module.get_submodule(path)
            if kind not in BLOCK_TYPES or field != "weight" or not isinstance(linear, torch.nn.Linear):
                raise ValueError(f"{full_name}: unsupported GGUF type {kind}")
            module.set_submodule(path, WeightOnlyLinear(
                linear.in_features, linear.out_features, bias=linear.bias is not None, device="meta",
            ))
            dtype = torch.float32
        values = dequantize(tensor.data, tensor.tensor_type)
        if not np.isfinite(values).all():
            raise ValueError(f"{full_name}: non-finite weights")
        weights[name] = torch.from_numpy(values.copy()).to(device, dtype=dtype)
    module.load_state_dict(weights, strict=True, assign=True)
    return module.eval()


def run_bailing(args):
    from configuration_bailing_moe_v2 import BailingMoeV2Config
    from modeling_bailing_moe_v2 import (
        BailingMoeV2DecoderLayer,
        BailingMoeV2RMSNorm,
        BailingMoeV2RotaryEmbedding3D,
    )
    from safetensors import safe_open
    from transformers.modeling_attn_mask_utils import _prepare_4d_causal_attention_mask

    from tools.oracle.ming_image.compare import TEXT, check, load

    model = args.model / "mllm"
    config = BailingMoeV2Config.from_dict(json.loads((model / "config.json").read_text())["llm_config"])
    config._attn_implementation = "eager"
    if any(not 1 <= layer <= config.num_hidden_layers for layer in args.layer):
        raise ValueError(f"Bailing layer numbers must be in 1..={config.num_hidden_layers}")
    if args.gguf is not None:
        from tools.oracle.ming_image.same_weights import read_pack

        packed = read_pack(args.model, args.gguf)
    else:
        packed = None
        index = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    device = torch.device(args.device)

    def read(name, kind="f32"):
        shape, values = load(args.input_trace, name, kind)
        return torch.from_numpy(values.copy().reshape(shape)).to(device)

    def load_weights(module, prefix):
        if packed is not None:
            return load_bailing_pack(module, prefix, packed, device)
        shards = defaultdict(list)
        for name in module.state_dict():
            shards[index[prefix + name]].append(name)
        weights = {}
        for shard, names in shards.items():
            with safe_open(model / shard, framework="pt") as tensors:
                for name in names:
                    weights[name] = tensors.get_tensor(prefix + name).to(device, dtype=torch.bfloat16)
        module.load_state_dict(weights, strict=True, assign=True)
        return module.eval()

    ids = read("text_token_ids", "u32").long()
    positions = read("text_position_ids")
    if ids.ndim != 1 or positions.shape != (ids.numel(), 3) or not torch.equal(positions, positions.long().float()):
        raise ValueError("Expected one token sequence and three integer coordinates per token")
    positions = positions.long().T.unsqueeze(1)
    image_mask = (ids == config.image_patch_token)[None, :, None]
    rotary = BailingMoeV2RotaryEmbedding3D(config, device=device)
    layers = []
    selected = set(args.layer)
    replay = range(1, max(selected) + 1) if args.chain else args.layer
    for layer in replay:
        block_index = layer - 1
        input_name = f"text_mllm_h{block_index}" if block_index else "text_mllm_embeddings"
        output_name = f"text_mllm_h{layer}"
        if not args.chain or layer == 1:
            hidden = read(input_name).to(torch.bfloat16).unsqueeze(0)
            if hidden.shape != (1, ids.numel(), config.hidden_size):
                raise ValueError(f"{input_name} does not match the Bailing input shape")
        causal = _prepare_4d_causal_attention_mask(None, (1, ids.numel()), hidden, 0)
        start = time.perf_counter()
        with torch.device("meta"):
            block = BailingMoeV2DecoderLayer(config, block_index)
        load_weights(block, f"model.model.layers.{block_index}.")
        if block_index >= config.first_k_dense_replace:
            trace_bailing_router(
                args.out, block, block_index, args.stable_router, cpu_autocast=device.type == "cpu",
            )
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            hidden, = block(
                hidden, attention_mask=causal, position_embeddings=rotary(hidden, positions),
                image_mask=image_mask,
            )
            if layer == config.num_hidden_layers:
                with torch.device("meta"):
                    norm = BailingMoeV2RMSNorm(config.hidden_size, config.rms_norm_eps)
                hidden = load_weights(norm, "model.model.norm.")(hidden)
        if layer in selected:
            dump(args.out, output_name, hidden[0])
            comparison = check(args.out, args.input_trace, output_name, limits=TEXT)
            layers.append(dict(comparison, layer=layer, input=input_name, seconds=time.perf_counter() - start))
        del block
    return {"dtype": "bf16", "router": "stable-lower-index" if args.stable_router else "torch-topk",
            "weights": str(args.gguf) if packed is not None else "safetensors",
            "replay": "chained" if args.chain else "same-input",
            "layers": layers, "passed": all(layer["passed"] for layer in layers)}


def run_text(args):
    from bailingmm_utils import process_ratio
    from infer import _build_messages, resolve_task_resolution
    from inference_profile import load_checkpoint_capabilities
    from modeling_bailingmm2 import BailingMM2NativeForConditionalGeneration
    from processing_bailingmm2 import load_bailingmm2_processor

    profile = load_checkpoint_capabilities(args.model)
    processor = load_bailingmm2_processor(args.model / "mllm")
    task = "image-edit" if args.reference else "text-to-image"
    reference = None
    if args.reference:
        with Image.open(args.reference) as image:
            reference = image.convert("RGBA")
    resolution = resolve_task_resolution(task, args.resolution)
    messages = _build_messages(task, args.prompt, args.reference)
    text = processor.apply_chat_template(messages, add_generation_prompt=True)
    images, videos, _ = processor.process_vision_info(messages)
    inputs = processor(
        text=[text],
        images=images,
        videos=videos,
        return_tensors="pt",
        image_gen_highres=resolution,
        image_gen_ref_images=reference,
        image_gen_input_channels=profile.vae_input_channels,
    )
    height, width = (inputs[f"image_gen_{axis}"].item() for axis in ("height", "width"))
    internal, output = process_ratio(ori_h=height, ori_w=width, highres=resolution)
    inputs = inputs.to(args.device, torch.bfloat16)
    reference_pixels = inputs.get("image_gen_pixel_values_reference")

    placement = {"device_map": {"": args.device}}
    if args.text_gpu_memory is not None:
        device = torch.device(args.device)
        if device.type != "cuda" or args.text_gpu_memory <= 0:
            raise ValueError("--text-gpu-memory requires a positive GiB limit and a CUDA device")
        placement = {
            "device_map": "auto",
            "max_memory": {device.index or 0: f"{args.text_gpu_memory}GiB", "cpu": "36GiB"},
        }
    load_start = time.perf_counter()
    model = BailingMM2NativeForConditionalGeneration.from_pretrained(
        str(args.model),
        torch_dtype=torch.bfloat16,
        attn_implementation="eager",
        load_image_gen=True,
        load_image_gen_diffusion=False,
        image_gen_device=args.device,
        local_files_only=True,
        **placement,
    ).eval()
    load_seconds = time.perf_counter() - load_start
    print(f"Loaded official text model in {load_seconds:.3f}s", flush=True)

    def mllm_input(_module, _inputs, kwargs):
        dump(args.out, "text_token_ids", kwargs["input_ids"][0], "u32")
        dump(args.out, "text_mllm_embeddings", kwargs["inputs_embeds"][0])

    def mllm_output(_module, _inputs, result):
        for layer, hidden in enumerate(result.hidden_states[1:], start=1):
            dump(args.out, f"text_mllm_h{layer}", hidden[0])

    def rotary_input(_module, inputs):
        dump(args.out, "text_position_ids", inputs[1][:, 0, :].T)

    mllm = model.model.model
    mllm.register_forward_pre_hook(mllm_input, with_kwargs=True)
    mllm.register_forward_hook(mllm_output)
    mllm.rotary_emb.register_forward_pre_hook(rotary_input)
    first_moe = mllm.config.first_k_dense_replace
    router_dtypes = {}
    cpu_autocast = torch.device(args.device).type == "cpu"
    for layer, block in enumerate(mllm.layers[first_moe:], start=first_moe):
        trace_bailing_router(
            args.out, block, layer, args.stable_router, router_dtypes if layer == first_moe else None,
            cpu_autocast=cpu_autocast,
        )
    model.proj_in.register_forward_hook(lambda _, inputs, result: dump(args.out, "text_connector_in", result[0]))
    model.proj_out.register_forward_pre_hook(lambda _, inputs: dump(args.out, "text_connector_hidden", inputs[0][0]))
    if reference_pixels is not None:
        extract = model.extract_image_feature

        def capture_vision(pixels, grid_thw):
            features = extract(pixels, grid_thw)
            dump(args.out, "text_reference_grid", grid_thw[0])
            dump(args.out, "text_reference_embeddings", features)
            return features

        model.extract_image_feature = capture_vision

    start = time.perf_counter()
    connector, _, direct, _ = model.generate(
        **inputs, image_gen=True, image_gen_task=task, image_gen_only_extract_hidden_states=True,
    )
    dump(args.out, "text_connector", connector[0])
    dump(args.out, "text_direct", direct[0])
    seconds = time.perf_counter() - start
    torch.save({
        "connector": connector.cpu(),
        "direct": direct.cpu(),
        "reference": reference_pixels.cpu() if reference_pixels is not None else None,
        "internal": internal,
        "output": output,
    }, args.out / "condition.pt")
    print(f"Official text ran in {seconds:.3f}s", flush=True)
    return {"prompt": args.prompt, "task": task, "dtype": "bf16", "load_seconds": load_seconds, "seconds": seconds,
            "internal": internal, "output": output, "first_moe_router_dtypes": router_dtypes,
            "mllm_gpu_budget_gib": args.text_gpu_memory,
            "router": "stable-lower-index" if args.stable_router else "torch-topk"}


def run_diffusion(args):
    from modeling_bailingmm2 import BailingMM2NativeForConditionalGeneration

    condition_dir = args.condition_dir or args.out
    condition = torch.load(condition_dir / "condition.pt", weights_only=True)
    height, width = condition["internal"]
    dtype = {"bf16": torch.bfloat16, "f32": torch.float32}[args.dtype]
    load_start = time.perf_counter()
    model = BailingMM2NativeForConditionalGeneration.from_pretrained(
        str(args.model),
        torch_dtype=dtype,
        load_vlm=False,
        load_image_gen=True,
        load_image_gen_others=False,
        image_gen_device=args.device,
        local_files_only=True,
    ).eval()
    load_seconds = time.perf_counter() - load_start
    print(f"Loaded official diffusion ({args.dtype}) in {load_seconds:.3f}s", flush=True)

    generator = model.diffusion_loss
    sampling = model.inference_profile.resolve_sampling_parameters(steps=args.steps, cfg=args.cfg)
    pipe = generator.pipelines
    assert generator.train_model.dtype == pipe.vae.dtype == dtype
    print(f"Effective VAE scaling: {pipe.vae.config.scaling_factor}", flush=True)
    transformer = generator.train_model.transformer
    image_rows = height * width // 256
    caption_rows = condition["connector"].shape[1] + condition["direct"].shape[1]
    has_reference = condition["reference"] is not None
    if has_reference:
        image_rows *= 2
        dump(args.out, "reference_pixels", condition["reference"][0])

    step_seconds = []
    width_alignment = 32
    padded_image_rows = (image_rows + width_alignment - 1) // width_alignment * width_alignment
    start = time.perf_counter()
    step_start = start
    decode_start = start
    prepare_latents = pipe.prepare_latents
    scheduler_step = pipe.scheduler.step
    decode = pipe.vae.decode
    encode = pipe.vae.encode

    def capture_noise(*inputs, **kwargs):
        nonlocal step_start
        result = prepare_latents(*inputs, **kwargs)
        dump(args.out, "initial_noise", result[0])
        step_start = time.perf_counter()
        return result

    def capture_step(*inputs, **kwargs):
        nonlocal step_start, decode_start
        index = len(step_seconds)
        result = scheduler_step(*inputs, **kwargs)
        if index == 0:
            dump(args.out, "sigmas", pipe.scheduler.sigmas)
        dump(args.out, f"latent_{index}", result[0][0])
        now = time.perf_counter()
        step_seconds.append(now - step_start)
        print(f"Official diffusion step {index + 1}/{sampling.steps} in {step_seconds[-1]:.3f}s", flush=True)
        step_start = decode_start = now
        return result

    def capture_decode(*inputs, **kwargs):
        if dtype == torch.float32 and torch.device(args.device).type == "cuda":
            # The decoder can use the transformer's VRAM after the final step.
            transformer.to("meta")
            torch.cuda.empty_cache()
        return decode(*inputs, **kwargs)

    def capture_encode(*inputs, **kwargs):
        result = encode(*inputs, **kwargs)
        mean = (result.latent_dist.mode() - pipe.vae.config.shift_factor) * pipe.vae.config.scaling_factor
        dump(args.out, "vae.encoder.mean", mean[0, :, 0])
        return result

    pipe.prepare_latents = capture_noise
    pipe.scheduler.step = capture_step
    pipe.vae.decode = capture_decode
    pipe.vae.encode = capture_encode
    pipe.vae.post_quant_conv.register_forward_hook(
        lambda _, inputs, result: dump(args.out, "vae.decoder.post_quant", result[0, :, 0])
    )
    # The VAE clamps this tensor after calling its decoder.
    pipe.vae.decoder.register_forward_hook(
        lambda _, inputs, result: dump(args.out, "vae.decoder.output", result[0, :, 0])
    )

    if args.trace_dit:
        def trace_last(name, values):
            # Rust writes the same DiT names on each step and branch.
            if len(step_seconds) == sampling.steps - 1:
                dump(args.out, name, values)

        def capture_image(_module, _inputs, result):
            trace_last("dit_image_embed", result[-padded_image_rows:][:image_rows])

        transformer.t_embedder.register_forward_hook(lambda _, inputs, result: trace_last("dit_time", result[-1]))
        transformer.all_x_embedder["2-1"].register_forward_hook(capture_image)
        transformer.context_refiner[0].register_forward_pre_hook(
            lambda _, inputs: trace_last("dit_caption_embed", inputs[0][-1, :caption_rows])
        )
        for name, layers in (("noise_refiner", transformer.noise_refiner),
                             ("context_refiner", transformer.context_refiner), ("layer", transformer.layers)):
            for layer, block in enumerate(layers):
                def capture_block(_module, inputs, result, name=f"dit_{name}.{layer}"):
                    if len(step_seconds) == sampling.steps - 1:
                        dump(args.out, name, result[-1, inputs[1][-1]])

                block.register_forward_hook(capture_block)
        transformer.all_final_layer["2-1"].register_forward_hook(
            lambda _, inputs, result: trace_last("dit_final_patches", result[-1, :height * width // 256])
        )
        transformer.register_forward_hook(
            lambda _, inputs, result: trace_last("dit_velocity", result[0][-1][:, 0])
        )

    image, = generator.sample(
        encoder_hidden_states=condition["connector"],
        directvlm_hidden_states=condition["direct"],
        ref_x=condition["reference"],
        steps=sampling.steps, cfg=sampling.cfg, seed=args.seed, height=height, width=width,
    )
    assert len(step_seconds) == sampling.steps and image.size == (width, height) and image.mode == "RGBA"
    decode_seconds = time.perf_counter() - decode_start
    out_height, out_width = condition["output"]
    image_path = args.out / "output.png"
    image.resize((out_width, out_height), Image.Resampling.LANCZOS).save(image_path)
    with image_path.open("rb") as file:
        image_sha256 = hashlib.file_digest(file, "sha256").hexdigest()
    return {
        "internal": condition["internal"], "output": condition["output"],
        "dtype": args.dtype, "cfg": sampling.cfg, "steps": sampling.steps, "seed": args.seed,
        "condition_dir": str(condition_dir.resolve()),
        "load_seconds": load_seconds, "step_seconds": step_seconds, "decode_seconds": decode_seconds,
        "vae_scaling_factor": pipe.vae.config.scaling_factor,
        "trace_dit": args.trace_dit,
        "seconds": time.perf_counter() - start,
        "png_sha256": image_sha256,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("text", "diffusion", "bailing"))
    parser.add_argument("--oracle", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--prompt", default='小熊 holding a "WELCOME" sign.')
    parser.add_argument("--resolution", type=int, default=1024)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--text-gpu-memory", type=int, help="Offload text layers past this GPU budget in GiB")
    parser.add_argument("--stable-router", action="store_true",
                        help="Use stable lower-index ties for a cross-runtime text diagnostic")
    parser.add_argument("--condition-dir", type=Path)
    parser.add_argument("--dtype", choices=("bf16", "f32"), default="bf16")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--cfg", type=float, default=1.0)
    parser.add_argument("--trace-dit", action="store_true", help="Save all final-step transformer sidecars")
    parser.add_argument("--input-trace", type=Path, help="Rust text trace for the bailing stage")
    parser.add_argument("--layer", type=int, nargs="+", help="One-based Bailing layer numbers to replay")
    parser.add_argument("--chain", action="store_true",
                        help="Run Bailing from the trace embeddings through the last selected layer")
    parser.add_argument("--gguf", type=Path,
                        help="Use this Ming GGUF for Bailing, keeping the decoded packed weights in F32")
    args = parser.parse_args()
    if args.stage == "bailing":
        if args.input_trace is None or args.layer is None:
            parser.error("The bailing stage requires --input-trace and --layer.")
        if args.input_trace.resolve() == args.out.resolve():
            parser.error("--out must be different from --input-trace.")
    elif args.input_trace is not None or args.layer is not None or args.chain or args.gguf is not None:
        parser.error("--input-trace, --layer, --chain and --gguf apply to the bailing stage.")
    sys.path.insert(0, str(args.oracle.resolve()))
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_float32_matmul_precision("highest")
    print(f"PyTorch {torch.__version__} on {args.device}", flush=True)
    with torch.inference_mode():
        result = {"text": run_text, "diffusion": run_diffusion, "bailing": run_bailing}[args.stage](args)
    if torch.device(args.device).type == "cuda":
        result["peak_vram_allocated_bytes"] = torch.cuda.max_memory_allocated(args.device)
    result["torch"] = torch.__version__
    (args.out / f"{args.stage}.json").write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    print(json.dumps(result, ensure_ascii=False, allow_nan=False), flush=True)
    return 0 if result.get("passed", True) else 1


if __name__ == "__main__":
    if __package__ is None:
        sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    raise SystemExit(main())
