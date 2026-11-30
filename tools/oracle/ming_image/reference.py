#!/usr/bin/env python3
"""Run the official Ming-Image-0.2-Design code in two GPU memory stages."""

import argparse
import hashlib
import json
import sys
import time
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
    reference_pixels = inputs.get("image_gen_pixel_values_reference")
    inputs = inputs.to(args.device, torch.bfloat16)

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
    config = mllm.config
    first_moe = config.first_k_dense_replace
    if args.stable_router:
        from router_probe import stable_experts

        def stable_topk(scores):
            groups = scores.view(len(scores), config.n_group, -1).topk(2, dim=-1)[0].sum(dim=-1)
            ids, _ = stable_experts(groups, scores, config)
            return scores.gather(-1, ids), ids

        for layer in mllm.layers[first_moe:]:
            for gate in (layer.mlp.gate, layer.mlp.image_gate, layer.mlp.audio_gate):
                gate.group_limited_topk = stable_topk

    router_dtypes = {}

    def capture_router(gate, inputs, result, layer, name):
        indices, weights, logits = result
        prefix = f"text_mllm_layer{layer}.{name}"
        dump(args.out, f"{prefix}_logits", logits)
        dump(args.out, f"{prefix}_indices", indices, "u32")
        dump(args.out, f"{prefix}_weights", weights)
        if layer != first_moe:
            return
        scores = logits.sigmoid()
        adjusted = scores + gate.expert_bias
        group_scores = adjusted.view(logits.shape[0], gate.n_group, -1).topk(2, dim=-1)[0].sum(dim=-1)
        router_dtypes[name] = {
            "input": str(inputs[0].dtype), "bias": str(gate.expert_bias.dtype), "logits": str(logits.dtype),
            "scores": str(scores.dtype), "adjusted": str(adjusted.dtype), "group_scores": str(group_scores.dtype),
            "weights": str(weights.dtype),
        }

    for layer, block in enumerate(mllm.layers[first_moe:], start=first_moe):
        for name in ("gate", "image_gate"):
            getattr(block.mlp, name).register_forward_hook(
                lambda gate, inputs, result, layer=layer, name=name: capture_router(gate, inputs, result, layer, name)
            )
        block.mlp.image_gate.register_forward_pre_hook(
            lambda _, inputs, layer=layer: dump(args.out, f"text_mllm_layer{layer}.router_input", inputs[0][0])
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
        "reference": reference_pixels,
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
        result = decode(*inputs, **kwargs)
        dump(args.out, "vae.decoder.output", result[0][0, :, 0])
        return result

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
    parser.add_argument("stage", choices=("text", "diffusion"))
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
    args = parser.parse_args()
    sys.path.insert(0, str(args.oracle.resolve()))
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_float32_matmul_precision("highest")
    print(f"PyTorch {torch.__version__} on {args.device}", flush=True)
    with torch.inference_mode():
        result = run_text(args) if args.stage == "text" else run_diffusion(args)
    if torch.device(args.device).type == "cuda":
        result["peak_vram_allocated_bytes"] = torch.cuda.max_memory_allocated(args.device)
    result["torch"] = torch.__version__
    (args.out / f"{args.stage}.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
