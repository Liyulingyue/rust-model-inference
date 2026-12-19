"""Pinned Diffusers H3 DiT, with block-at-a-time parameter materialization."""

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import torch
from diffusers.models.transformers.transformer_minimax_h3 import (
    MiniMaxH3RotaryPosEmbed,
    MiniMaxH3Transformer3DModel,
)
from diffusers.modular_pipelines.minimax_h3.before_denoise import (
    MiniMaxH3PrepareLayoutStep,
    MiniMaxH3Ref2VAPrepareLayoutStep,
    MiniMaxH3SetTimestepsStep,
    patchify_video_latents,
)
from diffusers.schedulers.scheduling_minimax_h3 import MiniMaxH3Scheduler
from scripts.convert_minimax_h3_to_diffusers import (
    MINIMAX_H3_TRANSFORMER_CONFIG as CONFIG,
    convert_transformer_key,
    reorder_interleaved_qkv,
)

from .checkpoint import Checkpoint, read, write


class PrefixComplete(Exception):
    """Stop after block 1 for the two-block diagnostic."""


def state(checkpoint, prefix, include_heads):
    result = {}
    for key in checkpoint.files:
        if not key.startswith(checkpoint.variant + "."):
            continue
        name = key.split(".", 1)[1]
        if prefix:
            if not name.startswith(prefix):
                continue
        elif name.startswith("blocks.") or (not include_heads and name.startswith("final_layer.")):
            continue
        w = checkpoint.get(key)
        if name.endswith(".attn.qkv_proj.weight"):
            w = reorder_interleaved_qkv(w, CONFIG["num_attention_heads"], CONFIG["attention_head_dim"])
        for k, value in convert_transformer_key(name, w, CONFIG):
            result[k.removeprefix(prefix.replace("blocks.", "transformer_blocks."))] = value
    return result


def model(checkpoint, out, prefix, times):
    with torch.device("meta"):
        net = MiniMaxH3Transformer3DModel(**CONFIG).eval()
    net.rope = MiniMaxH3RotaryPosEmbed()
    missing, unexpected = net.load_state_dict(state(checkpoint, "", not prefix), strict=False, assign=True)
    allowed = ("transformer_blocks.",) + (("norm_out.", "proj_out.", "audio_proj_out.") if prefix else ())
    assert not unexpected and all(k.startswith(allowed) for k in missing), (missing, unexpected)

    def prepare(i):
        def enter(block, inputs):
            block.load_state_dict(state(checkpoint, f"blocks.{i}.", False), strict=True, assign=True)
            times["start"] = time.perf_counter()

        return enter

    def release(i):
        def leave(block, inputs, output):
            times["blocks_s"] += time.perf_counter() - times["start"]
            block.to_empty(device="meta")
            if prefix or i in (0, 24, 49):
                write(out, f"block.{i}", output)
            if prefix and i == 1:
                raise PrefixComplete()

        return leave

    for i, block in enumerate(net.transformer_blocks):
        block.register_forward_pre_hook(prepare(i))
        block.register_forward_hook(release(i))
    net.token_refiner.register_forward_hook(lambda _, __, x: write(out, "refined", x))
    return net


def mixed_conditions(checkpoint):
    from diffusers import AutoencoderKLMiniMaxH3Audio
    from diffusers.modular_pipelines.minimax_h3.encoders import encode_vae_condition
    from safetensors.torch import load_file

    from .components import MEAN, STD, video_model
    from .media import references

    import numpy as np

    refs = references()
    video = torch.from_numpy(refs[1].frames[:22]).permute(3, 0, 1, 2)[None]
    still = torch.from_numpy(np.array(refs[2].image)).permute(2, 0, 1)[None, :, None]
    vae = video_model(checkpoint)
    visual = [encode_vae_condition(vae, pixels, MEAN, STD) for pixels in (video, still)]
    del vae
    folder = checkpoint.root / "FL2VA/audio_vae"
    cfg = json.loads((folder / "config.json").read_text())
    net = AutoencoderKLMiniMaxH3Audio().eval()
    net.load_state_dict(load_file(folder / "model.safetensors"))
    audio = []
    for ref in refs[:2]:
        mean = net.encode(ref.audio[:, None]).latent_dist.mode().transpose(1, 2)
        normalized = (mean - torch.tensor(cfg["latents_mean"])) / torch.tensor(cfg["latents_std"])
        audio.append(normalized.reshape(-1, 32))
    return refs, visual, audio


def layout_and_latents(checkpoint, args, grid, na, txt, gen, scheduler):
    text_dir = args.text or args.out
    meta = json.loads((text_dir / "tokens.json").read_text())
    tags = torch.tensor(meta["tags"], dtype=torch.long)
    if len(tags) != txt.size(1):
        raise ValueError("presentation does not match text activations")
    visual, tracks, refs = [], [], []
    anchors = ()
    if args.reference == "mixed":
        refs, visual, tracks = mixed_conditions(checkpoint)
    elif args.reference:
        import numpy as np
        from PIL import Image
        from diffusers.modular_pipelines.minimax_h3.encoders import encode_vae_condition
        from diffusers.modular_pipelines.minimax_h3.references import MiniMaxH3ImageReference

        from .components import MEAN, STD, video_model

        anchors = ("first", "last") if args.reference == "both" else (args.reference,)
        vae = video_model(checkpoint)
        for name in ("reference.png", "last.png")[: len(anchors)]:
            picture = Image.open(text_dir / name).convert("RGB")
            pixels = torch.from_numpy(np.array(picture)).permute(2, 0, 1)[None, :, None]
            visual.append(encode_vae_condition(vae, pixels, MEAN, STD))
            refs.append(MiniMaxH3ImageReference(image=picture))
    if checkpoint.variant == "ref2va":
        layout = MiniMaxH3Ref2VAPrepareLayoutStep.build_ref2va_packed_sequence(
            tags, refs, visual, tracks, *grid, na, (1, 2, 2), 2, 2, 0
        )
    else:
        layout = MiniMaxH3PrepareLayoutStep.build_packed_sequence(
            tags, *grid, na, (1, 2, 2), 2, 2, 0, anchors
        )
    conditions = []
    for condition in visual:
        noised = scheduler.scale_noise(condition, 0.999, torch.randn(condition.shape, generator=gen))
        conditions.append(patchify_video_latents(noised, (1, 2, 2)))
    target = patchify_video_latents(torch.randn(1, 24, *grid, generator=gen), (1, 2, 2))
    video = torch.cat(conditions + [target])
    audio = torch.cat(tracks + [torch.randn(na * 2, 32, generator=gen)])
    return layout, video, audio


def schedule(steps, shift):
    if not math.isfinite(shift) or shift <= 0:
        raise ValueError("expected a positive finite flow shift")
    scheduler = MiniMaxH3Scheduler(shift=shift)
    scheduler.set_timesteps(steps)
    # Diffusers collapses adjacent FP32 sigmas. A shorter clock would
    # silently truncate both streams when zipping the timesteps.
    sigmas = scheduler.sigmas
    if len(sigmas) != steps or not torch.isfinite(sigmas).all() or not torch.all(sigmas[:-1] > sigmas[1:]):
        raise ValueError("expected strictly decreasing sigma grids with the requested step count")
    return scheduler


def run(checkpoint, args, *, replay_inputs=None):
    sched_v = schedule(args.steps, getattr(args, "flow_shift", 12.0))
    sched_a = schedule(args.steps, getattr(args, "audio_flow_shift", 3.0))
    out = args.out
    txt = read(args.text or out, "text.3" if args.prefix else "text.50").view(1, -1, 5120)
    if args.text and args.text != out:
        for name in ["tokens.json", "text.3.f32" if args.prefix else "text.50.f32"]:
            (out / name).write_bytes((args.text / name).read_bytes())
    grid = ((args.frames - 5) // 17 * 5 + 2, args.height // 16, args.width // 16)
    na = round(args.frames / 24 * 40)
    gen = torch.Generator().manual_seed(args.seed)
    layout, video, audio = layout_and_latents(checkpoint, args, grid, na, txt, gen, sched_v)
    positions, tags, vi, ai, ti, nv_cond, na_cond = layout
    write(out, "positions", positions)
    write(out, "tags", tags)
    write(out, "initial.video", video)
    write(out, "initial.audio", audio)
    times = {"blocks_s": 0.0}
    net = model(checkpoint, out, args.prefix, times)
    start = time.perf_counter()
    for i, (tv, ta) in enumerate(zip(sched_v.timesteps, sched_a.timesteps)):
        override = replay_inputs(i) if replay_inputs is not None else None
        if override is not None:
            # Diagnostic only. Keep the reference layout, clocks and update
            # rule, but start each evaluation from the corresponding Rust state.
            txt, positions, video, audio = (
                torch.from_numpy(values).view_as(tensor)
                for values, tensor in zip(override, (txt, positions, video, audio), strict=True)
            )
        t, indices = MiniMaxH3SetTimestepsStep.build_row_timesteps(
            vi,
            ai,
            nv_cond,
            na_cond,
            ti.numel(),
            0.25 if args.prefix else float(tv),
            0.75 if args.prefix else float(ta),
            max(float(tv), 0.999),
            1.0,
        )
        try:
            pred = net(video[None], audio[None], txt, t, indices, tags, positions, vi, ai, ti)
        except PrefixComplete:
            config = {key: getattr(args, key) for key in ("width", "height", "frames", "seed")}
            (out / "prefix.json").write_text(json.dumps(config, indent=2) + "\n")
            break
        video[nv_cond:] = sched_v.step(pred.sample[0, nv_cond:], tv, video[nv_cond:]).prev_sample
        audio[na_cond:] = sched_a.step(pred.audio_sample[0, na_cond:], ta, audio[na_cond:]).prev_sample
        write(out, f"latents.video.{i}", video)
        write(out, f"latents.audio.{i}", audio)
    print({"wall_s": time.perf_counter() - start, "blocks_s": times["blocks_s"]})


def complete(checkpoint, args):
    """Time the entire reference including loading individual weights and writing fixtures."""
    from PIL import Image
    from transformers import Qwen3VLConfig

    from . import components, conditioning

    start = time.perf_counter()
    config = Qwen3VLConfig.from_pretrained(checkpoint.root / "FL2VA/text_encoder")
    mixed = args.reference == "mixed"
    images = 2 if args.reference == "both" else int(args.reference in ("image", "first", "last"))
    keyframes = []
    for path in args.keyframe:
        with Image.open(path) as picture:
            if picture.size != (args.width, args.height):
                raise ValueError(f"expected a {args.width}x{args.height} keyframe, got {picture.size}")
            keyframes.append(picture.convert("RGB"))
    if images or mixed:
        conditioning.vision(
            checkpoint,
            args.out,
            config.vision_config,
            images,
            mixed,
            vision_fp64=args.vision_fp64,
            resize_test=args.resize_test,
            keyframes=keyframes,
        )
    # Identify the PNG inputs before the potentially long denoising loop.
    # The features and generated media are compared by numerical tolerances.
    keyframe_hashes = [
        hashlib.sha256((args.out / name).read_bytes()).hexdigest()
        for name in ("reference.png", "last.png")[: len(keyframes)]
    ]
    conditioning.text(checkpoint, args.out, config, args.prompt, 0, 50, images, mixed)
    encoded = time.perf_counter()
    run(checkpoint, args)
    denoised = time.perf_counter()
    components.decode_joint(checkpoint, args.out, args.steps, args.frames, args.height, args.width)
    end = time.perf_counter()
    timings = {
        "conditioning_s": encoded - start,
        "joint_s": denoised - encoded,
        "decode_s": end - denoised,
        "total_s": end - start,
    }
    case = {
        k: getattr(args, k)
        for k in ("variant", "format", "reference", "frames", "width", "height", "steps", "seed")
    }
    for key in ("flow_shift", "audio_flow_shift"):
        if hasattr(args, key):
            case[key] = getattr(args, key)
    if args.vision_fp64:
        case["vision_fp64"] = True
    if args.resize_test:
        case["resize_test"] = True
    if keyframe_hashes:
        case["keyframe_sha256"] = keyframe_hashes
    (args.out / "case.json").write_text(json.dumps(case, indent=2) + "\n")
    (args.out / "timing.json").write_text(json.dumps(timings, indent=2) + "\n")
    print(timings)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--text", type=Path)
    parser.add_argument("--prompt", help="exact prompt for --end-to-end, defaults to 'A cat'")
    parser.add_argument("--format", default="q8_0")
    parser.add_argument("--variant", default="fl2va", choices=["fl2va", "ref2va"])
    parser.add_argument("--reference", choices=["first", "last", "both", "image", "mixed"])
    parser.add_argument(
        "--keyframe",
        type=Path,
        action="append",
        default=[],
        help="canvas-sized FL2VA still, in anchor order",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--frames", type=int, default=22)
    parser.add_argument("--height", type=int, default=32)
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--flow-shift", type=float, default=argparse.SUPPRESS)
    parser.add_argument("--audio-flow-shift", type=float, default=argparse.SUPPRESS)
    parser.add_argument("--prefix", action="store_true")
    parser.add_argument("--end-to-end", action="store_true", help="include the conditioner and both VAEs")
    parser.add_argument(
        "--vision-fp64",
        action="store_true",
        help="sensitivity experiment only, run the vision encoder in FP64",
    )
    parser.add_argument(
        "--resize-test",
        action="store_true",
        help="use an 83 by 47 nonuniform first frame or reference image",
    )
    args = parser.parse_args()
    if not 2 <= args.steps <= 1000:
        parser.error("expected 2 to 1000 sigma points")
    for key in ("flow_shift", "audio_flow_shift"):
        if hasattr(args, key):
            if not args.end_to_end:
                parser.error("custom flow shifts require --end-to-end")
            try:
                schedule(args.steps, getattr(args, key))
            except (ValueError, OverflowError, RuntimeError) as exc:
                parser.error(f"--{key.replace('_', '-')}: {exc}")
    if args.prompt is not None and (not args.end_to_end or not args.prompt.strip()):
        parser.error("--prompt needs --end-to-end and a nonempty input")
    args.prompt = args.prompt or "A cat"
    if args.resize_test and not (args.end_to_end and args.reference in ("first", "image")):
        parser.error("--resize-test requires --end-to-end and --reference first or image")
    if args.vision_fp64 and not (args.end_to_end and args.reference):
        parser.error("--vision-fp64 needs --end-to-end and a visual --reference")
    if args.end_to_end and (args.prefix or args.text):
        parser.error("--end-to-end computes its own conditioning and runs all blocks")
    if args.frames < 22 or (args.frames - 5) % 17:
        parser.error("expected 17*n + 5 frames, n >= 1")
    if any(x < 32 or x % 32 for x in (args.width, args.height)):
        parser.error("dimensions must be positive multiples of 32")
    if args.keyframe:
        count = {"first": 1, "last": 1, "both": 2}.get(args.reference)
        if not args.end_to_end or args.resize_test or len(args.keyframe) != count:
            parser.error("provide one --keyframe per FL2VA anchor with --end-to-end and no --resize-test")
        if args.out.exists() and (not args.out.is_dir() or any(args.out.iterdir())):
            parser.error("use a fresh output directory for custom keyframes")
    elif args.reference in ("first", "last", "both") and (args.width, args.height) != (32, 32):
        parser.error("the built-in keyframe fixtures use a 32 x 32 canvas")
    if args.prefix and args.reference:
        parser.error("--prefix uses the text-only diagnostic")
    if not args.prefix and (args.variant == "ref2va") != (args.reference in ("image", "mixed")):
        parser.error("the Ref2VA full reference case requires --reference image or mixed")
    if args.reference == "mixed" and (args.frames, args.height, args.width) != (39, 64, 32):
        parser.error("use --frames 39 --height 64 --width 32 for the fixed mixed case")
    torch.set_num_threads(8)
    args.out.mkdir(parents=True, exist_ok=True)
    checkpoint = Checkpoint(args.model_dir, args.format, args.variant)
    if args.end_to_end:
        complete(checkpoint, args)
    else:
        run(checkpoint, args)


if __name__ == "__main__":
    main()
