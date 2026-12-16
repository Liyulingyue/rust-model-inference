"""Run the pinned Iris reference with shared noise and record uncompressed checkpoints."""
import argparse
from contextlib import nullcontext
import json
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image, ImageOps
from safetensors.torch import load_file

COMMIT = "bb5303ebf3b4a85c80ce471a66072f4a7ff41ba9"
WIDTH, HEIGHT, REFERENCE = 64, 32, 32
REFERENCE_SLOTS = ("head", "front", "left", "right", "back")
PROMPT = "A calm walk in an old town.  雨后的街道 &amp; lanterns."
LOCALS = (
    "The camera moves forward.", "镜头慢慢向左转。",
    "Rain starts to fall.", "雨越下越大。",
    "A lantern lights up.", "灯笼亮了。",
    "The street empties.", "街道空了。",
    "A quiet ending.",
)
KEYS = ("W", "IJ", "A", "S", "D", "K", "L", "WA", "WS")


def create_inputs(directory, blocks=2, slots=("head",), reference_size=REFERENCE,
                  first_size=None, width=WIDTH, height=HEIGHT):
    directory.mkdir(parents=True, exist_ok=True)
    if first_size is None:
        first_size = (width, height)
    y, x = np.indices(first_size[::-1])
    frame = np.stack(((19 * x + 3 * y) % 256, (3 * x + 13 * y) % 256, (x + 9 * y) % 256), axis=-1)
    Image.fromarray(frame.astype(np.uint8)).save(directory / "first.png")
    for index, name in enumerate(REFERENCE_SLOTS):
        if name not in slots:
            continue
        y, x = np.indices((REFERENCE, REFERENCE))
        ref = np.stack((((x * 11 + y * 5 + index * 37) % 256), x * 6, y * 7), axis=-1)
        Image.fromarray(ref.astype(np.uint8)).save(directory / f"{name}.png")
    rng = torch.Generator(device="cpu").manual_seed(42)
    shape = (1, 3, 48, height // 16, width // 16)
    steps = 4
    samples = blocks * steps
    noise = torch.stack([torch.randn(shape, generator=rng) for _ in range(samples)]).reshape(blocks, steps, *shape)
    noise.numpy().astype("<f4").tofile(directory / "noise.f32")
    request = dict(prompt=PROMPT, first_frame=str(directory / "first.png"), keys=KEYS[0],
                   references={name: str(directory / f"{name}.png") for name in slots},
                   local_prompt=LOCALS[0],
                   width=width, height=height, blocks=blocks, fps=16, seed=42,
                   reference_size=reference_size,
                   changes=[dict(block=b, keys=KEYS[b], local_prompt=LOCALS[b])
                            for b in range(1, blocks)])
    (directory / "request.json").write_text(json.dumps(request, ensure_ascii=False))
    return noise


class Trace:
    def __init__(self, directory):
        self.directory = directory
        directory.mkdir(parents=True, exist_ok=False)
        self.counts = {}
        self.rows = []

    def __call__(self, name, tensor):
        tensor = tensor.detach().float().cpu().contiguous()
        occurrence = self.counts.get(name, 0)
        self.counts[name] = occurrence + 1
        path = self.directory / f"{name}.{occurrence}.f32"
        tensor.numpy().astype("<f4").tofile(path)
        self.rows.append(dict(name=name, occurrence=occurrence, shape=list(tensor.shape), binary_path=str(path)))

    def tokens(self, name, ids):
        self.rows.append(dict(name=name, token_ids=ids.detach().cpu().tolist()))

    def finish(self):
        with (self.directory / "trace.jsonl").open("w") as stream:
            for row in self.rows:
                stream.write(json.dumps(row) + "\n")


def official_text(root, device, dtype, trace, blocks=2):
    from abot_world.iris.wan.modules.t5 import umt5_xxl
    from abot_world.iris.wan.modules.tokenizers import HuggingfaceTokenizer

    encoder = umt5_xxl(encoder_only=True, device="meta", dtype=dtype).eval()
    checkpoint = root / "models_t5_umt5-xxl-enc-bf16.pth"
    state = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=True)
    encoder.load_state_dict(state, strict=True, assign=True)
    del state
    encoder = encoder.to(device=device, dtype=dtype)
    tokenizer = HuggingfaceTokenizer(str(root / "google/umt5-xxl"), seq_len=512, clean="whitespace")

    def row(prompt, budget, tag):
        ids, mask = tokenizer([prompt], return_mask=True, add_special_tokens=True, max_length=budget)
        nonpad = int(mask.sum())
        trace.tokens(tag, ids[0, :nonpad])
        hidden = encoder(ids[:, :nonpad].to(device), mask[:, :nonpad].to(device))
        return torch.nn.functional.pad(hidden, (0, 0, 0, budget - nonpad))

    global_row = row(PROMPT, 384, "iris.global_ids")
    return [torch.cat((global_row, row(p, 128, "iris.local_ids")), dim=1)
            for p in LOCALS[:blocks]]


def official_images(root, inputs, device, dtype, trace, reference_size=32,
                    width=WIDTH, height=HEIGHT):
    from abot_world.iris.utils.wan_wrapper import WanVAEWrapper

    encoder = WanVAEWrapper(pretrained_path=str(root / "Wan2.2_VAE.pth")).to(device, dtype)

    def latent(path, first=False):
        image = Image.open(path).convert("RGB")
        if first:
            # The released pipeline fits the first frame onto the canvas, so
            # the aspect ratio is kept and the overflow is cropped away.
            image = ImageOps.fit(image, (width, height), method=Image.BICUBIC,
                                 centering=(0.5, 0.5))
        pixels = torch.from_numpy(np.array(image)).permute(2, 0, 1)[None, :, None]
        if first:
            pixels = pixels.to(device=device, dtype=dtype).mul_(2.0 / 255.0).sub_(1.0)
        else:
            pixels = (pixels.float() / 127.5 - 1.0).to(device=device, dtype=dtype)
        return encoder.encode_to_latent(pixels).to(dtype)

    def reference(path):
        # The released pipeline resizes an auxiliary reference to the
        # resolution with a bicubic filter before the encoder sees it.
        image = Image.open(path).convert("RGB").resize(
            (reference_size, reference_size), Image.BICUBIC)
        pixels = torch.from_numpy(np.array(image, dtype=np.float32) / 127.5 - 1.0)
        pixels = pixels.permute(2, 0, 1)[None, :, None]
        pixels = pixels.to(device=device, dtype=dtype)
        return encoder.encode_to_latent(pixels).to(dtype).permute(0, 2, 1, 3, 4)

    first = latent(inputs / "first.png", True)
    trace("iris.first_frame", first[0].permute(1, 0, 2, 3))
    # The five character slots keep the released order, and a slot without an
    # image is masked rather than dropped.
    slots = []
    for name in REFERENCE_SLOTS:
        path = inputs / f"{name}.png"
        if path.exists():
            slots.append(reference(path)[0])
        else:
            slots.append(torch.zeros(48, 1, reference_size // 16, reference_size // 16,
                                     device=device, dtype=dtype))
    refs = torch.stack(slots, dim=0)[None]
    return first, refs


def restore_gguf(state, path):
    # Independent GGUF block decoding, exercised only for alternate DiT storage.
    from gguf import GGUFReader, dequantize

    reader = GGUFReader(path, "r")
    f16_projections = set()
    for tensor in reader.tensors:
        key = tensor.name.removeprefix("iris.")
        original = state[key]
        if tensor.tensor_type.name == "BF16":
            continue
        decoded = dequantize(tensor.data, tensor.tensor_type)
        state[key] = torch.from_numpy(np.array(decoded, copy=True)).reshape(original.shape)
        if tensor.tensor_type.name == "F16" and key.endswith(".weight") and (
            original.ndim == 2 or key == "patch_embedding.weight"
        ):
            f16_projections.add(key.removesuffix(".weight"))
    return f16_projections


def match_f16_inputs(model, projections):
    if not projections:
        raise ValueError("expected F16 linear weights in the DiT GGUF")

    def round_input(_module, inputs):
        values, = inputs
        return (values.to(torch.float16).to(values.dtype),)

    for name in sorted(projections):
        module = model.get_submodule(name)
        # Iris exports the unfused Wan patch convolution as a matrix.
        projection = torch.nn.Conv3d if name == "patch_embedding" else torch.nn.Linear
        if not isinstance(module, projection):
            raise ValueError(f"{name}: expected an F16 {projection.__name__} projection")
        module.register_forward_pre_hook(round_input)


def official_generator(root, device, dtype, gguf, rounded_f16_inputs):
    from abot_world.iris.utils.scheduler import FlowMatchScheduler
    from abot_world.iris.utils.wan_wrapper import WanDiffusionWrapper
    from abot_world.iris.wan.modules import causal_model
    from abot_world.iris.wan.modules.model import rope_params

    config = json.loads((root / "config.json").read_text())
    config.pop("_class_name")
    state = load_file(root / "diffusion_pytorch_model.safetensors", device="cpu")
    f16_projections = restore_gguf(state, gguf) if gguf else set()
    with torch.device("meta"):
        model = causal_model.CausalWanModel(**config)
    model.freqs = torch.cat([rope_params(1024, n) for n in (44, 42, 42)], dim=1)
    model.load_state_dict(state, strict=True, assign=True)
    del state
    model = model.to(device=device, dtype=dtype).eval()
    if rounded_f16_inputs:
        match_f16_inputs(model, f16_projections)

    if dtype == torch.float32:
        def fp32_attention(q, k, v, **kwargs):
            # The released AMD SDPA fallback casts FP32 input to BF16. Keep
            # this run in FP32 so storage conversion is measured independently.
            assert kwargs.get("k_lens") is None
            return torch.nn.functional.scaled_dot_product_attention(
                q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
            ).transpose(1, 2)

        causal_model.attention = fp32_attention

    generator = WanDiffusionWrapper.__new__(WanDiffusionWrapper)
    torch.nn.Module.__init__(generator)
    generator.model_type, generator.uniform_timestep, generator.seq_len = "ci2v", False, None
    generator.model = model
    generator.scheduler = FlowMatchScheduler(shift=5.0, sigma_min=0.0, extra_one_step=True)
    generator.scheduler.set_timesteps(1000, training=True)
    return generator


@torch.inference_mode()
def run(args):
    commit = subprocess.check_output(["git", "-C", args.oracle, "rev-parse", "HEAD"], text=True).strip()
    if commit != COMMIT:
        raise ValueError(f"expected ABot-World oracle {COMMIT}, found {commit}")
    sys.path.insert(0, str(args.oracle))
    from abot_world.iris.pipeline.causal_inference import CausalInferencePipeline
    from abot_world.iris.wan.modules.taehv import TAEHV, StreamingTAEHV

    device = torch.device(args.device)
    dtype = torch.bfloat16 if args.native_bf16 else torch.float32
    trace = Trace(args.output)
    noise = create_inputs(args.inputs, args.blocks, args.slots,
                          args.reference_size,
                          args.first_size,
                          args.width, args.height).to(device=device, dtype=dtype)
    torch.set_num_threads(4)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    started = time.perf_counter()
    texts = official_text(args.weights, device, dtype, trace, args.blocks)
    first, refs = official_images(args.weights, args.inputs, device, dtype, trace,
                                  args.reference_size, args.width, args.height)
    generator = official_generator(args.weights, device, dtype, args.gguf, args.match_f16_inputs)
    pipeline = CausalInferencePipeline.__new__(CausalInferencePipeline)
    torch.nn.Module.__init__(pipeline)
    from omegaconf import OmegaConf
    pipeline.args = OmegaConf.create({"context_noise": 0})
    pipeline.generator = generator
    pipeline.scheduler = generator.scheduler
    pipeline.device, pipeline.torch_dtype = device, dtype
    pipeline.frame_seq_length = args.width * args.height // (32 * 32)
    pipeline.num_transformer_blocks, pipeline.local_attn_size = 30, 21
    pipeline.independent_first_frame, pipeline.pyramid_sample_ratio = True, None
    pipeline.vae = None
    pipeline.conditional_dict = dict(
        first_frame_latents=first, ref_latents=refs,
        # A slot without an image is masked, which is what the runtime
        # expresses with a zero reference token.
        ref_mask=torch.tensor(
            [[float((args.inputs / f"{name}.png").exists()) for name in REFERENCE_SLOTS]],
            device=device),
    )
    pipeline.kv_cache1 = None
    pipeline.denoising_step_list = generator.scheduler.timesteps[[0, 250, 500, 750]]
    pipeline.reset_stream(1, dtype, device)

    def layer_hook(name):
        def hook(_module, _input, output):
            trace(name, output[0])
        return hook

    def action_hook(_module, _input, output):
        # Redundant across frames and evaluated once per key state on the Rust side.
        if transition == 0 and record_action[0]:
            trace("iris.action", output[0, :, 0].flatten(1).T)
            record_action[0] = False

    def flow_hook(_module, _input, kwargs, output):
        if float(kwargs["timestep"][0, 0]) > 0:
            trace("iris.step.input", kwargs["noisy_image_or_video"][0])
            trace("iris.step.flow", output[0][0])

    generator.model.act_control_adapter.register_forward_hook(action_hook)
    generator.register_forward_hook(flow_hook, with_kwargs=True)
    for i in (0, 14, 29):
        generator.model.blocks[i].register_forward_hook(layer_hook(f"iris.dit.layer.{i}"))
    official_noise = generator.scheduler.add_noise
    if args.decoder == "fantasy":
        from abot_world.iris.fantasydecoder.inference import FantasyDecoder

        decoder = FantasyDecoder(str(args.weights / "FantasyDecoder/model.pt")).to(device, dtype).eval()

        def decode(values=None, final=False):
            pixels = decoder.decode_stream(values, final=final)
            return None if pixels is None else pixels.mul(0.5).add(0.5)
    else:
        decoder_dtype = torch.float16 if args.native_bf16 else torch.float32
        decoder = StreamingTAEHV(TAEHV(str(args.weights / "taew2_2.pth")).to(device, decoder_dtype).eval())

        def decode(values=None, final=False):
            return None if values is None else decoder.decode(values.to(decoder_dtype))

    def record_pixels(pixels):
        if pixels is None:
            return 0
        for frame in pixels[0].permute(0, 2, 3, 1):
            trace("iris.rgb", frame)
        return pixels.shape[1]

    for block in range(args.blocks):
        keys = KEYS[block]
        transition = 0
        record_action, record_text = [True], [True]

        def add_noise(clean, _unused, timestep):
            nonlocal transition
            transition += 1
            return official_noise(clean, noise[block, transition].flatten(0, 1), timestep)

        def record_embedded(_module, _input, hidden):
            if record_text[0]:
                trace("iris.dit.text", hidden[0])
                record_text[0] = False

        hook = generator.model.text_embedding.register_forward_hook(record_embedded)
        generator.scheduler.add_noise = add_noise
        trace("iris.text", texts[block][0])
        pipeline.set_prompt_embeddings(texts[block], device)
        if block:
            pipeline.conditional_dict["first_frame_latents"] = None
        pipeline.set_act(dict.fromkeys(keys, True), args.height, args.width, 3, device)
        pipeline.conditional_dict["act_context"] = pipeline.conditional_dict["act_context"].to(dtype)
        # Only the timing barrier at the end of the official block is CUDA-specific.
        barrier = (nullcontext() if device.type == "cuda" else
                   patch.object(torch.cuda, "current_stream", return_value=SimpleNamespace(synchronize=lambda: None)))
        with barrier:
            generated = pipeline.generate_next_block(noise[block, 0])
        trace("iris.block", generated[0, -3:])
        hook.remove()
        print(f"block={block} frames={record_pixels(decode(generated))}", flush=True)
    print(f"flush frames={record_pixels(decode(final=True))}", flush=True)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    trace.finish()
    print(json.dumps({"seconds_wall": time.perf_counter() - started, "dtype": str(dtype),
                      "device": str(device), "frames": trace.counts["iris.rgb"]}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--oracle", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--native-bf16", action="store_true")
    parser.add_argument("--decoder", choices=("tae", "fantasy"), default="tae")
    parser.add_argument("--gguf", type=Path)
    parser.add_argument("--match-f16-inputs", action="store_true",
                        help="round inputs to F16-stored DiT projections before F32 computation")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--slots", default="head",
                        help="comma-separated character slots to populate")
    parser.add_argument("--reference-size", type=int, default=REFERENCE,
                        help="the resolution the character references are resized to")
    parser.add_argument("--first-size", default=None,
                        help="the size of the first frame, as WIDTHxHEIGHT; the "
                             "default matches the canvas")
    parser.add_argument("--width", type=int, default=WIDTH,
                        help="the canvas width; the default canvas is 64 x 32")
    parser.add_argument("--height", type=int, default=HEIGHT,
                        help="the canvas height; the default canvas is 64 x 32")
    parser.add_argument("--blocks", type=int, default=2, choices=range(1, len(KEYS) + 1),
                        help="rollout length; the 21-latent attention window only "
                             "evicts from block 6 on")
    args = parser.parse_args()
    if args.first_size is not None:
        width, _, height = args.first_size.partition("x")
        args.first_size = (int(width), int(height))
    args.slots = tuple(name for name in args.slots.split(",") if name)
    for name in args.slots:
        if name not in REFERENCE_SLOTS:
            parser.error(f"unknown reference slot {name}")
    if args.match_f16_inputs and (args.gguf is None or args.native_bf16):
        parser.error("--match-f16-inputs requires --gguf with F32 computation")
    run(args)


if __name__ == "__main__":
    main()
