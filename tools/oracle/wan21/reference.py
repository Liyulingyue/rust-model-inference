"""Wan2.1 reference using the pinned Wan repository's own model classes.

The default device is the CPU, which is what the recorded reports were
measured with. `--device cuda` runs the same official model classes on
the GPU; the noise is still generated on the CPU with the same seed, so
the two devices start from the same latent.
"""
import argparse
import gc
import importlib.util
import json
import math
import subprocess
import sys
import tempfile
import types
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True  # Keep dynamically imported Oracle files read-only.
REVISION = "9737cba9c1c3c4d04b33fcad41c111989865d315"


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    sys.modules[name] = result
    spec.loader.exec_module(result)
    return result


class Trace:
    def __init__(self, directory):
        self.directory = directory.resolve()
        self.directory.mkdir(parents=True, exist_ok=True)
        self.path = self.directory / "reference.jsonl"

    def write(self, name, value, field=None):
        name = "wan21." + name
        value = torch.as_tensor(value).detach().cpu().contiguous()
        row = {"name": name, "shape": list(value.shape)}
        if field:
            row[field] = value.flatten().tolist()
        else:
            if not torch.isfinite(value).all():
                raise ValueError(f"non-finite reference at {name}")
            path = self.directory / (name + ".f32")
            value.numpy().astype("<f4").tofile(path)
            row["binary_path"] = str(path)
        with self.path.open("a") as handle:
            print(json.dumps(row), file=handle)


class Weights:
    """Map F32 tensors and independently expand other GGUF types one tensor at a time."""
    def __init__(self, args):
        self.scratch = args.output.resolve()
        self.gguf = args.gguf
        self.device = torch.device(args.device)
        if self.gguf:
            from tools.converter.utils.gguf import _read_gguf
            _, self.entries = _read_gguf(self.gguf)

    def place(self, tensor):
        """Move a tensor to the device the run uses.

        The CPU path keeps the tensor where it is: the expanded weights are
        file backed there, and the OS reclaims them when the mapping closes.
        """
        return tensor if self.device.type == "cpu" else tensor.to(self.device)

    def get(self, component, name, state, rows=None):
        if not self.gguf:
            return self.place((state[name] if rows is None else state[name][rows]).float())
        from tools.oracle.thx02.oracle import dequantize
        kind, dims, size, offset = self.entries[f"{component}.{name}"]
        shape = tuple(reversed(dims))
        if kind == 0:
            mapped = np.memmap(self.gguf, dtype="<f4", offset=offset, mode="c", shape=shape)
            return self.place(torch.from_numpy(mapped if rows is None else mapped[rows]))
        raw = np.memmap(self.gguf, dtype=np.uint8, offset=offset, shape=(size,), mode="r")
        if rows is not None:
            raw = raw.reshape(shape[0], -1)[rows].flatten()
            shape = (len(rows), *shape[1:])
        if kind == 3:  # GGML Q4_1 uses fp16 (scale, minimum) and 32 nibbles.
            blocks = raw.reshape(-1, 20)
            factors = blocks[:, :4].copy().view("<f2").astype(np.float32)
            q = blocks[:, 4:]
            codes = np.concatenate((q & 15, q >> 4), axis=1)
            values = factors[:, :1] * codes + factors[:, 1:2]
        else:
            values = dequantize(raw, kind, math.prod(shape))
        values = values.reshape(shape)
        if component == "dit":
            # File-backed expanded weights remain reclaimable when other workers
            # compete for RAM. The OS removes each file when its mapping closes.
            with tempfile.TemporaryFile(dir=self.scratch) as file:
                values.tofile(file)
                values = np.memmap(file, dtype="<f4", mode="c", shape=shape)
        return self.place(torch.from_numpy(values))

    def fill(self, component, model, state, prefix=""):
        model.load_state_dict({
            k: self.get(component, prefix + k, state).reshape(v.shape)
            for k, v in model.state_dict().items()
        }, assign=True)


def text_stage(args, weights, trace):
    mod_dir = args.official / "wan/modules"
    tok = module("wan_cpu.tokenizers", mod_dir / "tokenizers.py")
    with patch.object(torch.cuda, "current_device", return_value=args.device):
        t5 = module("wan_cpu.t5", mod_dir / "t5.py")
    tokenizer = tok.HuggingfaceTokenizer(str(args.model_dir / "google/umt5-xxl"),
                                         seq_len=512, clean="whitespace", local_files_only=True)
    with torch.device("meta"):
        encoder = t5.umt5_xxl(encoder_only=True, device="meta").eval()
    state = {} if weights.gguf else torch.load(
        args.model_dir / "models_t5_umt5-xxl-enc-bf16.pth", map_location="cpu", mmap=True,
        weights_only=True)
    encoder.to_empty(device=weights.device)
    ids, masks = tokenizer([args.prompt, args.negative], return_mask=True, add_special_tokens=True)
    branches = ["positive", "negative"]
    # Padding keys are masked in each encoder layer and padding queries are discarded.
    # Remove those rows before the official blocks to keep the CPU fixture inexpensive.
    hidden = []
    for branch, tokens, mask in zip(branches, ids, masks):
        tokens = tokens[mask.bool()]
        trace.write("token_ids." + branch, tokens, "token_ids")
        hidden.append(weights.get("text", "token_embedding.weight", state, tokens.tolist())[None])
    for i, block in enumerate(encoder.blocks):
        weights.fill("text", block, state, f"blocks.{i}.")
        hidden = [block(x) for x in hidden]
        block.to_empty(device="meta")
        print(f"text block {i} complete", flush=True)
    weights.fill("text", encoder.norm, state, "norm.")
    for branch, x in zip(branches, hidden):
        x = encoder.norm(x)[0]
        trace.write("text." + branch, F.pad(x, (0, 0, 0, 512 - len(x))))


def dit_stage(args, weights, trace):
    def attention(q, k, v, **kwargs):
        # The fixture is a single clip. Self-attention has no padded video
        # tokens and official text cross-attention includes all 512 positions.
        if kwargs.get("k_lens") is not None and not torch.all(kwargs["k_lens"] == k.size(1)):
            raise ValueError("CPU oracle expects an unpadded video")
        return F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        ).transpose(1, 2).contiguous()

    attn = types.ModuleType("wan_cpu.attention")
    attn.flash_attention = attention
    sys.modules[attn.__name__] = attn
    mod = module("wan_cpu.model", args.official / "wan/modules/model.py")
    if args.solver == "unipc":
        sched = module("wan_cpu.unipc", args.official / "wan/utils/fm_solvers_unipc.py")
        solver = sched.FlowUniPCMultistepScheduler(num_train_timesteps=1000, shift=1,
                                                   use_dynamic_shifting=False)
        solver.set_timesteps(args.steps, device=args.device, shift=args.shift)
    else:
        sched = module("wan_cpu.dpm", args.official / "wan/utils/fm_solvers.py")
        solver = sched.FlowDPMSolverMultistepScheduler(num_train_timesteps=1000, shift=1,
                                                       use_dynamic_shifting=False)
        sched.retrieve_timesteps(solver, device="cpu",
                                 sigmas=sched.get_sampling_sigmas(args.steps, args.shift))
    # A full clip starts at the first sigma, even if its rounded timestep
    # occurs again. The scheduler's default index lookup is for mid-run starts.
    solver.set_begin_index(0)
    trace.write("timesteps", solver.timesteps, "usize_values")
    trace.write("sigmas", solver.sigmas)
    with torch.device("meta"):
        model = mod.WanModel(dim=1536, ffn_dim=8960, num_heads=12, num_layers=30).eval()
    model.to_empty(device=weights.device)
    state = {} if weights.gguf else load_file(args.model_dir / "diffusion_pytorch_model.safetensors")
    weights.fill("dit", model, state)
    del state
    model.freqs = weights.place(
        torch.cat([mod.rope_params(1024, dim) for dim in (44, 42, 42)], dim=1))
    shape = (16, (args.frames - 1) // 4 + 1, args.height // 8, args.width // 8)
    if args.noise:
        x = torch.from_numpy(np.fromfile(args.noise, dtype="<f4").reshape(shape))
    else:
        # The noise is generated on the CPU with the same seed on every
        # device, so the CPU and the GPU runs start from the same latent.
        x = torch.randn(shape, generator=torch.Generator().manual_seed(args.seed))
    x = weights.place(x)
    trace.write("noise", x)
    contexts = [weights.place(torch.from_numpy(
        np.fromfile(trace.directory / f"wan21.text.{branch}.f32", dtype="<f4").reshape(512, 4096)))
        for branch in ("positive", "negative")]
    for step, t in enumerate(solver.timesteps):
        prefix = f"dit_s{step}_t{int(t)}"
        flows = []
        for branch, context in zip(("cond", "uncond"), contexts):
            handles = []
            if branch == "cond":
                handles.append(model.patch_embedding.register_forward_hook(
                    lambda m, a, y: trace.write(prefix + "_patch", y.flatten(2).transpose(1, 2)[0])))
            for i in (0, 29):
                handles.append(model.blocks[i].register_forward_hook(
                    lambda m, a, y, i=i: trace.write(f"{prefix}_{branch}_block{i}", y[0])))
            flow, = model([x], t[None], [context], math.prod(shape[1:]) // 4)
            trace.write(f"{prefix}_{branch}_flow", flow)
            flows.append(flow)
            for h in handles:
                h.remove()
        guided = flows[1] + args.guidance * (flows[0] - flows[1])
        trace.write(f"flow.{step}", guided)
        x = solver.step(guided[None], t, x[None], return_dict=False)[0][0]
        trace.write(f"latent.{step}", x)
        print(f"step {step} at timestep {t.item()} complete", flush=True)


def vae_stage(args, weights, trace):
    mod = module("wan_cpu.vae", args.official / "wan/modules/vae.py")
    if weights.gguf:
        # WanVAE supplies the published latent mean and scale. Its encoder
        # is unused during decoding and is absent from the inference bundle.
        def decoder_from_gguf(**kwargs):
            with torch.device("meta"):
                net = mod.WanVAE_(dim=96, z_dim=16, dim_mult=[1, 2, 4, 4],
                                  num_res_blocks=2, temperal_downsample=[False, True, True])
            # clear_cache() counts encoder convolutions even while decoding.
            net.encoder = torch.nn.Identity()
            del net.conv1
            weights.fill("vae", net, {})
            return net
        with patch.object(mod, "_video_vae", decoder_from_gguf):
            vae = mod.WanVAE(device=args.device)
    else:
        vae = mod.WanVAE(vae_pth=args.model_dir / "Wan2.1_VAE.pth", device=args.device)
    vae.model.float()
    shape = (16, (args.frames - 1) // 4 + 1, args.height // 8, args.width // 8)
    latent = np.fromfile(trace.directory / f"wan21.latent.{args.steps-1}.f32",
                         dtype="<f4").reshape(shape)
    decoded, = vae.decode([weights.place(torch.from_numpy(latent))])
    trace.write("decoded", decoded)
    rgb = ((decoded.permute(1, 2, 3, 0) + 1) * 127.5).to(torch.uint8).cpu().contiguous().numpy()
    rgb.tofile(trace.directory / "reference.rgb")
    import imageio_ffmpeg

    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-loglevel", "error", "-y", "-f",
                    "rawvideo", "-pix_fmt", "rgb24", "-video_size", f"{args.width}x{args.height}",
                    "-r", str(args.fps), "-i", "-", "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    "-movflags", "+faststart", str(trace.directory / "reference.mp4")],
                   input=rgb.tobytes(), check=True)


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--official", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gguf", type=Path)
    parser.add_argument("--noise", type=Path)
    parser.add_argument("--prompt", default="A red kite in the wind.")
    parser.add_argument("--negative", default="blur")
    parser.add_argument("--width", type=int, default=16)
    parser.add_argument("--height", type=int, default=16)
    parser.add_argument("--frames", type=int, default=5)
    parser.add_argument("--fps", type=int, default=16)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--shift", type=float, default=5.)
    parser.add_argument("--guidance", type=float, default=5.)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--solver", choices=["unipc", "dpm++"], default="unipc")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", default="cpu",
                        help="cpu (the recorded reports) or cuda (the same classes on the GPU)")
    parser.add_argument("--stage", choices=["all", "text", "dit", "vae"], default="all")
    return parser.parse_args()


def main():
    args = arguments()
    revision = subprocess.check_output(
        ["git", "-C", args.official, "rev-parse", "HEAD"], text=True
    ).strip()
    if revision != REVISION:
        raise ValueError(f"official checkout is {revision}, expected {REVISION}")
    subprocess.run(["git", "-C", args.official, "diff", "--quiet", "HEAD", "--",
                    "wan/modules", "wan/utils/fm_solvers.py", "wan/utils/fm_solvers_unipc.py"],
                   check=True)
    if min(args.width, args.height, args.frames, args.steps, args.threads) < 1:
        raise ValueError("width, height, frames, steps and threads must be positive")
    if not 1 <= args.fps <= 60:
        raise ValueError("fps must be in 1..=60")
    if args.width % 16 or args.height % 16 or (args.frames - 1) % 4:
        raise ValueError("Wan requires width and height divisible by 16 and frames equal to 4n+1")
    torch.set_num_threads(args.threads)
    sys.modules["wan_cpu"] = types.ModuleType("wan_cpu")
    weights = Weights(args)
    trace = Trace(args.output)
    if args.stage in ("all", "text"):
        if trace.path.exists():
            raise FileExistsError(f"use a fresh output directory: {trace.path}")
        text_stage(args, weights, trace)
        gc.collect()
    if args.stage in ("all", "dit"):
        dit_stage(args, weights, trace)
        gc.collect()
    if args.stage in ("all", "vae"):
        vae_stage(args, weights, trace)

if __name__ == "__main__":
    with torch.inference_mode():
        main()
