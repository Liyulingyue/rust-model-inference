"""Run the pinned OpenBMB generator in F32 on original or gguf-py decoded weights."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
import subprocess
import sys
from tempfile import NamedTemporaryFile
from time import perf_counter
from types import ModuleType
from unittest.mock import patch

import gguf
import numpy as np
from safetensors import safe_open
import torch
from transformers import LlamaTokenizerFast

from codec_reference import UPSTREAM
from fixtures import CASES, DEFAULTS, TOKENIZER_CASES, write_inputs


def official(upstream):
    def git(*args):
        return subprocess.check_output(["git", "-C", upstream, *args], text=True).strip()
    if git("rev-parse", "HEAD") != UPSTREAM or git("status", "--porcelain", "--", "src"):
        raise ValueError(f"Expected a clean OpenBMB/VoxCPM checkout at {UPSTREAM}")
    # Import only v2. Package initializers eagerly import v1 and its torchaudio dependency.
    for name in ["voxcpm", "voxcpm.model"]:
        mod = sys.modules[name] = ModuleType(name)
        mod.__path__ = [str(upstream / "src" / name.replace(".", "/"))]
    from voxcpm.model import voxcpm2
    return voxcpm2


def weights(root, gguf_file):
    if gguf_file is None:
        with safe_open(root / "model.safetensors", framework="pt", device="cpu") as source:
            for name in source.keys():
                yield name, source.get_tensor(name).float()
    else:
        for tensor in gguf.GGUFReader(gguf_file).tensors:
            if not tensor.name.startswith("audio_vae."):
                data = gguf.dequantize(tensor.data, tensor.tensor_type)
                yield tensor.name, torch.from_numpy(np.asarray(data).reshape(tuple(tensor.shape[::-1])))


def load(args, module, tokenizer):
    config = module.VoxCPMConfig.model_validate_json((args.checkpoint / "config.json").read_text())
    config.dtype = "float32"
    vae = module.AudioVAEV2(config=config.audio_vae_config)
    checkpoint = torch.load(args.checkpoint / "audiovae.pth", map_location="cpu", weights_only=True, mmap=True)
    vae.load_state_dict(checkpoint.get("state_dict", checkpoint), strict=True)
    # Skip random initialization of 2B parameters. Every parameter is checked and
    # overwritten below, one at a time, to keep peak RSS near the weight size.
    with patch.object(torch.nn.Linear, "reset_parameters", lambda self: None), \
            patch.object(torch.nn.Embedding, "reset_parameters", lambda self: None):
        model = module.VoxCPM2Model(config, tokenizer, vae, device="cpu").eval()
    expected = {k: p for k, p in model.state_dict(keep_vars=True).items() if not k.startswith("audio_vae.")}
    # A complete F32 model plus the quantized source can force repeated swap
    # on small hosts. Allow the OS to reclaim pages of the decoded matrices.
    # The official modules still see ordinary contiguous F32 parameters.
    # Map just the base LM feed-forward stack. Keep the frequently reused
    # diffusion layers in memory across all Euler evaluations.
    mapped = None
    mapped_names = {k for k in expected if k.startswith("base_lm.layers.") and ".mlp." in k}
    if args.mmap_lm:
        size = sum(expected[k].numel() for k in mapped_names)
        with NamedTemporaryFile() as scratch:
            mapped = torch.from_file(scratch.name, shared=True, size=size, dtype=torch.float32)
    offset = 0
    for name, src in weights(args.checkpoint, args.gguf):
        dst = expected.pop(name)
        if dst.shape != src.shape or src.dtype != torch.float32:
            raise ValueError(f"{name}: expected {dst.shape} F32, got {src.shape} {src.dtype}")
        if mapped is not None and name in mapped_names:
            dst.set_(mapped[offset:offset + dst.numel()].view_as(dst))
            offset += dst.numel()
        dst.copy_(src)
    if expected:
        raise ValueError(f"Uninitialized weights: {list(expected)}")
    return model


def capture(model, request, inputs, stream, output, *, history=None):
    text = request["input"]
    if "instruction" in request:
        text = f'({request["instruction"]}){text}'
    text = re.sub(r"\s+", " ", text)
    trace = defaultdict(list)
    inference = model._inference
    solve = model.feat_decoder.solve_euler

    def record_prefix(ids, text_mask, features, mask, **kwargs):
        trace["prefix"].append(ids.masked_fill(mask.bool(), -1)[0])
        return inference(ids, text_mask, features, mask, **kwargs)

    def record_noise(**kwargs):
        trace["noise"].append(kwargs["x"][0].T.clone())
        return solve(**kwargs)

    def save(name, value):
        trace[name].append(value.detach().clone())

    def prediction(module, inputs, value):
        step = len(trace["latent"])
        save("latent", value[0].T)
        if history is not None:
            # Diagnostic only. Record the official prediction BEFORE feeding
            # the native patch to the next autoregressive step.
            return torch.from_numpy(history[step].T.copy()).unsqueeze(0).to(value)

    hooks = [
        model.lm_to_dit_proj.register_forward_pre_hook(lambda m, x: save("semantic", x[0][0])),
        model.res_to_dit_proj.register_forward_pre_hook(lambda m, x: save("residual", x[0][0])),
        model.feat_decoder.register_forward_hook(prediction),
        model.stop_head.register_forward_hook(lambda m, x, y: save("stop", y[0])),
    ]
    with patch.object(model, "_inference", record_prefix), patch.object(model.feat_decoder, "solve_euler", record_noise):
        start = perf_counter()
        cache = None
        if "reference" in request or "prompt" in request:
            cache = model.build_prompt_cache(
                prompt_text=request.get("prompt_text"),
                prompt_wav_path=str(inputs / request["prompt"]) if "prompt" in request else None,
                reference_wav_path=str(inputs / request["reference"]) if "reference" in request else None,
            )
        result = model._generate_with_prompt_cache(
            text, cache, max_len=request["max_tokens"], inference_timesteps=request["steps"],
            cfg_value=request["cfg_scale"], seed=request["seed"], streaming=stream, retry_badcase=not stream,
        )
        waveform = torch.cat([pcm.flatten() for pcm, _, _ in result])
        seconds = perf_counter() - start
    for hook in hooks:
        hook.remove()
    arrays = {name: torch.stack(values).numpy() for name, values in trace.items()}
    if history is not None:
        # Never export the substituted audio as an end-to-end reference.
        return arrays
    np.savez(output, waveform=waveform.numpy(), **arrays)
    return {"seconds": seconds, "samples": waveform.numel(), "prefix": arrays["prefix"][0].tolist()}


def export_replay(directory, case):
    """Export official plain-text history for the opt-in Rust step test."""
    request = DEFAULTS | CASES[case]
    with np.load(directory / f"{case}.npz") as data:
        report = {"steps": request["steps"], "cfg": request["cfg_scale"],
                  "prefix": data["prefix"][0].tolist(), "stop": data["stop"].tolist()}
        for name in ("noise", "latent"):
            report[name] = data[name].reshape(len(data["stop"]), -1).tolist()
    (directory / f"{case}-replay.json").write_text(json.dumps(report, allow_nan=False) + "\n")


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, default=Path("target/voxcpm-upstream"))
    parser.add_argument("--checkpoint", type=Path, default=Path("models/VoxCPM2"))
    parser.add_argument("--gguf", type=Path)
    parser.add_argument("--mmap-lm", action="store_true", help="use temporary F32 mapping for base LM MLPs")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    module = official(args.upstream)
    tokenizer = LlamaTokenizerFast.from_pretrained(args.checkpoint, local_files_only=True)
    inputs = args.output / "inputs"
    write_inputs(inputs)
    wrapper = module.mask_multichar_chinese_tokens(tokenizer)
    ids = {text: wrapper(text) for text in TOKENIZER_CASES}
    (args.output / "tokens.json").write_text(json.dumps(ids, ensure_ascii=False, indent=2) + "\n")
    start = perf_counter()
    model = load(args, module, tokenizer)
    results = {"upstream": UPSTREAM, "torch": torch.__version__, "threads": args.threads,
               "load_s": perf_counter() - start, "weights": args.gguf.name if args.gguf else "source",
               "mapped_f32": args.mmap_lm}
    for case in args.cases:
        for stream in [False, True]:
            name = case + ("-stream" if stream else "")
            results[name] = capture(model, DEFAULTS | CASES[case], inputs, stream, args.output / f"{name}.npz")
            if not stream and case in ("greeting", "journey"):
                export_replay(args.output, case)
            print(name, results[name], flush=True)
            (args.output / "report.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
