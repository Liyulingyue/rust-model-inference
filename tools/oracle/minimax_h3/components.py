"""Build deterministic component fixtures using the pinned Diffusers modules."""

import argparse
import json
import time
from pathlib import Path

import torch
from safetensors.torch import load_file


from .checkpoint import Checkpoint, read, write


def audio(model, out):
    from diffusers import AutoencoderKLMiniMaxH3Audio

    folder = model / "FL2VA/audio_vae"
    config = json.loads((folder / "config.json").read_text())
    net = AutoencoderKLMiniMaxH3Audio().eval()
    net.load_state_dict(load_file(folder / "model.safetensors"), strict=True)
    std = torch.tensor(config["latents_std"])
    mean = torch.tensor(config["latents_mean"])
    t = torch.arange(2401) / 32000
    x = torch.stack([torch.sin(t * (2 * torch.pi * hz)) * 0.2 for hz in (440, 880)])
    write(out, "audio.input", x)
    start = time.perf_counter()
    encoded = net.encode(x[:, None]).latent_dist.mode().transpose(1, 2)
    normalized = (encoded - mean) / std
    write(out, "audio.encoded", normalized)
    start_decode = time.perf_counter()
    pcm = net.decode((normalized * std + mean).transpose(1, 2)).sample
    end = time.perf_counter()
    write(out, "audio.decoded", pcm.squeeze(1))
    print({"encode_s": start_decode - start, "decode_s": end - start_decode})


def video_model(checkpoint):
    from diffusers import AutoencoderKLMiniMaxH3
    from diffusers.models.autoencoders.autoencoder_kl_minimax_h3 import MiniMaxH3VideoRotaryPosEmbed
    from scripts.convert_minimax_h3_to_diffusers import (
        MINIMAX_H3_VIDEO_VAE_CONFIG,
        convert_video_vae_key,
    )

    config = json.loads((checkpoint.root / "FL2VA/video_vae/config.json").read_text())
    with torch.device("meta"):
        net = AutoencoderKLMiniMaxH3(
            **MINIMAX_H3_VIDEO_VAE_CONFIG,
            latents_mean=config["latents_mean"],
            latents_std=config["latents_std"],
        ).eval()
    state = {}
    raw = checkpoint.load_video()
    while raw:
        k, w = raw.popitem()
        state.update(convert_video_vae_key(k, w, MINIMAX_H3_VIDEO_VAE_CONFIG))
    net.load_state_dict(state, strict=True, assign=True)
    net.decoder.rope = MiniMaxH3VideoRotaryPosEmbed(48)
    return net


MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def decode_pixels(net, z):
    mean = torch.tensor(net.config.latents_mean)
    std = torch.tensor(net.config.latents_std)
    raw = (z * std + mean).permute(0, 4, 1, 2, 3)
    dec = net.decode(raw).sample.permute(0, 2, 3, 4, 1)
    return (dec * torch.tensor(STD) + torch.tensor(MEAN)).clamp(0, 1)


def video(checkpoint, out, *, tiled=False):
    from diffusers.modular_pipelines.minimax_h3.encoders import encode_vae_condition

    net = video_model(checkpoint)
    if tiled:
        # 18 x 18 latents span four overlapping 16 x 16 spatial tiles.
        pixels = (torch.arange(288 * 288 * 3) % 251).view(1, 1, 288, 288, 3).to(torch.uint8)
        start = time.perf_counter()
        encoded = encode_vae_condition(net, pixels.permute(0, 4, 1, 2, 3), MEAN, STD)
        print({"tiles.encoded_s": time.perf_counter() - start})
        write(out, "tiles.encoded", encoded.permute(0, 2, 3, 4, 1))
        z = torch.randn(1, 7, 18, 18, 24, generator=torch.Generator().manual_seed(42))
        write(out, "tiles.input", z)
        start = time.perf_counter()
        decoded = decode_pixels(net, z)
        print({"tiles.decoded_s": time.perf_counter() - start})
        write(out, "tiles.decoded", decoded)
        return
    for t, name in [(1, "video.encoded"), (22, "clip.encoded")]:
        image = (torch.arange(t * 32 * 32 * 3) % 251).view(1, t, 32, 32, 3).to(torch.uint8)
        start = time.perf_counter()
        enc = encode_vae_condition(net, image.permute(0, 4, 1, 2, 3), MEAN, STD)
        elapsed = time.perf_counter() - start
        write(out, name, enc.permute(0, 2, 3, 4, 1))
        print({name + "_s": elapsed})
    for t, name in [(7, "video"), (12, "overlap")]:
        z = torch.randn(1, t, 2, 2, 24, generator=torch.Generator().manual_seed(42))
        write(out, name + ".input", z)
        start = time.perf_counter()
        pixels = decode_pixels(net, z)
        elapsed = time.perf_counter() - start
        write(out, name + ".decoded", pixels)
        print({name + ".decoded_s": elapsed})


def decode_joint(checkpoint, out, steps, frames, height, width):
    from diffusers import AutoencoderKLMiniMaxH3Audio

    t = (frames - 5) // 17 * 5 + 2
    video_rows = read(out, f"latents.video.{steps - 2}")[-(t * (height // 32) * (width // 32) * 96) :]
    z = video_rows.view(1, t, height // 32, width // 32, 24, 2, 2)
    z = z.permute(0, 1, 2, 5, 3, 6, 4).reshape(1, t, height // 16, width // 16, 24)
    net = video_model(checkpoint)
    start = time.perf_counter()
    write(out, "pixels", decode_pixels(net, z))
    print({"video_s": time.perf_counter() - start})
    del net
    folder = checkpoint.root / "FL2VA/audio_vae"
    config = json.loads((folder / "config.json").read_text())
    net = AutoencoderKLMiniMaxH3Audio().eval()
    net.load_state_dict(load_file(folder / "model.safetensors"), strict=True)
    na = round(frames / 24 * 40)
    audio_rows = read(out, f"latents.audio.{steps - 2}")[-(na * 64) :].view(2, na, 32)
    raw = audio_rows * torch.tensor(config["latents_std"]) + torch.tensor(config["latents_mean"])
    start = time.perf_counter()
    pcm = net.decode(raw.transpose(1, 2)).sample.squeeze(1).transpose(0, 1)
    write(out, "pcm", pcm)
    print({"audio_s": time.perf_counter() - start})


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--component", choices=["audio", "video", "tiles", "decode"], required=True)
    parser.add_argument("--format", default="q8_0")
    parser.add_argument("--frames", type=int, default=22)
    parser.add_argument("--height", type=int, default=32)
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--steps", type=int, default=2)
    args = parser.parse_args()
    torch.set_num_threads(8)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.component == "audio":
        audio(args.model_dir, args.out)
    elif args.component in ("video", "tiles"):
        video(Checkpoint(args.model_dir, args.format), args.out, tiled=args.component == "tiles")
    else:
        decode_joint(
            Checkpoint(args.model_dir, args.format),
            args.out,
            args.steps,
            args.frames,
            args.height,
            args.width,
        )


if __name__ == "__main__":
    main()
