"""Build the released Wan2.2 fixture for the native Motubrain video codec test."""

import argparse
import hashlib
import time
from pathlib import Path

if __package__:
    from .compare import ORACLE_COMMIT, use_official, write
else:
    from compare import ORACLE_COMMIT, use_official, write


RELEASED_SHA256 = {
    "config.json": "d996c340fe9a7df5d7371f76a7d8d6956f6c98256080074d8434fa5eeac11360",
    "diffusion_pytorch_model.safetensors": (
        "62cd18f19438e35b32ac63020e2852f566e9b02f46b6cdbd87972a356e3c6f4b"
    ),
}


def load_encoder(official, vae_path, threads):
    use_official(official)
    for name, expected in RELEASED_SHA256.items():
        with (vae_path / name).open("rb") as file:
            digest = hashlib.file_digest(file, "sha256").hexdigest()
        if digest != expected:
            raise ValueError(f"{name} SHA256 {digest} does not match the pinned Wan2.2 release")

    import torch
    from diffusers import AutoencoderKLWan
    from motubrain2.model.encoders import WanVideoEncoder

    torch.set_num_threads(threads)
    vae = AutoencoderKLWan.from_pretrained(vae_path, torch_dtype=torch.float32, local_files_only=True)
    return WanVideoEncoder(vae, device="cpu", dtype=torch.float32)


def decode_view(encoder, rows, shape):
    import torch
    from diffusers.video_processor import VideoProcessor

    time_count, height, width = shape
    with torch.inference_mode():
        z = rows.reshape(time_count, height, width, 48).permute(3, 0, 1, 2).contiguous()
        z = z / encoder.inv_std + encoder.mean
        result = encoder.vae.decode(z.unsqueeze(0)).sample
        expected = (1, 3, 1 + 4 * (time_count - 1), 16 * height, 16 * width)
        if tuple(result.shape) != expected:
            raise ValueError(f"Expected decoded dimensions {expected}, got {tuple(result.shape)}")
        return VideoProcessor().postprocess_video(result, output_type="pil")[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--official", type=Path, required=True)
    parser.add_argument("--vae", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    started = time.monotonic()
    encoder = load_encoder(args.official, args.vae, args.threads)
    loaded = time.monotonic()

    import diffusers
    import torch

    t = torch.arange(5)[:, None, None]
    y = torch.arange(16)[None, :, None]
    x = torch.arange(32)[None, None, :]
    clip = torch.stack((11 * t + 5 * x + 3 * y, 19 * t + 2 * x + 7 * y,
                        37 * t + 9 * x + 13 * y), dim=1).remainder(256).byte()
    with torch.inference_mode():
        rows = encoder.encode_views([clip], latent_frames=3, observed_frames=2, view_ids=[2])
        encoded = time.monotonic()
        assert rows["video"].shape == (6, 48)
        assert rows["video"].dtype == torch.float32
        assert rows["observed"].tolist() == [True, True, True, True, False, False]
        decode_video = rows["video"].clone()
        decode_video[-2:] = (
            (torch.arange(96, dtype=torch.int32).reshape(2, 48) * 17 % 61 - 30).float() / 32
        )
        frames = decode_view(encoder, decode_video, (3, 1, 2))
        pixels = [list(frame.tobytes()) for frame in frames]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write(args.output, {
        "official_revision": ORACLE_COMMIT,
        "vae_sha256": RELEASED_SHA256,
        "torch": torch.__version__,
        "diffusers": diffusers.__version__,
        "video": rows["video"].tolist(),
        "positions": rows["video_positions"].tolist(),
        "observed": rows["observed"].tolist(),
        "view_ids": rows["view_ids"].tolist(),
        "decode_video": decode_video.tolist(),
        "pixels": pixels,
    })
    print(f"Wan2.2 fixture {args.output} load={loaded - started:.2f}s "
          f"encode={encoded - loaded:.2f}s decode={time.monotonic() - encoded:.2f}s")


if __name__ == "__main__":
    main()
