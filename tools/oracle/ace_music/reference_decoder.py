"""The pinned reference for the spectrogram decoder.

The upstream's `backend/pytorch/audio_decoder_model.py` is the EAR_VAE2
spectral decoder (Apache-2.0, revision a0a2f653 of
Eps-Acoustic-Revolution-Lab/EAR_VAE2), with the trained decoder's dimensions
and its 4096-point FFT.  This script transcribes it -- the SnakeBeta
activations, the residual decoder blocks, the bottleneck and the centered
inverse STFT -- so the engine's decoder can be compared against the
reference's waveform:

```sh
python tools/oracle/ace_music/reference_decoder.py \
  --checkpoint models/ACE-Music-V1-Flash --frames 8 --dtype float32 \
  --dump /tmp/waveform.bin
```

The release's bundle stores two things in its own layout, and both are
undone here the way the upstream's `_load_folded` undoes them:

* the SnakeBeta activations are stored **folded** -- the exponential of
  `alpha` and `1 / (beta + eps)` -- so the activation only multiplies;
* the convolution weights are stored **permuted** -- `(out, h, w, in)` for a
  convolution and `(in, h, w, out)` for a transposed one.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open
from torch.nn import functional as F


#: The decoder's seven stream stages: (in multiplier, out multiplier, time
#: and frequency stride, input frequency divisor).
DECODER_SPECS = (
    (8, 8, (2, 2), 256),
    (8, 4, (2, 2), 128),
    (4, 4, (1, 2), 64),
    (4, 4, (1, 2), 32),
    (4, 2, (1, 4), 16),
    (2, 2, (1, 2), 4),
    (2, 1, (1, 2), 2),
)


def snake1d(x: torch.Tensor, alpha: torch.Tensor, inverse_beta: torch.Tensor) -> torch.Tensor:
    """The upstream's folded `SnakeBeta1d`."""
    a = alpha.view(1, -1, 1)
    b = inverse_beta.view(1, -1, 1)
    y = x * a
    torch.sin(y, out=y)
    y.mul_(y).mul_(b).add_(x)
    return y


def snake2d(x: torch.Tensor, alpha: torch.Tensor, inverse_beta: torch.Tensor) -> torch.Tensor:
    """The upstream's folded `SnakeBeta2d`."""
    a = alpha.view(1, 1, 1, -1)
    b = inverse_beta.view(1, 1, 1, -1)
    y = x * a
    torch.sin(y, out=y)
    y.mul_(y).mul_(b).add_(x)
    return y


class Decoder:
    """The upstream's `SpecDecoder`, transcribed."""

    def __init__(self, state: dict, width: int, raw_bins: int) -> None:
        self.state = state
        self.width = width
        self.raw_bins = raw_bins

    def weight(self, name: str, shape: tuple, transposed: bool = False) -> torch.Tensor:
        """One convolution's weight, in torch's layout.

        The bundle stores a convolution's weight as `(out, h, w, in)` and a
        transposed convolution's as `(in, h, w, out)`; torch wants
        `(out, in, h, w)` for both.
        """
        value = self.state[name].float()
        if value.dim() == 4:
            if transposed:
                # (in, h, w, out) -> (out, in, h, w)
                value = value.permute(3, 0, 1, 2)
            else:
                # (out, h, w, in) -> (out, in, h, w)
                value = value.permute(0, 3, 1, 2)
        if value.dim() == 2 and len(shape) == 2:
            # A one-by-one convolution: (out, in) -> (out, in, 1, 1).
            return value.reshape(shape[0], shape[1], 1, 1).contiguous()
        return value.reshape(shape).contiguous()

    def bias(self, name: str) -> torch.Tensor:
        return self.state[name].float()

    def forward(self, embedding: torch.Tensor):
        """The upstream's `SpecDecoder.forward`."""
        state = self.state
        shortcut = F.conv1d(
            embedding,
            self.weight("bottleneck_block.shortcut.weight", (8192, 128, 1)),
            self.bias("bottleneck_block.shortcut.bias"),
        )
        x = snake1d(
            embedding,
            state["bottleneck_block.act.alpha"].float(),
            state["bottleneck_block.act.inverse_beta"].float(),
        )
        x = F.conv1d(
            x,
            self.weight("bottleneck_block.conv1.weight", (8192, 128, 1)),
            self.bias("bottleneck_block.conv1.bias"),
        )
        x = snake2d_1d(
            x,
            state["bottleneck_block.act2.alpha"].float(),
            state["bottleneck_block.act2.inverse_beta"].float(),
        )
        x = F.conv1d(
            x,
            self.weight("bottleneck_block.conv2.weight", (8192, 8192, 1)),
            self.bias("bottleneck_block.conv2.bias"),
        )
        x = x + shortcut

        batch, _, frames = x.shape
        # (B, 64*C0, T) -> (B, 8*C0, T, 8)
        x = x.reshape(batch, 8 * self.width, 8, frames).permute(0, 1, 3, 2)

        x = self.block(
            "pre_split_block",
            x,
            (1, 1),
            (2048, 1024, 3, 3),
            (2048, 2048, 3, 3),
            (2048, 1024),
        )
        left, right = torch.chunk(x, 2, dim=1)
        return self.branch(left), self.branch(right)

    def block(
        self,
        name: str,
        x: torch.Tensor,
        stride,
        conv1_shape: tuple,
        transposed_shape: tuple,
        projection_shape: tuple,
    ) -> torch.Tensor:
        """The upstream's `DecoderBlock.forward`."""
        state = self.state
        alpha = state[f"{name}.act.alpha"].float()
        inverse = state[f"{name}.act.inverse_beta"].float()
        kernel_t = max(3, 2 * stride[0])
        kernel_f = max(3, 2 * stride[1])
        padding = ((kernel_t - stride[0]) // 2, (kernel_f - stride[1]) // 2)

        shortcut = F.conv2d(
            x,
            self.weight(f"{name}.projection.weight", projection_shape),
            self.bias(f"{name}.projection.bias"),
        )
        if stride != (1, 1):
            shortcut = F.interpolate(shortcut, scale_factor=stride, mode="nearest")

        y = snake2d(x, alpha, inverse)
        y = F.conv2d(
            y,
            self.weight(f"{name}.conv1.weight", conv1_shape),
            self.bias(f"{name}.conv1.bias"),
            padding=1,
        )
        y = snake2d(y, alpha, inverse)
        y = F.conv_transpose2d(
            y,
            self.weight(f"{name}.transposed_conv.weight", transposed_shape, transposed=True),
            self.bias(f"{name}.transposed_conv.bias"),
            stride=stride,
            padding=padding,
        )
        if y.shape[2] != shortcut.shape[2] or y.shape[3] != shortcut.shape[3]:
            start_t = (y.shape[2] - shortcut.shape[2]) // 2
            start_f = (y.shape[3] - shortcut.shape[3]) // 2
            y = y[
                :,
                :,
                start_t : start_t + shortcut.shape[2],
                start_f : start_f + shortcut.shape[3],
            ]
        return y + shortcut

    def branch(self, z: torch.Tensor) -> torch.Tensor:
        """The upstream's `SpecDecoder._branch`."""
        for index, (im, om, stride, divisor) in enumerate(DECODER_SPECS):
            name = f"decoder_stream.{index}"
            in_ch = im * self.width
            out_ch = om * self.width
            kernel_t = max(3, 2 * stride[0])
            kernel_f = max(3, 2 * stride[1])
            z = self.block(
                name,
                z,
                stride,
                (out_ch, in_ch, 3, 3),
                (out_ch, out_ch, kernel_t, kernel_f),
                (out_ch, in_ch),
            )
        return F.conv2d(
            z,
            self.weight("output_conv.weight", (2, self.width, 7, 7)),
            self.bias("output_conv.bias"),
            padding=3,
        )


def snake2d_1d(x: torch.Tensor, alpha: torch.Tensor, inverse_beta: torch.Tensor):
    """`SnakeBeta1d` on a 1-D feature map: the channels are the second axis."""
    a = alpha.view(1, -1, 1)
    b = inverse_beta.view(1, -1, 1)
    y = x * a
    torch.sin(y, out=y)
    y.mul_(y).mul_(b).add_(x)
    return y


def load_decoder(checkpoint: Path):
    """Load the release's decoder and return it with its configuration."""
    config = json.loads((checkpoint / "decoder" / "config.json").read_text(encoding="utf-8"))
    with safe_open(
        str(checkpoint / "decoder" / "weights.safetensors"), framework="pt", device="cpu"
    ) as archive:
        state = {name: archive.get_tensor(name) for name in archive.keys()}
    width = config["width"]
    raw_bins = config["fft_size"] // 2
    return Decoder(state, width, raw_bins), config


def istft_center_true(X, n_fft, hop_length, win_length, window, original_length):
    """The upstream's `istft_center_true`, transcribed."""
    pad_right = hop_length // 2
    istft_length = original_length + pad_right
    wav = torch.istft(
        X,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        window=window,
        center=True,
        length=istft_length,
        onesided=True,
    )
    return wav[:, :original_length]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, help="the release directory")
    parser.add_argument("--frames", type=int, default=8, help="the latent's frame count")
    parser.add_argument(
        "--dtype",
        choices=("float32", "float16"),
        default="float32",
        help="the arithmetic the decoder runs in",
    )
    parser.add_argument("--dump", help="write the waveform to this path")
    parser.add_argument("--spectrum-dump", help="write the complex spectrum to this path")
    parser.add_argument("--input-dump", help="write the latent the run used to this path")
    args = parser.parse_args()

    model, config = load_decoder(Path(args.checkpoint))
    dtype = torch.float32 if args.dtype == "float32" else torch.float16

    generator = torch.Generator().manual_seed(1234)
    latent = torch.randn(args.frames, config["latent_channels"], generator=generator)
    if args.input_dump:
        latent.numpy().astype("<f4").tofile(args.input_dump)
        print(f"wrote the latent to {args.input_dump}")

    features = latent.T.unsqueeze(0).to(dtype)
    with torch.no_grad():
        left, right = model.forward(features)
    stereo = torch.cat((left, right), dim=0).float()
    spectrum = torch.complex(stereo[:, 0], stereo[:, 1]).transpose(1, 2)
    spectrum = F.pad(spectrum, (0, 0, 0, 1))
    window = torch.hann_window(config.get("fft_size", 4096))
    waveforms = istft_center_true(
        spectrum,
        config["fft_size"],
        config["hop_size"],
        config["fft_size"],
        window,
        args.frames * config["samples_per_latent"],
    )
    print(f"waveform: {tuple(waveforms.shape)}")
    if args.spectrum_dump:
        import numpy as np
        values = spectrum.detach().cpu().numpy()
        # The complex spectrum's own bytes: the real and the imaginary part
        # of every bin, in that order.
        np.ascontiguousarray(values).view("<f4").tofile(args.spectrum_dump)
        print(f"wrote the spectrum to {args.spectrum_dump}")
    if args.dump:
        waveforms.transpose(0, 1).contiguous().numpy().astype("<f4").tofile(args.dump)
        print(f"wrote the waveform to {args.dump}")


if __name__ == "__main__":
    main()
