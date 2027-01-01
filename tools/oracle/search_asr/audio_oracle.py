#!/usr/bin/env python3
"""Search-ASR audio-tower reference for the Rust parity trace.

The oracle mirrors the Transformers 5.6.2 ``Qwen3OmniMoeAudioEncoder``
forward pass and the Whisper feature extractor used by the Qwen3-Omni
processor.  It reads the original BF16 safetensors shard and applies the
same lossy conversions as the GGUF exporter:

* conv2d / conv_out weights are rounded to F16;
* audio attention / FFN / projector weights stay BF16 (exactly representable
  in F32);
* ``a.position_embd.weight`` uses the exporter's F32 sinusoid table.

The reference deliberately runs in F32 on CPU.  It is not a bit-exact
oracle for the Rust F16 convolution or the 32-layer accumulation order; the
comparison reports max-abs, RMSE and cosine instead.
"""

from __future__ import annotations

import argparse
import math
import sys
import wave
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.converter.search_asr.convert_search_asr import (  # noqa: E402
    ShardedSafetensors,
    sinusoid_position_embedding,
)
from tools.converter.utils.gguf import bf16_to_f32  # noqa: E402

SAMPLE_RATE = 16_000
N_FFT = 400
HOP = 160
MEL_BINS = 128
CHUNK_FRAMES = 100
WINDOW_FRAMES = 800
POSITION_LENGTH = 1500


def read_pcm16_wav(path: Path) -> torch.Tensor:
    with wave.open(str(path), "rb") as source:
        if source.getnchannels() != 1:
            raise ValueError(f"{path}: expected mono WAV")
        if source.getsampwidth() != 2:
            raise ValueError(f"{path}: expected 16-bit PCM")
        if source.getframerate() != SAMPLE_RATE:
            raise ValueError(f"{path}: expected {SAMPLE_RATE} Hz")
        frames = source.readframes(source.getnframes())
    samples = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
    if samples.size == 0 or not np.isfinite(samples).all():
        raise ValueError(f"{path}: empty or non-finite PCM")
    return torch.from_numpy(samples.copy())


def hertz_to_mel(freq: np.ndarray) -> np.ndarray:
    min_log_hertz = 1000.0
    min_log_mel = 15.0
    logstep = 27.0 / np.log(6.4)
    mels = 3.0 * freq / 200.0
    log_region = freq >= min_log_hertz
    mels[log_region] = min_log_mel + np.log(freq[log_region] / min_log_hertz) * logstep
    return mels


def mel_to_hertz(mels: np.ndarray) -> np.ndarray:
    min_log_hertz = 1000.0
    min_log_mel = 15.0
    logstep = np.log(6.4) / 27.0
    freq = 200.0 * mels / 3.0
    log_region = mels >= min_log_mel
    freq[log_region] = min_log_hertz * np.exp(logstep * (mels[log_region] - min_log_mel))
    return freq


def mel_filter_bank() -> np.ndarray:
    num_frequency_bins = N_FFT // 2 + 1
    mel_bounds = hertz_to_mel(np.asarray([0.0, 8000.0]))
    mel_min = mel_bounds[0]
    mel_max = mel_bounds[1]
    mel_freqs = np.linspace(mel_min, mel_max, MEL_BINS + 2)
    filter_freqs = mel_to_hertz(mel_freqs)
    fft_freqs = np.linspace(0, SAMPLE_RATE // 2, num_frequency_bins)
    filter_diff = np.diff(filter_freqs)
    slopes = np.expand_dims(filter_freqs, 0) - np.expand_dims(fft_freqs, 1)
    down_slopes = -slopes[:, :-2] / filter_diff[:-1]
    up_slopes = slopes[:, 2:] / filter_diff[1:]
    filters = np.maximum(np.zeros(1), np.minimum(down_slopes, up_slopes))
    enorm = 2.0 / (filter_freqs[2 : MEL_BINS + 2] - filter_freqs[:MEL_BINS])
    filters *= np.expand_dims(enorm, 0)
    return filters.astype(np.float32)


def log_mel(samples: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    window = torch.hann_window(N_FFT)
    stft = torch.stft(
        samples,
        N_FFT,
        HOP,
        window=window,
        center=True,
        pad_mode="reflect",
        return_complex=True,
    )
    magnitudes = stft[..., :-1].abs() ** 2
    filters = torch.from_numpy(mel_filter_bank())
    mel_spec = filters.T @ magnitudes
    raw = torch.clamp(mel_spec, min=1e-10).log10()
    # The Rust trace stores the pre-clamp log-Mel for diagnostics; the model
    # input is the clamped, normalized tensor.
    clamped = torch.maximum(raw, raw.max() - 8.0)
    normalized = (clamped + 4.0) / 4.0
    return raw, normalized


def split_windows(normalized: torch.Tensor) -> list[tuple[torch.Tensor, int]]:
    frames = normalized.shape[1]
    windows: list[tuple[torch.Tensor, int]] = []
    start = 0
    while start < frames:
        valid = min(WINDOW_FRAMES, frames - start)
        padded = ((valid + CHUNK_FRAMES - 1) // CHUNK_FRAMES) * CHUNK_FRAMES
        values = torch.zeros((MEL_BINS, padded), dtype=torch.float32)
        values[:, :valid] = normalized[:, start : start + valid]
        windows.append((values, valid))
        start += valid
    return windows


def chunk_output_length(frames: int) -> int:
    leave = frames % 100
    feat = (leave - 1) // 2 + 1
    return ((feat - 1) // 2 + 1 - 1) // 2 + 1 + (frames // 100) * 13


def load_bf16(
    shards: ShardedSafetensors,
    name: str,
    shape: tuple[int, ...],
    *,
    f16: bool = False,
) -> torch.Tensor:
    tensor = shards.tensor(name)
    if tensor.shape != shape:
        raise ValueError(f"{name}: expected shape {shape}, got {tensor.shape}")
    values = np.frombuffer(bf16_to_f32(tensor.raw), dtype="<f4").reshape(shape)
    if f16:
        values = values.astype("<f2").astype("<f4")
    return torch.from_numpy(values.copy())


class AudioTower:
    def __init__(self, shards: ShardedSafetensors):
        prefix = "thinker.audio_tower"
        self.hidden = 1280
        self.ffn = 5120
        self.heads = 20
        self.head_dim = self.hidden // self.heads
        self.eps = 1e-5
        self.conv_weights = [
            load_bf16(shards, f"{prefix}.conv2d1.weight", (480, 1, 3, 3), f16=True),
            load_bf16(shards, f"{prefix}.conv2d2.weight", (480, 480, 3, 3), f16=True),
            load_bf16(shards, f"{prefix}.conv2d3.weight", (480, 480, 3, 3), f16=True),
        ]
        self.conv_biases = [
            load_bf16(shards, f"{prefix}.conv2d1.bias", (480,)),
            load_bf16(shards, f"{prefix}.conv2d2.bias", (480,)),
            load_bf16(shards, f"{prefix}.conv2d3.bias", (480,)),
        ]
        self.conv_out = load_bf16(
            shards, f"{prefix}.conv_out.weight", (self.hidden, 480 * 16), f16=True
        )
        self.position = torch.from_numpy(
            sinusoid_position_embedding(channels=self.hidden, length=POSITION_LENGTH)
        )
        self.ln_post = (
            load_bf16(shards, f"{prefix}.ln_post.weight", (self.hidden,)),
            load_bf16(shards, f"{prefix}.ln_post.bias", (self.hidden,)),
        )
        self.proj1 = (
            load_bf16(shards, f"{prefix}.proj1.weight", (self.hidden, self.hidden)),
            load_bf16(shards, f"{prefix}.proj1.bias", (self.hidden,)),
        )
        self.proj2 = (
            load_bf16(shards, f"{prefix}.proj2.weight", (2048, self.hidden)),
            load_bf16(shards, f"{prefix}.proj2.bias", (2048,)),
        )
        self.layers = []
        for layer in range(32):
            source = f"{prefix}.layers.{layer}"
            self.layers.append(
                {
                    "ln1": (
                        load_bf16(shards, f"{source}.self_attn_layer_norm.weight", (self.hidden,)),
                        load_bf16(shards, f"{source}.self_attn_layer_norm.bias", (self.hidden,)),
                    ),
                    "q": (
                        load_bf16(shards, f"{source}.self_attn.q_proj.weight", (self.hidden, self.hidden)),
                        load_bf16(shards, f"{source}.self_attn.q_proj.bias", (self.hidden,)),
                    ),
                    "k": (
                        load_bf16(shards, f"{source}.self_attn.k_proj.weight", (self.hidden, self.hidden)),
                        load_bf16(shards, f"{source}.self_attn.k_proj.bias", (self.hidden,)),
                    ),
                    "v": (
                        load_bf16(shards, f"{source}.self_attn.v_proj.weight", (self.hidden, self.hidden)),
                        load_bf16(shards, f"{source}.self_attn.v_proj.bias", (self.hidden,)),
                    ),
                    "o": (
                        load_bf16(shards, f"{source}.self_attn.out_proj.weight", (self.hidden, self.hidden)),
                        load_bf16(shards, f"{source}.self_attn.out_proj.bias", (self.hidden,)),
                    ),
                    "ln2": (
                        load_bf16(shards, f"{source}.final_layer_norm.weight", (self.hidden,)),
                        load_bf16(shards, f"{source}.final_layer_norm.bias", (self.hidden,)),
                    ),
                    "fc1": (
                        load_bf16(shards, f"{source}.fc1.weight", (self.ffn, self.hidden)),
                        load_bf16(shards, f"{source}.fc1.bias", (self.ffn,)),
                    ),
                    "fc2": (
                        load_bf16(shards, f"{source}.fc2.weight", (self.hidden, self.ffn)),
                        load_bf16(shards, f"{source}.fc2.bias", (self.hidden,)),
                    ),
                }
            )

    def attention(self, hidden: torch.Tensor, layer: dict) -> torch.Tensor:
        rows = hidden.shape[0]
        q = F.linear(hidden, *layer["q"]).view(rows, self.heads, self.head_dim)
        k = F.linear(hidden, *layer["k"]).view(rows, self.heads, self.head_dim)
        v = F.linear(hidden, *layer["v"]).view(rows, self.heads, self.head_dim)
        scores = torch.einsum("thd,shd->hts", q, k) / math.sqrt(self.head_dim)
        probabilities = torch.softmax(scores, dim=-1)
        output = torch.einsum("hts,shd->thd", probabilities, v).reshape(rows, self.hidden)
        return F.linear(output, *layer["o"])

    def encode_window(
        self, values: torch.Tensor, valid_frames: int
    ) -> tuple[list[torch.Tensor], torch.Tensor, torch.Tensor]:
        chunks = values.shape[1] // CHUNK_FRAMES
        if chunks == 0 or values.shape[1] != chunks * CHUNK_FRAMES:
            raise ValueError("window must contain whole 100-frame chunks")
        chunk_valid = [
            min(CHUNK_FRAMES, max(0, valid_frames - chunk * CHUNK_FRAMES))
            for chunk in range(chunks)
        ]
        if any(length == 0 for length in chunk_valid):
            raise ValueError("every chunk must contain at least one valid frame")
        hidden = values.reshape(MEL_BINS, chunks, CHUNK_FRAMES).permute(1, 0, 2).unsqueeze(1)
        hidden = hidden.to(torch.float16).to(torch.float32).contiguous()
        after_conv = []
        for weight, bias in zip(self.conv_weights, self.conv_biases):
            hidden = F.gelu(F.conv2d(hidden, weight, bias, stride=2, padding=1))
        after_conv = [hidden[chunk].clone() for chunk in range(chunks)]
        hidden = hidden.permute(0, 3, 1, 2).reshape(chunks, 13, 480 * 16)
        hidden = F.linear(hidden, self.conv_out)
        hidden = hidden + self.position[:13].unsqueeze(0)
        hidden = torch.cat(
            [
                hidden[chunk, : chunk_output_length(length)]
                for chunk, length in enumerate(chunk_valid)
            ],
            dim=0,
        )
        for layer in self.layers:
            residual = hidden
            normed = F.layer_norm(hidden, (self.hidden,), *layer["ln1"], self.eps)
            hidden = residual + self.attention(normed, layer)
            residual = hidden
            normed = F.layer_norm(hidden, (self.hidden,), *layer["ln2"], self.eps)
            hidden = F.linear(normed, *layer["fc1"])
            hidden = F.gelu(hidden)
            hidden = F.linear(hidden, *layer["fc2"])
            hidden = residual + hidden
        after_transformer = hidden.clone()
        hidden = F.layer_norm(hidden, (self.hidden,), *self.ln_post, self.eps)
        hidden = F.linear(hidden, *self.proj1)
        hidden = F.gelu(hidden)
        projected = F.linear(hidden, *self.proj2)
        return after_conv, after_transformer, projected


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--wav", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    torch.set_num_threads(1)
    torch.set_grad_enabled(False)
    samples = read_pcm16_wav(args.wav)
    raw, normalized = log_mel(samples)
    windows = split_windows(normalized)
    shards = ShardedSafetensors(args.model_dir)
    try:
        tower = AudioTower(shards)
    finally:
        shards.close()

    padded_mel = torch.cat([values for values, _ in windows], dim=1)
    after_conv: list[torch.Tensor] = []
    after_transformer: list[torch.Tensor] = []
    projected: list[torch.Tensor] = []
    for values, valid in windows:
        conv, transformer, projection = tower.encode_window(values, valid)
        after_conv.extend(conv)
        after_transformer.append(transformer)
        projected.append(projection)

    output = {
        "pcm": samples.numpy(),
        "raw_log_mel": raw.numpy(),
        "normalized_mel": normalized.numpy(),
        "padded_mel": padded_mel.numpy(),
        "window_valid_frames": np.asarray([valid for _, valid in windows], dtype=np.int64),
        "window_padded_frames": np.asarray(
            [values.shape[1] for values, _ in windows], dtype=np.int64
        ),
        "after_conv": np.stack([value.numpy() for value in after_conv]),
        "after_transformer": np.concatenate([value.numpy() for value in after_transformer]),
        "projected": np.concatenate([value.numpy() for value in projected]),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, **output)
    print(
        f"wrote {args.out}: {samples.numel()} samples, {raw.shape[1]} mel frames, "
        f"{len(windows)} windows, {len(after_conv)} chunks, "
        f"{output['after_transformer'].shape[0]} tokens"
    )


if __name__ == "__main__":
    main()
