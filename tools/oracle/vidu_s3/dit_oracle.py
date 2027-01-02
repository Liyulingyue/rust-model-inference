#!/usr/bin/env python3
"""Independent PyTorch oracle for the Vidu-S3-VTuber dense DiT.

Reads the released EntroPack INT8 checkpoint directly (no DiffSynth import),
dequantizes the convrot-rotated weights in F32 and runs the head forward with
the same fixed input as the ignored Rust trace test.
"""

import argparse
import json
import math
import os
import struct
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

HIDDEN = 4096
HEADS = 32
HEAD_DIM = 128
LAYERS = 24
FFN = 10880
VIDEO_CHANNELS = 48
TEXT_DIM = 3584
AUDIO_CHANNELS = 64 + 768
RMS_EPS = 1e-6
ROPE_INTERPOLATE = 8.333333333333334

_SEED = np.array(
    [
        [1.0, 1.0, 1.0, -1.0],
        [1.0, 1.0, -1.0, 1.0],
        [1.0, -1.0, 1.0, 1.0],
        [-1.0, 1.0, 1.0, 1.0],
    ],
    dtype=np.float32,
)


def is_group(value: int) -> bool:
    return value >= 4 and (value & (value - 1)) == 0 and (value.bit_length() - 1) % 2 == 0


def choose_group(features: int, requested: int = 256) -> int:
    group = requested
    while group >= 4 and features % group:
        group //= 4
    assert group >= 4 and features % group == 0, (features, requested)
    return group


def dense_convrot(group: int) -> np.ndarray:
    matrix = np.array([[1.0]], dtype=np.float32)
    while matrix.shape[0] < group:
        matrix = np.kron(matrix, _SEED)
    return matrix / math.sqrt(group)


_MATRICES: dict[int, torch.Tensor] = {}


def convrot_matrix(group: int) -> torch.Tensor:
    matrix = _MATRICES.get(group)
    if matrix is None:
        matrix = torch.from_numpy(dense_convrot(group).astype(np.float32))
        _MATRICES[group] = matrix
    return matrix


def rotate_activation(x: torch.Tensor, group: int) -> torch.Tensor:
    features = x.shape[-1]
    assert features % group == 0
    grouped = x.reshape(-1, features // group, group)
    return torch.matmul(grouped, convrot_matrix(group)).reshape(x.shape)


class QuantizedCheckpoint:
    def __init__(self, path: Path):
        self.path = path
        with open(path, "rb") as handle:
            header_len = struct.unpack("<Q", handle.read(8))[0]
            self.header = json.loads(handle.read(header_len))
            self.data_start = 8 + header_len
        self._torch = safe_open(str(path), framework="pt")
        self._cache: dict[str, torch.Tensor] = {}

    def tensor(self, name: str) -> torch.Tensor:
        if name not in self._cache:
            self._cache[name] = self._torch.get_tensor(name)
        return self._cache[name]

    def raw_int8(self, name: str) -> tuple[torch.Tensor, torch.Tensor]:
        state = self._torch.get_tensor(name).contiguous()
        raw = state.numpy().tobytes()
        header_len = struct.unpack("<Q", raw[:8])[0]
        header = json.loads(raw[8 : 8 + header_len])
        assert header["compress_method"] == "raw"
        assert header["dtype"] == "int8"
        assert header["buffer_names"] == ["data"]
        rows, columns = header["buffer_shapes"][0]
        offset = (8 + header_len + 15) & ~15
        codes = np.frombuffer(raw, dtype=np.int8, count=rows * columns, offset=offset)
        weight_name = name[: -len(".entropack_quant_state")]
        scale = self.tensor(weight_name + "_quant_scale").float()
        assert scale.shape == (rows,)
        return torch.from_numpy(codes.reshape(rows, columns).copy()), scale


class Oracle:
    def __init__(self, directory: Path, q8_activation: bool = False):
        self.ckpt = QuantizedCheckpoint(directory / "dit_int8.safetensors")
        self.q8_activation = q8_activation

    def linear(
        self,
        x: torch.Tensor,
        name: str,
        bias: str | None = None,
    ) -> torch.Tensor:
        codes, scale = self.ckpt.raw_int8(name + ".weight.entropack_quant_state")
        rows, columns = codes.shape
        group = choose_group(columns)
        if columns % 32 == 0:
            # Rust stores the row scale as Q8_0 F16 and rotates the activation.
            x_rot = rotate_activation(x, group)
            if self.q8_activation:
                flat = x_rot.reshape(-1, columns)
                block_count = columns // 32
                blocks = flat.reshape(-1, block_count, 32)
                amax = blocks.abs().amax(dim=-1)
                block_scale = amax / 127.0
                inverse = torch.where(block_scale > 0, 1.0 / block_scale, torch.zeros_like(block_scale))
                scaled = blocks * inverse.unsqueeze(-1)
                # aarch64 NEON quantizer: clamp to [-127, 127] then round to nearest even.
                quantized = torch.round(scaled.clamp(-127.0, 127.0))
                block_scale_f16 = block_scale.to(torch.float16).float()
                weight_codes = codes.reshape(rows, block_count, 32).to(torch.int32)
                activation_codes = quantized.to(torch.int32)
                dots = torch.einsum("tbc,rbc->trb", activation_codes, weight_codes)
                weight_scale_f16 = scale.to(torch.float16).float()
                block_products = dots.float() * (
                    weight_scale_f16.unsqueeze(0).unsqueeze(-1) * block_scale_f16.unsqueeze(1)
                )
                out = block_products.sum(dim=-1)
            else:
                out = (x_rot @ codes.float().T) * scale.to(torch.float16).float().unsqueeze(0)
        else:
            dense = codes.float() * scale.unsqueeze(1)
            matrix = convrot_matrix(group)
            grouped = dense.reshape(rows, columns // group, group)
            dense = torch.matmul(grouped, matrix).reshape(rows, columns)
            out = x @ dense.T
        if bias is not None:
            out = out + self.ckpt.tensor(bias).float()
        return out

    def norm(self, x: torch.Tensor, weight: torch.Tensor | None = None) -> torch.Tensor:
        scale = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + RMS_EPS)
        out = x * scale
        if weight is not None:
            out = out * weight.float()
        return out

    def head_norm(self, x: torch.Tensor, weight: torch.Tensor | None) -> torch.Tensor:
        return self.norm(x, weight)

    def attention(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        # q: [tq, H, D], k/v: [tk, H, D]
        scale = 1.0 / math.sqrt(HEAD_DIM)
        scores = torch.einsum("thd,shd->hts", q, k) * scale
        weights = torch.softmax(scores, dim=-1)
        return torch.einsum("hts,shd->thd", weights, v)

    def mlp(self, x: torch.Tensor, prefix: str) -> torch.Tensor:
        packed = self.linear(x, f"{prefix}.linear_fc1")
        gate, up = packed.chunk(2, dim=-1)
        return self.linear(F.silu(gate) * up, f"{prefix}.linear_fc2")

    def run_head(self) -> torch.Tensor:
        video = torch.tensor(
            [((i * 17 % 101) - 50) / 50.0 for i in range(VIDEO_CHANNELS)],
            dtype=torch.float32,
        ).reshape(1, VIDEO_CHANNELS)
        caption = torch.tensor(
            [((i * 13 % 97) - 48) / 48.0 for i in range(2 * TEXT_DIM)],
            dtype=torch.float32,
        ).reshape(2, TEXT_DIM)
        audio = torch.tensor(
            [((i * 7 % 89) - 44) / 44.0 for i in range(8 * AUDIO_CHANNELS)],
            dtype=torch.float32,
        ).reshape(8, AUDIO_CHANNELS)

        hidden = self.linear(video, "patch_embed.0", "patch_embed.0.bias")
        hidden = self.norm(hidden, self.ckpt.tensor("patch_embed.1.weight"))
        trace_layers = os.environ.get("VIDU_TRACE_LAYERS") is not None
        if trace_layers:
            print("patch", " ".join(f"{v:.6f}" for v in hidden[0, :4].tolist()))
        caption = self.linear(caption, "c_embed.y_proj", "c_embed.y_proj.bias")
        audio = self.linear(audio, "a_embed.0", "a_embed.0.bias")
        audio = self.norm(audio, self.ckpt.tensor("a_embed.1.weight"))

        x_modulation = self.ckpt.tensor("x_modulation_table").float()
        a_modulation = self.ckpt.tensor("a_modulation_table").float()
        c_modulation = self.ckpt.tensor("c_modulation_table").float()
        final_scale = self.ckpt.tensor("final_scale_table").float()

        audio_rope = temporal_rope(0, 8, HEAD_DIM // 4, ROPE_INTERPOLATE)
        video_rope = video_rope_table([(1, 1, 1)], 0, HEAD_DIM, pinned=False)

        for layer in range(LAYERS):
            prefix = f"vidu_blocks.{layer}"
            attention_prefix = f"{prefix}.self_attention"
            c_mod = c_modulation[layer]
            a_mod = a_modulation[layer]

            caption_norm = self.norm(caption) * c_mod[0]
            audio_norm = self.norm(audio) * a_mod[0]

            c_qkv = self.linear(caption_norm, f"{attention_prefix}.c_qkv").reshape(
                -1, HEADS, 3, HEAD_DIM
            )
            cq, ck, cv = c_qkv.unbind(2)
            cq = self.norm(cq, self.ckpt.tensor(f"{attention_prefix}.c_q_layernorm.weight"))
            ck = self.norm(ck, self.ckpt.tensor(f"{attention_prefix}.c_k_layernorm.weight"))
            caption_out = None
            if layer + 1 < LAYERS:
                attended = self.attention(cq, ck, cv).reshape(-1, HIDDEN)
                caption_out = self.linear(attended, f"{attention_prefix}.c_proj")

            a_qkv = self.linear(audio_norm, f"{attention_prefix}.a_qkv").reshape(
                -1, HEADS, 3, HEAD_DIM
            )
            aq, ak, av = a_qkv.unbind(2)
            aq = self.norm(aq, self.ckpt.tensor(f"{attention_prefix}.a_q_layernorm.weight"))
            ak = self.norm(ak, self.ckpt.tensor(f"{attention_prefix}.a_k_layernorm.weight"))
            aq = apply_rotary(aq, audio_rope)
            ak = apply_rotary(ak, audio_rope)
            audio_keys = torch.cat([ak, ck], dim=0)
            audio_values = torch.cat([av, cv], dim=0)
            attended = self.attention(aq, audio_keys, audio_values).reshape(-1, HIDDEN)
            audio_out = self.linear(attended, f"{attention_prefix}.a_proj")

            if caption_out is not None:
                caption = caption + self.norm(caption_out) * c_mod[1]
                caption = caption + self.norm(
                    self.mlp(self.norm(caption) * c_mod[2], f"{prefix}.c_mlp")
                ) * c_mod[3]
            audio = audio + self.norm(audio_out) * a_mod[1]
            audio = audio + self.norm(
                self.mlp(self.norm(audio) * a_mod[2], f"{prefix}.a_mlp")
            ) * a_mod[3]

            x_scale, x_gate, x_mlp_scale, x_mlp_gate = x_modulation[layer, 0]
            video_norm = self.norm(hidden) * x_scale
            x_qkv = self.linear(video_norm, f"{attention_prefix}.x_qkv").reshape(
                -1, HEADS, 3, HEAD_DIM
            )
            q, k, v = x_qkv.unbind(2)
            q = self.norm(q, self.ckpt.tensor(f"{attention_prefix}.q_layernorm.weight"))
            k = self.norm(k, self.ckpt.tensor(f"{attention_prefix}.k_layernorm.weight"))
            q = apply_rotary(q, video_rope)
            k = apply_rotary(k, video_rope)
            identity = self.ckpt.tensor(f"{attention_prefix}.r_embed.weight").float()[0]
            q = q + identity
            k = k + identity
            video_keys = torch.cat([k, ak, ck], dim=0)
            video_values = torch.cat([v, av, cv], dim=0)
            attended = self.attention(q, video_keys, video_values).reshape(-1, HIDDEN)
            projected = self.linear(attended, f"{attention_prefix}.x_proj")
            hidden = hidden + self.norm(projected) * x_gate
            hidden = hidden + self.norm(
                self.mlp(self.norm(hidden) * x_mlp_scale, f"{prefix}.x_mlp")
            ) * x_mlp_gate
            if trace_layers:
                print(f"layer {layer}", " ".join(f"{v:.6f}" for v in hidden[0, :4].tolist()))

        hidden = self.norm(hidden) * final_scale[0]
        return self.linear(hidden, "final_layer.linear", "final_layer.linear.bias")


class Rotary:
    def __init__(self, cos: torch.Tensor, sin: torch.Tensor, widths: list[int]):
        self.cos = cos
        self.sin = sin
        self.widths = widths


def video_rope_table(
    grids: list[tuple[int, int, int]],
    start: int,
    head_dim: int,
    pinned: bool,
) -> Rotary:
    widths = [head_dim // 4, 3 * head_dim // 8, 3 * head_dim // 8]
    half = head_dim // 2
    cos_rows, sin_rows = [], []
    frame_start = start
    for frames, height, width in grids:
        for frame in range(frames):
            time = 0 if pinned else frame_start + frame
            for y in range(height):
                for x in range(width):
                    positions = [float(time), float(y), float(x)]
                    cos_row, sin_row = [], []
                    for position, axis_width in zip(positions, widths):
                        index = torch.arange(axis_width // 2, dtype=torch.float32)
                        frequency = torch.exp2((-16.0 * index) / float(axis_width))
                        angle = position * frequency
                        cos_row.append(torch.cos(angle))
                        sin_row.append(torch.sin(angle))
                    cos_rows.append(torch.cat(cos_row))
                    sin_rows.append(torch.cat(sin_row))
        frame_start += frames
    return Rotary(torch.stack(cos_rows), torch.stack(sin_rows), widths)


def temporal_rope(start: int, length: int, dim: int, interpolation: float) -> Rotary:
    half = dim // 2
    index = torch.arange(half, dtype=torch.float32)
    frequency = torch.exp2((-16.0 * index) / float(dim))
    tokens = torch.arange(length, dtype=torch.float32)
    position = (tokens + start) * (1.0 / interpolation)
    angle = position.unsqueeze(1) * frequency.unsqueeze(0)
    return Rotary(torch.cos(angle), torch.sin(angle), [dim])


def apply_rotary(x: torch.Tensor, rope: Rotary) -> torch.Tensor:
    out = x.clone()
    tokens = x.shape[0]
    offset = 0
    for width in rope.widths:
        pair_count = width // 2
        cos = rope.cos[:, offset // 2 : offset // 2 + pair_count]
        sin = rope.sin[:, offset // 2 : offset // 2 + pair_count]
        if cos.shape[0] == 1:
            cos = cos.expand(tokens, -1)
            sin = sin.expand(tokens, -1)
        left = out[:, :, offset : offset + pair_count]
        right = out[:, :, offset + pair_count : offset + width]
        new_left = left * cos.unsqueeze(1) - right * sin.unsqueeze(1)
        new_right = right * cos.unsqueeze(1) + left * sin.unsqueeze(1)
        out[:, :, offset : offset + pair_count] = new_left
        out[:, :, offset + pair_count : offset + width] = new_right
        offset += width
    return out


def metrics(actual: np.ndarray, expected: np.ndarray) -> dict:
    diff = actual.astype(np.float64) - expected.astype(np.float64)
    max_abs = float(np.max(np.abs(diff)))
    rmse = float(np.sqrt(np.mean(diff**2)))
    denom = float(np.linalg.norm(expected.astype(np.float64)))
    rel = float(np.linalg.norm(diff) / denom) if denom else float("nan")
    cosine = float(
        np.dot(actual.astype(np.float64), expected.astype(np.float64))
        / (np.linalg.norm(actual.astype(np.float64)) * denom)
    )
    return {
        "max_abs": max_abs,
        "rmse": rmse,
        "rel_rmse": rel,
        "cosine": cosine,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--rust", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--q8-activation", action="store_true")
    args = parser.parse_args()

    torch.set_num_threads(8)
    oracle = Oracle(args.model, q8_activation=args.q8_activation)
    with torch.no_grad():
        output = oracle.run_head().reshape(-1).numpy().astype(np.float32)
    print("oracle", output[:8].tolist())
    if args.out:
        output.astype("<f4").tofile(args.out)
    if args.rust:
        rust = np.fromfile(args.rust, dtype="<f4")
        assert rust.shape == output.shape, (rust.shape, output.shape)
        print(json.dumps({"vs_rust": metrics(output, rust)}, indent=2))


if __name__ == "__main__":
    main()
