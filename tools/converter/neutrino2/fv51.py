"""Decoder for Fermion Research Neutrino-2 FV51MAC1 weight containers."""

from __future__ import annotations

import json
import math
import struct
from pathlib import Path

import numpy as np


NF3 = np.asarray(
    [
        -2.1519456,
        -1.3439093,
        -0.7560053,
        -0.2450942,
        0.2450942,
        0.7560053,
        1.3439093,
        2.1519456,
    ],
    dtype=np.float64,
)
NF4 = np.asarray(
    [
        -2.7325894832611084,
        -2.069017171859741,
        -1.6180464029312134,
        -1.2562311887741089,
        -0.9423404932022095,
        -0.6567590832710266,
        -0.38804829120635986,
        -0.12839500606060028,
        0.12839500606060028,
        0.38804829120635986,
        0.6567590832710266,
        0.9423404932022095,
        1.2562311887741089,
        1.6180464029312134,
        2.069017171859741,
        2.7325894832611084,
    ],
    dtype=np.float64,
)
NF5 = np.asarray(
    [
        -3.2617583,
        -2.692283,
        -2.3189867,
        -2.0300245,
        -1.7885486,
        -1.5775354,
        -1.3876137,
        -1.2130193,
        -1.0499164,
        -0.8955948,
        -0.7480425,
        -0.6057003,
        -0.4673115,
        -0.331824,
        -0.1983227,
        -0.0659805,
        0.0659805,
        0.1983227,
        0.331824,
        0.4673115,
        0.6057003,
        0.7480425,
        0.8955948,
        1.0499164,
        1.2130193,
        1.3876137,
        1.5775354,
        1.7885486,
        2.0300245,
        2.3189867,
        2.692283,
        3.2617583,
    ],
    dtype=np.float64,
)

DTYPES = {
    "<f4": (np.dtype("<f4"), 4),
    "<f2": (np.dtype("<f2"), 2),
    "|u1": (np.dtype("u1"), 1),
    "<u4": (np.dtype("<u4"), 4),
    "|i1": (np.dtype("i1"), 1),
}

TRELLIS_STREAMS = {
    4: (8,),
    5: (8, 2),
    6: (8, 4),
    7: (8, 4, 2),
    8: (16,),
}

ATTN_SHAPES = {
    "q": (3072, 2304, "attn_in"),
    "k": (1024, 2304, "attn_in"),
    "v": (1024, 2304, "attn_in"),
    "o": (2304, 3072, "o_in"),
    "og": (3072, 2304, "attn_in"),
    "rel": (384, 2304, "attn_in"),
}


class FormatError(ValueError):
    """Raised when a container does not match the pinned FV51MAC1 contract."""


def fwht_last(values: np.ndarray) -> np.ndarray:
    """Unnormalized Sylvester-Hadamard transform along the last axis."""
    result = np.asarray(values, dtype=np.float64).copy()
    width = result.shape[-1]
    if width == 0 or width & (width - 1):
        raise ValueError(f"Hadamard width must be a power of two, got {width}")
    step = 1
    while step < width:
        view = result.reshape(*result.shape[:-1], width // (2 * step), 2, step)
        left = view[..., 0, :].copy()
        right = view[..., 1, :]
        view[..., 0, :] = left + right
        view[..., 1, :] = left - right
        step *= 2
    return result / math.sqrt(width)


def rot_inv(values: np.ndarray, signs: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Undo the R51 input rotation along the last axis."""
    arr = np.asarray(values, dtype=np.float64)
    was_1d = arr.ndim == 1
    if was_1d:
        arr = arr[None, :]
    signs = np.asarray(signs, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    blocks = q.shape[0]
    if q.shape != (blocks, blocks) or arr.shape[1] != signs.size:
        raise ValueError("R51 rotation dimensions do not match")
    width = arr.shape[1] // blocks
    if width * blocks != arr.shape[1] or width & (width - 1):
        raise ValueError("R51 Hadamard block width is invalid")
    transformed = fwht_last(arr.reshape(arr.shape[0], blocks, width))
    out = np.einsum("ji,njk->nik", q, transformed).reshape(arr.shape[0], -1)
    out *= signs[None, :]
    return out[0] if was_1d else out


def mix16_bijective(values: np.ndarray) -> np.ndarray:
    mixed = np.asarray(values, dtype=np.uint32) & 0xFFFF
    mixed = ((mixed ^ (mixed >> 8)) * np.uint32(0x88B5)) & 0xFFFF
    mixed = ((mixed ^ (mixed >> 7)) * np.uint32(0xDB2D)) & 0xFFFF
    return (mixed ^ (mixed >> 9)) & 0xFFFF


def expand_trellis_table(lut_i8: np.ndarray, sigma: float = 36.0) -> np.ndarray:
    lut = np.asarray(lut_i8, dtype=np.float64)
    if lut.shape != (1024, 4):
        raise FormatError(f"trellis LUT shape {lut.shape} != (1024, 4)")
    base = lut / float(sigma)
    mixed = mix16_bijective(np.arange(65536, dtype=np.uint32))
    lut_row = mixed & 1023
    signs = (mixed >> 10) & 0xF
    rotation = (mixed >> 14) & 0x3
    table = np.empty((65536, 4), dtype=np.float64)
    for lane in range(4):
        source = (lane + rotation) & 3
        sign = np.where((signs >> lane) & 1, -1.0, 1.0)
        table[:, lane] = base[lut_row, source] * sign
    return table


def unpack_trellis(packed: np.ndarray, rate: int, steps: int = 144) -> np.ndarray:
    if rate not in TRELLIS_STREAMS:
        raise ValueError(f"unsupported trellis rate {rate}")
    arr = np.asarray(packed, dtype=np.uint8)
    was_1d = arr.ndim == 1
    if was_1d:
        arr = arr[None, :]
    expected = steps * rate // 8
    if arr.shape[1] != expected:
        raise ValueError(f"trellis row has {arr.shape[1]} bytes, expected {expected}")
    bits = np.unpackbits(arr, axis=1, bitorder="big").reshape(arr.shape[0], steps, rate)
    weights = np.left_shift(
        np.ones(rate, dtype=np.int32), np.arange(rate - 1, -1, -1, dtype=np.int32)
    )
    symbols = (bits.astype(np.int32) * weights).sum(axis=2, dtype=np.int32)
    result = np.zeros((arr.shape[0], steps), dtype=np.int32)
    shifts = 0
    while shifts * rate < 16:
        result |= np.roll(symbols, shifts, axis=1) << (shifts * rate)
        shifts += 1
    result &= 0xFFFF
    return result[0] if was_1d else result


def untile_trellis_mac(payload: np.ndarray, rows: int, row_tiles: int, rate: int) -> np.ndarray:
    if rows % 32 or rate not in TRELLIS_STREAMS:
        raise ValueError("invalid FV51 trellis tiling shape")
    streams = TRELLIS_STREAMS[rate]
    blocks = np.asarray(payload, dtype=np.uint8).reshape(
        rows // 32, row_tiles, 9, 32 * 2 * rate
    )
    parts = []
    position = 0
    for width in streams:
        segment = blocks[:, :, :, position : position + 32 * width].reshape(
            rows // 32, row_tiles, 9, 32, width
        )
        position += 32 * width
        if width >= 4:
            segment = (
                segment.reshape(rows // 32, row_tiles, 9, 32, width // 4, 4)[..., ::-1]
                .reshape(rows // 32, row_tiles, 9, 32, width)
            )
        else:
            segment = segment[..., ::-1]
        parts.append(segment)
    return np.concatenate(parts, axis=-1).transpose(0, 3, 1, 2, 4).reshape(
        rows, row_tiles, 18 * rate
    )


def untile_scales(raw: np.ndarray, rows: int, groups: int, group: int = 32) -> np.ndarray:
    return (
        np.asarray(raw, dtype=np.float64)
        .reshape(rows // group, groups, group)
        .transpose(0, 2, 1)
        .reshape(rows, groups)
    )


def untile_4bit(payload: np.ndarray, rows: int, cols: int, group: int = 32) -> np.ndarray:
    return (
        np.asarray(payload, dtype=np.uint8)
        .reshape(rows // group, cols // 32, group, 16)
        .transpose(0, 2, 1, 3)
        .reshape(rows, cols // 2)
    )


def decode_4bit_rot(
    payload: np.ndarray, scales: np.ndarray, rows: int, cols: int
) -> np.ndarray:
    packed = untile_4bit(payload, rows, cols)
    scale = untile_scales(scales, rows, cols // 128)
    codes = np.empty((rows, cols), dtype=np.int32)
    codes[:, 0::2] = packed & 0xF
    codes[:, 1::2] = packed >> 4
    return NF4[codes] * np.repeat(scale, 128, axis=1)


def decode_5bit_rot(
    payload: np.ndarray, scales: np.ndarray, rows: int, cols: int
) -> np.ndarray:
    blocks = np.asarray(payload, dtype=np.uint8).reshape(rows // 32, cols // 64, 1280)
    low0 = blocks[:, :, :512].reshape(rows // 32, cols // 64, 32, 16)
    low1 = blocks[:, :, 512:1024].reshape(rows // 32, cols // 64, 32, 16)
    low_bytes = np.concatenate([low0, low1], axis=3)
    low = np.empty((rows // 32, cols // 64, 32, 64), dtype=np.int32)
    low[..., 0::2] = low_bytes & 0xF
    low[..., 1::2] = low_bytes >> 4
    high = np.unpackbits(
        blocks[:, :, 1024:].reshape(rows // 32, cols // 64, 32, 8),
        axis=-1,
        bitorder="little",
    )
    codes = (low | (high.astype(np.int32) << 4)).transpose(0, 2, 1, 3).reshape(rows, cols)
    scale = untile_scales(scales, rows, cols // 64)
    return NF5[codes] * np.repeat(scale, 64, axis=1)


def decode_3bit_rot(
    payload: np.ndarray, scales: np.ndarray, rows: int, cols: int
) -> np.ndarray:
    blocks = np.asarray(payload, dtype=np.uint8).reshape(rows // 32, cols // 128, 1536)
    low0 = blocks[:, :, :512].reshape(rows // 32, cols // 128, 32, 16)
    low1 = blocks[:, :, 512:1024].reshape(rows // 32, cols // 128, 32, 16)
    low_bytes = np.concatenate([low0, low1], axis=3)
    low = np.empty((rows // 32, cols // 128, 32, 128), dtype=np.int32)
    low[..., 0::4] = low_bytes & 3
    low[..., 1::4] = (low_bytes >> 2) & 3
    low[..., 2::4] = (low_bytes >> 4) & 3
    low[..., 3::4] = (low_bytes >> 6) & 3
    high = np.unpackbits(
        blocks[:, :, 1024:].reshape(rows // 32, cols // 128, 32, 16),
        axis=-1,
        bitorder="little",
    )
    codes = (low | (high.astype(np.int32) << 2)).transpose(0, 2, 1, 3).reshape(rows, cols)
    scale = untile_scales(scales, rows, cols // 128)
    return NF3[codes] * np.repeat(scale, 128, axis=1)


def unpack_nbits_rows(raw: np.ndarray, count: int, bits: int) -> np.ndarray:
    arr = np.asarray(raw, dtype=np.uint8)
    if bits == 4:
        codes = np.empty((arr.shape[0], count), dtype=np.int32)
        codes[:, 0::2] = arr & 0xF
        codes[:, 1::2] = arr >> 4
        return codes
    if bits == 3:
        words = (
            arr.reshape(arr.shape[0], count // 8, 3).astype(np.uint32)
            & np.array([0xFF, 0xFF, 0xFF], dtype=np.uint32)
        )
        packed = words[:, :, 0] | (words[:, :, 1] << 8) | (words[:, :, 2] << 16)
        shifts = np.arange(8, dtype=np.uint32) * 3
        return ((packed[:, :, None] >> shifts) & 7).reshape(arr.shape[0], count).astype(
            np.int32
        )
    raise ValueError(f"unsupported packed width {bits}")


class Container:
    """Read-only mmap view of an FV51MAC1 model container."""

    def __init__(self, path: Path):
        self.path = Path(path)
        size = self.path.stat().st_size
        if size < 16:
            raise FormatError(f"{self.path}: file is too short")
        with self.path.open("rb") as source:
            magic = source.read(8)
            if magic != b"FV51MAC1":
                raise FormatError(
                    f"{self.path}: expected FV51MAC1, got {magic!r}; "
                    "download neutrino-2-mac.weights"
                )
            header_len = struct.unpack("<Q", source.read(8))[0]
            if header_len == 0 or header_len > min(size - 16, 64_000_000):
                raise FormatError(f"{self.path}: invalid JSON header length {header_len}")
            raw_header = source.read(header_len)
        try:
            self.header = json.loads(raw_header)
        except ValueError as error:
            raise FormatError(f"{self.path}: invalid JSON header: {error}") from error
        self.entries = {entry["name"]: entry for entry in self.header.get("entries", [])}
        if len(self.entries) != len(self.header.get("entries", [])):
            raise FormatError(f"{self.path}: duplicate tensor names")
        self._validate_layout(size, header_len)
        self._map = np.memmap(self.path, dtype=np.uint8, mode="r", shape=(size,))

    def _validate_layout(self, size: int, header_len: int) -> None:
        entries = self.header.get("entries")
        if not isinstance(entries, list) or not entries:
            raise FormatError("container has no tensor entries")
        previous_end = 16 + header_len
        for entry in entries:
            try:
                name = entry["name"]
                offset = int(entry["offset"])
                length = int(entry["nbytes"])
                dtype = DTYPES[entry["dtype"]]
                shape = tuple(int(dim) for dim in entry["shape"])
            except (KeyError, TypeError, ValueError) as error:
                raise FormatError(f"invalid tensor entry: {entry!r}") from error
            if not name or offset < previous_end or length < 0 or offset + length > size:
                raise FormatError(f"invalid range for tensor {name!r}")
            if math.prod(shape) * dtype[1] != length:
                raise FormatError(f"{name}: byte length does not match shape and dtype")
            previous_end = offset + length
        if previous_end != size:
            raise FormatError("tensor entries do not cover the file through EOF")
        first_offset = int(entries[0]["offset"])
        padding = first_offset - (16 + header_len)
        if padding < 0 or np.any(self._map_bytes(16 + header_len, padding) != 0):
            raise FormatError("container padding before the first tensor is not zero")

    def _map_bytes(self, offset: int, length: int) -> np.ndarray:
        with self.path.open("rb") as source:
            source.seek(offset)
            return np.frombuffer(source.read(length), dtype=np.uint8)

    def raw(self, name: str) -> np.ndarray:
        entry = self.entries[name]
        return self._map[entry["offset"] : entry["offset"] + entry["nbytes"]]

    def slice(self, name: str, offset: int, length: int) -> np.ndarray:
        entry = self.entries[name]
        if offset < 0 or length < 0 or offset + length > entry["nbytes"]:
            raise FormatError(f"{name}: slice [{offset}, {offset + length}) is out of range")
        start = entry["offset"] + offset
        return self._map[start : start + length]

    def blob(self, name: str, shape: tuple[int, ...] | None = None) -> np.ndarray:
        entry = self.entries[name]
        dtype = DTYPES[entry["dtype"]][0]
        expected = tuple(int(dim) for dim in entry["shape"])
        arr = self.raw(name).view(dtype)
        if shape is not None and tuple(shape) != expected:
            raise FormatError(f"{name}: shape {expected} != requested {shape}")
        return arr.reshape(shape or expected)


def decode_attention(container: Container, layer: int, name: str) -> np.ndarray:
    rows, cols, rotation = ATTN_SHAPES[name]
    prefix = f"L{layer:02d}.attn.{name}"
    bits = int(container.header["attn_bits"].get(f"L{layer:02d}.{name}", 4))
    payload = container.raw(prefix + ".pay")
    scales = container.blob(prefix + ".sc")
    if bits == 4:
        rotated = decode_4bit_rot(payload, scales, rows, cols)
    elif bits == 5:
        rotated = decode_5bit_rot(payload, scales, rows, cols)
    else:
        raise FormatError(f"{prefix}: unsupported bit width {bits}")
    plain = rot_inv(
        rotated,
        container.blob(f"L{layer:02d}.sg.{rotation}"),
        container.blob(f"L{layer:02d}.Q.{rotation}"),
    )
    if prefix + ".eora_A" in container.entries:
        left = container.blob(prefix + ".eora_A").astype(np.float64)
        right = container.blob(prefix + ".eora_B").astype(np.float64)
        plain = plain + left @ right
    return np.ascontiguousarray(plain, dtype=np.float32)


def decode_expert(
    container: Container,
    layer: int,
    side: str,
    expert: int,
    codebook: np.ndarray,
    meta: np.ndarray | None = None,
) -> np.ndarray:
    if side not in ("gu", "dn"):
        raise ValueError(f"unknown expert side {side!r}")
    rows = 2304
    row_tiles, cols, rate_column, offset_column = (
        (4, 2304, 0, 2) if side == "gu" else (2, 1152, 1, 3)
    )
    if meta is None:
        meta = container.blob(f"L{layer:02d}.moe.meta", (128, 4))
    rate = int(meta[expert, rate_column])
    offset = int(meta[expert, offset_column])
    length = rows * row_tiles * 18 * rate
    raw = container.slice(f"L{layer:02d}.moe.{side}_pay", offset, length)
    server_order = untile_trellis_mac(raw, rows, row_tiles, rate)
    indices = unpack_trellis(server_order.reshape(rows * row_tiles, 18 * rate), rate)
    rotated = codebook[indices].reshape(rows, cols)
    alpha = container.blob(f"L{layer:02d}.moe.{side}_al").astype(np.float64)[expert]
    rotated *= alpha[:, None]
    plain = rot_inv(
        rotated,
        container.blob(f"L{layer:02d}.sg.{side}"),
        container.blob(f"L{layer:02d}.Q.{side}"),
    )
    return np.ascontiguousarray(plain, dtype=np.float32)


def decode_embedding_rows(
    container: Container,
    token_ids: np.ndarray,
    vocab_codebook: np.ndarray,
) -> np.ndarray:
    tokens = np.asarray(token_ids, dtype=np.int64)
    tier = container.blob("embed.tier_of_tok")[tokens]
    row = container.blob("embed.row_of_tok")[tokens].astype(np.int64)
    signs = container.blob("embed.sg")
    ortho = container.blob("embed.Q")
    result = np.empty((tokens.size, 2304), dtype=np.float64)

    selected = np.flatnonzero(tier == 0)
    if selected.size:
        rows = row[selected]
        payload = container.blob("embed.q4_q")[rows]
        scales = container.blob("embed.q4_sc")[rows].astype(np.float64)
        codes = unpack_nbits_rows(payload, 2304, 4)
        rotated = NF4[codes] * np.repeat(scales, 128, axis=1)
        result[selected] = rot_inv(rotated, signs, ortho)

    selected = np.flatnonzero(tier == 1)
    if selected.size:
        rows = row[selected]
        payload = container.blob("embed.q3_q")[rows]
        scales = container.blob("embed.q3_sc")[rows].astype(np.float64)
        codes = unpack_nbits_rows(payload, 2304, 3)
        rotated = NF3[codes] * np.repeat(scales, 128, axis=1)
        result[selected] = rot_inv(rotated, signs, ortho)

    selected = np.flatnonzero(tier == 2)
    if selected.size:
        rows = row[selected]
        payload = container.blob("embed.tail_p")[rows].reshape(selected.size * 4, 126)
        indices = unpack_trellis(payload, 7)
        alpha = container.blob("embed.tail_al")[rows].astype(np.float64)
        rotated = vocab_codebook[indices].reshape(selected.size, 2304) * alpha[:, None]
        result[selected] = rot_inv(rotated, signs, ortho)

    selected = np.flatnonzero(tier == 3)
    if selected.size:
        rows = row[selected]
        result[selected] = container.blob("embed.t0_w")[rows].astype(np.float64)

    if not np.all(np.isfinite(result)):
        raise FormatError("embedding decode produced non-finite values")
    return np.ascontiguousarray(result, dtype=np.float32)


def decode_head_rows(
    container: Container,
    positions: np.ndarray,
    vocab_codebook: np.ndarray,
) -> np.ndarray:
    positions = np.asarray(positions, dtype=np.int64)
    if positions.size == 0:
        return np.empty((0, 2304), dtype=np.float32)
    if np.any(positions < 0) or np.any(positions >= 200058):
        raise FormatError("head row index is out of range")
    signs = container.blob("head.sg")
    ortho = container.blob("head.Q")
    result = np.empty((positions.size, 2304), dtype=np.float64)
    cursor = 0
    while cursor < positions.size:
        start = cursor
        tier = _head_tier(int(positions[cursor]))
        cursor += 1
        while cursor < positions.size and _head_tier(int(positions[cursor])) == tier:
            cursor += 1
        pos = positions[start:cursor]
        if tier == 0:
            result[start:cursor] = container.blob("head.t0_w")[
                pos - 200000
            ].astype(np.float64)
            continue
        # The payload is tiled in 32-row blocks, while callers may ask for
        # arbitrary rows (including small fixture subsets). Decode every
        # consecutive run of needed blocks once and select the requested lanes.
        blocks = np.unique(pos // 32)
        split = np.flatnonzero(np.diff(blocks) != 1) + 1
        for run in np.split(blocks, split):
            first_block = int(run[0])
            last_block = int(run[-1])
            aligned_start = first_block * 32
            rows = (last_block - first_block + 1) * 32
            if tier == 1:
                payload = container.slice(
                    "head.t1_pay", aligned_start * 1152, rows * 1152
                )
                scales = container.slice(
                    "head.t1_sc", aligned_start * 36, rows * 36
                ).view("<f2")
                rotated = decode_4bit_rot(payload, scales, rows, 2304)
            elif tier == 2:
                local = aligned_start - 32768
                payload = container.slice("head.t2_pay", local * 864, rows * 864)
                scales = container.slice("head.t2_sc", local * 36, rows * 36).view(
                    "<f2"
                )
                rotated = decode_3bit_rot(payload, scales, rows, 2304)
            else:
                local = aligned_start - 98304
                payload = container.slice("head.t3_pay", local * 576, rows * 576)
                server_order = untile_trellis_mac(payload, rows, 4, 8)
                indices = unpack_trellis(server_order.reshape(rows * 4, 144), 8)
                alpha = container.blob("head.t3_al")[local : local + rows]
                rotated = vocab_codebook[indices].reshape(rows, 2304) * alpha.astype(
                    np.float64
                )[:, None]
            decoded = rot_inv(rotated, signs, ortho)
            selected = np.flatnonzero(
                (pos // 32 >= first_block) & (pos // 32 <= last_block)
            )
            result[start + selected] = decoded[pos[selected] - aligned_start]
    if not np.all(np.isfinite(result)):
        raise FormatError("head decode produced non-finite values")
    return np.ascontiguousarray(result, dtype=np.float32)


def _head_tier(position: int) -> int:
    if position < 32768:
        return 1
    if position < 98304:
        return 2
    if position < 200000:
        return 3
    return 0


def validate_model_contract(container: Container) -> dict:
    """Validate the pinned Neutrino-2 dimensions and required tensor families."""
    try:
        text = container.header["config"]["text_config"]
        loop = text["loop_config"]
    except (KeyError, TypeError) as error:
        raise FormatError("FV51 header is missing text_config or loop_config") from error
    expected = {
        "model_type": "inkling2_loop_text",
        "hidden_size": 2304,
        "num_hidden_layers": 24,
        "vocab_size": 201024,
        "unpadded_vocab_size": 200058,
        "num_attention_heads": 24,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "d_rel": 16,
        "rel_extent": 1024,
        "sliding_window_size": 1024,
        "sconv_kernel_size": 4,
        "n_routed_experts": 128,
        "num_experts_per_tok": 8,
        "intermediate_size": 1152,
        "n_layers_per_attn_res_block": 6,
        "q_bias": False,
        "o_bias": False,
        "n_shared_experts": 0,
        "use_value_norm_no_gamma": True,
        "attn_res_normalize_values": True,
        "use_gate_bias": True,
    }
    for key, wanted in expected.items():
        if text.get(key) != wanted:
            raise FormatError(f"text_config.{key}={text.get(key)!r}, expected {wanted!r}")
    expected_loop = {
        "core_start": 6,
        "core_end": 18,
        "num_passes": 3,
        "gate_rank": 64,
        "is_varloop": False,
    }
    for key, wanted in expected_loop.items():
        if loop.get(key) != wanted:
            raise FormatError(f"loop_config.{key}={loop.get(key)!r}, expected {wanted!r}")
    if sorted(text.get("local_layer_ids", [])) != [0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 18, 19, 20, 21, 22]:
        raise FormatError("local_layer_ids does not match the pinned Neutrino-2 contract")
    if container.header.get("head_meta") != {
        "n4": 32768,
        "n3": 65536,
        "nt": 101696,
        "n0": 58,
    }:
        raise FormatError("head_meta does not match the pinned four-tier LM head")
    if container.header.get("embed_meta") != {
        "tail_r": 7,
        "q4_g": 128,
        "q3_g": 128,
    }:
        raise FormatError("embed_meta does not match the pinned four-tier embedding")
    five_bit = {
        f"L{layer:02d}.{name}"
        for layer in range(6, 18)
        for name in ("k", "v")
    }
    actual_five = {
        key for key, value in container.header.get("attn_bits", {}).items() if value == 5
    }
    if actual_five != five_bit:
        raise FormatError("attn_bits does not mark exactly L06..L17 k/v as 5-bit")
    if set(container.header.get("attn_bits", {}).values()) - {4, 5}:
        raise FormatError("attn_bits contains an unsupported width")
    required = [
        "embed.sg",
        "embed.Q",
        "embed.tier_of_tok",
        "embed.row_of_tok",
        "head.sg",
        "head.Q",
        "head.inv_perm",
        "exp_lut_i8",
        "vocab_lut_i8",
        "router_bias",
        "side.message_input.query",
    ]
    missing = [name for name in required if name not in container.entries]
    if missing:
        raise FormatError(f"FV51 container is missing tensors: {missing[:8]}")
    if container.blob("router_bias").shape != (24, 128):
        raise FormatError("router_bias must have shape (24, 128)")
    if container.blob("embed.tier_of_tok").shape != (200058,):
        raise FormatError("embed.tier_of_tok must have shape (200058,)")
    if container.blob("head.inv_perm").shape != (200058,):
        raise FormatError("head.inv_perm must have shape (200058,)")
    inverse = container.blob("head.inv_perm")
    if int(inverse.min()) != 0 or int(inverse.max()) != 200057 or np.unique(inverse).size != 200058:
        raise FormatError("head.inv_perm is not a permutation of the active vocabulary")
    return text
