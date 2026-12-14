#!/usr/bin/env python3
"""Replay the Rust ASR decoder's Q8_0 x Q8_0 matmul contract.

The Rust ASR session does not compute `dequant(W) @ x` in f32. It quantizes the
activation to Q8_0 and runs ggml's Q8_0-vs-Q8_0 kernel: per 32-element block
an integer dot product, scaled by `scale_w * scale_x` and accumulated into four
f32 lanes (two blocks interleaved), then summed with ggml's reduction order.
This script replays that arithmetic on a numpy reference, so the parity test
can compare like with like.

Usage:
  python3 tools/oracle/vibevoice/vibevoice_q8_0_matmul.py --help
"""

from __future__ import annotations

import numpy as np


def quantize_q8_0(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Quantize to Q8_0: 32-element blocks, one f16 scale each.

    Returns the int8 codes and the f32 scales (the f16 scale is what ggml
    stores, so it is rounded through f16 here too).
    """
    flat = np.ascontiguousarray(values).reshape(-1)
    blocks = flat.size // 32
    codes = np.zeros(flat.size, dtype=np.int8)
    scales = np.zeros(blocks, dtype=np.float32)
    for index in range(blocks):
        block = flat[index * 32 : (index + 1) * 32]
        amax = np.abs(block).max()
        if amax == 0:
            continue
        scale = np.float32(amax / 127.0)
        # ggml stores the scale as f16, so the effective scale is the f16 value
        scale = np.float32(np.float16(scale))
        q = np.round(block / scale)
        q = np.clip(q, -127, 127)
        codes[index * 32 : (index + 1) * 32] = q.astype(np.int8)
        scales[index] = scale
    return codes, scales


def q8_0_matmul(
    weight_codes: np.ndarray,
    weight_scales: np.ndarray,
    input_codes: np.ndarray,
    input_scales: np.ndarray,
    n_in: int,
) -> np.ndarray:
    """ggml's Q8_0-vs-Q8_0 dot product, replayed on one row.

    `weight_codes` is the row's int8 codes, `weight_scales` its f32 scales.
    The four-lane interleaving and the final reduction order follow
    `src/ops/kernel/q8_0/ggml.rs`.
    """
    blocks = n_in // 32
    sumv0 = np.zeros(4, dtype=np.float32)
    sumv1 = np.zeros(4, dtype=np.float32)
    index = 0
    while index + 1 < blocks:
        weight0 = weight_codes[index * 32 : (index + 1) * 32].reshape(4, 8)
        weight1 = weight_codes[(index + 1) * 32 : (index + 2) * 32].reshape(4, 8)
        input0 = input_codes[index * 32 : (index + 1) * 32].reshape(4, 8)
        input1 = input_codes[(index + 1) * 32 : (index + 2) * 32].reshape(4, 8)
        d0 = np.float32(weight_scales[index] * input_scales[index])
        d1 = np.float32(weight_scales[index + 1] * input_scales[index + 1])
        for lane in range(4):
            # the kernel groups four consecutive elements per lane
            dot0 = int(np.dot(weight0[lane, :4].astype(np.int32), input0[lane, :4].astype(np.int32)))
            dot1 = int(np.dot(weight1[lane, :4].astype(np.int32), input1[lane, :4].astype(np.int32)))
            sumv0[lane] = np.float32(dot0) * d0 + sumv0[lane]
            sumv1[lane] = np.float32(dot1) * d1 + sumv1[lane]
        index += 2
    total = np.float32(
        (sumv0[0] + sumv0[1]) + (sumv0[2] + sumv0[3])
        + (sumv1[0] + sumv1[1])
        + (sumv1[2] + sumv1[3])
    )
    while index < blocks:
        weight = weight_codes[index * 32 : (index + 1) * 32].astype(np.int32)
        value = input_codes[index * 32 : (index + 1) * 32].astype(np.int32)
        scale = np.float32(weight_scales[index] * input_scales[index])
        total = total + np.float32(int(np.dot(weight, value))) * scale
        index += 1
    return total
