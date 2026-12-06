"""Shared Q8_0 activation block quantization for the model oracles.

`blocks` carries the block width on its last axis. The int8 levels and the F32
scale are returned before the scale is stored in F16, matching the host's
shared quantized matmul input preparation.
"""

from __future__ import annotations

import platform

import numpy as np


def q8_0_activation_blocks(blocks):
    """Return the int8 levels and the scale before it is stored in F16."""
    maximum = np.max(np.abs(blocks), axis=-1, keepdims=True)
    scale = maximum / np.float32(127)
    machine = platform.machine().lower()
    if machine in ("x86_64", "amd64"):
        inverse = np.divide(np.float32(127), maximum, out=np.zeros_like(scale), where=maximum != 0)
    else:
        inverse = np.divide(np.float32(1), scale, out=np.zeros_like(scale), where=scale != 0)
    codes = blocks * inverse
    if machine in ("arm64", "aarch64", "x86_64", "amd64"):
        codes = np.rint(np.clip(codes, -127, 127))
    else:
        codes = np.copysign(np.floor(np.abs(codes) + np.float32(0.5)), codes)
    return codes.astype(np.int8), scale
