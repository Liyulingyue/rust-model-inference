"""Shared Q8_0 activation block quantization for the model oracles.

`blocks` carries the block width on its last axis. The int8 levels and the F32
scale are returned before the scale is stored in F16, matching the host's
shared quantized matmul input preparation.
"""

from __future__ import annotations

import platform

import numpy as np


def q8_0_reciprocal_recipe():
    """The host-matching choices the Q8_0 activation QDQ makes.

    The reciprocal is platform dependent: the x86_64 host divides the block
    maximum by 127, the aarch64 host inverts the scale, and the two differ by
    one F32 ULP. A fixture therefore only describes the host that produced it,
    so the choice is recorded next to the fixture instead of being implied.
    """
    machine = platform.machine().lower()
    return {
        "platform": machine,
        "reciprocal": "127/max" if machine in ("x86_64", "amd64") else "1/(max/127)",
        "rounding": (
            "nearest-even"
            if machine in ("arm64", "aarch64", "x86_64", "amd64")
            else "away-from-zero"
        ),
        "scale_storage": "f16",
    }


def q8_0_activation_blocks(blocks):
    """Return the int8 levels and the scale before it is stored in F16."""
    recipe = q8_0_reciprocal_recipe()
    maximum = np.max(np.abs(blocks), axis=-1, keepdims=True)
    scale = maximum / np.float32(127)
    if recipe["reciprocal"] == "127/max":
        inverse = np.divide(np.float32(127), maximum, out=np.zeros_like(scale), where=maximum != 0)
    else:
        inverse = np.divide(np.float32(1), scale, out=np.zeros_like(scale), where=scale != 0)
    codes = blocks * inverse
    if recipe["rounding"] == "nearest-even":
        codes = np.rint(np.clip(codes, -127, 127))
    else:
        codes = np.copysign(np.floor(np.abs(codes) + np.float32(0.5)), codes)
    return codes.astype(np.int8), scale
