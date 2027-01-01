"""Which Q8 activation formula a kernel under test uses.

The Q8_0 activation quantizer computes an inverse scale, and the two
algebraically equal ways to write it differ by one ULP:

* `127 / amax`            -- division
* `1 / (amax / 127)`      -- reciprocal

The repository's kernels do not agree on which one they use. The scalar and
aarch64 NEON CPU kernels reciprocate; the x86_64 AVX2+FMA CPU kernel divides;
and the Vulkan quantizer divides, with a correctly rounded divide
(`divide_finite_normal(127.0, amax)` in `shaders/glsl/quantize_q8_0.comp`).

That difference is rare but real: one activation code in 239,616 flipped on
the d3.1-nano layer-0 projection fixture, which is a rounding boundary, not
a weight-decoding error. A reference that does not name its contract turns
that flip into a false projection error, so the contract is recorded
alongside the numbers instead of being left implied by the host.

This module is deliberately free of torch and numpy: the CLI/HTTP probes
need the contract without the reference's dependencies.
"""

import platform
import subprocess
import sys
from pathlib import Path

#: The contract the device path uses.
DEVICE_CONTRACT = "division"
#: The contract the scalar and aarch64 NEON CPU kernels use.
CPU_SCALAR_CONTRACT = "reciprocal"
#: The contract the x86_64 AVX2+FMA CPU kernel uses.
CPU_FMA_CONTRACT = "division"


def _x86_has_avx2_fma():
    if platform.machine() not in ("x86_64", "AMD64"):
        return False
    try:
        if sys.platform.startswith("linux"):
            flags = Path("/proc/cpuinfo").read_text().lower()
            return "avx2" in flags and "fma" in flags
        if sys.platform == "darwin":
            features = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.features", "machdep.cpu.leaf7_features"],
                capture_output=True,
                text=True,
                check=False,
            ).stdout.lower()
            return "avx2" in features and "fma" in features
    except OSError:
        pass
    return False


def host_cpu_contract():
    """The contract the host's own CPU kernels use."""
    return CPU_FMA_CONTRACT if _x86_has_avx2_fma() else CPU_SCALAR_CONTRACT


def default_q8_contract(backend=None):
    """The contract the backend under test uses.

    `backend` is the backend under test: "cpu", "auto" or "vulkan". Without
    it the host's CPU contract is used. "auto" is a mix -- the device runs
    the eligible projections and the host runs the rest -- so it is reported
    as the device contract, and the caller says that the reference itself
    comes from the CPU path.

    Hosts where the feature probe is unavailable fall back to the scalar
    contract; pass `--activation-contract` to override.
    """
    if backend in ("vulkan", "gpu", "device", "auto"):
        return DEVICE_CONTRACT
    return host_cpu_contract()
