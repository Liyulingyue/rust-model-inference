"""Host CPU feature selection for the D3 Q8 activation contract."""

from importlib import import_module
from pathlib import Path
import platform
import subprocess
import sys


def _numpy_cpu_features():
    for module_name in ("numpy._core._multiarray_umath", "numpy.core._multiarray_umath"):
        try:
            module = import_module(module_name)
        except ImportError:
            continue
        features = getattr(module, "__cpu_features__", None)
        if isinstance(features, dict):
            return features
    return {}


def _has_avx2_fma(features):
    return bool(features.get("AVX2") and (features.get("FMA3") or features.get("FMA")))


def _linux_has_avx2_fma():
    flags = Path("/proc/cpuinfo").read_text().lower().split()
    return "avx2" in flags and "fma" in flags


def _darwin_has_avx2_fma():
    features = subprocess.run(
        ["sysctl", "-n", "machdep.cpu.features", "machdep.cpu.leaf7_features"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout.lower().split()
    return "avx2" in features and "fma" in features


def has_avx2_fma():
    if platform.machine() not in ("x86_64", "AMD64", "x86-64"):
        return False
    try:
        if sys.platform.startswith("linux"):
            return _linux_has_avx2_fma()
        if sys.platform == "darwin":
            return _darwin_has_avx2_fma()
        if sys.platform == "win32":
            return _has_avx2_fma(_numpy_cpu_features())
    except OSError:
        pass
    return False


#: The contract the device path uses: the Vulkan quantizer divides
#: (`127/amax`, correctly rounded -- `shaders/glsl/quantize_q8_0.comp`).
DEVICE_CONTRACT = "division"


def default_q8_contract(backend=None):
    """Select the Q8 activation formula of the backend under test.

    The device path is not the host's CPU path. The Vulkan quantizer
    divides (`127/amax`, correctly rounded -- see
    `shaders/glsl/quantize_q8_0.comp`), the `x86_64` AVX2+FMA CPU kernel
    divides as well, and the scalar and `aarch64` NEON CPU kernels
    reciprocate (`1/(amax/127)`). The two differ by one ULP on rare
    rounding boundaries -- measured: one activation code in 239,616 flipped
    -- so a number has to be read against the contract of the kernel that
    produced it instead of against the host's.

    `backend` is the backend under test: "cpu", "auto" or "vulkan". Without
    it the host's CPU contract is used, which is what the independent
    reference wants: it runs on the host CPU. "auto" is a mix -- the device
    runs the eligible projections and the host runs the rest -- so it is
    reported as the device contract, and the caller says that the reference
    itself comes from the CPU path.

    x86_64 with AVX2+FMA computes `127/amax`, while scalar and aarch64 NEON
    kernels compute `1/(amax/127)`. Windows uses NumPy's runtime CPU feature
    map because the standard library has no CPUID/FMA probe there.
    """
    if backend in ("vulkan", "gpu", "device", "auto"):
        return DEVICE_CONTRACT
    return "division" if has_avx2_fma() else "reciprocal"
