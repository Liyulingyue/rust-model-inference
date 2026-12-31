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


def default_q8_contract():
    """Select the Q8 activation formula used by the host's production kernel.

    x86_64 with AVX2+FMA computes `127/amax`, while scalar and aarch64 NEON
    kernels compute `1/(amax/127)`. Windows uses NumPy's runtime CPU feature
    map because the standard library has no CPUID/FMA probe there.
    """
    return "division" if has_avx2_fma() else "reciprocal"
