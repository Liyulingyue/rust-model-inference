"""Exercise one format axis at a time, releasing each converted DAC after its test.

Run with -m tools.oracle.drama3.matrix after fixture and GGUF generation.
"""
from argparse import ArgumentParser, Namespace
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

from tools.oracle.drama3 import entrypoints


ROOT = Path("target/drama3")
MODES = ("f32", "f16", "bf16", "q8_0", "q4_0", "q4_1", "q4_k", "q5_k", "q6_k")


def samples(path):
    return np.frombuffer(entrypoints.pcm(path.read_bytes()), dtype="<i2").astype(np.float64)


def distance(left, right):
    x, y = samples(left), samples(right)
    assert x.shape == y.shape
    delta = (x - y) / 32767
    return float(np.max(np.abs(delta))), float(np.sqrt(np.mean(delta**2)))


def exercise(args, directory, name, *, lossless=False, reference=False, limits=(2e-4, 2e-5)):
    print(f"\n{name}", flush=True)
    outputs = []
    for hybrid, binaries in [(False, args.cpu_bin), (True, args.vulkan_bin)]:
        if not binaries:
            continue
        out = args.out / name / ("hybrid" if hybrid else "cpu")
        entrypoints.run(Namespace(
            bin=binaries, model=directory, out=out, hybrid=hybrid, frames=2, reference=reference,
            oracle=ROOT / "tiny-pcm.json" if lossless else None, swap=args.swap,
            baseline=None, repeat=False, prompt="你好。", temperature=0.0, seed=42,
        ))
        outputs.append(out / "cli.wav")
    if len(outputs) == 2:
        peak, rms = distance(*outputs)
        print(f"{name} hybrid vs CPU max_abs={peak:.8g} RMSE={rms:.8g}", flush=True)
        assert peak < limits[0] and rms < limits[1]
    return outputs[0]


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--cpu-bin", type=Path, default=ROOT / "cpu", help="build without Vulkan")
    parser.add_argument("--vulkan-bin", type=Path, help="also check the Vulkan build on a real device")
    parser.add_argument("--swap", action="store_true", help="swap CLI and HTTP compute policies")
    parser.add_argument("--codec", action="store_true", help="vary DAC precision, keep the native tiny model")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    tiny = ROOT / "tiny"
    if not args.codec:
        for mode in ("native", *MODES):
            model = tiny if mode == "native" else ROOT / f"tiny-{mode}"
            exercise(args, model, mode, lossless=mode in ("native", "f32", "f16", "bf16"))
        exercise(args, tiny, "tone", reference=True)
        return

    for mode in MODES:
        # Use a subprocess so that Torch and materialized weights are gone
        # before bringing up either Rust process.
        with TemporaryDirectory(dir=ROOT, prefix="dac-") as work:
            model = Path(work)
            for source in [tiny / "config.json", tiny / "tokenizer.json", *tiny.glob("model*")]:
                (model / source.name).symlink_to(source.resolve())
            subprocess.run([sys.executable, "-B", "-m", "tools.oracle.drama3.convert_codec",
                            "models/drama-3", "--out-dir", model, "--format", mode], check=True)
            # Use the existing ArkTTS waveform tolerances for the shared DAC.
            limits = (2e-4, 2e-5) if mode == "f32" else (
                (1e-3, 1e-4) if mode in ("f16", "bf16") else (6e-3, 1e-3)
            )
            result = exercise(args, model, mode, lossless=mode == "f32", limits=limits)
            if mode == "f32":
                baseline = result
            else:
                peak, rms = distance(result, baseline)
                print(f"{mode} conversion vs F32 max_abs={peak:.8g} RMSE={rms:.8g}", flush=True)


if __name__ == "__main__":
    main()
