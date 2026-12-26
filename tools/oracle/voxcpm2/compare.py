"""Compare the two executables against the same-weight OpenBMB model."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from fixtures import CASES

FORMATS = ("BF16", "F32", "F16", "Q8_0", "Q4_0", "Q4_1", "Q4_K", "Q5_K", "Q6_K")
BACKENDS = ("cpu", "auto", "vulkan")


def error(actual, expected):
    a = np.asarray(actual, dtype=np.float64).ravel()
    b = np.asarray(expected, dtype=np.float64).ravel()
    if a.shape != b.shape or not a.size or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError(f"Bad sample count or non-finite values: {a.shape}, {b.shape}")
    norm = np.linalg.norm(b)
    if norm == 0 or np.linalg.norm(a) == 0:
        raise ValueError("Unexpected silent output")
    return {
        "max_abs": float(abs(a - b).max()),
        "rel_rmse": float(np.linalg.norm(a - b) / norm),
        "cos": float(a @ b / (np.linalg.norm(a) * norm)),
    }


def spectrum(signal):
    signal = np.asarray(signal, dtype=np.float64).ravel()
    frames = np.lib.stride_tricks.sliding_window_view(signal, 1024)[::240]
    return np.log1p(np.abs(np.fft.rfft(frames * np.hanning(1024))) * 100)


def load_reference(root, fmt, case):
    # audit.py checks every original BF16 value against both lossless exports.
    path = root / ("source" if fmt in {"BF16", "F32"} else fmt)
    report = json.loads((path / "report.json").read_text())
    assert report["weights"] == ("source" if path.name == "source" else f"VoxCPM2-{fmt}.gguf")
    expected = dict(np.load(path / f"{case}.npz"))
    streaming = dict(np.load(path / f"{case}-stream.npz"))
    assert np.array_equal(expected["prefix"], streaming["prefix"])
    return expected, streaming


def check_audio(actual, reference):
    metrics = error(actual, np.clip(reference, -1.0, 1.0))
    return metrics, metrics["cos"] >= 0.99 and metrics["rel_rmse"] <= 0.1


def compare(directory, case, ref, streamed, cpu, modes):
    data = dict(np.load(directory / f"{case}.npz"))
    np.testing.assert_array_equal(data["prefix"], ref["prefix"])
    np.testing.assert_array_equal(data["stop"].argmax(-1), ref["stop"].argmax(-1))
    checks = {}
    for name in ("semantic", "residual", "noise", "latent", "stop"):
        if data[name].shape != ref[name].shape:
            raise ValueError(f"{name}: {data[name].shape} != {ref[name].shape}")
        checks[name] = error(data[name], ref[name])
    checks["waveform"] = error(data["waveform"], ref["waveform"])
    checks["sample_count"] = int(data["pcm"].size)
    assert checks["sample_count"] == 7680 * len(ref["latent"])
    checks["spectrum"] = error(spectrum(data["pcm"]), spectrum(ref["waveform"]))["cos"]
    passed = (
        checks["noise"]["max_abs"] <= 2e-5
        and checks["latent"]["rel_rmse"] <= 0.01
        and checks["stop"]["max_abs"] <= 0.05
        and checks["waveform"]["cos"] >= 0.99
        and checks["waveform"]["rel_rmse"] <= 0.1
    )
    if case in ("natural", "greeting", "journey"):
        assert len(ref["stop"]) < CASES[case]["max_tokens"] and ref["stop"][-1].argmax() == 1
    for mode in modes:
        actual = data["pcm"] if mode == "cli" else np.load(directory / f"{case}-{mode}.npy")
        expected = streamed if mode == "stream" else ref
        checks[mode], ok = check_audio(actual, expected["waveform"])
        passed &= ok
        if cpu is not None:
            baseline = np.load(cpu / f"{case}.npz")["pcm"] if mode == "cli" else np.load(cpu / f"{case}-{mode}.npy")
            metrics, ok = check_audio(actual, baseline)
            checks[mode]["vs_cpu"] = metrics["rel_rmse"]
            passed &= ok
    checks["passed"] = bool(passed)
    return checks


def matrix(path, results, modes):
    """Keep per-entry errors and observed execution separate from quantization drift."""
    with path.open("w", newline="") as file:
        writer = csv.writer(file, delimiter="\t", lineterminator="\n")
        writer.writerow([
            "case", "storage", "backend", "passed", "samples", "noise_max", "semantic_rel",
            "residual_rel", "latent_rel", "stop_max", "float_wave_rel", "spectral_cos",
            "pcm_min_cos", "pcm_vs_cpu_max_rel", "weight_latent_rel", "weight_wave_rel",
            "weight_spectral_cos", *[f"{m}_{k}" for m in modes for k in
                                    ("rel", "seconds", "cpu_groups", "vk_groups", "submissions_total")],
        ])
        for key, row in sorted(results["runs"].items()):
            drift = results["quality_vs_source"][key.rsplit("/", 1)[0]]
            metrics = [
                row["noise"]["max_abs"], row["semantic"]["rel_rmse"], row["residual"]["rel_rmse"],
                row["latent"]["rel_rmse"], row["stop"]["max_abs"], row["waveform"]["rel_rmse"],
                row["spectrum"], min(row[m]["cos"] for m in modes),
                max(row[m].get("vs_cpu", 0) for m in modes), drift["latent"]["rel_rmse"],
                drift["waveform"]["rel_rmse"], drift["spectral_cos"],
            ]
            for name in modes:
                execution = row[name]["execution"]
                metrics.extend((row[name]["rel_rmse"], execution["seconds"], execution["cpu"],
                                execution["vulkan"], execution["submissions_total"]))
            writer.writerow([*key.split("/"), row["passed"], row["sample_count"],
                             *(f"{v:.8g}" for v in metrics)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--native", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--matrix", type=Path, help="optional compact TSV")
    parser.add_argument("--formats", nargs="+", choices=FORMATS, default=FORMATS)
    parser.add_argument("--backends", nargs="+", choices=BACKENDS, default=BACKENDS)
    parser.add_argument("--cases", nargs="+", choices=CASES, default=["combined"])
    parser.add_argument("--pcm", action="store_true", help="also check non-streaming raw PCM")
    parser.add_argument("--fallback", action="store_true", help="check CPU fallback on a host without Vulkan")
    args = parser.parse_args()
    if args.fallback and args.backends != ["auto"]:
        parser.error("--fallback requires --backends auto")
    modes = ["cli", "wav", "stream"] + (["pcm"] if args.pcm else [])
    result = {"quality_vs_source": {}, "runs": {}}
    failed = []
    for case in args.cases:
        source, _ = load_reference(args.reference, "BF16", case)
        for fmt in args.formats:
            ref, streamed = load_reference(args.reference, fmt, case)
            key = f"{case}/{fmt}"
            result["quality_vs_source"][key] = {
                "latent": error(ref["latent"], source["latent"]),
                "waveform": error(ref["waveform"], source["waveform"]),
                "spectral_cos": error(spectrum(ref["waveform"]), spectrum(source["waveform"]))["cos"],
            }
            for backend in args.backends:
                directory = args.native / fmt / backend
                report = json.loads((directory / "report.json").read_text())
                assert report["model"] == f"VoxCPM2-{fmt}.gguf" and report["compute"] == backend
                checks = compare(directory, case, ref, streamed,
                                 directory.parent / "cpu" if backend != "cpu" else None, modes)
                for mode in modes:
                    execution = report[case if mode == "cli" else f"{case}-{mode}"]
                    assert execution["samples"] == checks["sample_count"]
                    if backend == "cpu" or args.fallback:
                        assert execution["cpu"] > 0 and not execution["vulkan"]
                    else:
                        assert execution["submissions_total"] > 0 and execution["vulkan"] > 0
                        if backend == "vulkan":
                            assert execution["cpu"] == 0
                    checks[mode]["execution"] = execution
                row = f"{key}/{backend}"
                result["runs"][row] = checks
                if not checks["passed"]:
                    failed.append(row)
                print(row, "PASS" if checks["passed"] else "FAIL",
                      "latent", "%.4g" % checks["latent"]["rel_rmse"],
                      "max PCM relRMSE", "%.4g" % max(checks[m]["rel_rmse"] for m in modes))
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    if args.matrix:
        matrix(args.matrix, result, modes)
    if failed:
        raise SystemExit(f"Failed rows: {failed}")


if __name__ == "__main__":
    main()
