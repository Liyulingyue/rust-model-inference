"""Time a fresh CLI and repeated loopback requests without trace I/O."""
import argparse
import json
import os
from pathlib import Path
import subprocess
from time import perf_counter

from check_interfaces import native_request, post, read_audio, server


def measure(args, backend, directory):
    request = native_request(args.case)
    common = ["--model", str(args.model), "--tts", "--threads", str(args.threads), "--compute", backend]
    wav = directory / f"{backend}.wav"
    command = [str(args.bin_dir / "rust-model-inference"), *common, "--prompt", request["input"],
               "--seed", str(request["seed"]), "--out", str(wav), "--overwrite"]
    for name, flag in [("steps", "--steps"), ("cfg_scale", "--cfg-scale"), ("max_tokens", "--max-tokens")]:
        if name in request:
            command.extend([flag, str(request[name])])
    env = os.environ.copy()
    env.pop("RMI_COMPUTE_TRACE", None)
    env.pop("RMI_PARITY_TRACE", None)
    start = perf_counter()
    subprocess.run(command, env=env, timeout=900, check=True)
    result = {"cli": perf_counter() - start, "samples": read_audio(wav.read_bytes(), False).size}
    start = perf_counter()
    with server(args, common, directory / f"{backend}.log", trace=False) as port:
        result["startup"] = perf_counter() - start
        for mode, count in [("first_wav", 1), ("warm_wav", args.repeat), ("warm_stream", args.repeat)]:
            samples = []
            for _ in range(count):
                start = perf_counter()
                audio = post(port, request | {"stream": mode == "warm_stream"})
                samples.append(perf_counter() - start)
                assert audio.size == result["samples"]
            result[mode] = samples
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--bin-dir", type=Path, default=Path("target/release-fast"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--serve", action="store_true")
    parser.add_argument("--case", choices=("natural", "greeting", "journey"), default="natural")
    parser.add_argument("--backends", nargs="+", choices=("cpu", "auto", "vulkan"), default=["cpu", "auto", "vulkan"])
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    report = {"model": args.model.name, "case": args.case, "threads": args.threads, "seconds": {}}
    for backend in args.backends:
        result = measure(args, backend, args.output)
        print(backend, result, flush=True)
        report["seconds"][backend] = result
        (args.output / "timing.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
