"""Run the checkpoint's `tests/samples.json` matrix through the Rust CLI.

Each sample is transcribed in every requested mode and compared to the
transcript shipped with the checkpoint. Dither is on by default because the
released transcripts were generated with the official dither; pass
``--dither off`` to reproduce the no-dither oracle condition.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

LANG_BY_ID = {
    28: "ar",
    76: "de",
    77: "el",
    62: "en",
    169: "es",
    69: "fr",
    97: "it",
    98: "ja",
    110: "ko",
    60: "nl",
    148: "pl",
    149: "pt",
    194: "vi",
    50: "zh",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--gguf", type=Path, required=True)
    parser.add_argument(
        "--binary",
        type=Path,
        default=Path("./target/release-fast/rust-model-inference"),
    )
    parser.add_argument("--modes", default="verbatim,clean")
    parser.add_argument("--samples", default="all", help="comma-separated sample-id substrings")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--dither", choices=["on", "off"], default="on")
    parser.add_argument("--timeout", type=float, default=600.0)
    args = parser.parse_args()

    manifest = json.loads((args.model_dir / "tests" / "samples.json").read_text())
    modes = [mode.strip() for mode in args.modes.split(",") if mode.strip()]
    filters = [value.strip() for value in args.samples.split(",") if value.strip()]
    samples = [
        sample
        for sample in manifest["samples"]
        if args.samples == "all" or any(value in sample["sample_id"] for value in filters)
    ]
    if not samples:
        raise SystemExit(f"no samples matched {args.samples!r}")

    env = dict(os.environ)
    if args.dither == "off":
        env["RMI_COHERE_ASR_DITHER"] = "0"
    else:
        env.pop("RMI_COHERE_ASR_DITHER", None)

    def run(sample: dict, mode: str) -> tuple[str, str, str, str, int, str]:
        output = sample["outputs"][mode]
        prompt = output["decoder_prompt_ids"]
        language = LANG_BY_ID.get(prompt[-1])
        if language is None:
            raise ValueError(f"{sample['sample_id']}: unknown language token {prompt[-1]}")
        command = [
            str(args.binary),
            "--model",
            str(args.gguf),
            "--audio",
            str(args.model_dir / "tests" / sample["audio"]),
            "--language",
            language,
            "--transcript-mode",
            mode,
            "--max-tokens",
            str(args.max_tokens),
            "--threads",
            str(args.threads),
        ]
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            env=env,
            timeout=args.timeout,
        )
        return (
            sample["sample_id"],
            mode,
            result.stdout.strip(),
            output["transcript"].strip(),
            result.returncode,
            result.stderr,
        )

    failures = []
    jobs = [(sample, mode) for sample in samples for mode in modes]
    with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as executor:
        futures = [executor.submit(run, sample, mode) for sample, mode in jobs]
        for future in as_completed(futures):
            sample_id, mode, got, reference, returncode, stderr = future.result()
            ok = returncode == 0 and got == reference
            print(f"[{'OK ' if ok else 'BAD'}] {sample_id} {mode}", flush=True)
            if not ok:
                failures.append((sample_id, mode, got, reference, returncode, stderr))

    print(f"{len(jobs) - len(failures)}/{len(jobs)} exact (dither={args.dither})")
    for sample_id, mode, got, reference, returncode, stderr in failures:
        print(f"--- {sample_id} {mode} rc={returncode}", file=sys.stderr)
        print(f"GOT: {got!r}", file=sys.stderr)
        print(f"REF: {reference!r}", file=sys.stderr)
        print(stderr[-2000:], file=sys.stderr)
    raise SystemExit(1 if failures else 0)


if __name__ == "__main__":
    main()
