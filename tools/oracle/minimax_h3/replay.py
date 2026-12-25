"""Separate single-step numerical error from drift along a complete H3 trajectory."""

import argparse
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace

from .compare import measurements, records, reference
from .exercise import check_bundle, inputs


def step_inputs(arrays, step):
    # The scheduler mutates its samples. Keep the measurements and the
    # following step independent of that mutation.
    def previous(stream):
        return f"latents.{stream}.{step - 1}" if step else f"initial.{stream}"

    return [arrays[k].copy() for k in ("text.50", "positions", previous("video"), previous("audio"))]


def first_update_inputs(arrays, oracle, step):
    """Replace only the result of update 1. Leave every other forward independent."""
    if step != 1:
        return None
    return (
        reference(oracle, "text.50"),
        reference(oracle, "positions"),
        arrays["latents.video.0"].copy(),
        arrays["latents.audio.0"].copy(),
    )


def failures(trajectory, diagnostic, label="fixed_input"):
    return [
        f"{group}/{key}"
        for group, scores in (("trajectory", trajectory), (label, diagnostic))
        for key, score in scores.items()
        if not score["ok"]
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--oracle", type=Path, required=True, help="independent joint --end-to-end output")
    parser.add_argument("--run", type=Path, required=True, help="exercise output including trace.jsonl")
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument(
        "--carry-first",
        action="store_true",
        help="measure propagation of just the first Rust update instead of fixing every input",
    )
    args = parser.parse_args()
    if args.report.exists():
        parser.error("choose a new report path")
    case = json.loads((args.oracle / "case.json").read_text())
    if args.carry_first and (case["reference"] is not None or case["steps"] < 3):
        parser.error("--carry-first needs a text-only case with at least two updates")
    result = json.loads((args.run / "result.json").read_text())
    if any(result.get(k) != v for k, v in case.items()):
        parser.error("the Rust run and reference case differ")
    first = f"minimax-h3-{case['variant']}-{case['format']}-00001-of-00027.gguf"
    check_bundle(args.model_dir / "gguf" / first, case)
    if "keyframe_sha256" in case:
        inputs(args.oracle, case)  # Recheck the media before rebuilding the joint layout.
    geometry = {k: case[k] for k in ("width", "height", "frames")}
    steps = case["steps"]
    arrays = records(args.run / "trace.jsonl", steps, **geometry)
    trajectory = measurements(arrays, args.oracle, **geometry)
    for key in ("ids", "tags", "text.50", "positions", "initial.video", "initial.audio"):
        if not trajectory[key]["ok"]:
            parser.error(f"resolve the {key} mismatch before replay")

    import torch

    from . import components, joint
    from .checkpoint import Checkpoint

    torch.set_num_threads(8)
    with torch.inference_mode(), tempfile.TemporaryDirectory() as directory:
        out = Path(directory)
        checkpoint = Checkpoint(args.model_dir, case["format"], case["variant"])
        spec = SimpleNamespace(**case, prefix=False, text=args.oracle, out=out)
        if args.carry_first:
            label = "carry_first"
            joint.run(checkpoint, spec, replay_inputs=lambda i: first_update_inputs(arrays, args.oracle, i))
            components.decode_joint(checkpoint, out, steps, **geometry)
            # The callback runs before update 2, after the original step 1 was written.
            propagated = {
                k: arrays[k] if k in ("latents.video.0", "latents.audio.0") else reference(out, k)
                for k in arrays
                if k.startswith("latents.") or k in ("pixels", "pcm")
            }
            diagnostic = measurements(propagated, args.oracle, **geometry)
        else:
            label = "fixed_input"
            joint.run(checkpoint, spec, replay_inputs=lambda i: step_inputs(arrays, i))
            updates = {k: v for k, v in arrays.items() if k == "refined" or k.startswith("latents.")}
            diagnostic = measurements(updates, out, **geometry)
            # Decode the actual last Rust state, separately from the predictions above.
            for stream in ("video", "audio"):
                key = f"latents.{stream}.{steps - 2}"
                arrays[key].tofile(out / f"{key}.f32")
            components.decode_joint(checkpoint, out, steps, **geometry)
            diagnostic.update(measurements({k: arrays[k] for k in ("pixels", "pcm")}, out, **geometry))

    failed = failures(trajectory, diagnostic, label)
    report = {"case": case, "trajectory": trajectory, label: diagnostic, "failures": failed}
    with args.report.open("x") as file:
        json.dump(report, file, indent=2, allow_nan=False)
        file.write("\n")
    if failed:
        raise SystemExit(f"outside tolerance: {', '.join(failed)}")


if __name__ == "__main__":
    main()
