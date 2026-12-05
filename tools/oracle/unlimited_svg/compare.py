"""Compare Rust checkpoints to the same stored weights in upstream PyTorch."""

import argparse
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from PIL import Image


def metrics(actual, expected):
    if actual.shape != expected.shape or not (np.isfinite(actual).all() and np.isfinite(expected).all()):
        raise ValueError(f"non-finite or incompatible checkpoint: {actual.shape}, {expected.shape}")
    a, b = actual.astype(np.float64).ravel(), expected.astype(np.float64).ravel()
    aa, bb = np.linalg.norm(a), np.linalg.norm(b)
    return {
        "max_abs": float(np.max(np.abs(a - b))),
        "relative_rmse": float(np.linalg.norm(a - b) / max(bb, 1e-12)),
        "cosine": float(np.dot(a, b) / (aa * bb)) if aa > 0 and bb > 0 else float(aa == bb),
    }


def raster(path):
    from cairosvg.surface import PNGSurface

    def deny_resource(url, resource_type):
        raise ValueError(f"unexpected external SVG resource: {url}")

    png = PNGSurface.convert(bytestring=path.read_bytes(), output_width=256, output_height=256,
                             background_color="white", url_fetcher=deny_resource)
    return np.asarray(Image.open(BytesIO(png)).convert("RGB"), dtype=np.float32) / 255


def validate(trace, reference, svg, weight_kind):
    rows = [json.loads(line) for line in trace.read_text().splitlines()]
    summary = json.loads((reference / "reference.json").read_text())

    def selected(name):
        return [row for row in rows if row["name"] == f"usvg.{name}"]

    def one(name):
        matching = selected(name)
        if len(matching) != 1:
            raise ValueError(f"expected one usvg.{name} checkpoint, found {len(matching)}")
        return matching[0]

    def values(row):
        return np.fromfile(row["binary_path"], dtype="<f4").reshape(row["shape"])

    generated = one("generated")["token_ids"]
    expected = summary["generated"]
    prefix = next((i for i, (a, b) in enumerate(zip(generated, expected)) if a != b),
                  min(len(generated), len(expected)))
    teacher = summary.get("teacher_forced", False)
    result = {"prompt_exact": one("prompt")["token_ids"] == summary["prompt"],
              "greedy_prefix": None if teacher else prefix,
              "rust_tokens": len(generated), "reference_tokens": len(expected)}
    pixels = values(one("pixels"))
    result["pixels_exact"] = bool(np.array_equal(pixels, np.load(reference / "pixels.npy")))
    for stage in ("sam", "visual"):
        result[stage] = metrics(values(one(stage)), np.load(reference / f"{stage}.npy"))
    arrays = np.load(reference / "logits.npy")
    matched = len(arrays) if teacher else min(len(arrays), prefix + 1)
    if matched == 0:
        raise ValueError("the initial prefill logits are required")
    if teacher and prefix < matched - 1:
        raise ValueError("the teacher-forced token prefix does not match the Rust contexts")
    rust_logits = selected("logits")
    if len(rust_logits) < matched:
        raise ValueError(f"expected at least {matched} Rust logits records, found {len(rust_logits)}")
    pairs = [(values(row), other) for row, other in zip(rust_logits[:matched], arrays[:matched])]
    result["matched_contexts"] = matched
    result["decode_compared"] = matched > 1
    result["logits"] = [metrics(actual, other) for actual, other in pairs]
    result["matched_context_argmax"] = sum(int(actual.argmax() == other.argmax()) for actual, other in pairs)
    if not teacher and svg and summary["complete_svg"]:
        a, b = raster(svg), raster(reference / "reference.svg")
        a_mask, b_mask = (a < 0.9).any(axis=-1), (b < 0.9).any(axis=-1)
        result["svg"] = {
            "rmse": float(np.sqrt(((a - b) ** 2).mean())),
            "foreground_iou": float((a_mask & b_mask).sum() / max(1, (a_mask | b_mask).sum())),
        }
    threshold = 0.01 if weight_kind in ("bf16", "f16", "f32") else 0.06
    result["numeric_pass"] = (
        result["prompt_exact"] and result["pixels_exact"]
        and all(item["relative_rmse"] <= threshold and item["cosine"] >= 1 - threshold ** 2
                for item in [result["sam"], result["visual"], *result["logits"]]))
    result["svg_pass"] = (
        None if teacher else "svg" in result and result["svg"]["rmse"] <= 0.12
        and result["svg"]["foreground_iou"] >= 0.6)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--svg", type=Path)
    parser.add_argument("--weight-kind", required=True,
                        choices=("bf16", "f16", "f32", "q8_0", "q4_0", "q4_1", "q4_k", "q5_k", "q6_k"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = validate(args.trace, args.reference, args.svg, args.weight_kind)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(f"numeric={result['numeric_pass']} decode={result['decode_compared']} svg={result['svg_pass']} "
          f"greedy_prefix={result['greedy_prefix']} / {result['rust_tokens']}")
    raise SystemExit(not (result["numeric_pass"] and result["decode_compared"] and result["svg_pass"] is not False))
