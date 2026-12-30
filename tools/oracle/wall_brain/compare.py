"""Compare an RMI run with a same-weight reference and the original BF16 model."""

import argparse
import json
from pathlib import Path

import numpy as np

from .fixtures import VIDEO_KINDS

MAX_RL2 = 0.03


def metrics(logits, expected):
    if (
        logits.ndim != 2
        or logits.shape != expected.shape
        or not logits.size
        or not np.isfinite(logits).all()
        or not np.isfinite(expected).all()
    ):
        raise ValueError(f"invalid logits {logits.shape}, expected {expected.shape}")
    x, y = logits.astype(np.float64), expected.astype(np.float64)
    nx, ny = np.linalg.norm(x, axis=1), np.linalg.norm(y, axis=1)
    if (nx == 0).any() or (ny == 0).any():
        raise ValueError("relative error and cosine require nonzero logit vectors")
    return {
        "max_abs": float(np.max(np.abs(x - y))),
        "max_rl2": float(np.max(np.linalg.norm(x - y, axis=1) / ny)),
        "min_cosine": float(np.min((x * y).sum(axis=1) / (nx * ny))),
    }


def delta(actual, reference):
    # Stop at the first top-1 disagreement. The next inputs would differ.
    n = min(len(actual), len(reference))
    x, y = actual[:n].argmax(1), reference[:n].argmax(1)
    mismatch = np.flatnonzero(x != y)
    result = {}
    if mismatch.size:
        i = int(mismatch[0])
        n = i + 1
        result["first_difference"] = {
            "step": i,
            "actual": int(x[i]),
            "expected": int(y[i]),
            "margin": float(reference[i, y[i]] - reference[i, x[i]]),
        }
    elif len(actual) != len(reference):
        raise ValueError("generation ended early without a top-1 mismatch")
    return dict(rows=n, **result, **metrics(actual[:n], reference[:n]))


def traces(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def values(records, key, field):
    return [r[field] for r in records if r["name"] == "wall_brain." + key]


def logits(records):
    steps = values(records, "logits", "step")
    if steps != list(range(len(steps))):
        raise ValueError("out-of-order logit traces")
    return np.stack(
        [np.fromfile(p, dtype="<f4") for p in values(records, "logits", "binary_path")]
    )


def emitted(ids):
    return ids[:-1] if ids and ids[-1] in (248044, 248046) else ids


def scores(result):
    rows = []
    for group in result.get("groups", [result]):
        choice, confidence = group["choice"], group["confidence"]
        p = group["probabilities"]
        if (
            p.keys() != {"A", "B"}
            or not all(0 <= x <= 1 for x in p.values())
            or abs(sum(p.values()) - 1) > 1e-4
            or choice != max(p, key=p.get)
            or not abs(p[choice] - confidence) <= 1e-4
        ):
            raise ValueError(f"inconsistent JEV result: {group}")
        rows.append((choice, confidence))
    return rows


def compare(root, same, original, compute, cpu=None):
    reference = json.loads((same / "reference.json").read_text())
    source = json.loads((original / "reference.json").read_text())
    results = json.loads((root / "results.json").read_text())
    if not results:
        raise ValueError("no runs")
    report = {}
    stream = iter(traces(root / "http.jsonl"))
    for key, entry in results.items():
        api, mode, kind = key.split("-")
        ref, src = reference[kind], source[kind]
        data = entry["result"]
        chat = mode in ("chat", "native")
        if api == "cli":
            records = traces(root / f"{key}.jsonl")
        else:
            records = []
            for event in stream:
                records.append(event)
                if (chat and event["name"] == "wall_brain.greedy_token_ids") or (
                    not chat
                    and len(values(records, "vulkan.submissions", "usize_values")) == 3
                ):
                    break
        submits = [v[0] for v in values(records, "vulkan.submissions", "usize_values")]
        if values(records, "prefill_limit", "usize_values") != [
            [entry["prefill_limit"]]
        ]:
            raise ValueError(f"{key}: parity trace changed the session's prefill limit")
        if len(submits) < 3:
            raise ValueError(f"{key}: build with --features vulkan,parity-trace")
        row = {
            "seconds": round(entry["seconds"], 5),
            "vision_submits": submits[1] - submits[0],
            "decoder_submits": submits[-1] - submits[1],
            "vulkan_rows": entry["vulkan_rows"],
            "reused": entry["reused"],
        }
        report[key] = row
        if compute == "cpu" and any(submits):
            raise ValueError(f"{key}: unexpected CPU device submission")
        if compute == "vulkan" and row["decoder_submits"] <= 0:
            raise ValueError(f"{key}: Vulkan decoder did not submit")
        if bool(row["decoder_submits"]) != bool(row["vulkan_rows"]):
            raise ValueError(f"{key}: submissions disagree with committed Vulkan rows")
        if kind in VIDEO_KINDS and values(
            records, "video.frame_indices", "token_ids"
        ) != [[0, 2, 5, 7]]:
            raise ValueError(f"{key}: wrong sampled frames")
        if not chat:
            current = scores(data if api == "cli" else data["results"][0])
            cli = scores(results[f"cli-{mode}-{kind}"]["result"])
            row["scores"] = current
            if (
                not current
                or len(current) != len(cli)
                or any(
                    a != "A" or a != b or abs(x - y) > 1e-4
                    for (a, x), (b, y) in zip(current, cli)
                )
            ):
                raise ValueError(f"{key}: score mismatch {current} vs {cli}")
            continue
        if (
            not values(records, "prompt_ids", "token_ids")
            == ref["input_ids"]
            == src["input_ids"]
        ):
            raise ValueError(f"{key}: mismatched template or token IDs")
        (positions,) = values(records, "mrope_positions", "usize_values")
        if row["vulkan_rows"]:
            prompt_len = len(positions) // 4
            batch = entry["prefill_limit"]
            chunks = [min(batch, prompt_len - i) for i in range(0, prompt_len, batch)]
            # Two preparation counters, then prefill and one counter per decode.
            if row["vulkan_rows"] != chunks + [1] * (len(submits) - 3):
                raise ValueError(f"{key}: incomplete or mistiled Vulkan decode")
        if (
            not np.array(positions).reshape(-1, 4)[:, :3].tolist()
            == ref["positions"]
            == src["positions"]
        ):
            raise ValueError(f"{key}: mismatched M-RoPE")
        (generated,) = values(records, "greedy_token_ids", "token_ids")
        row.update(
            tokens=generated,
            same_weight=generated == emitted(ref["tokens"]),
            source=generated == emitted(src["tokens"]),
        )
        if api == "http":
            if mode == "native":
                if data["token_ids"] != generated:
                    raise ValueError("video token IDs differ")
                data = data["text"]
            else:
                usage = data["usage"]
                n = len(positions) // 4
                if (
                    usage["prompt_tokens"],
                    usage["completion_tokens"],
                    usage["total_tokens"],
                ) != (n, len(generated), n + len(generated)):
                    raise ValueError(f"{key}: bad token usage")
                data = data["choices"][0]["message"]["content"]
        if generated == emitted(ref["tokens"]) and data != ref["text"]:
            raise ValueError(f"{key}: decoded text differs from Transformers")
        if data != results[f"cli-chat-{kind}"]["result"]:
            raise ValueError(f"{key}: CLI/HTTP mismatch {data!r}")
        if api == "cli":
            x = logits(records)
            if emitted(x.argmax(axis=1).tolist()) != generated:
                raise ValueError(f"{key}: greedy token IDs differ from logits")
            y = np.load(same / f"{kind}.npy")
            z = np.load(original / f"{kind}.npy")
            if (
                y.argmax(1).tolist() != ref["tokens"]
                or z.argmax(1).tolist() != src["tokens"]
            ):
                raise ValueError(f"{key}: reference logits do not reproduce generation")
            row["implementation"] = delta(x, y)
            row["quality"] = delta(x, z)
            row["conversion"] = delta(y, z)
            if cpu is not None:
                row["cpu"] = delta(x, logits(traces(cpu / f"{key}.jsonl")))
    if next(stream, None) is not None:
        raise ValueError("unexpected trailing trace")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("--compute", required=True, choices=("cpu", "auto", "vulkan"))
    parser.add_argument("--cpu", type=Path, help="same GGUF pair on CPU")
    args = parser.parse_args()
    report = compare(args.run, args.reference, args.source, args.compute, args.cpu)
    print(json.dumps(report, indent=2, allow_nan=False))
    if any(
        not row.get("same_weight", True)
        or any(
            "first_difference" in row[k] or row[k]["max_rl2"] > MAX_RL2
            for k in ("implementation", "cpu")
            if k in row
        )
        for row in report.values()
    ):
        raise SystemExit("check the first differing token and relative L2 errors")
