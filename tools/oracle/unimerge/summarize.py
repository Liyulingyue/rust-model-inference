"""Make compact, inspectable evidence from complete verify.py runs."""

import argparse
import csv
import json
from pathlib import Path
import re

from tokenizers import Tokenizer

from verify import KINDS, POLICIES, assess, assess_video_score, compare, complete_count, probability_a
from tools.converter.unimerge.convert import DIRECT, QUANTIZED, digest, load_manifest


def read(path):
    return json.loads(path.read_text())


def field(text):
    return text.replace("\\", "\\\\").replace("\n", "\\n").replace("\t", "\\t")


def record(extended, tokenizer, data, policy, kind):
    result, detail = assess(data, tokenizer, policy, kind)
    errors = detail.get("checks", [])
    if kind == "text" and ("top1" in errors or "generation" in errors):
        detail.update(reference_text=extended["reference"], reply=extended[policy])
    row = [
        kind, policy, result["device"], "yes", "+".join(errors) or "pass",
        *result["submissions"], ",".join(map(str, result["expected"])),
        ",".join(map(str, result["actual"])), *map(field, result["responses"]),
        *(f"{v:.8g}" for v in result["scores"]),
    ]
    return row, detail


def summarize(root, source, out):
    manifest = load_manifest()
    assert digest(source / "tokenizer.json") == manifest["common"]["tokenizer.json"]
    tokenizer = Tokenizer.from_file(str(source / "tokenizer.json"))
    assert [tokenizer.encode(c, add_special_tokens=False).ids for c in "AB"] == [[32], [33]]
    matrix, weights, timing, differences = [], [], {}, {}
    continuations = []
    video_scores = []
    layouts = {}
    prompts = {}
    for name in manifest["models"]:
        short = name.removeprefix("UniMerge-Qwen3.5-")
        base = root / name / "bf16"
        base_files = read(base / "report.json")["files"]
        templates = read(root / name / "q8_0" / "templates.json")
        default = "no-thinking" if short.startswith("2B") else "thinking"
        assert templates["default"] == templates[default]
        assert templates["http"]["default"] == templates["http"][default]
        for mode in ("thinking", "no-thinking"):
            assert templates["http"][mode][0] == len(templates[mode])
        prompts.setdefault("http_prompt_lengths", {})[short] = templates["http"]
        tools = templates["tools"]
        assert len(tools) == 12
        for kind in ("text", "image", "history", "history_only"):
            assert tools[f"{kind}/default"] == tools[f"{kind}/{default}"]
            for mode in ("thinking", "no-thinking"):
                key = f"{kind}/{mode}"
                assert tools[key] == prompts.setdefault("tools", {}).setdefault(key, tools[key])
        assert templates["image"] == [[1, 16, 16]] and templates["video"] == [[2, 6, 6]]
        for key in ("thinking", "no-thinking", "five-1", "five-4"):
            assert templates[key] == prompts.setdefault(key, templates[key])
        for fmt in DIRECT + QUANTIZED:
            work = root / name / fmt
            data = read(work / "report.json")
            ref = data["oracle"]
            tokens = read(work / "tokens.json")
            assert tokens == prompts.setdefault("fixtures", tokens)
            assert ref["prompt"] == tokens[0][1]
            for key in ("image_prompt", "video_prompt"):
                assert ref[key] == prompts.setdefault(key, ref[key])
            runs = data["runs"]
            assert set(runs) == set(POLICIES)
            projection = fmt if fmt in DIRECT else "bf16"
            projector = f"mmproj-{name}-{projection}.gguf"
            assert list(data["files"]) == [f"{name}-{fmt}.gguf", projector]
            if fmt in QUANTIZED:
                assert data["files"][projector] == base_files[projector]
            # DomainMix and General of the same size must have identical tensor layouts.
            key = (manifest["models"][name]["size"], fmt)
            assert data["tensors"] == layouts.setdefault(key, data["tensors"]), key
            assert fmt.upper().removesuffix("_M") in data["tensors"][0]["types"]
            assert projection.upper() in data["tensors"][1]["types"]
            artifact = [short, fmt, projection]
            for spec, (size, checksum) in zip(data["tensors"], data["files"].values(), strict=True):
                types = ",".join(f"{k}={v}" for k, v in sorted(spec["types"].items()))
                artifact.extend([size, checksum, spec["layout"], types])
            for file in ("text.0.f32", "image.f32", "video.f32"):
                diff = compare(base / file, work / file)
                artifact.extend([f"{diff['rel_l2']:.8g}", f"{diff['kl']:.8g}"])
            jev = read(work / "video-jev.json")
            assert len(jev) == 106 and jev == prompts.setdefault("video_jev_prompt", jev)
            reference_a = probability_a(work / "video-jev.f32")
            artifact.append(f"{reference_a:.8g}")
            weights.append(artifact)
            scores = read(work / "video-scores.json")
            assert set(scores) == set(POLICIES)
            for policy in POLICIES:
                submits = scores[policy]["submissions"]
                score = assess_video_score(work, policy, runs[policy]["entries"]["video"], submits)
                assert score["within_limits"] == scores[policy]["within_limits"], (work, policy)
                metrics = [score[side][key] for side in ("reference", "cpu") for key in ("rel_l2", "kl")]
                video_scores.append([
                    short, fmt, policy, submits, "pass" if score["within_limits"] else "fail",
                    *(f"{v:.8g}" for v in [reference_a, score["A"], score["delta"], *metrics]),
                ])
            extended = read(work / "divergence.json")
            for policy in ("reference", *POLICIES):
                assert complete_count(extended[policy]), (short, fmt, policy, extended[policy])
            assert extended["reference"].startswith(tokenizer.decode(ref["greedy"]))
            for policy in POLICIES:
                assert extended[policy].startswith(runs[policy]["entries"]["text"]["cli"])
            continuations.append([short, fmt, *(field(extended[p]) for p in ("reference", *POLICIES))])
            key = f"{short}/{fmt}"
            times = [ref, *(runs[p]["metrics"] for p in POLICIES)]
            timing[key] = [[round(t[k] * 1000, 3) for k in ("prefill_s", "decode_s")] for t in times]
            for policy in POLICIES:
                for kind in KINDS:
                    row, detail = record(extended, tokenizer, data, policy, kind)
                    matrix.append([short, fmt, projection, *row])
                    if detail:
                        differences[f"{key}/{kind}/{policy}"] = detail

    assert len(weights) == len(timing) == len(manifest["models"]) * len(DIRECT + QUANTIZED)
    assert len(video_scores) == len(weights) * len(POLICIES)
    assert len(matrix) == len(weights) * len(POLICIES) * len(KINDS)
    out.mkdir(parents=True, exist_ok=True)
    for file, header, rows in [
        ("matrix", "checkpoint main vision input requested decoder implemented verification "
         "cli_submits jev_submits server_submits probe_submits reference_ids forced_ids cli http sse "
         "cli_A http_A jev_delta max_abs rel_l2 kl vs_cpu_rel_l2 vs_cpu_kl", matrix),
        ("continuations", "checkpoint main reference cpu auto vulkan", continuations),
        ("video_scores", "checkpoint main requested probe_submits numeric reference_A rust_A "
         "entry_delta rel_l2 kl vs_cpu_rel_l2 vs_cpu_kl", video_scores),
        ("weights", "checkpoint main vision main_bytes main_sha256 main_layout main_types "
         "vision_bytes vision_sha256 vision_layout vision_types "
         "text_rel_l2 text_kl image_rel_l2 image_kl video_rel_l2 video_kl video_jev_A", weights),
    ]:
        with (out / f"{file}.tsv").open("w", newline="") as f:
            writer = csv.writer(f, delimiter="\t", lineterminator="\n")
            writer.writerow(header.split())
            assert all(len(row) == len(header.split()) for row in rows)
            writer.writerows(rows)
    perf = {
        "unit": "ms", "threads": 8, "batch": 128, "context": 1024, "kv": "f32",
        "columns": ["llama.cpp CPU", "CPU", "Auto", "Vulkan"],
        "per_column": ["prefill 20", "decode 3"], "measurements": timing,
    }
    for file, records in [("performance", perf), ("differences", differences), ("tokens", prompts)]:
        text = json.dumps(records, ensure_ascii=False, indent=2)
        # Keep each numeric vector on a single line for review.
        text = re.sub(r"\[\n +[0-9][0-9., \n]*\]", lambda m: json.dumps(json.loads(m[0])), text)
        assert json.loads(text) == records
        (out / f"{file}.json").write_text(text + "\n")
    print(f"{len(weights)} pairs, {len(matrix)} rows, {len(differences)} rows with differences")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("source", type=Path, help="any of the six folders with the shared tokenizer")
    parser.add_argument("out", type=Path)
    summarize(**vars(parser.parse_args()))
