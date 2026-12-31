"""Validate a converted Neutrino-2 GGUF against the pinned contract."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

from tools.converter.neutrino2 import fv51
from tools.converter.neutrino2.convert import (
    ACTIVE_VOCAB,
    EXPERTS,
    FILE_TYPES,
    FORMAT_TYPES,
    LAYERS,
    LOOP_END,
    LOOP_START,
    PADDED_VOCAB,
    WIDTH,
    _nbytes,
    _type_for,
    metadata_entries,
)
from tools.converter.utils.gguf import GGML_F32, read_gguf_directory


def expected_tensors(target_format: str) -> dict[str, tuple[int, tuple[int, ...], int]]:
    result: dict[str, tuple[int, tuple[int, ...], int]] = {}

    def add(
        name: str,
        dims: tuple[int, ...],
        *,
        width: int | None = None,
        force_q8: bool = False,
    ) -> None:
        ggml_type = (
            _type_for(target_format, width, force_q8=force_q8)
            if width is not None
            else GGML_F32
        )
        result[name] = (ggml_type, dims, _nbytes(ggml_type, dims))

    for name in ("token_embd_norm.weight", "output_norm.weight", "output_res_query.weight"):
        add(name, (WIDTH,))
    add("token_embd.weight", (WIDTH, PADDED_VOCAB), width=WIDTH)
    add("output.weight", (WIDTH, PADDED_VOCAB), width=WIDTH)

    local_layers = set(range(0, 5)) | set(range(6, 11)) | set(range(12, 17)) | set(range(18, 23))
    attention = (
        ("q", 3072, 2304),
        ("k", 1024, 2304),
        ("v", 1024, 2304),
        ("o", 2304, 3072),
        ("og", 3072, 2304),
        ("rel", 384, 2304),
    )
    for layer in range(LAYERS):
        prefix = f"blk.{layer}"
        for suffix, rows, cols in attention:
            gguf_name = {
                "q": "attn_q.weight",
                "k": "attn_k.weight",
                "v": "attn_v.weight",
                "o": "attn_output.weight",
                "og": "attn_gate.weight",
                "rel": "attn_rel.weight",
            }[suffix]
            add(f"{prefix}.{gguf_name}", (cols, rows), width=cols)
        add(f"{prefix}.attn_q_clip.weight", (128, 24))
        add(f"{prefix}.attn_rel_clip.weight", (16, 24))
        add(f"{prefix}.attn_rel_bias.weight", (16, 1024))
        add(f"{prefix}.attn_sink_proj.weight", (WIDTH, 24))
        add(f"{prefix}.attn_post_conv.weight", (4, WIDTH))
        add(f"{prefix}.ffn_post_conv.weight", (4, WIDTH))
        if layer in local_layers:
            add(f"{prefix}.attn_norm.weight", (WIDTH,))
            add(f"{prefix}.attn_k_conv.weight", (4, 1024))
            add(f"{prefix}.attn_v_conv.weight", (4, 1024))
        else:
            add(f"{prefix}.attn_q_inp_norm.weight", (WIDTH,))
            add(f"{prefix}.attn_k_inp_norm.weight", (WIDTH,))
            add(f"{prefix}.attn_v_inp_norm.weight", (WIDTH,))
            add(f"{prefix}.attn_k_conv.weight", (4, 1024))
            add(f"{prefix}.attn_v_conv.weight", (4, 1024))
            add(f"{prefix}.attn_k_conv_proj.weight", (WIDTH, 32), width=WIDTH)
            add(f"{prefix}.attn_v_conv_proj.weight", (WIDTH, 32), width=WIDTH)
        if layer > 0:
            dims = (WIDTH, 3) if layer in (5, 11, 17, 23) else (WIDTH,)
            add(f"{prefix}.attn_res_query.weight", dims)
        add(f"{prefix}.ffn_res_query.weight", (WIDTH,))
        add(f"{prefix}.ffn_norm.weight", (WIDTH,))
        add(
            f"{prefix}.ffn_gate_inp.weight",
            (WIDTH, EXPERTS),
            width=WIDTH,
            force_q8=target_format == "q4_k",
        )
        add(f"{prefix}.exp_probs_b.bias", (EXPERTS,))
        if LOOP_START <= layer < LOOP_END:
            add(f"{prefix}.loop_msg_query.weight", (WIDTH, 4))
            for component in ("q", "k", "v", "ffn"):
                add(f"{prefix}.loop_{component}_ctrl_down.weight", (2 * WIDTH, 64))
                add(f"{prefix}.loop_{component}_ctrl_gain.weight", (64, WIDTH))
                add(f"{prefix}.loop_{component}_ctrl_forget.weight", (64, WIDTH))
        add(
            f"{prefix}.ffn_gate_up_exps.weight",
            (WIDTH, WIDTH, EXPERTS),
            width=WIDTH,
        )
        add(
            f"{prefix}.ffn_down_exps.weight",
            (1152, WIDTH, EXPERTS),
            width=1152,
        )
    return result


def verify(model_dir: Path, path: Path, target_format: str | None = None) -> None:
    metadata, tensors = read_gguf_directory(path)
    if target_format is None:
        by_file_type = {value: key for key, value in FILE_TYPES.items()}
        target_format = by_file_type.get(int(metadata["general.file_type"]))
        if target_format is None:
            raise ValueError(f"Unknown general.file_type {metadata['general.file_type']!r}")
    if target_format not in FORMAT_TYPES:
        raise ValueError(f"Unknown target format {target_format!r}")

    config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    weights = model_dir / "neutrino-2-mac.weights"
    if not weights.is_file():
        raise FileNotFoundError(weights)
    container = fv51.Container(weights)
    text = fv51.validate_model_contract(container)
    expected_metadata = dict(
        metadata_entries(text, config, model_dir, target_format)
    )
    if set(metadata) != set(expected_metadata):
        missing = sorted(set(expected_metadata) - set(metadata))
        extra = sorted(set(metadata) - set(expected_metadata))
        raise ValueError(
            f"metadata key mismatch: missing={missing[:8]} extra={extra[:8]}"
        )
    for key, expected in expected_metadata.items():
        actual = metadata[key]
        if isinstance(expected, float):
            if not isinstance(actual, (int, float)) or not math.isclose(
                float(actual), expected, rel_tol=1e-6, abs_tol=1e-7
            ):
                raise ValueError(f"{key}={actual!r}, expected {expected!r}")
        elif actual != expected:
            raise ValueError(f"{key}={actual!r}, expected {expected!r}")
    tokens = metadata["tokenizer.ggml.tokens"]
    if not isinstance(tokens, list) or len(tokens) != ACTIVE_VOCAB:
        raise ValueError("tokenizer vocabulary length does not match 200058")
    template = metadata["tokenizer.chat_template"]
    expected_template = (model_dir / "chat_template.jinja").read_text(encoding="utf-8")
    if template != expected_template:
        raise ValueError("embedded chat template differs from chat_template.jinja")

    expected = expected_tensors(target_format)
    if tensors.keys() != expected.keys():
        missing = sorted(expected.keys() - tensors.keys())
        extra = sorted(tensors.keys() - expected.keys())
        raise ValueError(f"tensor directory mismatch: missing={missing[:8]} extra={extra[:8]}")
    for name, wanted in expected.items():
        if tensors[name] != wanted:
            raise ValueError(f"{name}: {tensors[name]} != {wanted}")
    with path.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    print(
        json.dumps(
            {
                "path": str(path),
                "format": target_format,
                "size": path.stat().st_size,
                "tensors": len(tensors),
                "tensor_bytes": sum(item[2] for item in tensors.values()),
                "sha256": digest,
            },
            indent=2,
        )
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("gguf", type=Path)
    parser.add_argument("--format", choices=sorted(FORMAT_TYPES))
    opts = parser.parse_args()
    verify(opts.model_dir, opts.gguf, opts.format)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
