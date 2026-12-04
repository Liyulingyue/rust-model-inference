#!/usr/bin/env python3
"""Replay the official first MoE router with the captured Ming Image activations."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open


def read_tensor(trace, name, kind="f32"):
    shape = tuple(map(int, (trace / f"{name}.shape").read_text().split()))
    dtype = {"f32": "<f4", "u32": "<u4"}[kind]
    return torch.from_numpy(np.fromfile(trace / f"{name}.{kind}", dtype).reshape(shape)).cuda()


def stable_experts(groups, adjusted, config):
    selected = groups.argsort(dim=-1, descending=True, stable=True)[:, :config.topk_group]
    mask = torch.zeros_like(groups, dtype=torch.bool).scatter_(1, selected, True)
    mask = mask.unsqueeze(-1).expand(-1, -1, config.num_experts // config.n_group)
    masked = adjusted.masked_fill(~mask.reshape_as(adjusted), float("-inf"))
    values, ids = masked.sort(dim=-1, descending=True, stable=True)
    return ids[:, :config.num_experts_per_tok], values


def sets_differ(left, right):
    return (left.sort(dim=-1).values != right.sort(dim=-1).values).any(dim=-1)


def probe(trace, name, gate, config):
    dtype = torch.bfloat16
    x = read_tensor(trace, "text_mllm_layer1.router_input").to(dtype)
    tokens = read_tensor(trace, "text_token_ids", "u32").long()
    used = tokens == config.image_patch_token if name == "image_gate" else tokens != config.image_patch_token
    prefix = f"text_mllm_layer1.{name}"
    recorded = read_tensor(trace, f"{prefix}_indices", "u32").long()
    weights = read_tensor(trace, f"{prefix}_weights")
    logits = read_tensor(trace, f"{prefix}_logits").to(dtype)
    with torch.inference_mode(), torch.autocast("cuda", dtype=dtype):
        ids, _, replayed_logits = gate(x)
        adjusted = logits.sigmoid() + gate.expert_bias
        groups = adjusted.view(len(x), config.n_group, -1).topk(2, dim=-1)[0].sum(dim=-1)
        stable, sorted_experts = stable_experts(groups, adjusted, config)
        rounded, _ = stable_experts(groups.to(dtype).float(), adjusted, config)
        repeated = [gate.group_limited_topk(adjusted)[1] for _ in range(25)]
    with torch.inference_mode():
        f32_ids, _, f32_logits = gate(x.float())
    sorted_groups = groups.sort(dim=-1, descending=True).values
    group_cutoff = config.topk_group
    expert_cutoff = config.num_experts_per_tok
    lost_weights = weights * ~(recorded.unsqueeze(-1) == stable.unsqueeze(1)).any(dim=-1)
    lost_weights = lost_weights.sum(dim=-1)[used]
    counts = {
        "group_boundary_ties": sorted_groups[:, group_cutoff - 1] == sorted_groups[:, group_cutoff],
        "expert_boundary_ties": sorted_experts[:, expert_cutoff - 1] == sorted_experts[:, expert_cutoff],
        "repeated_topk_set_difference": torch.stack([sets_differ(recorded, item) for item in repeated]).any(dim=0),
        "lower_id_tie_set_difference": sets_differ(recorded, stable),
        "rounded_group_sum_set_difference": sets_differ(recorded, rounded),
        "f32_gate_set_difference": sets_differ(recorded, f32_ids),
        "replayed_gate_logit_difference": (logits != replayed_logits).any(dim=1),
        "replayed_gate_set_difference": sets_differ(recorded, ids),
    }
    return {
        "trace": str(trace), "gate": name, "active_rows": int(used.sum()),
        **{name: int((rows & used).sum()) for name, rows in counts.items()},
        "lower_id_mean_weight_mass_difference": float(lost_weights.mean()),
        "lower_id_max_weight_mass_difference": float(lost_weights.max()),
        "f32_gate_logit_dtype": str(f32_logits.dtype),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--oracle", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("trace", type=Path, nargs="+")
    args = parser.parse_args()
    sys.path.insert(0, str(args.oracle.resolve()))
    from configuration_bailing_moe_v2 import BailingMoeV2Config
    from modeling_bailing_moe_v2 import BailingMoeV2Gate

    mllm = args.model / "mllm"
    config = BailingMoeV2Config.from_dict(json.loads((mllm / "config.json").read_text())["llm_config"])
    index = json.loads((mllm / "model.safetensors.index.json").read_text())["weight_map"]
    results = []
    for name in ("gate", "image_gate"):
        gate = BailingMoeV2Gate(config).to("cuda", dtype=torch.bfloat16).eval()
        for param in ("weight", "expert_bias"):
            key = f"model.model.layers.{config.first_k_dense_replace}.mlp.{name}.{param}"
            with safe_open(mllm / index[key], framework="pt") as file, torch.no_grad():
                getattr(gate, param).copy_(file.get_tensor(key))
        results.extend(probe(trace, name, gate, config) for trace in args.trace)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
