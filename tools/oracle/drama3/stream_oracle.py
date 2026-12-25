"""Run the pinned Drama 3 CPU oracle with one layer resident at a time.

Default: compare against the tiny fixture. For a checkpoint with only shard 1:
    .venv/bin/python -B tools/oracle/drama3/stream_oracle.py models/drama-3 \
        --layers 2 --output target/drama3/prefix.json
Omit --layers for the two-frame oracle. --trace adds the first layer's hidden
states and each layer's actual routed experts and probability margins.
"""

import argparse
import json
from functools import lru_cache
from pathlib import Path

import fixture


class PrefixComplete(Exception):
    """Stop before touching weights past the requested layer prefix."""


class Shards:
    def __init__(self, directory):
        self.directory = directory
        index = directory / "model.safetensors.index.json"
        self.files = json.loads(index.read_text())["weight_map"]

    @lru_cache(maxsize=1)
    def open(self, name):
        from safetensors import safe_open

        if Path(name).name != name or not name.endswith(".safetensors"):
            raise ValueError(f"invalid shard filename {name}")
        return safe_open(self.directory / name, framework="pt", device="cpu")

    def __getitem__(self, key):
        return self.open(self.files[key]).get_tensor(key)

    def load(self, module, prefix):
        # The original expert module stays on meta. Its forward still handles
        # dispatch, grouping, activations and accumulation using our lazy rows.
        state = {
            name: self[prefix + name].float()
            for name, _ in module.named_parameters()
            if not name.startswith("mlp.experts.")
        }
        module.load_state_dict(state, strict=False, assign=True)

    def expert_reader(self, prefix):
        import torch
        from fish_speech.models.text2semantic.fish_omni.moe import dequantize_fp8_blocks

        def read(index, dtype):
            # Upstream passes one expert in grouped prefill and a vector in decode.
            if isinstance(index, torch.Tensor):
                pairs = [read(i, dtype) for i in index.tolist()]
                return tuple(torch.stack(group) for group in zip(*pairs))

            def projection(part):
                key = f"{prefix}mlp.experts.{index}.{part}_proj."
                return dequantize_fp8_blocks(
                    self[key + "weight"], self[key + "weight_scale_inv"], dtype,
                )

            return torch.cat((projection("gate"), projection("up"))), projection("down")

        return read


def stream_layer(layer, store, prefix, *, index=None, trace=None, limit=None):
    text = index is not None
    if text:
        # The official backbone takes the layer's device from this small vector
        # before invoking its forward hooks, including during cache allocation.
        layer.input_layernorm.to_empty(device="cpu")
        layer.mlp.experts.expert_weights = store.expert_reader(prefix)

    def load(module, _args):
        store.load(module, prefix)
        if hasattr(module, "transformer_layer"):
            attention = module.transformer_layer.attention
            if attention.k_cache.is_meta:
                attention.setup_cache(attention.k_cache.shape[-2])

    def release(module, _args, output):
        # Official KV, convolution and recurrent states are ordinary attributes,
        # not parameters or registered buffers, so they survive to_empty.
        module.to_empty(device="meta")
        # Consecutive layers can share multi-GB files. Drop the map as well
        # as the F32 copies rather than retaining previous layers' pages.
        store.open.cache_clear()
        if text:
            module.input_layernorm.to_empty(device="cpu")
            if trace is not None:
                event = trace["layers"][-1]
                if index == 0 or limit:
                    event["hidden"] = output[0].tolist()
                else:
                    event["last_hidden"] = output[0, -1].tolist()
            if index + 1 == limit:
                raise PrefixComplete

    if text and trace is not None:
        def routing(_module, _args, logits):
            k = layer.mlp.top_k
            top = logits.softmax(-1).topk(k + 1).values
            trace["layers"].append({
                "layer": index,
                "margin": (top[:, k - 1] - top[:, k]).tolist(),
            })

        def selected(_module, args):
            trace["layers"][-1]["experts"] = args[1].tolist()

        layer.mlp.gate.register_forward_hook(routing)
        layer.mlp.experts.register_forward_pre_hook(selected)
    layer.register_forward_pre_hook(load)
    layer.register_forward_hook(release)


def run(args):
    import torch
    from tokenizers import Tokenizer
    from fish_speech.models.text2semantic.fish_omni.backbone import FishOmniBackbone
    from fish_speech.models.text2semantic.fish_omni.config import FishOmniConfig
    from fish_speech.models.text2semantic.fish_omni.generate import build_drama3_prompt
    from fish_speech.models.text2semantic.fish_omni.model import FishOmniModel
    from fish_speech.models.text2semantic.fish_omni.tower import (
        FishOmniAudioDecoder,
        TOWER_CHECKPOINT_PREFIXES,
    )

    store = Shards(args.checkpoint)
    config = json.loads((args.checkpoint / "config.json").read_text())
    cfg = FishOmniConfig.from_dict(config)
    if not cfg.fp8_experts:
        raise ValueError("the streaming reader expects per-expert FP8 checkpoints")
    tokenizer = Tokenizer.from_file(str(args.checkpoint / "tokenizer.json"))
    if args.layers is not None and not 1 <= args.layers <= cfg.text.num_hidden_layers:
        raise ValueError("requested layer prefix is outside the backbone")
    trace = {"layers": []} if args.trace or args.layers else None
    with torch.device("meta"):
        backbone = FishOmniBackbone(cfg.text, dtype=torch.float32)
    prefix = "model.language_model."
    if args.layers:
        backbone.model.layers = backbone.model.layers[:args.layers]
    for i, layer in enumerate(backbone.model.layers):
        stream_layer(
            layer, store, f"{prefix}layers.{i}.", index=i, trace=trace, limit=args.layers,
        )

    def embed(ids):
        return store[prefix + "embed_tokens.weight"].index_select(0, ids).float()

    backbone.embed = embed
    if args.layers:
        prompt = build_drama3_prompt(fixture.TEXT, tokenizer, cfg)
        x = embed(prompt[:, 0])
        trace["embedding"] = x.tolist()
        backbone.setup_caches(1, len(x))
        try:
            backbone(inputs_embeds=x[None])
        except PrefixComplete:
            return {
                "seed": fixture.SEED, "text": fixture.TEXT, "oracle": fixture.PIN,
                "torch": str(torch.__version__), "input_ids": prompt[:, 0].tolist(),
                "trace": trace,
            }
        raise RuntimeError("did not stop after the requested layer prefix")

    class CandidateHead(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.ids = torch.tensor([
                cfg.eos_token_id, *range(cfg.semantic_start_token_id, cfg.semantic_end_token_id + 1),
            ])
            self.weight = store["lm_head.weight"].index_select(0, self.ids).float()

        def forward(self, x):
            output = x.new_full((len(x), cfg.text.vocab_size), -torch.inf)
            output[:, self.ids] = torch.nn.functional.linear(x, self.weight)
            return output

    store.load(backbone.model.norm, prefix + "norm.")
    backbone.lm_head = CandidateHead()
    with torch.device("meta"):
        tower = FishOmniAudioDecoder(cfg, dtype=torch.float32)
    for key, local in TOWER_CHECKPOINT_PREFIXES.items():
        group = getattr(tower, local.rstrip("."))
        if group is tower.codebook_embeddings:
            store.load(group, key)
        else:
            for i, layer in enumerate(group):
                stream_layer(layer, store, f"{key}{i}.")
    model = FishOmniModel(cfg, backbone, tower, tokenizer).eval()
    result = fixture.run_reference(model, args.frames)
    if trace is not None:
        result["trace"] = trace
    return result


def check(result, expected):
    import torch

    for key in ("input_ids", "frames"):
        if result[key] != expected[key]:
            raise ValueError(f"{key} changed")
    for key in ("hidden", "logits", "residual_logits"):
        a, b = torch.tensor(result[key]), torch.tensor(expected[key])
        torch.testing.assert_close(a, b, rtol=0.0, atol=1e-5)
        print(key, "max_abs", (a - b).abs().max().item())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", nargs="?", type=Path, default=fixture.OUT)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--layers", type=int)
    parser.add_argument("--frames", type=int, default=2, help="greedy generation budget, stop at EOS")
    parser.add_argument("--trace", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.frames <= 2048:
        parser.error("--frames must be 1..2048")
    if (args.layers or args.trace or args.frames != 2 or args.checkpoint.resolve() != fixture.OUT) and not args.output:
        parser.error("supply --output for a trace or external checkpoint")
    if args.output and args.output.resolve() == fixture.OUT / "expected.json":
        parser.error("do not overwrite the reference output")
    fixture.prepare_reference()
    import torch

    with torch.inference_mode():
        data = run(args)
    if args.output:
        args.output.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False) + "\n")
    if not args.layers and args.frames == 2 and args.checkpoint.resolve() == fixture.OUT:
        check(data, json.loads((fixture.OUT / "expected.json").read_text()))
    print("input_ids", data["input_ids"])
    if "frames" in data:
        print("finish", data["finish_reason"], "frames", data["frames"])


if __name__ == "__main__":
    main()
