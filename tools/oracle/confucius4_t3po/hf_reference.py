"""Independent Transformers reference, BF16 weights widened to FP32, one layer at a time."""
import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open
from transformers.models.qwen2.modeling_qwen2 import (
    Qwen2Config, Qwen2DecoderLayer, Qwen2RMSNorm, Qwen2RotaryEmbedding,
)


def checkpoint_tensors(root):
    index = json.loads((root / "model.safetensors.index.json").read_bytes())["weight_map"]
    for filename in sorted(set(index.values())):
        with safe_open(root / filename, framework="pt", device="cpu") as shard:
            for key in shard.keys():
                yield key, shard.get_tensor(key)


@torch.inference_mode()
def run(root, cases, out, tensors):
    config = Qwen2Config.from_pretrained(root, local_files_only=True)
    config._attn_implementation = "eager"
    cache = {}

    def take(key):
        while key not in cache:
            name, tensor = next(tensors)
            if tensor.dtype != torch.bfloat16:
                raise ValueError(f"{name} is not BF16")
            cache[name] = tensor
        return cache.pop(key)

    # A causal full forward over the recorded history gives the teacher-forced
    # logits at every step. Right padding is always after the selected positions.
    tokens = [torch.tensor(c["ids"] + c["replay"][:-1]) for c in cases]
    ids = torch.nn.utils.rnn.pad_sequence(tokens, batch_first=True)
    hidden = take("model.embed_tokens.weight")[ids].float()
    length = ids.shape[1]
    positions = torch.arange(length).unsqueeze(0)
    rope = Qwen2RotaryEmbedding(config)(hidden, positions)
    mask = torch.full((1, 1, length, length), -torch.inf).triu(1)
    for i in range(config.num_hidden_layers):
        with torch.device("meta"):
            layer = Qwen2DecoderLayer(config, layer_idx=i)
        layer.load_state_dict({k: take(f"model.layers.{i}.{k}") for k in layer.state_dict()}, assign=True)
        hidden = layer.float().eval()(hidden, attention_mask=mask, position_embeddings=rope)[0]
        del layer
    norm = Qwen2RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
    norm.load_state_dict({"weight": take("model.norm.weight")})
    head = take("lm_head.weight")
    if cache or next(tensors, None) is not None:
        raise ValueError("unexpected tensors")
    out.mkdir(exist_ok=True, parents=True)
    for case, row in zip(cases, hidden, strict=True):
        selected = norm(row[len(case["ids"]) - 1:][:len(case["replay"])])
        logits = torch.cat([selected @ block.float().T for block in head.split(8192)], dim=1)
        print(case["name"], logits.argmax(dim=-1).tolist(), flush=True)
        for step, values in enumerate(logits):
            values.numpy().tofile(out / f"{case['name']}.{step}.f32")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("fixtures", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(6)
    manifest = args.out / "hf-cases.json"
    raw = (args.fixtures / "cases.json").read_bytes()
    cases = json.loads(raw)
    manifest.unlink(missing_ok=True)
    run(args.checkpoint, [c for c in cases if c["replay"]], args.out, checkpoint_tensors(args.checkpoint))
    manifest.write_bytes(raw)


if __name__ == "__main__":
    main()
