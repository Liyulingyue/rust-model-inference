"""The pinned reference for the DiT's towers.

The upstream's `acemusic/backend/pytorch/dit_tower.py` builds the DiT's
three towers out of Transformers' Qwen3.5 layers:

* `prompt_encoder` and `lyrics_encoder` -- two **causal** text stacks
  (hidden 1024, 24 layers, the same 3:1 GDN/attention mix as the language
  model) that encode the caption and the lyric;
* `model.transformer` -- the **bidirectional** main tower (hidden 2048, 24
  layers) whose last six layers carry the refiner weights.

This script transcribes the upstream's `Tower` and runs the two text
towers, so the engine's text encoding can be compared against the
reference's hidden states:

```sh
python tools/oracle/ace_music/reference_dit.py \
  --checkpoint models/ACE-Music-V1-Flash \
  --tower prompt --token-ids 248045,8678,198 --dump /tmp/prompt.bin
```

The main tower needs the flow model's window preparation, which this script
grows into as the engine's side lands.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open
from torch import nn
from transformers import Qwen3_5TextConfig
from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen


#: The refiner weights the upstream's `dit_refiner` expects on the main
#: tower's last layers.
REFINER_FIELDS = {
    "refiner_key": ((16, 2048), torch.bfloat16),
    "refiner_value": ((16, 2048), torch.bfloat16),
    "refiner_scale": ((), torch.float32),
}


def _load_refiner_buffers(layers, state, bidirectional: bool) -> bool:
    """The upstream's `_load_refiner_buffers`, transcribed."""
    present = {key for key in state if key.rsplit(".", 1)[-1] in REFINER_FIELDS}
    if not present:
        if bidirectional:
            raise ValueError("the main tower is missing its refiner buffers")
        return False
    expected = {f"layers.{i}.{name}" for i in range(18, 24) for name in REFINER_FIELDS}
    if not bidirectional or len(layers) != 24 or present != expected:
        raise ValueError("Expected refiner buffers only on DiT layers 18 through 23")
    for index in range(18, 24):
        for name, (shape, dtype) in REFINER_FIELDS.items():
            tensor = state[f"layers.{index}.{name}"]
            if tensor.shape != shape or tensor.dtype != dtype or not torch.isfinite(tensor).all():
                raise ValueError(f"Invalid refiner buffer layers.{index}.{name}")
            layers[index].register_buffer(name, tensor)
    return True


class Tower(nn.Module):
    """The upstream's `dit_tower.Tower`, transcribed.

    The checkpoint's tensors are loaded into Transformers' Qwen3.5 decoder
    layers, and the trained audio directions are applied on top: the
    attention layers become non-causal, the GDN's gate norm is the unfused
    Qwen one, and the last six layers read the refiner.
    """

    def __init__(self, spec, state, norm, device, *, bidirectional: bool):
        super().__init__()
        attention = "sdpa"
        config = Qwen3_5TextConfig.from_dict(dict(spec), attn_implementation=attention)
        self.attention = getattr(config, "_attn_implementation", attention)
        self.bidirectional = bidirectional
        with torch.device("meta"):
            self.layers = nn.ModuleList(
                qwen.Qwen3_5DecoderLayer(config, index) for index in range(config.num_hidden_layers)
            )
            self.norm = qwen.Qwen3_5RMSNorm(config.hidden_size, config.rms_norm_eps)
            for layer in self.layers:
                if hasattr(layer, "self_attn"):
                    layer.self_attn.is_causal = not bidirectional
                else:
                    gdn = layer.linear_attn
                    # The trained layer applies the unfused Qwen gate norm
                    # after the recurrence.
                    gdn.norm = qwen.Qwen3_5RMSNormGated(gdn.head_v_dim, eps=config.rms_norm_eps)

        self.has_refiner = _load_refiner_buffers(self.layers, state, bidirectional)
        self.load_state_dict({**state, "norm.weight": norm}, assign=True, strict=True)
        with torch.device(device):
            self.rotary = qwen.Qwen3_5TextRotaryEmbedding(config)
        self.requires_grad_(False)
        self.eval()

    def positions(self, length, dtype):
        """The upstream's `Tower.positions`: one position on all the axes."""
        device = self.rotary.inv_freq.device
        ids = torch.arange(length, device=device)[None, :]
        return self.rotary(torch.empty(0, device=device, dtype=dtype), ids)

    def forward(self, hidden, positions, mask=None, reverse=None, audio_start=None, dump=None):
        """The upstream's `Tower.forward`.

        `dump` collects the hidden states after every layer, which is what
        the engine's per-layer dump is compared against.
        """
        for index, layer in enumerate(self.layers):
            if dump is not None:
                dump.append(hidden.detach().to(torch.float32).clone())
                # The normed branch: the input every mixer sees.
                dump.append(
                    layer.input_layernorm(hidden).detach().to(torch.float32).clone()
                )
            if self.has_refiner and index >= 18:
                direction = reverse if index % 2 and hasattr(layer, "linear_attn") else None
                hidden = _refiner_layer(
                    layer, hidden, positions, mask, direction, audio_start, self.attention
                )
            elif hasattr(layer, "self_attn"):
                hidden = layer(hidden, position_embeddings=positions, attention_mask=mask)
            elif self.bidirectional and index % 2:
                hidden = layer(hidden[:, reverse], position_embeddings=positions)[:, reverse]
            else:
                hidden = layer(hidden, position_embeddings=positions)
            if dump is not None:
                dump.append(hidden.detach().to(torch.float32).clone())
        return self.norm(hidden)


def _refiner_attention(query, keys, values, attention):
    """The upstream's `_refiner_attention` (the SDPA path)."""
    batch = query.shape[0]
    return torch.nn.functional.scaled_dot_product_attention(
        query.contiguous(),
        keys.unsqueeze(0).expand(batch, -1, -1, -1).contiguous(),
        values.unsqueeze(0).expand(batch, -1, -1, -1).contiguous(),
    )


def _gdn_with_query(mixer, hidden):
    """The upstream's `_gdn_with_query`: the output and the post-conv query."""
    from torch.nn import functional as F

    output = mixer(hidden)
    width = mixer.key_dim
    projected = F.linear(hidden, mixer.in_proj_qkv.weight[:width]).transpose(1, 2)
    conv = mixer.conv1d
    bias = None if conv.bias is None else conv.bias[:width]
    kernel = getattr(mixer, "causal_conv1d_fn", qwen.causal_conv1d_fn)
    if kernel is None:
        q = F.conv1d(projected, conv.weight[:width], bias, padding=conv.padding, groups=width)
        q = F.silu(q[..., : hidden.shape[1]])
    else:
        q = kernel(projected, conv.weight[:width, 0], bias, activation=mixer.activation)
    return output, q.transpose(1, 2).reshape(*hidden.shape[:2], -1, mixer.head_k_dim)


def _attention_with_query(mixer, hidden, positions, mask):
    """The upstream's `_attention_with_query`: the output and the rotated query."""
    output, _ = mixer(hidden, position_embeddings=positions, attention_mask=mask)
    projected = mixer.q_proj(hidden).reshape(*hidden.shape[:2], -1, 2 * mixer.head_dim)
    query = mixer.q_norm(projected[..., : mixer.head_dim]).transpose(1, 2)
    query, _ = qwen.apply_rotary_pos_emb(query, query, *positions)
    return output, query.transpose(1, 2)


def _refiner_layer(layer, hidden, positions, mask, reverse, audio_start, attention):
    """The upstream's `_refiner_layer`."""
    normalized = layer.input_layernorm(hidden)
    if hasattr(layer, "self_attn"):
        mixed, query = _attention_with_query(layer.self_attn, normalized, positions, mask)
    else:
        scan = normalized if reverse is None else normalized[:, reverse]
        mixed, query = _gdn_with_query(layer.linear_attn, scan)
        if reverse is not None:
            mixed, query = mixed[:, reverse], query[:, reverse]

    heads, width = query.shape[-2:]
    keys = layer.refiner_key.unflatten(-1, (heads, width)).transpose(0, 1)
    values = layer.refiner_value.unflatten(-1, (heads, width)).transpose(0, 1)
    audio_q = query[:, audio_start:].transpose(1, 2)
    update = _refiner_attention(audio_q, keys, values, attention)
    update = update.transpose(1, 2).flatten(2)
    audio = mixed[:, audio_start:] + (layer.refiner_scale * update).to(mixed.dtype)
    residual = hidden + torch.cat((mixed[:, :audio_start], audio), dim=1)
    return residual + layer.mlp(layer.post_attention_layernorm(residual))


def text_tower(
    checkpoint: Path,
    which: str,
    token_ids: list[int],
    device: str = "cpu",
    dtype: torch.dtype = torch.bfloat16,
    dump: list | None = None,
):
    """Run one of the two text towers and return its hidden states.

    The release's towers are bfloat16, which is what the upstream runs them
    in. `--dtype float32` runs the same weights in float32, which is the
    engine's arithmetic and therefore the sharper comparison.
    """
    config = json.loads((checkpoint / "dit" / "config.json").read_text(encoding="utf-8"))
    prefix = f"{which}_encoder.transformer."
    state = {}
    norm = None
    embedding = None
    with safe_open(
        str(checkpoint / "dit" / "weights.safetensors"), framework="pt", device="cpu"
    ) as archive:
        for key in archive.keys():
            if key.startswith(prefix):
                state[key.removeprefix(prefix)] = archive.get_tensor(key)
            elif key == f"{which}_encoder.norm.weight":
                norm = archive.get_tensor(key)
            elif key == f"{which}_encoder.embed_tokens.weight":
                embedding = archive.get_tensor(key)
    if norm is None or embedding is None:
        raise ValueError(f"the {which} encoder is missing its norm or its embedding")
    tower = Tower(config["text_tower"], state, norm, device, bidirectional=False)
    tower = tower.to(dtype)
    table = nn.Embedding.from_pretrained(embedding).to(dtype)
    ids = torch.tensor([token_ids], dtype=torch.long)
    tokens = table(ids).to(device)
    layers = []
    with torch.no_grad():
        hidden = tower(
            tokens, tower.positions(ids.shape[1], tokens.dtype), dump=layers if dump is not None else None
        )
    if dump is not None:
        dump.extend(layers)
    return hidden


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, help="the release directory")
    parser.add_argument("--tower", choices=("prompt", "lyric"), default="prompt")
    parser.add_argument("--token-ids", required=True, help="a comma-separated list of ids")
    parser.add_argument("--dump", help="write the float32 hidden states to this path")
    parser.add_argument(
        "--layer-dump", help="write the hidden states after every layer to this path"
    )
    parser.add_argument(
        "--dtype",
        choices=("bfloat16", "float32"),
        default="bfloat16",
        help="the arithmetic the tower runs in (the release's is bfloat16)",
    )
    args = parser.parse_args()

    token_ids = [int(value) for value in args.token_ids.split(",") if value.strip()]
    dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float32
    layers = [] if args.layer_dump else None
    hidden = text_tower(
        Path(args.checkpoint), args.tower, token_ids, dtype=dtype, dump=layers
    )
    print(f"{args.tower} tower: {tuple(hidden.shape)}")
    if args.dump:
        hidden.to(torch.float32).numpy().astype("<f4").tofile(args.dump)
        print(f"wrote {hidden.numel()} float32 values to {args.dump}")
    if args.layer_dump:
        with open(args.layer_dump, "wb") as handle:
            for rows in layers:
                rows.to(torch.float32).numpy().astype("<f4").tofile(handle)
        print(f"wrote {len(layers)} layers to {args.layer_dump}")


if __name__ == "__main__":
    main()
