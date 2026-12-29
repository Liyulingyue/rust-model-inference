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


def main_tower(
    checkpoint: Path,
    token_rows: int,
    dtype: torch.dtype = torch.float32,
    dump: list | None = None,
):
    """Run the **main** tower over a deterministic input and return its output.

    The main tower is the diffusion transformer's backbone: hidden 2048, 24
    layers, a *bidirectional* attention and a gated delta net whose odd
    layers scan the sequence backwards. Its last six layers read the
    refiner.

    The input is a seeded normal sample, so both sides can be handed the
    same rows without a checkpoint.
    """
    config = json.loads((checkpoint / "dit" / "config.json").read_text(encoding="utf-8"))
    state = {}
    norm = None
    with safe_open(
        str(checkpoint / "dit" / "weights.safetensors"), framework="pt", device="cpu"
    ) as archive:
        for key in archive.keys():
            if key.startswith("model.transformer."):
                state[key.removeprefix("model.transformer.")] = archive.get_tensor(key)
            elif key == "model.final_norm.weight":
                norm = archive.get_tensor(key)
    if norm is None:
        raise ValueError("the main tower is missing its final norm")
    tower = Tower(config["tower"], state, norm, "cpu", bidirectional=True).to(dtype)

    generator = torch.Generator().manual_seed(1234)
    hidden = torch.randn(1, token_rows, config["tower"]["hidden_size"], generator=generator)
    hidden = hidden.to(dtype)
    positions = tower.positions(token_rows, hidden.dtype)
    reverse = torch.arange(token_rows - 1, -1, -1, device="cpu", dtype=torch.long)
    layers = []
    with torch.no_grad():
        out = tower(hidden, positions, reverse=reverse, audio_start=0, dump=layers)
    if dump is not None:
        dump.extend(layers)
    return hidden, out


class TimestepEmbedding(nn.Module):
    """The upstream's `dit_model.TimestepEmbedding`, transcribed."""

    def __init__(self, hidden_dim: int, frequency_embedding_size: int = 256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_dim, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(t, dim, max_period=10000):
        half = dim // 2
        freqs = torch.exp(
            -torch.log(torch.tensor(max_period))
            * torch.arange(start=0, end=half, dtype=torch.float32)
            / half
        ).to(device=t.device)
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, t):
        original_shape = t.shape
        t_flat = t.reshape(-1)
        t_freq = self.timestep_embedding(t_flat, self.frequency_embedding_size)
        t_freq = t_freq.to(dtype=self.mlp[0].weight.dtype)
        t_emb = self.mlp(t_freq)
        return t_emb.reshape(*original_shape, -1)


class FlowText2Music(nn.Module):
    """The upstream's `dit_model.FlowText2Music`, transcribed."""

    def __init__(self, hidden, text_width, state):
        super().__init__()
        self.target_proj = nn.Linear(128, hidden)
        self.src_proj = nn.Linear(128, hidden)
        self.proj_in = nn.Conv1d(4 * hidden, hidden, 1)
        self.proj_out = nn.ConvTranspose1d(hidden, hidden, 1)
        self.prompt_proj = nn.Linear(text_width, hidden)
        self.lyric_proj = nn.Linear(text_width, hidden)
        self.flow_head = nn.Linear(hidden, 128)
        self.t_embed = TimestepEmbedding(hidden)
        self.embeddings = nn.Module()
        for name in ("mask_embed", "time_embed", "ace_music_token_embed"):
            size, width = state[f"embeddings.{name}.weight"].shape
            setattr(self.embeddings, name, nn.Embedding(size, width))
        music_width = self.embeddings.ace_music_token_embed.embedding_dim
        self.embeddings.ace_music_token_proj = nn.Linear(music_width, hidden, bias=False)
        self.vocal_ref_encoder = nn.Module()
        self.vocal_ref_encoder.null_token = nn.Parameter(torch.empty(1, 1, hidden))

    def prepare_window(self, source, chunk_mask, music_tokens, prompt, lyric):
        """The upstream's `prepare_window`, transcribed."""
        dtype = self.proj_in.weight.dtype
        length = len(source)
        device = source.device
        pos = torch.arange(length, device=device)
        table = self.embeddings.time_embed
        marks = torch.where(pos % 5 == 0, (pos // 5 + 1).clamp_max(table.num_embeddings - 1), 0)
        src_emb = self.src_proj(source.to(dtype))
        mask_emb = self.embeddings.mask_embed(chunk_mask)
        time_emb = table(marks)
        static_tail = torch.cat([src_emb, mask_emb, time_emb], dim=-1)
        music_h = self.embeddings.ace_music_token_proj(
            self.embeddings.ace_music_token_embed(music_tokens)
        )
        prompt_h = self.prompt_proj(prompt)
        lyric_h = self.lyric_proj(lyric)
        vocal = self.vocal_ref_encoder.null_token.to(prompt_h.dtype)
        prefix_h = torch.cat([prompt_h, lyric_h, vocal], dim=1)
        total_len = prefix_h.shape[1] + 1 + length
        positions = self.transformer.positions(total_len, prefix_h.dtype)
        reverse = torch.arange(total_len - 1, -1, -1, device=device, dtype=torch.long)
        return prefix_h, static_tail, music_h, positions, reverse

    def forward(
        self,
        value,
        source,
        chunk_mask,
        music_tokens,
        time,
        prompt,
        lyric,
        *,
        prepared=None,
        dump=None,
        window_dump=None,
    ):
        """The upstream's `forward`, transcribed."""
        from torch.nn import functional as F

        if prepared is None:
            prepared = self.prepare_window(source, chunk_mask, music_tokens, prompt, lyric)
        prefix_h, static_tail, music_h, positions, reverse = prepared
        dtype = self.proj_in.weight.dtype
        length = value.shape[0]
        target_emb = self.target_proj(value.to(dtype))
        audio_4d_flat = torch.cat([target_emb, static_tail], dim=-1)
        audio_h = F.linear(audio_4d_flat, self.proj_in.weight[:, :, 0], self.proj_in.bias) + music_h
        time_h = self.t_embed(time).unsqueeze(1)
        packed = torch.cat([prefix_h, time_h, audio_h.unsqueeze(0)], dim=1)
        if window_dump is not None:
            window_dump.extend(
                [
                    prefix_h.detach().to(torch.float32).reshape(-1),
                    time_h.detach().to(torch.float32).reshape(-1),
                    audio_h.detach().to(torch.float32).reshape(-1),
                ]
            )
        hidden = self.transformer(
            packed,
            positions,
            reverse=reverse,
            audio_start=packed.shape[1] - length,
            dump=dump,
        )
        audio_out = hidden[0, -length:]
        depatched = F.linear(audio_out, self.proj_out.weight[:, :, 0].T, self.proj_out.bias)
        return self.flow_head(depatched)


def flow_model(
    checkpoint: Path,
    frames: int,
    dtype: torch.dtype = torch.float32,
    seed: int = 1234,
):
    """Run the flow model's **forward** over a deterministic window.

    The window is the upstream's: the prompt and the lyric are seeded
    normal samples, the music tokens are seeded ids and the time is a fixed
    fraction of the flow.  The engine's window is handed the same rows.
    """
    config = json.loads((checkpoint / "dit" / "config.json").read_text(encoding="utf-8"))
    tower_spec = config["tower"]
    text_spec = config["text_tower"]
    tower_state = {}
    wrapper_state = {}
    norm = None
    with safe_open(
        str(checkpoint / "dit" / "weights.safetensors"), framework="pt", device="cpu"
    ) as archive:
        for key in archive.keys():
            if key.startswith("model.transformer."):
                tower_state[key.removeprefix("model.transformer.")] = archive.get_tensor(key)
            elif key == "model.final_norm.weight":
                norm = archive.get_tensor(key)
            elif key.startswith("model."):
                wrapper_state[key.removeprefix("model.")] = archive.get_tensor(key)
    tower = Tower(tower_spec, tower_state, norm, "cpu", bidirectional=True).to(dtype)
    with torch.device("meta"):
        model = FlowText2Music(
            tower_spec["hidden_size"], text_spec["hidden_size"], wrapper_state
        )
    model.load_state_dict(wrapper_state, strict=True, assign=True)
    model.transformer = tower
    model = model.to(dtype).eval().requires_grad_(False)

    generator = torch.Generator().manual_seed(seed)
    hidden = tower_spec["hidden_size"]
    text_width = text_spec["hidden_size"]
    prompt = torch.randn(1, 3, text_width, generator=generator).to(dtype)
    lyric = torch.randn(1, 4, text_width, generator=generator).to(dtype)
    value = torch.randn(frames, 128, generator=generator).to(dtype)
    source = torch.randn(frames, 128, generator=generator).to(dtype)
    chunk_mask = torch.ones(frames, dtype=torch.long)
    music_tokens = torch.randint(
        0, 32768, (frames,), generator=generator, dtype=torch.long
    )
    time = torch.tensor([0.375], dtype=torch.float32)
    return model, {
        "value": value,
        "source": source,
        "chunk_mask": chunk_mask,
        "music_tokens": music_tokens,
        "time": time,
        "prompt": prompt,
        "lyric": lyric,
    }



#: The header of the flow window the engine is handed.
FLOW_MAGIC = 0x524D4946
FLOW_VERSION = 1


def write_flow_input(path: Path, window: dict, hidden: int, text_width: int, latent: int) -> None:
    """Write the flow window in the layout the engine reads.

    The header is eight little-endian ``u32`` -- the magic, the version,
    the frame count, the prompt and lyric row counts, the tower's width,
    the text towers' width and the latent width -- and the arrays follow in
    a fixed order: the value, the source, the prompt, the lyric, the music
    tokens, the chunk mask and the time.
    """
    import struct

    frames = window["value"].shape[0]
    prompt_rows = window["prompt"].shape[1]
    lyric_rows = window["lyric"].shape[1]
    with path.open("wb") as handle:
        handle.write(
            struct.pack(
                "<8I",
                FLOW_MAGIC,
                FLOW_VERSION,
                frames,
                prompt_rows,
                lyric_rows,
                hidden,
                text_width,
                latent,
            )
        )
        for name in ("value", "source"):
            window[name].to(torch.float32).numpy().astype("<f4").tofile(handle)
        for name in ("prompt", "lyric"):
            window[name].to(torch.float32).numpy().astype("<f4").tofile(handle)
        window["music_tokens"].to(torch.int64).numpy().astype("<u8").tofile(handle)
        window["chunk_mask"].to(torch.int64).numpy().astype("<u8").tofile(handle)
        window["time"].to(torch.float32).numpy().astype("<f4").tofile(handle)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, help="the release directory")
    parser.add_argument("--tower", choices=("prompt", "lyric"), default="prompt")
    parser.add_argument("--token-ids", help="a comma-separated list of ids")
    parser.add_argument("--dump", help="write the float32 hidden states to this path")
    parser.add_argument(
        "--layer-dump", help="write the hidden states after every layer to this path"
    )
    parser.add_argument("--main", action="store_true", help="run the main tower")
    parser.add_argument("--rows", type=int, default=8, help="the main tower's row count")
    parser.add_argument(
        "--output-dump", help="write the main tower's final hidden states to this path"
    )
    parser.add_argument("--flow", action="store_true", help="run the flow model's forward")
    parser.add_argument("--flow-input", help="write the flow window to this path")
    parser.add_argument(
        "--window-dump",
        help="write the packed window's parts (prefix, timestep, audio) to this path",
    )
    parser.add_argument(
        "--dtype",
        choices=("bfloat16", "float32"),
        default="bfloat16",
        help="the arithmetic the tower runs in (the release's is bfloat16)",
    )
    args = parser.parse_args()

    token_ids = [
        int(value) for value in (args.token_ids or "").split(",") if value.strip()
    ]
    dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float32
    if args.flow:
        model, window = flow_model(Path(args.checkpoint), args.rows, dtype=dtype)
        layers = []
        window_dump = []
        with torch.no_grad():
            velocity = model(window["value"], window["source"], window["chunk_mask"],
                             window["music_tokens"], window["time"], window["prompt"],
                             window["lyric"], dump=layers, window_dump=window_dump)
        print(f"flow velocity: {tuple(velocity.shape)}")
        if args.window_dump:
            with open(args.window_dump, "wb") as handle:
                for block in window_dump:
                    block.numpy().astype("<f4").tofile(handle)
            print(f"wrote the window's parts to {args.window_dump}")
        if args.flow_input:
            config = json.loads(
                (Path(args.checkpoint) / "dit" / "config.json").read_text(encoding="utf-8")
            )
            write_flow_input(
                Path(args.flow_input),
                window,
                config["tower"]["hidden_size"],
                config["text_tower"]["hidden_size"],
                128,
            )
            print(f"wrote the window to {args.flow_input}")
        if args.dump:
            velocity.to(torch.float32).numpy().astype("<f4").tofile(args.dump)
            print(f"wrote the velocity to {args.dump}")
        if args.layer_dump:
            with open(args.layer_dump, "wb") as handle:
                for rows in layers:
                    rows.to(torch.float32).numpy().astype("<f4").tofile(handle)
            print(f"wrote {len(layers)} layers to {args.layer_dump}")
        return
    if args.main:
        layers = []
        hidden, out = main_tower(
            Path(args.checkpoint), args.rows, dtype=dtype, dump=layers
        )
        print(f"main tower: {tuple(out.shape)}")
        if args.dump:
            hidden.to(torch.float32).numpy().astype("<f4").tofile(args.dump)
            print(f"wrote the input rows to {args.dump}")
        if args.layer_dump:
            with open(args.layer_dump, "wb") as handle:
                for rows in layers:
                    rows.to(torch.float32).numpy().astype("<f4").tofile(handle)
            print(f"wrote {len(layers)} layers to {args.layer_dump}")
        if args.output_dump:
            out.to(torch.float32).numpy().astype("<f4").tofile(args.output_dump)
            print(f"wrote the output to {args.output_dump}")
        return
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
