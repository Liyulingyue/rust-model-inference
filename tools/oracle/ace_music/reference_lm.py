"""The ACE-Music language model stage, on stock PyTorch.

This is the reference the engine is compared against.  It is transcribed from
the pinned upstream files, not paraphrased:

* ``acemusic/lm/flash_loop.py`` -- the physical-to-logical layer map
  (``CORE = range(8, 16)``) and the boundary's write,
  ``(hidden @ projection.T) * scale``.
* ``acemusic/backend/pytorch/lm_transformers.py`` -- the portable runtime this
  script mirrors: the same weight loading, the same loop boundary, the same
  prompt, the same depth of two.
* ``acemusic/backend/pytorch/loop_boundary.py`` -- the orthogonal injection.
* ``acemusic/lm/contract.py`` -- the prompt format and the music vocabulary.
* ``acemusic/lm/loop_config.py`` -- the loop's layout and its epsilon.

```bash
python tools/oracle/ace_music/reference_lm.py \
  --checkpoint models/ACE-Music-V1-Flash \
  --caption "a warm acoustic guitar" --lyrics "[Instrumental]" \
  --max-tokens 8 --depth 2
```

The script prints the prompt's token ids, the generated token ids (one line
per step) and the top of the first step's distribution.  The generated ids
are the parity gate: the engine has to produce the same ones.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import torch
import torch.nn as nn

# --- the upstream's loop -------------------------------------------------

PREFIX = tuple(range(0, 8))
CORE = tuple(range(8, 16))
SUFFIX = tuple(range(16, 24))
#: The upstream's table covers this many positions.
CONTEXT = 24576

SAMPLES = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}


def logical_layout(depth: int) -> tuple[int, ...]:
    """The upstream's expansion of the physical stack."""
    return (*PREFIX, *(CORE * depth), *SUFFIX)


def inject(state: torch.Tensor, decay: torch.Tensor, write: torch.Tensor, epsilon):
    """The upstream's ``loop_boundary.inject``."""
    retained = state * decay
    if epsilon is not None:
        value, anchor = retained.float(), write.float()
        coefficient = (value * anchor).sum(dim=-1, keepdim=True) / (
            anchor.square().sum(dim=-1, keepdim=True) + epsilon
        )
        retained = (value - coefficient * anchor).to(retained.dtype)
    return retained + write


# --- the upstream's prompt ----------------------------------------------

SYSTEM_PROMPT = "# Instruction\nGenerate audio semantic tokens based on the given conditions:\n\n"
MUSIC_TOKEN_RATE_HZ = 25
MUSIC_TOKEN_VOCAB = 32_768


def prepare_user_prompt(caption: str, lyrics: str) -> str:
    """The upstream's ``contract.prepare_user_prompt``."""
    caption = caption.lstrip("﻿").strip()
    if not caption:
        raise ValueError("LM caption cannot be empty")
    normalized = lyrics.lstrip("﻿").replace("\r\n", "\n").replace("\r", "\n")
    normalized = "\n".join(line.strip() for line in normalized.splitlines())
    if not normalized:
        normalized = "[Instrumental]"
    prompt = f"# Caption\n{caption}\n\n# Lyric\n{normalized}\n"
    return prompt[:4096]


def build_chat_prompt(user_prompt: str) -> str:
    """The upstream's ``contract.build_chat_prompt``."""
    return (
        f"<|im_start|>system\n{SYSTEM_PROMPT.rstrip()}<|im_end|>\n"
        f"<|im_start|>user\n{user_prompt}<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


# --- the upstream's loop boundary ----------------------------------------


class LoopInjection(nn.Module):
    """The learned boundary of the loop: projection, step width and decay, and the table."""

    def __init__(self, directory: Path, width: int, context: int, dtype) -> None:
        super().__init__()
        directory = Path(directory)
        config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
        epsilon = None
        if config.get("injection") == "orthoinj":
            epsilon = float(config["ortho_eps"])
            if not math.isfinite(epsilon) or epsilon <= 0:
                raise ValueError(f"Expected a positive finite ortho_eps in {directory}")
        self.ortho_eps = epsilon

        from safetensors.torch import load_file

        saved = load_file(str(directory / "weights.safetensors"))
        if set(saved) != {"projection.weight", "log_a", "dt_bias"}:
            raise ValueError(f"unexpected loop parameter names: {sorted(saved)}")
        projection, log_a, dt_bias = (saved[name] for name in ("projection.weight", "log_a", "dt_bias"))
        if projection.shape != (width, width) or log_a.shape != (width,) or dt_bias.shape != (width,):
            raise ValueError("the loop's injection dimensions differ from the decoder")

        step = torch.nn.functional.softplus(dt_bias.float())
        self.register_buffer("projection", projection.to(dtype).contiguous())
        self.register_buffer("scale", step.to(dtype))
        self.register_buffer("decay", torch.exp(-step * log_a.float().exp()).to(dtype))

        # The released checkpoint carries no table; the reference builds it from
        # this seed exactly as the vLLM adapter does, so both runtimes start
        # from the same state.
        generator = torch.Generator(device="cpu").manual_seed(42)
        initial = torch.randn(context, width, generator=generator) / math.sqrt(width)
        self.register_buffer("initial_state", initial.to(dtype).contiguous())
        self.write = None


class Boundary(nn.Module):
    """A core visit preceded by the loop boundary.

    The first visit writes ``P(hidden) * scale`` and starts from the position
    table; the second reuses that write and only decays the hidden state it
    was given.
    """

    def __init__(self, layer, loop, *, first: bool) -> None:
        super().__init__()
        self.layer = layer
        self.loop = loop
        self.first = first

    def forward(
        self,
        hidden_states,
        position_embeddings,
        attention_mask=None,
        position_ids=None,
        **kwargs,
    ):
        loop = self.loop
        if self.first:
            loop.write = (hidden_states @ loop.projection.T) * loop.scale
            length = hidden_states.shape[1]
            # The first token of this call. The model hands every layer the text positions.
            start = int(position_ids[0, 0]) if position_ids is not None else 0
            state = loop.initial_state[start : start + length].to(hidden_states.dtype)
        else:
            if loop.write is None:
                raise RuntimeError("the second core visit ran without the first one in the same forward")
            state = hidden_states
        return self.layer(
            inject(state, loop.decay, loop.write, loop.ortho_eps),
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            position_ids=position_ids,
            **kwargs,
        )


# --- the upstream's weight loading ---------------------------------------


def load_looped_model(checkpoint: Path, *, device, dtype):
    """Build the released text checkpoint as a looped ``Qwen3_5ForCausalLM``."""
    from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

    checkpoint = Path(checkpoint)
    raw = json.loads((checkpoint / "config.json").read_text(encoding="utf-8"))
    options = dict(raw.get("text_config") or raw)
    depth = 2
    types = options["layer_types"]
    if len(types) != len(PREFIX) + len(CORE) + len(SUFFIX):
        raise ValueError(f"the loop needs the original 24-layer Qwen3.5-2B, not {len(types)} layers")
    layout = logical_layout(depth)
    options["layer_types"] = [types[layer] for layer in layout]
    options["num_hidden_layers"] = len(layout)
    options["dtype"] = dtype
    config = Qwen3_5TextConfig(**options)

    with torch.device("meta"):
        model = Qwen3_5ForCausalLM(config)

    from safetensors.torch import load_file

    weights = load_file(str(checkpoint / "model.safetensors"), device=str(device))
    prefix = "model.language_model."
    canonical = {physical: layout.index(physical) for physical in layout}
    state, dropped = {}, []
    for name, value in weights.items():
        if name.startswith("model.visual."):
            continue
        if not name.startswith(prefix):
            dropped.append(name)
            continue
        rest = name[len(prefix) :]
        match = re.match(r"layers\.(\d+)\.(.+)$", rest)
        # Only the first visit of a shared core layer is loaded; the second is aliased below.
        key = f"model.layers.{canonical[int(match[1])]}.{match[2]}" if match else f"model.{rest}"
        state[key] = value.to(dtype)
    if dropped:
        raise ValueError(f"the checkpoint holds weights this runtime does not use: {sorted(dropped)[:4]}")
    result = model.load_state_dict(state, strict=False, assign=True)
    unexpected = list(result.unexpected_keys)
    if unexpected:
        raise ValueError(f"the checkpoint keys do not match Qwen3.5: {sorted(unexpected)[:4]}")

    layers = model.model.layers
    for logical, physical in enumerate(layout):
        first = canonical[physical]
        if logical == first:
            continue
        # The same weights, and the same linear modules, at a second cache slot.
        for name, parameter in layers[first].named_parameters():
            module_name, _, leaf = name.rpartition(".")
            layers[logical].get_submodule(module_name).register_parameter(leaf, parameter)
        for name, buffer in layers[first].named_buffers():
            module_name, _, leaf = name.rpartition(".")
            layers[logical].get_submodule(module_name).register_buffer(leaf, buffer)

    # The checkpoint ties the output head to the embedding and stores one table.
    model.lm_head.weight = model.model.embed_tokens.weight
    # The rotary tables are non-persistent buffers, so a meta build leaves them without data.
    model.model.rotary_emb = type(model.model.rotary_emb)(config)
    stray = [
        name
        for name, tensor in list(model.named_parameters()) + list(model.named_buffers())
        if tensor.is_meta
    ]
    if stray:
        raise RuntimeError(f"the checkpoint left these tensors uninitialized: {stray[:4]}")

    loop = LoopInjection(checkpoint / "loop", config.hidden_size, CONTEXT, dtype)
    # Only the first core layer carries the boundary; the rest of the core is shared as is.
    model.model.layers = nn.ModuleList(
        Boundary(layers[logical], loop, first=logical == canonical[CORE[0]])
        if physical == CORE[0]
        else layers[logical]
        for logical, physical in enumerate(layout)
    )
    model.loop_injection = loop
    model.eval()
    model.requires_grad_(False)
    return model, config


def _tap_hook(tap: int, store: list[torch.Tensor]):
    """Keep the last row of a logical layer's input.

    The draft reads the hidden state at the top of a visit, which is the
    input of the layer that visit runs. The last row is the one the
    comparison uses, the same convention the parity work follows.
    """

    def hook(module, args):
        hidden = args[0]
        store.append(hidden[0, -1].detach().float().cpu())

    return hook


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--caption", default="a warm acoustic guitar")
    parser.add_argument("--lyrics", default="[Instrumental]")
    parser.add_argument("--max-tokens", type=int, default=8)
    parser.add_argument("--depth", type=int, default=2)
    parser.add_argument("--dtype", choices=tuple(SAMPLES), default="bfloat16")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--topk", action="store_true", help="print the top-5 at every step")
    parser.add_argument(
        "--dump-logits", type=Path, help="write every step's float32 logits to this file"
    )
    parser.add_argument(
        "--dump-taps",
        type=Path,
        help="write the hidden state at every tapped logical layer to this file",
    )
    parser.add_argument(
        "--taps",
        default="1,6,23,26,29",
        help="the logical layers the DSpark draft reads (the upstream's taps for depth 2)",
    )
    parser.add_argument("--prompt-only", action="store_true", help="print the prompt and stop")
    args = parser.parse_args()

    torch.set_num_threads(args.threads)

    user_prompt = prepare_user_prompt(args.caption, args.lyrics)
    chat_prompt = build_chat_prompt(user_prompt)
    if args.prompt_only:
        print(chat_prompt)
        return

    from transformers import AutoTokenizer

    dtype = SAMPLES[args.dtype]
    device = args.device
    model, config = load_looped_model(args.checkpoint / "lm", device=device, dtype=dtype)
    model.to(device)

    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint / "lm")
    ids = tokenizer(chat_prompt, add_special_tokens=False)["input_ids"]
    print(f"[reference] prompt tokens: {len(ids)} ids={ids}")

    cache = None
    produced: list[int] = []
    collected: list[torch.Tensor] = []
    # The DSpark draft reads the hidden state at a few logical layers: the
    # upstream's taps for this depth. The engine captures the same states at
    # the top of the matching visits, so the two are compared.
    taps = [int(value) for value in args.taps.split(",") if value.strip()]
    tapped: list[torch.Tensor] = []
    if args.dump_taps:
        layers = model.model.layers
        for tap in taps:
            if not 0 <= tap < len(layers):
                raise SystemExit(f"the tap {tap} is outside the {len(layers)} logical layers")
            layers[tap].register_forward_pre_hook(_tap_hook(tap, tapped))
    # The prefill is the whole prompt; every step after it feeds **one**
    # token on top of the cache, as the upstream's `sample` does. Feeding the
    # whole sequence again would append it to the cache a second time, which
    # silently produces a plausible but wrong continuation.
    pending = list(ids)
    for step in range(args.max_tokens):
        input_ids = torch.tensor([pending], dtype=torch.long, device=device)
        with torch.no_grad():
            out = model(input_ids=input_ids, use_cache=True, past_key_values=cache)
        cache = out.past_key_values
        logits = out.logits[0, -1].float()
        collected.append(logits.cpu())
        top = torch.topk(logits, 5)
        if step == 0 or args.topk:
            # The margin between the first two ids says how much noise a
            # step tolerates: a step whose top two are within a fraction of a
            # logit can flip under another precision without either side
            # being wrong.
            print(
                "[reference] top-5 ids: "
                f"{[(int(i), round(float(v), 6)) for i, v in zip(top.indices, top.values)]}"
            )
        token = int(top.indices[0])
        produced.append(token)
        print(f"[reference] step {step}: {token}")
        pending = [token]
    print(f"[reference] ids: {produced}")
    if args.dump_logits:
        # One float32 row of logits per step, for compare_logits.py.
        torch.stack(collected).numpy().tofile(args.dump_logits)
        print(f"[reference] logits written to {args.dump_logits}")
    if args.dump_taps:
        # The hidden state at every tapped logical layer, one row per step
        # and tap, for the capture's gate.
        torch.stack(tapped).numpy().tofile(args.dump_taps)
        print(
            f"[reference] tapped hidden states written to {args.dump_taps} "
            f"({len(tapped)} rows, taps {taps})"
        )


if __name__ == "__main__":
    main()
