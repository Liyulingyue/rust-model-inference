"""Convert the official ACE-Music-V1-Flash checkpoint into one GGUF package.

The release ships five safetensors components (see ``tools/oracle/ace_music``):

============  ==========================================  ==========
component     source                                      tensors
============  ==========================================  ==========
``lm``        ``lm/model.safetensors``                     320
``loop``      ``lm/loop/weights.safetensors``                3
``dit``       ``dit/weights.safetensors``                 1003
``decoder``   ``decoder/weights.safetensors``               76
``drafter``   ``drafter/model.safetensors``                64
============  ==========================================  ==========

The converter writes a single ``general.architecture = "ace_music"`` GGUF
whose tensors live in per-component namespaces (``lm.``, ``loop.``, ``dit.``,
``decoder.``, ``drafter.``).  The LM and the two DiT text towers use the
Qwen3.5 trunk naming, so the engine loads them through the existing
``models::qwen35`` trunk with a prefix view (the same trick
``models::diffusion::dreamx::text`` uses).

Two conventions are worth stating up front:

* **GGUF reverses the declared dims.**  A torch ``[n_out, n_in]`` linear is
  stored as ``[n_in, n_out]`` and the bytes stay in torch order, which is
  exactly a transpose under ggml's ``ne[0]``-contiguous layout.  The
  converter therefore never transposes a matrix; it only reverses the dims.
* **One value transform.**  ``linear_attn.A_log`` becomes ``ssm_a`` as
  ``-exp(A_log)``: the trunk multiplies ``softplus(dt) * ssm_a``, so the
  decay is ``exp(-softplus(dt) * exp(A_log))``.
* **The zero-centred norms.**  Qwen3.5's ``Qwen3_5RMSNorm`` stores the
  scale **minus one** -- the upstream applies ``1 + weight`` -- while the
  repo's trunk multiplies by the weight it is given.  The one is folded in
  here, exactly as llama.cpp's converter does (``conversion/qwen.py``).  The
  GDN's ``linear_attn.norm`` is a ``Qwen3_5RMSNormGated`` and keeps a plain
  weight.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

# The shared converters live under tools/, so the repository root has to be
# importable when this file runs as a script.
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

ARCH = "ace_music"

#: Component -> (source file relative to the checkpoint root, tensor namespace).
#:
#: The language model keeps the **unprefixed** Qwen3.5 trunk names, the same
#: way tools/converter/yue2 leaves its AR stream unprefixed and namespaces the
#: NAR stream: the engine then loads the trunk with the stock loader.
COMPONENTS = {
    "lm": ("lm/model.safetensors", ""),
    "loop": ("lm/loop/weights.safetensors", "loop."),
    "dit": ("dit/weights.safetensors", "dit."),
    "decoder": ("decoder/weights.safetensors", "decoder."),
    "drafter": ("drafter/model.safetensors", "drafter."),
}

#: The Qwen3.5 trunk stems, upstream name -> our name.  The LM and the three
#: DiT towers all use the same layer layout, so one table serves all of them.
TOWER_STEMS = {
    "input_layernorm.weight": "attn_norm.weight",
    "post_attention_layernorm.weight": "post_attention_norm.weight",
    "self_attn.q_proj.weight": "attn_q.weight",
    "self_attn.k_proj.weight": "attn_k.weight",
    "self_attn.v_proj.weight": "attn_v.weight",
    "self_attn.o_proj.weight": "attn_output.weight",
    "self_attn.q_norm.weight": "attn_q_norm.weight",
    "self_attn.k_norm.weight": "attn_k_norm.weight",
    "linear_attn.in_proj_qkv.weight": "attn_qkv.weight",
    "linear_attn.in_proj_z.weight": "attn_gate.weight",
    "linear_attn.in_proj_a.weight": "ssm_alpha.weight",
    "linear_attn.in_proj_b.weight": "ssm_beta.weight",
    "linear_attn.conv1d.weight": "ssm_conv1d.weight",
    "linear_attn.A_log": "ssm_a",
    "linear_attn.dt_bias": "ssm_dt.bias",
    "linear_attn.norm.weight": "ssm_norm.weight",
    "linear_attn.out_proj.weight": "ssm_out.weight",
    "mlp.gate_proj.weight": "ffn_gate.weight",
    "mlp.up_proj.weight": "ffn_up.weight",
    "mlp.down_proj.weight": "ffn_down.weight",
}

#: The upstream layer prefixes and the path each one lands under, relative to
#: the component namespace.
TOWER_OWNERS = {
    "model.language_model": "",
    "model.transformer": "model",
    "prompt_encoder.transformer": "prompt_encoder",
    "lyrics_encoder.transformer": "lyrics_encoder",
}

#: The draft model is a plain Qwen3-style stack (no output gate), so it
#: follows the Qwen3 trunk naming rather than the Qwen3.5 one.
DRAFTER_STEMS = {
    "input_layernorm.weight": "attn_norm.weight",
    "post_attention_layernorm.weight": "post_attention_norm.weight",
    "self_attn.q_proj.weight": "attn_q.weight",
    "self_attn.k_proj.weight": "attn_k.weight",
    "self_attn.v_proj.weight": "attn_v.weight",
    "self_attn.o_proj.weight": "attn_output.weight",
    "self_attn.q_norm.weight": "attn_q_norm.weight",
    "self_attn.k_norm.weight": "attn_k_norm.weight",
    "mlp.gate_proj.weight": "ffn_gate.weight",
    "mlp.up_proj.weight": "ffn_up.weight",
    "mlp.down_proj.weight": "ffn_down.weight",
}

#: The bidirectional refiner weights of the main tower's last layers.
REFINER_STEMS = ("refiner_key", "refiner_value", "refiner_scale")

#: ``<owner>.layers.<index>.<stem>``
LAYER_RE = re.compile(r"^([^.]+(?:\.[^.]+)*?)\.layers\.(\d+)\.(.+)$")

#: Tensors the trunk reads through ``load_weight_f32``; they stay F32 in
#: every mode, exactly like the Qwen3.5 releases.  ``refiner_scale`` is
#: here for the same reason: the upstream keeps it in float32 (it is a
#: float32 buffer, not a weight), and rounding it to bfloat16 would move
#: the refiner's update by a fraction of a percent.  ``final_norm.weight``
#: is the diffusion transformer's own output norm: the upstream folds its
#: one into the scale, and a bfloat16 payload would round that sum.
F32_SUFFIXES = (
    "attn_norm.weight",
    "post_attention_norm.weight",
    "attn_q_norm.weight",
    "attn_k_norm.weight",
    "ssm_norm.weight",
    "ssm_dt.bias",
    "ssm_a",
    "output_norm.weight",
    "final_norm.weight",
    "refiner_scale",
)

#: The decoder's seven stream stages, mirroring the upstream ``SpecDecoder``:
#: (in multiplier, out multiplier, time/frequency stride, frequency divisor).
DECODER_SPECS = (
    (8, 8, (2, 2), 256),
    (8, 4, (2, 2), 128),
    (4, 4, (1, 2), 64),
    (4, 4, (1, 2), 32),
    (4, 2, (1, 4), 16),
    (2, 2, (1, 2), 4),
    (2, 1, (1, 2), 2),
)

#: The main tower's last six layers carry the bidirectional refiner weights.
REFINER_FIRST_LAYER = 18
REFINER_LAYERS = 6

#: The music-token block of the LM vocabulary: ``<|00000|>`` ..
#: ``<|32767|>``.  The 33 tokens below it are the Qwen3.5 specials.
MUSIC_TOKEN_FIRST = 248077
MUSIC_TOKEN_LAST = 280844

#: The sample rate the upstream decoder trains at (``freq_aware_init``).
SAMPLE_RATE = 48000

#: Fixed shapes of the main tower's own tensors.  They are release
#: properties rather than config fields, so the tests shrink them.
TOWER_EXTRAS = {
    "music_token_embed": (32768, 512),
    "music_token_proj": 512,
    "mask_embed_rows": 2,
    "time_embed_rows": 4096,
    "proj_in_channels": 8192,
    "silence_frames": 10000,
    "t_embed_width": 256,
}


class ContractError(ValueError):
    """Raised when the checkpoint disagrees with the pinned contract."""


def _require(condition: object, message: str) -> None:
    if not condition:
        raise ContractError(message)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_configs(root: Path) -> dict:
    """Read the six official config files of the release."""
    files = {
        "root": "config.json",
        "lm": "lm/config.json",
        "loop": "lm/loop/config.json",
        "dit": "dit/config.json",
        "decoder": "decoder/config.json",
        "drafter": "drafter/config.json",
    }
    configs = {}
    for key, relative in files.items():
        path = root / relative
        _require(path.is_file(), f"missing {relative}")
        configs[key] = json.loads(path.read_text(encoding="utf-8"))
    return configs


def tower_dims(
    *,
    hidden: int,
    intermediate: int,
    heads: int,
    kv_heads: int,
    head_dim: int,
    linear_key_heads: int,
    linear_value_heads: int,
    linear_key_head_dim: int,
    linear_value_head_dim: int,
    conv_kernel: int,
) -> dict:
    """Derive the trunk dimensions the Qwen3.5 config parser expects."""
    key_dim = linear_key_heads * linear_key_head_dim
    value_dim = linear_value_heads * linear_value_head_dim
    return {
        "h": hidden,
        "ffn": intermediate,
        "q_width": heads * head_dim,
        "kv_width": kv_heads * head_dim,
        "head_dim": head_dim,
        "key_dim": key_dim,
        "value_dim": value_dim,
        "dt_rank": linear_value_heads,
        "value_head_dim": linear_value_head_dim,
        "conv_kernel": conv_kernel,
        "conv_dim": 2 * key_dim + value_dim,
    }


def tower_layer_shapes(prefix: str, recurrent: bool, dims: dict) -> dict:
    """Upstream name -> shape for one Qwen3.5-style layer."""
    shapes = {
        f"{prefix}.input_layernorm.weight": (dims["h"],),
        f"{prefix}.post_attention_layernorm.weight": (dims["h"],),
        f"{prefix}.mlp.gate_proj.weight": (dims["ffn"], dims["h"]),
        f"{prefix}.mlp.up_proj.weight": (dims["ffn"], dims["h"]),
        f"{prefix}.mlp.down_proj.weight": (dims["h"], dims["ffn"]),
    }
    if recurrent:
        shapes.update(
            {
                f"{prefix}.linear_attn.in_proj_qkv.weight": (
                    dims["conv_dim"],
                    dims["h"],
                ),
                f"{prefix}.linear_attn.in_proj_z.weight": (
                    dims["value_dim"],
                    dims["h"],
                ),
                f"{prefix}.linear_attn.in_proj_a.weight": (dims["dt_rank"], dims["h"]),
                f"{prefix}.linear_attn.in_proj_b.weight": (dims["dt_rank"], dims["h"]),
                f"{prefix}.linear_attn.conv1d.weight": (
                    dims["conv_dim"],
                    1,
                    dims["conv_kernel"],
                ),
                f"{prefix}.linear_attn.A_log": (dims["dt_rank"],),
                f"{prefix}.linear_attn.dt_bias": (dims["dt_rank"],),
                f"{prefix}.linear_attn.norm.weight": (dims["value_head_dim"],),
                f"{prefix}.linear_attn.out_proj.weight": (dims["h"], dims["value_dim"]),
            }
        )
    else:
        shapes.update(
            {
                f"{prefix}.self_attn.q_proj.weight": (2 * dims["q_width"], dims["h"]),
                f"{prefix}.self_attn.k_proj.weight": (dims["kv_width"], dims["h"]),
                f"{prefix}.self_attn.v_proj.weight": (dims["kv_width"], dims["h"]),
                f"{prefix}.self_attn.o_proj.weight": (dims["h"], dims["q_width"]),
                f"{prefix}.self_attn.q_norm.weight": (dims["head_dim"],),
                f"{prefix}.self_attn.k_norm.weight": (dims["head_dim"],),
            }
        )
    return shapes


def lm_shapes(config: dict) -> dict:
    """Upstream name -> shape for the language model."""
    text = config["text_config"]
    dims = tower_dims(
        hidden=text["hidden_size"],
        intermediate=text["intermediate_size"],
        heads=text["num_attention_heads"],
        kv_heads=text["num_key_value_heads"],
        head_dim=text["head_dim"],
        linear_key_heads=text["linear_num_key_heads"],
        linear_value_heads=text["linear_num_value_heads"],
        linear_key_head_dim=text["linear_key_head_dim"],
        linear_value_head_dim=text["linear_value_head_dim"],
        conv_kernel=text["linear_conv_kernel_dim"],
    )
    shapes = {
        "model.language_model.embed_tokens.weight": (text["vocab_size"], dims["h"]),
        "model.language_model.norm.weight": (dims["h"],),
    }
    for index, layer_type in enumerate(text["layer_types"]):
        prefix = f"model.language_model.layers.{index}"
        shapes.update(
            tower_layer_shapes(prefix, layer_type == "linear_attention", dims)
        )
    return shapes


def loop_shapes(text_config: dict) -> dict:
    """Upstream name -> shape for the loop injection parameters."""
    width = text_config["hidden_size"]
    return {
        "projection.weight": (width, width),
        "log_a": (width,),
        "dt_bias": (width,),
    }


def dit_shapes(dit_config: dict, decoder_config: dict) -> dict:
    """Upstream name -> shape for the diffusion transformer."""
    tower = dit_config["tower"]
    text = dit_config["text_tower"]
    tower_d = tower_dims(
        hidden=tower["hidden_size"],
        intermediate=tower["intermediate_size"],
        heads=tower["num_attention_heads"],
        kv_heads=tower["num_key_value_heads"],
        head_dim=tower["head_dim"],
        linear_key_heads=tower["linear_num_key_heads"],
        linear_value_heads=tower["linear_num_value_heads"],
        linear_key_head_dim=tower["linear_key_head_dim"],
        linear_value_head_dim=tower["linear_value_head_dim"],
        conv_kernel=tower["linear_conv_kernel_dim"],
    )
    text_d = tower_dims(
        hidden=text["hidden_size"],
        intermediate=text["intermediate_size"],
        heads=text["num_attention_heads"],
        kv_heads=text["num_key_value_heads"],
        head_dim=text["head_dim"],
        linear_key_heads=text["linear_num_key_heads"],
        linear_value_heads=text["linear_num_value_heads"],
        linear_key_head_dim=text["linear_key_head_dim"],
        linear_value_head_dim=text["linear_value_head_dim"],
        conv_kernel=text["linear_conv_kernel_dim"],
    )
    shapes = {
        # Silent frames of the decoder's latent width.
        "silence_latents": (
            1,
            TOWER_EXTRAS["silence_frames"],
            decoder_config["latent_channels"],
        ),
        "prompt_null_emb": (1, text["hidden_size"]),
        "lyrics_null_emb": (1, text["hidden_size"]),
    }
    # The timestep embedding: a sinusoidal input into a 2-layer MLP.
    shapes["model.t_embed.mlp.0.weight"] = (
        tower["hidden_size"],
        TOWER_EXTRAS["t_embed_width"],
    )
    shapes["model.t_embed.mlp.0.bias"] = (tower["hidden_size"],)
    shapes["model.t_embed.mlp.2.weight"] = (tower["hidden_size"], tower["hidden_size"])
    shapes["model.t_embed.mlp.2.bias"] = (tower["hidden_size"],)
    # The main tower's own embeddings and projections.
    hidden = tower["hidden_size"]
    music_embed = TOWER_EXTRAS["music_token_embed"]
    music_proj = TOWER_EXTRAS["music_token_proj"]
    shapes.update(
        {
            # The music vocabulary the DiT consumes: 32768 codes projected to
            # 512 and then to the tower width.
            "model.embeddings.ace_music_token_embed.weight": music_embed,
            "model.embeddings.ace_music_token_proj.weight": (hidden, music_proj),
            # Two mask tokens (clean / noised).
            "model.embeddings.mask_embed.weight": (
                TOWER_EXTRAS["mask_embed_rows"],
                hidden,
            ),
            # A table of time steps.
            "model.embeddings.time_embed.weight": (
                TOWER_EXTRAS["time_embed_rows"],
                hidden,
            ),
            "model.final_norm.weight": (hidden,),
            # The flow head predicts the latent velocity.
            "model.flow_head.weight": (decoder_config["latent_channels"], hidden),
            "model.flow_head.bias": (decoder_config["latent_channels"],),
            # The text towers' outputs enter the main tower through these.
            "model.lyric_proj.weight": (hidden, text["hidden_size"]),
            "model.lyric_proj.bias": (hidden,),
            "model.prompt_proj.weight": (hidden, text["hidden_size"]),
            "model.prompt_proj.bias": (hidden,),
            # The packed audio projection.
            "model.proj_in.weight": (hidden, TOWER_EXTRAS["proj_in_channels"], 1),
            "model.proj_in.bias": (hidden,),
            "model.proj_out.weight": (hidden, hidden, 1),
            "model.proj_out.bias": (hidden,),
            # The flow-matching source and target latents.
            "model.src_proj.weight": (hidden, decoder_config["latent_channels"]),
            "model.src_proj.bias": (hidden,),
            "model.target_proj.weight": (hidden, decoder_config["latent_channels"]),
            "model.target_proj.bias": (hidden,),
            "model.vocal_ref_encoder.null_token": (1, 1, hidden),
        }
    )
    # The main tower repeats the text tower's 3:1 linear/full attention mix;
    # the release only ships the pattern with the text towers.
    layer_types = list(text["layer_types"])
    _require(
        len(layer_types) == tower["num_hidden_layers"],
        "the main tower and the text towers must have the same depth",
    )
    for index, layer_type in enumerate(layer_types):
        prefix = f"model.transformer.layers.{index}"
        shapes.update(
            tower_layer_shapes(prefix, layer_type == "linear_attention", tower_d)
        )
        if index >= REFINER_FIRST_LAYER:
            shapes[f"{prefix}.refiner_key"] = (16, tower["hidden_size"])
            shapes[f"{prefix}.refiner_value"] = (16, tower["hidden_size"])
            shapes[f"{prefix}.refiner_scale"] = ()
    for index, layer_type in enumerate(layer_types):
        for owner in ("prompt_encoder", "lyrics_encoder"):
            prefix = f"{owner}.transformer.layers.{index}"
            shapes.update(
                tower_layer_shapes(prefix, layer_type == "linear_attention", text_d)
            )
    for owner in ("prompt_encoder", "lyrics_encoder"):
        shapes[f"{owner}.embed_tokens.weight"] = (text["vocab_size"], text_d["h"])
        shapes[f"{owner}.norm.weight"] = (text_d["h"],)
    return shapes


def decoder_shapes(config: dict) -> dict:
    """Upstream name -> shape for the spectrogram decoder.

    Mirrors the upstream ``SpecDecoder``: ``C0`` is the latent width, the
    bottleneck widens it 64 times, and the seven stream stages carry the
    channel multipliers and the frequency divisors.
    """
    width = config["width"]
    c0 = width
    freq_bins = config["fft_size"] // 2
    wide = 64 * c0
    shapes = {
        "bottleneck_block.act.alpha": (width,),
        "bottleneck_block.act.inverse_beta": (width,),
        "bottleneck_block.act2.alpha": (wide,),
        "bottleneck_block.act2.inverse_beta": (wide,),
        "bottleneck_block.conv1.weight": (wide, width),
        "bottleneck_block.conv1.bias": (wide,),
        "bottleneck_block.conv2.weight": (wide, wide),
        "bottleneck_block.conv2.bias": (wide,),
        "bottleneck_block.shortcut.weight": (wide, width),
        "bottleneck_block.shortcut.bias": (wide,),
    }
    pre_in, pre_out = 8 * c0, 16 * c0
    shapes.update(
        {
            "pre_split_block.act.alpha": (freq_bins // 256,),
            "pre_split_block.act.inverse_beta": (freq_bins // 256,),
            "pre_split_block.conv1.weight": (pre_out, 3, 3, pre_in),
            "pre_split_block.conv1.bias": (pre_out,),
            "pre_split_block.transposed_conv.weight": (pre_out, 3, 3, pre_out),
            "pre_split_block.transposed_conv.bias": (pre_out,),
            "pre_split_block.projection.weight": (pre_out, pre_in),
            "pre_split_block.projection.bias": (pre_out,),
        }
    )
    for index, (in_mult, out_mult, stride, divisor) in enumerate(DECODER_SPECS):
        in_ch, out_ch = in_mult * c0, out_mult * c0
        kernel_t = max(3, 2 * stride[0])
        kernel_f = max(3, 2 * stride[1])
        shapes.update(
            {
                f"decoder_stream.{index}.act.alpha": (freq_bins // divisor,),
                f"decoder_stream.{index}.act.inverse_beta": (freq_bins // divisor,),
                f"decoder_stream.{index}.conv1.weight": (out_ch, 3, 3, in_ch),
                f"decoder_stream.{index}.conv1.bias": (out_ch,),
                f"decoder_stream.{index}.transposed_conv.weight": (
                    out_ch,
                    kernel_t,
                    kernel_f,
                    out_ch,
                ),
                f"decoder_stream.{index}.transposed_conv.bias": (out_ch,),
                f"decoder_stream.{index}.projection.weight": (out_ch, in_ch),
                f"decoder_stream.{index}.projection.bias": (out_ch,),
            }
        )
    shapes["output_conv.weight"] = (2, 7, 7, c0)
    shapes["output_conv.bias"] = (2,)
    return shapes


def drafter_shapes(config: dict) -> dict:
    """Upstream name -> shape for the DSpark draft model."""
    hidden = config["hidden_size"]
    q_width = config["num_attention_heads"] * config["head_dim"]
    kv_width = config["num_key_value_heads"] * config["head_dim"]
    markov_rank = config["markov_rank"]
    # The draft model reads the LM's hidden states at the tapped layers and
    # mixes them with the markov context.
    tapped = len(config["target_layer_ids"])
    shapes = {
        "embed_tokens.weight": (config["vocab_size"], hidden),
        "lm_head.weight": (config["vocab_size"], hidden),
        "fc.weight": (hidden, tapped * hidden),
        "hidden_norm.weight": (hidden,),
        "norm.weight": (hidden,),
        "confidence_head.proj.weight": (1, hidden + markov_rank),
        "confidence_head.proj.bias": (1,),
        "markov_head.markov_w1.weight": (config["vocab_size"], markov_rank),
        "markov_head.markov_w2.weight": (config["vocab_size"], markov_rank),
    }
    for index in range(config["num_hidden_layers"]):
        prefix = f"layers.{index}"
        shapes.update(
            {
                f"{prefix}.input_layernorm.weight": (hidden,),
                f"{prefix}.post_attention_layernorm.weight": (hidden,),
                f"{prefix}.self_attn.q_proj.weight": (q_width, hidden),
                f"{prefix}.self_attn.k_proj.weight": (kv_width, hidden),
                f"{prefix}.self_attn.v_proj.weight": (kv_width, hidden),
                f"{prefix}.self_attn.o_proj.weight": (hidden, q_width),
                f"{prefix}.self_attn.q_norm.weight": (config["head_dim"],),
                f"{prefix}.self_attn.k_norm.weight": (config["head_dim"],),
                f"{prefix}.mlp.gate_proj.weight": (config["intermediate_size"], hidden),
                f"{prefix}.mlp.up_proj.weight": (config["intermediate_size"], hidden),
                f"{prefix}.mlp.down_proj.weight": (hidden, config["intermediate_size"]),
            }
        )
    return shapes


def expected_shapes(configs: dict) -> dict:
    """Component -> upstream name -> shape."""
    return {
        "lm": lm_shapes(configs["lm"]),
        "loop": loop_shapes(configs["lm"]["text_config"]),
        "dit": dit_shapes(configs["dit"], configs["decoder"]),
        "decoder": decoder_shapes(configs["decoder"]),
        "drafter": drafter_shapes(configs["drafter"]),
    }


def target_name(component: str, upstream: str) -> str:
    """Map one upstream tensor name to its name in the GGUF."""
    namespace = COMPONENTS[component][1]
    if component in ("lm", "dit"):
        match = LAYER_RE.match(upstream)
        if match:
            owner, index, stem = match.groups()
            _require(
                owner in TOWER_OWNERS,
                f"unmapped tower owner: {owner}",
            )
            if stem in TOWER_STEMS:
                leaf = TOWER_STEMS[stem]
            else:
                _require(
                    stem in REFINER_STEMS,
                    f"unmapped tower tensor: {upstream}",
                )
                leaf = stem
            suffix = TOWER_OWNERS[owner]
            parts = [namespace.rstrip(".")]
            if suffix:
                parts.append(suffix)
            parts.extend(("blk", index, leaf))
            return ".".join(part for part in parts if part)
        if upstream == "model.language_model.embed_tokens.weight":
            return f"{namespace}token_embd.weight"
        if upstream == "model.language_model.norm.weight":
            return f"{namespace}output_norm.weight"
        if upstream == "prompt_encoder.embed_tokens.weight":
            return f"{namespace}prompt_encoder.token_embd.weight"
        if upstream == "lyrics_encoder.embed_tokens.weight":
            return f"{namespace}lyrics_encoder.token_embd.weight"
        if upstream == "prompt_encoder.norm.weight":
            return f"{namespace}prompt_encoder.output_norm.weight"
        if upstream == "lyrics_encoder.norm.weight":
            return f"{namespace}lyrics_encoder.output_norm.weight"
        if upstream.startswith("model."):
            # The main tower keeps the upstream leaf names under its own
            # namespace: the embeddings, the flow head and the projections
            # have no Qwen3.5 counterpart to map onto.
            return f"{namespace}{upstream}"
        if upstream == "silence_latents":
            return f"{namespace}silence_latents"
        if upstream in ("prompt_null_emb", "lyrics_null_emb"):
            return f"{namespace}{upstream}"
        raise ContractError(f"unmapped {component} tensor: {upstream}")
    if component == "loop":
        return f"{namespace}{upstream}"
    if component == "decoder":
        return f"{namespace}{upstream}"
    if component == "drafter":
        if upstream == "embed_tokens.weight":
            return f"{namespace}token_embd.weight"
        if upstream == "lm_head.weight":
            return f"{namespace}output.weight"
        if upstream.startswith("layers."):
            index, _, stem = upstream.split("layers.", 1)[1].partition(".")
            _require(stem in DRAFTER_STEMS, f"unmapped drafter tensor: {upstream}")
            return f"{namespace}blk.{index}.{DRAFTER_STEMS[stem]}"
        return f"{namespace}{upstream}"
    raise ContractError(f"unknown component: {component}")


def is_f32_tensor(name: str) -> bool:
    """Whether the trunk reads this tensor through the F32 path."""
    if name.endswith(".ssm_conv1d.weight"):
        return True
    return any(name.endswith(suffix) for suffix in F32_SUFFIXES)


def is_zero_centred_norm(upstream: str) -> bool:
    """Whether the upstream's weight is a zero-centred RMSNorm scale.

    Qwen3.5's ``Qwen3_5RMSNorm`` stores the scale **minus one**: the
    effective scale is ``1 + weight``. The upstream says so itself --
    ``backend/pytorch/nanovllm/layers.py``: "Zero-centred RMSNorm: the
    weight is added to one, as Transformers' Qwen3.5 does" -- and llama.cpp's
    converter folds the one into the stored weight
    (``conversion/qwen.py``: ``data_torch = data_torch + 1``), which is the
    convention the repo's trunk reads: its ``rms_norm_inplace`` multiplies by
    the weight it is given.

    ``Qwen3_5RMSNormGated`` -- the GDN's ``linear_attn.norm`` -- keeps a plain
    weight and multiplies by ``silu(gate)`` in float32, so it is not
    shifted.
    """
    return upstream.endswith("norm.weight") and not upstream.endswith(
        "linear_attn.norm.weight"
    )


def add_metadata(writer, root: Path, configs: dict) -> None:
    """Write the metadata the engine reads back."""
    lm = configs["lm"]
    text = lm["text_config"]
    rope = text["rope_parameters"]
    loop = configs["loop"]
    dit = configs["dit"]
    decoder = configs["decoder"]
    drafter = configs["drafter"]

    writer.add_meta("general.architecture", ARCH)
    writer.add_meta("general.name", "ACE-Music-V1-Flash")
    writer.add_meta(f"{ARCH}.source_config_sha256", _sha256(root / "config.json"))
    writer.add_meta(
        f"{ARCH}.upstream", "https://github.com/ACE-Music/ACE-Music-V1-Flash"
    )

    # The language model is the LLM part of the package, so its dimensions
    # live at the architecture prefix and the Qwen3.5 config parser can read
    # them without a translation table.
    values = {
        "embedding_length": text["hidden_size"],
        "block_count": text["num_hidden_layers"],
        "context_length": text["max_position_embeddings"],
        "feed_forward_length": text["intermediate_size"],
        "vocab_size": text["vocab_size"],
        "attention.head_count": text["num_attention_heads"],
        "attention.head_count_kv": text["num_key_value_heads"],
        "attention.key_length": text["head_dim"],
        "attention.value_length": text["head_dim"],
        "attention.layer_norm_rms_epsilon": text["rms_norm_eps"],
        "attention.recurrent_layers": [
            layer == "linear_attention" for layer in text["layer_types"]
        ],
        "rope.dimension_count": int(text["head_dim"] * text["partial_rotary_factor"]),
        "rope.dimension_sections": [*rope["mrope_section"], 0],
        "rope.freq_base": float(rope["rope_theta"]),
        "ssm.conv_kernel": text["linear_conv_kernel_dim"],
        "ssm.state_size": text["linear_key_head_dim"],
        "ssm.group_count": text["linear_num_key_heads"],
        "ssm.time_step_rank": text["linear_num_value_heads"],
        "ssm.inner_size": text["linear_num_value_heads"] * text["linear_value_head_dim"],
        "full_attention_interval": text["full_attention_interval"],
        "nextn_predict_layers": 0,
    }
    for key, value in values.items():
        writer.add_meta(f"{ARCH}.{key}", value)

    # The loop: a layer-list expansion of the physical stack.
    depth = loop["depth"]
    layout = loop["layout"]
    _require(len(layout) == 3, "loop layout must be [prelude, core, coda]")
    prelude, core, coda = layout
    _require(
        prelude + core + coda == text["num_hidden_layers"],
        "loop layout does not cover the physical stack",
    )
    writer.add_meta(f"{ARCH}.loop.depth", depth)
    writer.add_meta(f"{ARCH}.loop.prelude", prelude)
    writer.add_meta(f"{ARCH}.loop.core", core)
    writer.add_meta(f"{ARCH}.loop.coda", coda)
    writer.add_meta(f"{ARCH}.loop.core_start", prelude)
    writer.add_meta(f"{ARCH}.loop.core_end", prelude + core)
    writer.add_meta(f"{ARCH}.loop.injection", loop["injection"])
    writer.add_meta(f"{ARCH}.loop.ortho_eps", loop["ortho_eps"])
    writer.add_meta(f"{ARCH}.loop.state_seed", 42)

    # The music vocabulary: the LM emits ids in [first, last] and nothing else
    # may land there during the text stages.
    writer.add_meta(f"{ARCH}.music_token_first", MUSIC_TOKEN_FIRST)
    writer.add_meta(f"{ARCH}.music_token_last", MUSIC_TOKEN_LAST)

    # The diffusion transformer.
    tower = dit["tower"]
    text_tower = dit["text_tower"]
    writer.add_meta(f"{ARCH}.dit.tower_layers", tower["num_hidden_layers"])
    writer.add_meta(f"{ARCH}.dit.tower_hidden", tower["hidden_size"])
    writer.add_meta(f"{ARCH}.dit.text_layers", text_tower["num_hidden_layers"])
    writer.add_meta(f"{ARCH}.dit.text_hidden", text_tower["hidden_size"])
    writer.add_meta(f"{ARCH}.dit.text_vocab_size", text_tower["vocab_size"])
    writer.add_meta(f"{ARCH}.dit.refiner_first_layer", REFINER_FIRST_LAYER)
    writer.add_meta(f"{ARCH}.dit.refiner_layers", REFINER_LAYERS)
    for key, value in dit["sampler"].items():
        writer.add_meta(f"{ARCH}.dit.sampler.{key}", value)

    # The spectrogram decoder.
    writer.add_meta(f"{ARCH}.decoder.width", decoder["width"])
    writer.add_meta(f"{ARCH}.decoder.latent_channels", decoder["latent_channels"])
    writer.add_meta(f"{ARCH}.decoder.fft_size", decoder["fft_size"])
    writer.add_meta(f"{ARCH}.decoder.hop_size", decoder["hop_size"])
    writer.add_meta(f"{ARCH}.decoder.samples_per_latent", decoder["samples_per_latent"])
    writer.add_meta(f"{ARCH}.decoder.chunk_frames", decoder["chunk_frames"])
    writer.add_meta(f"{ARCH}.decoder.chunk_overlap", decoder["chunk_overlap"])
    writer.add_meta(f"{ARCH}.decoder.sample_rate", SAMPLE_RATE)

    # The DSpark draft model.
    writer.add_meta(f"{ARCH}.drafter.layers", drafter["num_hidden_layers"])
    writer.add_meta(f"{ARCH}.drafter.block_size", drafter["block_size"])
    writer.add_meta(f"{ARCH}.drafter.num_anchors", drafter["num_anchors"])
    writer.add_meta(f"{ARCH}.drafter.markov_rank", drafter["markov_rank"])
    writer.add_meta(
        f"{ARCH}.drafter.confidence_head", bool(drafter["enable_confidence_head"])
    )
    writer.add_meta(
        f"{ARCH}.drafter.markov_context", bool(drafter["confidence_head_with_markov"])
    )
    writer.add_meta(
        f"{ARCH}.drafter.target_layers_by_depth",
        json.dumps(drafter["target_layer_ids_by_depth"], separators=(",", ":")),
    )
    # The draft's own shape.  The engine loads it as a DSpark sidecar, so
    # the file has to declare the same hyper-parameters llama.cpp's DFlash
    # reads from its metadata.
    writer.add_meta(f"{ARCH}.drafter.hidden_size", drafter["hidden_size"])
    writer.add_meta(f"{ARCH}.drafter.intermediate_size", drafter["intermediate_size"])
    writer.add_meta(f"{ARCH}.drafter.attention_heads", drafter["num_attention_heads"])
    writer.add_meta(f"{ARCH}.drafter.attention_heads_kv", drafter["num_key_value_heads"])
    writer.add_meta(f"{ARCH}.drafter.head_dim", drafter["head_dim"])
    writer.add_meta(f"{ARCH}.drafter.rms_norm_eps", drafter["rms_norm_eps"])
    writer.add_meta(
        f"{ARCH}.drafter.rope_theta", float(drafter["rope_parameters"]["rope_theta"])
    )
    writer.add_meta(f"{ARCH}.drafter.context_length", drafter["max_position_embeddings"])
    # The draft's block holds the anchor and its masks, and every slot is a
    # prediction slot (llama.cpp's DSpark default).
    writer.add_meta(f"{ARCH}.drafter.sample_from_anchor", True)
    # The mask the draft fills its block with: a music id, so it is one of
    # the rows the reduced head keeps.
    writer.add_meta(f"{ARCH}.drafter.mask_token_id", drafter["mask_token_id"])
    _require(
        drafter["eos_token_id"] <= drafter["mask_token_id"] < drafter["vocab_size"],
        "the draft's mask token is not one of the ids it may propose",
    )
    # The upstream's reduction cuts the draft's head to the rows from the
    # text limit up (acemusic's `lm_reduce_drafter.py`): the draft proposes
    # control and music ids only.
    writer.add_meta(f"{ARCH}.drafter.text_limit", drafter["eos_token_id"])
    _require(
        drafter["eos_token_id"] == text["eos_token_id"],
        "the draft's text limit is not the target's eos token",
    )
    # The taps of the depth the package serves.
    writer.add_meta(f"{ARCH}.drafter.target_layers", drafter["target_layer_ids"])

    _add_tokenizer(writer, root, text, drafter)


def _add_tokenizer(writer, root: Path, text: dict, drafter: dict) -> None:
    """Write the LM tokenizer in the GGUF metadata."""
    path = root / "lm/tokenizer.json"
    tok = json.loads(path.read_text(encoding="utf-8"))
    _require(tok["model"]["type"] == "BPE", "expected a BPE tokenizer")
    _require(tok.get("normalizer") == {"type": "NFC"}, "expected an NFC normalizer")
    vocab = {i: t for t, i in tok["model"]["vocab"].items()}
    added = tok["added_tokens"]
    vocab.update({t["id"]: t["content"] for t in added})
    tokens = [vocab.get(i, f"<|reserved_{i}|>") for i in range(text["vocab_size"])]
    types = [1 if i in vocab else 5 for i in range(len(tokens))]
    for t in added:
        types[t["id"]] = 3 if t["special"] else 4
    merges = tok["model"]["merges"]
    for key, value in {
        "model": "gpt2",
        "pre": "qwen2",
        "tokens": tokens,
        "token_type": types,
        "merges": [" ".join(p) if isinstance(p, list) else p for p in merges],
        "eos_token_id": text["eos_token_id"],
        # The draft's mask token: the id the DSpark block fills with.  The
        # DFlash loader reads it from the tokenizer's namespace.
        "mask_token_id": drafter["mask_token_id"],
        "add_bos_token": False,
        "add_eos_token": False,
        "normalizer.nfc": True,
    }.items():
        writer.add_meta("tokenizer.ggml." + key, value)
    template = root / "lm/chat_template.jinja"
    if template.is_file():
        writer.add_meta("tokenizer.chat_template", template.read_text(encoding="utf-8"))


def _f32_values(tensor):
    """Decode a safetensors tensor into float32 numpy values."""
    import numpy as np

    if tensor.dtype == "F32":
        values = np.frombuffer(tensor.raw, dtype="<f4")
    elif tensor.dtype == "BF16":
        bits = np.frombuffer(tensor.raw, dtype="<u2").astype(np.uint32)
        values = (bits << np.uint32(16)).view("<f4")
    elif tensor.dtype == "F16":
        values = np.frombuffer(tensor.raw, dtype="<f2").astype(np.float32)
    else:
        raise ContractError(f"{tensor.name}: unsupported dtype {tensor.dtype}")
    return values.reshape(tensor.shape)


#: The payload is streamed in blocks of this size so the conversion's peak
#: memory does not depend on the model size.
CHUNK_BYTES = 16 * 1024 * 1024


def _iter_source(path: Path, data_offset: int, start: int, end: int):
    """Yield a safetensors payload in blocks, without materialising it."""
    with path.open("rb") as source:
        source.seek(data_offset + start)
        remaining = end - start
        while remaining > 0:
            block = source.read(min(CHUNK_BYTES, remaining))
            if not block:
                raise ContractError(f"{path}: truncated payload")
            remaining -= len(block)
            yield block


def _target_format(component: str, name: str, quant: str) -> str:
    """The precision one tensor is written in."""
    if is_f32_tensor(name):
        return "f32"
    if component == "decoder":
        # The decoder stays F32: its convolutions are the numerics bottleneck
        # of the spectrogram path.
        return "f32"
    if component == "dit":
        # The flow-matching towers stay BF16: a diffusion sampler amplifies
        # weight noise at every step, the same reason
        # tools/converter/yue2 keeps its NAR stream in BF16.
        return "f32" if quant == "f32" else "bf16"
    return quant


def convert(root: Path, output: Path, quant: str = "bf16") -> dict:
    """Write the ACE-Music package; returns the written tensor inventory."""
    import numpy as np
    from tools.converter.utils.gguf import (
        GGML_BF16,
        GGML_F16,
        GGML_F32,
        GgufWriter,
        gguf_dims,
        open_safetensors,
    )
    from tools.converter.utils.quantize_gguf import BLOCK_FORMATS, quantize_tensor

    _require(quant in BLOCK_FORMATS, f"unknown quant mode: {quant}")
    configs = read_configs(root)
    expected = expected_shapes(configs)

    sources = {}
    for component, (relative, _) in COMPONENTS.items():
        path = root / relative
        _require(path.is_file(), f"missing {relative}")
        sources[component] = open_safetensors(path)

    # The inventory must match exactly: a renamed or missing tensor would
    # otherwise load as a silently missing weight.
    for component, shapes in expected.items():
        header = {
            name: info
            for name, info in sources[component].header.items()
            if name != "__metadata__"
        }
        missing = set(shapes) - set(header)
        unexpected = set(header) - set(shapes)
        _require(
            not missing and not unexpected,
            f"{component}: tensor inventory mismatch: missing={sorted(missing)} "
            f"unexpected={sorted(unexpected)}",
        )
        for name, shape in shapes.items():
            info = header[name]
            _require(
                tuple(info["shape"]) == shape,
                f"{component}/{name}: expected shape {shape}, got {tuple(info['shape'])}",
            )
            _require(
                info["dtype"] in ("F32", "BF16", "F16"),
                f"{component}/{name}: unsupported dtype {info['dtype']}",
            )

    output = output.resolve()
    _require(not output.exists(), f"refusing to overwrite {output}")
    partial = output.with_suffix(".gguf.partial")
    _require(not partial.exists(), f"refusing to overwrite {partial}")

    written: dict[str, tuple] = {}
    writer = GgufWriter(partial)
    add_metadata(writer, root, configs)

    for component, shapes in expected.items():
        source = sources[component]
        for upstream in sorted(shapes):
            name = target_name(component, upstream)
            _require(name not in written, f"duplicate target name {name}")
            info = source.header[upstream]
            shape = tuple(info["shape"])
            start, end = info["data_offsets"]
            if name.endswith(".ssm_conv1d.weight"):
                # The trunk wants [kernel, channels]; the bytes already are
                # channel-major, so only the declared dims change.
                dims = gguf_dims((shape[0], shape[2]))
            elif name == "dit.model.proj_in.weight":
                # A one-by-one convolution is a matrix: the flow model applies
                # it as one, so it is declared as one.  The torch layout is
                # (out, in), which is the GGUF's (n_in, n_out) order with
                # the dimensions named -- the bytes need no transpose.
                dims = (shape[1], shape[0])
            elif name == "dit.model.proj_out.weight":
                # The output projection is a *transposed* convolution, so its
                # torch layout is (in, out): the dims keep that order and the
                # payload is transposed below.
                dims = (shape[0], shape[1])
            else:
                dims = gguf_dims(shape)
            fmt = _target_format(component, name, quant)
            source_dtype = info["dtype"]
            zero_centred = is_zero_centred_norm(upstream)

            if (
                fmt.upper() == source_dtype
                and not name.endswith(".ssm_a")
                and not zero_centred
                and name != "dit.model.proj_out.weight"
            ):
                # Same precision on both sides: stream the payload straight
                # from the source file instead of holding it in memory.
                ggml_type = {
                    "F32": GGML_F32,
                    "F16": GGML_F16,
                    "BF16": GGML_BF16,
                }[source_dtype]
                writer.add_tensor_chunks(
                    name,
                    ggml_type,
                    dims,
                    end - start,
                    lambda path=source.path, s=start, e=end: _iter_source(
                        path, source.data_offset, s, e
                    ),
                )
                written[name] = (ggml_type, dims, end - start)
                continue

            tensor = source.get(upstream)
            values = _f32_values(tensor)
            if zero_centred:
                # The scale the upstream applies is `1 + weight`; the repo's
                # trunk multiplies by the weight it is given, so the one is
                # folded in here.
                values = np.ascontiguousarray(values + np.float32(1.0), dtype="<f4")
            if name == "dit.model.proj_out.weight":
                # The output projection's weight is a transposed convolution's
                # (in, out) matrix; the GGUF's matrix is (n_in, n_out), so the
                # payload is transposed here.
                values = np.ascontiguousarray(values.transpose(1, 0, 2), dtype="<f4")
            raw = np.ascontiguousarray(values, dtype="<f4").tobytes()
            if name.endswith(".ssm_a"):
                # The trunk multiplies softplus(dt) * ssm_a, so the decay is
                # exp(-softplus(dt) * exp(A_log)).
                raw = (-np.exp(values)).astype("<f4").tobytes()
            if fmt == "f32":
                ggml_type, payload = GGML_F32, raw
            elif fmt == "f16":
                ggml_type, payload = GGML_F16, values.astype("<f2").tobytes()
            elif fmt == "bf16":
                from tools.converter.utils.gguf import f32_to_bf16

                ggml_type, payload = GGML_BF16, f32_to_bf16(raw)
            else:
                ggml_type, payload = quantize_tensor(name, raw, GGML_F32, dims, fmt)
            writer.add_tensor(name, ggml_type, dims, payload)
            written[name] = (ggml_type, dims, len(payload))

    writer.add_meta(f"{ARCH}.tensor_count", len(written))
    writer.write()
    partial.replace(output)
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="checkpoint root")
    parser.add_argument("--out", type=Path, required=True, help="output GGUF")
    parser.add_argument(
        "--quant",
        default="bf16",
        choices=("f32", "f16", "bf16", "q8_0", "q4_k", "q6_k"),
        help="precision of the LM and drafter matrices",
    )
    args = parser.parse_args()
    written = convert(args.root, args.out, args.quant)
    print(f"wrote {len(written)} tensors to {args.out}")


if __name__ == "__main__":
    main()
