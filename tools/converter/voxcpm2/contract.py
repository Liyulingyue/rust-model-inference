"""Tensor layouts for the published VoxCPM2 graph."""
from __future__ import annotations

import math

Shape = tuple[int, ...]
ENCODER_RATES = (2, 5, 8, 8)
DECODER_RATES = (8, 6, 5, 2, 2, 2)
SR_BINS = (20000, 30000, 40000)


def _check_fields(section: str, actual: object, **expected: object) -> None:
    if not isinstance(actual, dict):
        raise ValueError(f"{section} must be an object")
    for key, value in expected.items():
        if actual.get(key) != value:
            raise ValueError(f"{section}.{key} must be {value!r}")


def check_config(config: object) -> None:
    _check_fields(
        "config", config, architecture="voxcpm2", max_length=8192, patch_size=4, feat_dim=64,
        residual_lm_num_layers=8, residual_lm_no_rope=True,
        scalar_quantization_latent_dim=512, scalar_quantization_scale=9,
    )
    lm = config.get("lm_config")
    _check_fields(
        "lm_config", lm, hidden_size=2048, intermediate_size=6144, num_hidden_layers=28,
        num_attention_heads=16, num_key_value_heads=2, kv_channels=128, vocab_size=73448,
        bos_token_id=1, eos_token_id=2, use_mup=False, max_position_embeddings=32768,
        rope_theta=10000, rms_norm_eps=1e-5,
    )
    if lm.get("no_rope", False) is not False:
        raise ValueError("lm_config.no_rope must be false for the base LM")
    rope = lm.get("rope_scaling")
    _check_fields("rope_scaling", rope, type="longrope", original_max_position_embeddings=32768)
    for field in ("long_factor", "short_factor"):
        factors = rope.get(field)
        if not isinstance(factors, list) or len(factors) != 64 or not all(
            type(factor) in (int, float) and math.isfinite(factor) and factor > 0
            for factor in factors
        ):
            raise ValueError(f"rope_scaling.{field} must contain 64 positive finite values")
    for name in ("encoder_config", "dit_config"):
        _check_fields(name, config.get(name), hidden_dim=1024, ffn_dim=4096,
                      num_heads=16, num_layers=12, kv_channels=128)
    dit = config["dit_config"]
    if dit.get("dit_mean_mode", False) is not False or dit.get("mean_mode", False) is not False:
        raise ValueError("VoxCPM2 requires non-mean-mode inference")
    _check_fields("cfm_config", dit.get("cfm_config"), solver="euler")
    vae = config.get("audio_vae_config")
    _check_fields(
        "audio_vae_config", vae, encoder_dim=128, encoder_rates=list(ENCODER_RATES),
        latent_dim=64, decoder_dim=2048, decoder_rates=list(DECODER_RATES),
        sample_rate=16000, out_sample_rate=48000, sr_bin_boundaries=list(SR_BINS),
    )
    for key, default in (("depthwise", True), ("use_noise_block", False),
                         ("cond_type", "scale_bias"), ("cond_out_layer", False)):
        if vae.get(key, default) != default:
            raise ValueError(f"audio_vae_config.{key} must be {default!r}")


# The checkpoint uses 103/104 as numeric reference delimiters, but its
# tokenizer config assigns those slots two distinct (out-of-vocab) aliases.
BASE_SPECIALS = {0: "<unk>", 1: "<s>", 2: "</s>", **{
    i: f"<|{name}|>" for i, name in enumerate(
        "im_end im_start tool_call execute_start execute_end fim_prefix fim_middle fim_suffix".split(), 73440)
}}
AUDIO_SPECIALS = {i: f"<|{name}|>" for i, name in enumerate(
    ("audio_start audio_end audio_prompt_start audio_prompt_end background /background "
     "characters /characters speaker_id /speaker_id span /span").split(), 101)
}


def _check_special(section: str, entry: object, content: str) -> None:
    _check_fields(section, entry, content=content, special=True, lstrip=False, rstrip=False,
                  normalized=False, single_word=False)


def check_tokenizer(tokenizer: object) -> None:
    if not isinstance(tokenizer, dict) or not isinstance(tokenizer.get("model"), dict):
        raise ValueError("tokenizer.json must describe the VoxCPM2 BPE tokenizer")
    model = tokenizer["model"]
    vocab = model.get("vocab")
    if model.get("type") != "BPE" or not isinstance(vocab, dict) or len(vocab) != 73440:
        raise ValueError("tokenizer.json must contain the 73,440-entry VoxCPM2 BPE vocabulary")
    if any(type(token_id) is not int for token_id in vocab.values()) or set(vocab.values()) != set(range(73440)):
        raise ValueError("VoxCPM2 tokenizer vocabulary IDs must be contiguous")
    vocabulary = {**BASE_SPECIALS, **AUDIO_SPECIALS, 103: "<|ref_audio_start|>", 104: "<|ref_audio_end|>"}
    _check_fields("tokenizer vocabulary", vocab, **{t: i for i, t in vocabulary.items() if i < 73440})
    if tokenizer.get("padding") is not None or tokenizer.get("truncation") is not None:
        raise ValueError("VoxCPM2 tokenizer cannot pad or truncate input")
    added_tokens = tokenizer.get("added_tokens")
    if not isinstance(added_tokens, list) or len(added_tokens) != len(BASE_SPECIALS):
        raise ValueError("Unexpected VoxCPM2 added token count")
    remaining = BASE_SPECIALS.copy()
    for entry in added_tokens:
        token_id = entry.get("id") if isinstance(entry, dict) else None
        if type(token_id) is not int or token_id not in remaining:
            raise ValueError(f"Unexpected VoxCPM2 added token ID {token_id}")
        _check_special(f"added_tokens.{token_id}", entry, remaining.pop(token_id))


def check_specials(config: object) -> None:
    if not isinstance(config, dict) or not isinstance(config.get("added_tokens_decoder"), dict):
        raise ValueError("VoxCPM2 requires tokenizer_config.json added_tokens_decoder")
    entries = config["added_tokens_decoder"]
    expected = BASE_SPECIALS | AUDIO_SPECIALS
    if set(entries) != {str(i) for i in expected}:
        raise ValueError("Unexpected VoxCPM2 added token IDs")
    for index, content in expected.items():
        _check_special(f"added_tokens_decoder.{index}", entries[str(index)], content)


def expected_network_tensors() -> dict[str, Shape]:
    tensors: dict[str, Shape] = {"base_lm.embed_tokens.weight": (73448, 2048)}
    for prefix, depth, hidden, ffn in (
        ("base_lm", 28, 2048, 6144),
        ("residual_lm", 8, 2048, 6144),
        ("feat_encoder.encoder", 12, 1024, 4096),
        ("feat_decoder.estimator.decoder", 12, 1024, 4096),
    ):
        tensors[f"{prefix}.norm.weight"] = (hidden,)
        layer_shapes = {
            "input_layernorm.weight": (hidden,),
            "post_attention_layernorm.weight": (hidden,),
            "self_attn.q_proj.weight": (2048, hidden),
            "self_attn.k_proj.weight": (256, hidden),
            "self_attn.v_proj.weight": (256, hidden),
            "self_attn.o_proj.weight": (hidden, 2048),
            "mlp.gate_proj.weight": (ffn, hidden),
            "mlp.up_proj.weight": (ffn, hidden),
            "mlp.down_proj.weight": (hidden, ffn),
        }
        for layer in range(depth):
            tensors.update({f"{prefix}.layers.{layer}.{name}": shape for name, shape in layer_shapes.items()})

    estimator = "feat_decoder.estimator"
    for prefix, out, in_ in (
        ("enc_to_lm_proj", 2048, 1024),
        ("lm_to_dit_proj", 1024, 2048),
        ("res_to_dit_proj", 1024, 2048),
        ("fusion_concat_proj", 2048, 4096),
        ("fsq_layer.in_proj", 512, 2048),
        ("fsq_layer.out_proj", 2048, 512),
        ("stop_proj", 2048, 2048),
        ("feat_encoder.in_proj", 1024, 64),
        (f"{estimator}.in_proj", 1024, 64),
        (f"{estimator}.cond_proj", 1024, 64),
        (f"{estimator}.out_proj", 64, 1024),
        (f"{estimator}.time_mlp.linear_1", 1024, 1024),
        (f"{estimator}.time_mlp.linear_2", 1024, 1024),
        (f"{estimator}.delta_time_mlp.linear_1", 1024, 1024),
        (f"{estimator}.delta_time_mlp.linear_2", 1024, 1024),
    ):
        tensors[f"{prefix}.weight"] = (out, in_)
        tensors[f"{prefix}.bias"] = (out,)
    tensors["stop_head.weight"] = (2, 2048)
    tensors["feat_encoder.special_token"] = (1, 1, 1, 1024)
    return tensors


def expected_codec_tensors() -> dict[str, Shape]:
    tensors = {"decoder.sr_bin_boundaries": (3,)}

    def conv(prefix: str, shape: Shape, output_channels: int) -> None:
        tensors[f"{prefix}.weight_g"] = (shape[0], 1, 1)
        tensors[f"{prefix}.weight_v"] = shape
        tensors[f"{prefix}.bias"] = (output_channels,)

    def residuals(prefix: str, first: int, channels: int) -> None:
        for i in range(first, first + 3):
            unit = f"{prefix}.{i}.block"
            tensors[f"{unit}.0.alpha"] = (1, channels, 1)
            conv(f"{unit}.1", (channels, 1, 7), channels)
            tensors[f"{unit}.2.alpha"] = (1, channels, 1)
            conv(f"{unit}.3", (channels, channels, 1), channels)

    channels = 128
    conv("encoder.block.0", (channels, 1, 7), channels)
    for i, rate in enumerate(ENCODER_RATES, start=1):
        prefix = f"encoder.block.{i}.block"
        residuals(prefix, 0, channels)
        tensors[f"{prefix}.3.alpha"] = (1, channels, 1)
        conv(f"{prefix}.4", (channels * 2, channels, 2 * rate), channels * 2)
        channels *= 2
    conv("encoder.fc_mu", (64, channels, 3), 64)
    conv("encoder.fc_logvar", (64, channels, 3), 64)

    channels = 2048
    conv("decoder.model.0", (64, 1, 7), 64)
    conv("decoder.model.1", (channels, 64, 1), channels)
    for i, rate in enumerate(DECODER_RATES, start=2):
        prefix = f"decoder.model.{i}.block"
        cond = f"decoder.sr_cond_model.{i}"
        tensors[f"{cond}.scale_embed.weight"] = (len(SR_BINS) + 1, channels)
        tensors[f"{cond}.bias_embed.weight"] = (len(SR_BINS) + 1, channels)
        tensors[f"{prefix}.0.alpha"] = (1, channels, 1)
        # PyTorch ConvTranspose1d stores [in_channels, out_channels, kernel].
        conv(f"{prefix}.1", (channels, channels // 2, 2 * rate), channels // 2)
        channels //= 2
        residuals(prefix, 2, channels)
    tensors["decoder.model.8.alpha"] = (1, channels, 1)
    conv("decoder.model.9", (1, channels, 7), 1)
    return tensors
