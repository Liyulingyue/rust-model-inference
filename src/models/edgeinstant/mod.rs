//! EdgeIn-Omni-2B. The Thinker is a dense Qwen3.5 trunk with tied output,
//! no MTP weights and a separate audiovisual front end.
mod audio;
mod media;
mod runtime;
pub(crate) use media::{user_prompt, video_samples};
pub(crate) use runtime::Runtime;

use crate::core::tensor::{
    require_tensor_data, require_tensor_meta, GGMLType, MetaValue, TensorSource,
};
use crate::models::qwen35::{Qwen35Config, Qwen35Model};

pub const ARCH: &str = "edgeinstant";
pub(crate) const NATIVE_PROJECTOR_REQUIRED: &str =
    "EdgeInstant projector requires the native EdgeInstant runtime";
pub(crate) const RANKED_SAMPLING: crate::ops::generation_runtime::RankedSampling =
    crate::ops::generation_runtime::RankedSampling {
        top_k: Some(0),
        top_p: Some(1.0),
        seed: true,
    };
const REVISION: &str = "927510e582bdaf975425fb592f0262249a60af41";
const WIDTH: usize = 2048;

#[cfg(feature = "parity-trace")]
fn outer_trace_scope() -> crate::models::qwen35::trunk::trace::OuterTraceScope {
    crate::models::qwen35::trunk::trace::OuterTraceScope::new("edgeinstant.")
}

fn expect(source: &dyn TensorSource, key: &str, value: &str) -> Result<(), String> {
    if source.metadata(key).and_then(MetaValue::to_string_val) != Some(value) {
        return Err(format!("Expected {key}={value}"));
    }
    Ok(())
}

fn tensor(
    source: &dyn TensorSource,
    name: &str,
    dims: &[u64],
    types: &[GGMLType],
) -> Result<(), String> {
    require_tensor_meta(source, name, dims, types)?;
    require_tensor_data(source, name)
}

pub(crate) fn thinker(source: &dyn TensorSource) -> Result<Qwen35Model<'_>, String> {
    use GGMLType::*;
    expect(source, "general.architecture", ARCH)?;
    expect(source, "edgeinstant.revision", REVISION)?;
    let c = Qwen35Config::from_source_for_arch(source, ARCH)?;
    if c.n_embd != WIDTH
        || c.n_layer != 24
        || c.is_recurrent.len() != 24
        || c.n_nextn != 0
        || c.n_head != 8
        || c.n_head_kv != 2
        || c.n_ff != 6144
        || c.key_length != 256
        || c.value_length != 256
        || c.vocab_size != 248320
        || c.n_ctx != 262144
        || c.rope_freq_base != 10_000_000.
        || c.norm_eps != 1e-6
        || c.rope_dimension_count != 64
        || c.rope_dimension_sections != [11, 11, 10, 0]
        || c.ssm_d_conv != 4
        || c.ssm_d_state != 128
        || c.ssm_n_group != 16
        || c.ssm_dt_rank != 16
        || c.ssm_d_inner != 2048
        || c.full_attention_interval != 4
        || c.is_recurrent
            .iter()
            .enumerate()
            .any(|(i, &v)| v == ((i + 1) % 4 == 0))
        || source.tensor_info("output.weight").is_some()
        || source.tensor_info("blk.24.nextn.eh_proj.weight").is_some()
    {
        return Err("Invalid EdgeInstant 2B Thinker configuration or untied output".into());
    }
    let matrices = &[F32, F16, BF16, Q8_0, Q4_0, Q4_1, Q4K, Q5K, Q6K];
    tensor(source, "token_embd.weight", &[2048, 248320], matrices)?;
    tensor(source, "output_norm.weight", &[2048], &[F32])?;
    for (i, &recurrent) in c.is_recurrent.iter().enumerate() {
        let check = |name: &str, dims: &[u64], types: &[GGMLType]| {
            tensor(source, &format!("blk.{i}.{name}"), dims, types)
        };
        let linear = |name: &str, input, output| {
            check(&format!("{name}.weight"), &[input, output], matrices)
        };
        for norm in ["attn_norm.weight", "post_attention_norm.weight"] {
            check(norm, &[2048], &[F32])?;
        }
        linear("ffn_gate", 2048, 6144)?;
        linear("ffn_up", 2048, 6144)?;
        linear("ffn_down", 6144, 2048)?;
        if recurrent {
            for (name, rows) in [
                ("attn_qkv", 6144),
                ("attn_gate", 2048),
                ("ssm_out", 2048),
                ("ssm_alpha", 16),
                ("ssm_beta", 16),
            ] {
                linear(name, 2048, rows)?;
            }
            check("ssm_a", &[16], &[F32])?;
            check("ssm_dt.bias", &[16], &[F32])?;
            check("ssm_norm.weight", &[128], &[F32])?;
            check("ssm_conv1d.weight", &[4, 6144], &[F32])?;
        } else {
            for (name, rows) in [
                ("attn_q", 4096),
                ("attn_k", 512),
                ("attn_v", 512),
                ("attn_output", 2048),
            ] {
                linear(name, 2048, rows)?;
            }
            for name in ["attn_q_norm.weight", "attn_k_norm.weight"] {
                check(name, &[256], &[F32])?;
            }
        }
    }
    Qwen35Model::load_trunk(source, c, false)
}

/// The format markers identify EdgeInstant components even when a projector
/// also advertises the shared Qwen3-VL image layout.
pub(crate) fn is_component(source: &dyn TensorSource) -> bool {
    source.metadata("edgeinstant.revision").is_some()
        || source
            .metadata("clip.audio.projector_type")
            .and_then(MetaValue::to_string_val)
            .as_deref()
            == Some(ARCH)
}

pub(crate) fn validate_projector(source: &dyn TensorSource) -> Result<(), String> {
    use GGMLType::*;
    expect(source, "general.architecture", "clip")?;
    expect(source, "edgeinstant.revision", REVISION)?;
    expect(source, "clip.projector_type", "qwen3vl_merger")?;
    expect(source, "clip.audio.projector_type", ARCH)?;
    for (key, expected) in [
        ("block_count", 24),
        ("embedding_length", 1024),
        ("feed_forward_length", 4096),
        ("attention.head_count", 16),
        ("patch_size", 16),
        ("spatial_merge_size", 2),
        ("projection_dim", 2048),
        ("image_size", 768),
        ("image_min_pixels", 65536),
        ("image_max_pixels", 400000),
    ] {
        if source
            .metadata(&format!("clip.vision.{key}"))
            .and_then(MetaValue::to_u64)
            != Some(expected)
        {
            return Err(format!("Invalid EdgeInstant clip.vision.{key}"));
        }
    }
    for key in ["clip.has_audio_encoder", "clip.has_vision_encoder"] {
        if !matches!(source.metadata(key), Some(MetaValue::Bool(true))) {
            return Err(format!("EdgeInstant requires {key}"));
        }
    }
    let config = crate::models::qwen35::vision::clip_config::ClipVisionConfig::from_source(source)?;
    if config.image_mean != [0.5; 3]
        || config.image_std != [0.5; 3]
        || config.eps != 1e-6
        || !config.use_gelu
        || config.use_silu
        || config.n_wa_pattern != 0
        || config.has_deepstack_layers != [false; 24]
    {
        return Err("Invalid EdgeInstant vision normalization or layer configuration".into());
    }
    for name in ["v.patch_embd.weight", "v.patch_embd.weight.1"] {
        tensor(source, name, &[16, 16, 3, 1024], &[F16])?;
    }
    tensor(source, "v.patch_embd.bias", &[1024], &[F32])?;
    tensor(source, "v.position_embd.weight", &[1024, 2304], &[F32])?;
    let pair = |prefix: &str, dims: &[u64]| {
        tensor(
            source,
            &format!("{prefix}.weight"),
            dims,
            if dims.len() == 1 { &[F32] } else { &[F16] },
        )?;
        tensor(
            source,
            &format!("{prefix}.bias"),
            &dims[dims.len() - 1..],
            &[F32],
        )
    };
    pair("v.post_ln", &[1024])?;
    pair("mm.0", &[4096, 4096])?;
    pair("mm.2", &[4096, 2048])?;
    for i in 0..24 {
        let layer = |name: &str, dims: &[u64]| pair(&format!("v.blk.{i}.{name}"), dims);
        layer("ln1", &[1024])?;
        layer("ln2", &[1024])?;
        layer("attn_qkv", &[1024, 3072])?;
        layer("attn_out", &[1024, 1024])?;
        layer("ffn_up", &[1024, 4096])?;
        layer("ffn_down", &[4096, 1024])?;
    }
    audio::validate(source)
}

mod codec;
#[cfg(feature = "vulkan")]
mod device;
mod net;
mod talker;

#[cfg(test)]
mod probes;
mod state;
mod voice;
pub(crate) use voice::{Voice, SAMPLE_RATE};
pub(crate) mod duplex;
