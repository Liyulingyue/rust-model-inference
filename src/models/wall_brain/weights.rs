use crate::core::tensor::{require_tensor_type, GGMLType, MetaValue, TensorSource};
use crate::core::tokenizer::BPETokenizer;
use crate::models::qwen35::{vision::clip_config::ClipVisionConfig, Qwen35Config, Qwen35Model};
use crate::ops::kernel::Weight;

const REVISION: &str = "a43ed80d4ca82e06f4c5109aa5e6630b2e52991b";
const REVISION_KEY: &str = "wall_brain.source_revision";
pub(super) const IMAGE: u32 = 248056;
pub(super) const VIDEO: u32 = 248057;

pub fn is_model(source: &dyn TensorSource) -> bool {
    source
        .metadata("general.architecture")
        .and_then(MetaValue::to_string_val)
        == Some("qwen35")
        && source.metadata(REVISION_KEY).is_some()
}

pub(crate) fn validate_components(
    source: &dyn TensorSource,
    tokenizer: &BPETokenizer,
    projector: Option<&dyn TensorSource>,
) -> Result<(), String> {
    if tokenizer.vocab_size() != 248320
        || tokenizer.eos_id() != Some(248044)
        || tokenizer.add_bos()
        || tokenizer.add_eos()
    {
        return Err("incompatible Wall-Brain vocabulary or sequence boundaries".into());
    }
    for (name, id) in [
        ("image_pad", IMAGE),
        ("video_pad", VIDEO),
        ("vision_start", 248053),
        ("vision_end", 248054),
        ("im_start", 248045),
        ("im_end", 248046),
    ] {
        if tokenizer.special_token_id(name) != Some(id) {
            return Err(format!("Wall-Brain requires {name} token {id}"));
        }
        if !name.starts_with("im_") {
            let key = format!("qwen35.{}_token_id", name.trim_end_matches("_pad"));
            if source.metadata(&key).and_then(MetaValue::to_u64) != Some(id.into()) {
                return Err(format!("Wall-Brain requires {key} = {id}"));
            }
        }
    }
    if let Some(p) = projector {
        validate_projector(p)?;
    }
    Ok(())
}

pub(crate) fn load(source: &dyn TensorSource) -> Result<Qwen35Model<'_>, String> {
    if source
        .metadata(REVISION_KEY)
        .and_then(MetaValue::to_string_val)
        != Some(REVISION)
        || !matches!(
            source.metadata("qwen35.rope.mrope_interleaved"),
            Some(MetaValue::Bool(true))
        )
        || source
            .metadata("tokenizer.chat_template")
            .and_then(MetaValue::to_string_val)
            .is_none_or(str::is_empty)
    {
        return Err(
            "Wall-Brain requires the pinned Qwen3.5 weights, interleaved M-RoPE and chat template"
                .into(),
        );
    }
    let c = Qwen35Config::from_source(source)?;
    if (
        c.n_embd,
        c.n_layer,
        c.n_head,
        c.n_head_kv,
        c.n_ff,
        c.vocab_size,
    ) != (4096, 32, 16, 4, 12288, 248320)
        || (c.key_length, c.value_length, c.n_nextn, c.n_ctx) != (256, 256, 0, 262144)
        || (
            c.ssm_d_conv,
            c.ssm_d_state,
            c.ssm_n_group,
            c.ssm_dt_rank,
            c.ssm_d_inner,
        ) != (4, 128, 16, 32, 4096)
        || c.rope_freq_base != 10_000_000.
        || c.rope_dimension_count != 64
        || c.rope_dimension_sections != [11, 11, 10, 0]
        || c.norm_eps != 1e-6
        || c.is_recurrent
            .iter()
            .enumerate()
            .any(|(i, &v)| v == (i % 4 == 3))
    {
        return Err("incompatible Wall-Brain text configuration".into());
    }
    validate_decoder(source)?;
    let mut model = Qwen35Model::load_trunk_with(source, c, false, load_projection)?;
    model.interleaved_mrope = true;
    Ok(model)
}

const MATRICES: &[GGMLType] = {
    use GGMLType::*;
    &[F32, F16, BF16, Q8_0, Q4_0, Q4_1, Q4K, Q5K, Q6K]
};

// Rounding the activations again amplifies small errors across the recurrent layers.
fn load_projection<'a>(source: &'a dyn TensorSource, name: &str) -> Option<Weight<'a>> {
    let &[width, rows] = source.tensor_info(name)?.dims.as_slice() else {
        return None;
    };
    crate::core::tensor::load_weight_any(
        source,
        name,
        width.try_into().ok()?,
        rows.try_into().ok()?,
        Some(MATRICES),
    )
    .ok()
    .and_then(Weight::with_weight_only_q8_and_k)
}

fn validate_decoder(source: &dyn TensorSource) -> Result<(), String> {
    use GGMLType::*;
    // The shared trunk permits tied embeddings. This checkpoint has a distinct output head.
    for name in ["output.weight", "token_embd.weight"] {
        require_tensor_type(source, name, &[4096, 248320], MATRICES)?;
    }
    require_tensor_type(source, "output_norm.weight", &[4096], &[F32])?;
    for i in 0..32 {
        let check = |name: &str, dims: &[u64], kinds: &[GGMLType]| {
            require_tensor_type(source, &format!("blk.{i}.{name}"), dims, kinds)
        };
        let linear = |name: &str, input, output| {
            check(&format!("{name}.weight"), &[input, output], MATRICES)
        };
        for name in ["attn_norm.weight", "post_attention_norm.weight"] {
            check(name, &[4096], &[F32])?;
        }
        linear("ffn_up", 4096, 12288)?;
        linear("ffn_gate", 4096, 12288)?;
        linear("ffn_down", 12288, 4096)?;
        if i % 4 == 3 {
            for (name, rows) in [
                ("attn_q", 8192),
                ("attn_k", 1024),
                ("attn_v", 1024),
                ("attn_output", 4096),
            ] {
                linear(name, 4096, rows)?;
            }
            for name in ["attn_q_norm.weight", "attn_k_norm.weight"] {
                check(name, &[256], &[F32])?;
            }
        } else {
            for (name, rows) in [
                ("attn_qkv", 8192),
                ("attn_gate", 4096),
                ("ssm_out", 4096),
                ("ssm_alpha", 32),
                ("ssm_beta", 32),
            ] {
                linear(name, 4096, rows)?;
            }
            check("ssm_a", &[32], &[F32])?;
            check("ssm_dt.bias", &[32], &[F32])?;
            check("ssm_norm.weight", &[128], &[F32])?;
            check("ssm_conv1d.weight", &[4, 8192], &[F32])?;
        }
    }
    Ok(())
}

fn validate_projector(p: &dyn TensorSource) -> Result<(), String> {
    use GGMLType::*;
    if p.metadata(REVISION_KEY).and_then(MetaValue::to_string_val) != Some(REVISION)
        || p.metadata("general.architecture")
            .and_then(MetaValue::to_string_val)
            != Some("clip")
        || p.metadata("clip.projector_type")
            .and_then(MetaValue::to_string_val)
            != Some("qwen3vl_merger")
        || !matches!(
            p.metadata("clip.has_vision_encoder"),
            Some(MetaValue::Bool(true))
        )
    {
        return Err("Wall-Brain requires its matching --mmproj".into());
    }
    let c = ClipVisionConfig::from_source(p)?;
    if (c.n_layer, c.n_head, c.n_embd, c.n_ff, c.projection_dim) != (27, 16, 1152, 4304, 4096)
        || (c.patch_size, c.spatial_merge_size, c.image_size) != (16, 2, 768)
        || (
            c.image_min_pixels,
            c.image_max_pixels,
            c.video_min_pixels,
            c.video_max_pixels,
        ) != (1024, 1048576, 4096, 25165824)
        || c.image_mean != [0.5; 3]
        || c.image_std != [0.5; 3]
        || c.eps != 1e-6
        || !c.use_gelu
        || c.use_silu
        || c.n_wa_pattern != 0
        || c.has_deepstack_layers != [false; 27]
    {
        return Err("incompatible Wall-Brain vision configuration".into());
    }
    for name in ["v.patch_embd.weight", "v.patch_embd.weight.1"] {
        require_tensor_type(p, name, &[16, 16, 3, 1152], &[F32, F16, BF16])?;
    }
    require_tensor_type(p, "v.patch_embd.bias", &[1152], &[F32])?;
    require_tensor_type(p, "v.position_embd.weight", &[1152, 2304], &[F32])?;
    let pair = |name: &str, dims: &[u64]| {
        let types: &[_] = if dims.len() == 1 {
            &[F32]
        } else if dims[0] % 32 != 0 {
            &[F32, F16, BF16]
        } else {
            &[F32, F16, BF16, Q8_0]
        };
        require_tensor_type(p, &format!("{name}.weight"), dims, types)?;
        require_tensor_type(p, &format!("{name}.bias"), &dims[dims.len() - 1..], &[F32])
    };
    pair("v.post_ln", &[1152])?;
    pair("mm.0", &[4608, 4608])?;
    pair("mm.2", &[4608, 4096])?;
    for i in 0..27 {
        let layer = |name: &str, dims: &[u64]| pair(&format!("v.blk.{i}.{name}"), dims);
        layer("ln1", &[1152])?;
        layer("ln2", &[1152])?;
        layer("attn_qkv", &[1152, 3456])?;
        layer("attn_out", &[1152, 1152])?;
        layer("ffn_up", &[1152, 4304])?;
        layer("ffn_down", &[4304, 1152])?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::tensor::TensorInfo;

    struct Stub {
        arch: MetaValue,
        revision: Option<MetaValue>,
        output: Option<TensorInfo>,
    }
    impl TensorSource for Stub {
        fn metadata(&self, key: &str) -> Option<&MetaValue> {
            match key {
                "general.architecture" => Some(&self.arch),
                REVISION_KEY => self.revision.as_ref(),
                _ => None,
            }
        }
        fn tensor_info(&self, name: &str) -> Option<&TensorInfo> {
            self.output.as_ref().filter(|t| t.name == name)
        }
        fn tensor_slice(&self, name: &str) -> Option<&[u8]> {
            // In each layout the only nonzero weight is a one at column 1.
            const Q8: [u8; 34] = {
                let mut block = [0; 34];
                block[1] = 0x3c;
                block[3] = 1;
                block
            };
            const Q4K: [u8; 144] = {
                let mut block = [0; 144];
                block[1] = 0x3c;
                block[4] = 1;
                block[17] = 1;
                block
            };
            match name {
                "probe" => Some(&[0x80, 0x3f]),
                "q8" => Some(&Q8),
                "q4k" => Some(&Q4K),
                _ => None,
            }
        }
    }

    #[test]
    fn wall_brain_retains_sub_quantum_inputs_on_prefill_and_decode() {
        use crate::core::thread_pool::ComputePool;
        use crate::ops::kernel::PreparedRows;
        let pool = ComputePool::new(2);
        for (name, kind) in [("q8", GGMLType::Q8_0), ("q4k", GGMLType::Q4K)] {
            let width = kind.type_traits().0;
            let stub = Stub {
                arch: MetaValue::String("qwen35".into()),
                revision: Some(MetaValue::String(REVISION.into())),
                output: Some(TensorInfo {
                    name: name.into(),
                    dims: vec![width as u64, 1],
                    ggml_type: kind,
                    offset: 0,
                }),
            };
            let w = load_projection(&stub, name).unwrap();
            let mut x = vec![0.0; 2 * width];
            x[0] = 1.;
            x[1] = 0.001;
            x[width] = 1.;
            x[width + 1] = -0.002;
            let mut rows = PreparedRows::new(2, width);
            rows.prepare(&x, 2, width, w.needs_q8_0_activation(), w.uses_q8_k())
                .unwrap();
            let mut out = [0.; 2];
            rows.matmul(&w, &x, &mut out, &pool).unwrap();
            assert!(
                (out[0] - x[1]).abs() < 1e-7 && (out[1] - x[width + 1]).abs() < 1e-7,
                "{kind:?}: {out:?}"
            );
            assert!((w.matmul(&x[..width])[0] - x[1]).abs() < 1e-7);
            let mut last = [0.];
            w.quantize_and_matmul_with_scratch(
                &x[width..],
                &mut [],
                &mut [],
                &mut [],
                &mut last,
                &pool,
            );
            assert!((last[0] - x[width + 1]).abs() < 1e-7);
        }
    }

    #[test]
    fn wall_brain_bf16_storage_preserves_f32_activations() {
        let stub = Stub {
            arch: MetaValue::String("qwen35".into()),
            revision: Some(MetaValue::String(REVISION.into())),
            output: Some(TensorInfo {
                name: "probe".into(),
                dims: vec![1, 1],
                ggml_type: GGMLType::BF16,
                offset: 0,
            }),
        };
        let w = load_projection(&stub, "probe").unwrap();
        let mut out = [0.0];
        w.kernel
            .forward_prepared(&[1.003], &[], &[], None, &mut out, 1, 1, 0, 1);
        assert!((out[0] - 1.003).abs() < 1e-5, "{out:?}");
    }

    #[test]
    fn wall_brain_requires_opt_in_and_matching_projector() {
        let mut stub = Stub {
            arch: MetaValue::String("qwen35".into()),
            revision: None,
            output: None,
        };
        assert!(!is_model(&stub));
        stub.revision = Some(MetaValue::String(REVISION.into()));
        assert!(is_model(&stub));
        let error = crate::models::hybrid::HybridTextModel::from_source(&stub)
            .err()
            .expect("the hybrid loader must validate the marked checkpoint");
        assert!(error.contains("Wall-Brain"), "{error}");
        assert!(validate_projector(&stub).unwrap_err().contains("--mmproj"));
        stub.arch = MetaValue::String("qwen35moe".into());
        assert!(!is_model(&stub));
    }

    #[test]
    fn wall_brain_rejects_missing_wrong_or_truncated_output() {
        let mut stub = Stub {
            arch: MetaValue::String("qwen35".into()),
            revision: None,
            output: None,
        };
        assert!(validate_decoder(&stub)
            .unwrap_err()
            .contains("Missing tensor: output.weight"));
        stub.output = Some(TensorInfo {
            name: "output.weight".into(),
            dims: vec![248320, 4096],
            ggml_type: GGMLType::BF16,
            offset: 0,
        });
        assert!(validate_decoder(&stub)
            .unwrap_err()
            .contains("Invalid tensor output.weight"));
        stub.output.as_mut().unwrap().dims.reverse();
        assert!(validate_decoder(&stub)
            .unwrap_err()
            .contains("Missing tensor data: output.weight"));
    }
}
