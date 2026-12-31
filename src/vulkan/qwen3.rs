use super::dense::{DenseLayer, DenseShape, DenseWeight, DenseWeights};
use super::ops::{required_activation_contracts, AttentionMode, GpuPrecision, GpuWeightFormat};
use super::{VulkanContext, VulkanError};
use crate::core::scratchpad::{KvCache, KvFormat, KvState};
use crate::core::tensor::GGMLType;
use crate::models::qwen3::trunk::{Qwen3Model, Qwen3Rope};

#[derive(Debug, Clone)]
pub(crate) struct EligibilityFacts {
    pub(crate) architecture: String,
    pub(crate) has_moe: bool,
    pub(crate) n_deepstack_layers: usize,
    pub(crate) has_qkv_bias: bool,
    pub(crate) rope: Qwen3Rope,
    pub(crate) weight_formats: Vec<GGMLType>,
    pub(crate) output_weight_format: GGMLType,
    pub(crate) gate_up_formats: Vec<[GGMLType; 2]>,
}

pub(crate) fn check_eligibility(facts: &EligibilityFacts) -> Result<(), String> {
    // `qwen3vl` is the Qwen3-VL text tower: the same dense decoder plus
    // 4D M-RoPE positions and DeepStack injections, both of which the
    // resident decoder now implements.
    if !matches!(
        facts.architecture.as_str(),
        "qwen3" | "qwen3vl" | "qwen3vlmoe"
    ) {
        return Err(format!("unsupported architecture {}", facts.architecture));
    }
    if facts.has_moe {
        return Err("moe models are not supported".into());
    }
    if facts.has_qkv_bias {
        return Err("qkv bias is not supported".into());
    }
    // Plain NeoX and Qwen3-VL's M-RoPE both rotate split-half pairs, so the
    // same shader applies; only the angle table differs.
    if !matches!(facts.rope, Qwen3Rope::Neox | Qwen3Rope::Interleaved { .. }) {
        return Err("rope layout is not supported".into());
    }
    if facts.weight_formats.is_empty() {
        return Err("unsupported Vulkan weight format: no weights".into());
    }
    for &format in &facts.weight_formats {
        // Q4_K/Q5_K/Q6_K used to gate the resident decoder out: their
        // matmul shaders read weights byte-by-byte, which measured 17.6x
        // slower than the CPU on Qwen3-8B-Q4_K_M (45.8s vs 2.6s wall,
        // prefill 0.4 vs 13.0 t/s). The row and cooperative kernels now
        // load weights as u32 words with in-register nibble extraction,
        // verified bit-identical to the CPU AVX2 oracle, so these formats
        // run resident like every other k-quant family.
        GpuWeightFormat::from_ggml_type(format).map_err(|error| error.to_string())?;
    }
    // The output head follows the same eligibility rule; it runs one matmul
    // per token (not one per layer projection), so mixed UD files with a tied
    // Q5_K/Q6_K token_embd (UD-IQ1_S, UD-Q2_K_XL) go fully resident too.
    GpuWeightFormat::from_ggml_type(facts.output_weight_format)
        .map_err(|error| error.to_string())?;
    if facts
        .gate_up_formats
        .iter()
        .any(|formats| formats[0] != formats[1])
    {
        return Err("heterogeneous gate/up weight formats are not supported".into());
    }
    Ok(())
}

fn check_device_eligibility(shader_float16: bool) -> Result<(), String> {
    shader_float16
        .then_some(())
        .ok_or_else(|| "selected Vulkan device does not support shaderFloat16".into())
}

pub(crate) fn commit_shadow_kv(
    state: &mut KvState,
    position: usize,
    k_delta: &[f32],
    v_delta: &[f32],
) -> Result<(), String> {
    commit_shadow_kv_chunk(state, position, 1, k_delta, v_delta)
}

pub(crate) fn commit_shadow_kv_chunk(
    state: &mut KvState,
    position: usize,
    rows: usize,
    k_delta: &[f32],
    v_delta: &[f32],
) -> Result<(), String> {
    let stride = state
        .arch
        .n_head_kv
        .checked_mul(state.arch.n_embd_head_k.max(state.arch.n_embd_head_v))
        .ok_or("KV stride overflow")?;
    crate::compute::state::commit_kv_cache(
        &mut state.cache,
        state.arch.n_layer,
        state.capacity,
        stride,
        state.seq_len,
        position,
        rows,
        k_delta,
        v_delta,
    )?;
    state.seq_len = position + rows;
    state.update_access();
    Ok(())
}

pub(crate) use super::dense::{DenseVulkanSession as Qwen3VulkanSession, UploadedBuffers};

impl Qwen3VulkanSession {
    pub(crate) fn try_new(
        model: &Qwen3Model,
        capacity: usize,
        context: &'static VulkanContext,
        precision: GpuPrecision,
        kv_format: KvFormat,
    ) -> Result<Option<Self>, VulkanError> {
        Self::try_new_with_streaming(model, capacity, context, precision, kv_format, false)
    }

    pub(crate) fn try_new_with_streaming(
        model: &Qwen3Model,
        capacity: usize,
        context: &'static VulkanContext,
        precision: GpuPrecision,
        kv_format: KvFormat,
        streaming: bool,
    ) -> Result<Option<Self>, VulkanError> {
        let facts = match eligibility_facts(model) {
            Ok(facts) => facts,
            Err(reason) => {
                eprintln!("[GPU] Qwen3 Vulkan unavailable: {reason}. Falling back to CPU.");
                return Ok(None);
            }
        };
        if let Err(reason) = check_device_eligibility(context.supports_shader_float16())
            .and_then(|()| check_eligibility(&facts))
        {
            eprintln!("[GPU] Qwen3 Vulkan unavailable: {reason}. Falling back to CPU.");
            return Ok(None);
        }
        context
            .validate_qwen3_core_contract()
            .map_err(VulkanError::UnsupportedShape)?;
        if !model.uses_weight_only_projections() {
            let mut contract_formats = facts.weight_formats.clone();
            contract_formats.push(facts.output_weight_format);
            let contracts = required_activation_contracts(&contract_formats)
                .map_err(VulkanError::UnsupportedShape)?;
            if contracts.q8_0 {
                context
                    .validate_q8_0_activation_contract()
                    .map_err(VulkanError::UnsupportedShape)?;
            }
            if contracts.q8_k {
                context
                    .validate_q8_k_activation_contract()
                    .map_err(VulkanError::UnsupportedShape)?;
            }
        }
        let shape = dense_shape(model, kv_format);
        let weights = dense_weights(model)?;
        let mapped = if streaming && context.is_apple_integrated() {
            let matrices: Vec<_> = weights.projections().map(|w| w.bytes).collect();
            let file = super::file_weights::FileWeights::streaming(
                context,
                model.source.mapped_file(),
                Some(&matrices),
            )?;
            Some(file)
        } else {
            None
        };
        Self::new_with_precision(
            shape,
            &weights,
            capacity,
            capacity.min(crate::core::prefill::DEFAULT_PREFILL_BATCH_SIZE),
            context,
            precision,
            mapped,
        )
        .map(Some)
    }

    pub(crate) fn reserve_rows(
        &mut self,
        model: &Qwen3Model,
        rows: usize,
    ) -> Result<(), VulkanError> {
        // The rows fit: the weights are not needed. Building them is one
        // tensor lookup per weight, and a lookup is a **linear scan** of
        // the GGUF tensor table -- 196 of them (28 layers x 7) for a
        // Qwen3-0.6B -- so the list is a few milliseconds of string
        // comparisons, on the decode path, once per token. The reservation
        // below would have thrown them away anyway.
        if rows <= self.max_rows() {
            return Ok(());
        }
        self.reserve_dense_rows(&dense_weights(model)?, rows)
    }

    pub(crate) fn resize_for_request(
        self,
        model: &Qwen3Model,
        capacity: usize,
        precision: GpuPrecision,
    ) -> Result<Self, VulkanError> {
        self.resize_empty(
            &dense_weights(model)?,
            capacity,
            capacity.min(crate::core::prefill::DEFAULT_PREFILL_BATCH_SIZE),
            precision,
        )
    }
}

fn dense_shape(model: &Qwen3Model, kv_format: KvFormat) -> DenseShape {
    let c = &model.config;
    DenseShape {
        n_embd: c.n_embd,
        n_ff: c.n_ff,
        n_layer: c.n_layer,
        n_physical_layer: c.n_layer,
        loop_final_norm: false,
        n_head: c.n_head,
        n_head_kv: c.n_head_kv,
        n_embd_head_k: c.n_embd_head_k,
        n_embd_head_v: c.n_embd_head_v,
        eps: c.eps,
        has_qk_norm: c.has_qk_norm,
        vocab: c.vocab,
        freq_base: c.freq_base,
        rope_layout: match c.rope {
            crate::models::qwen3::Qwen3Rope::Interleaved { .. } => {
                super::ops::RopeLayout::MropeInterleaved
            }
            _ => super::ops::RopeLayout::Neox,
        },
        // Qwen3-VL's `Interleaved` rope rotates split-half pairs and picks
        // each pair's axis with the `sector % 3` rule, so the shader mode
        // stays NeoX and only the per-row angle table differs.
        rope_mrope_sections: match c.rope {
            crate::models::qwen3::Qwen3Rope::Interleaved { sections, .. } => Some(sections),
            _ => None,
        },
        n_deepstack_layers: c.n_deepstack_layers,
        approximate_silu_multiline: true,
        attention_mode: match kv_format {
            KvFormat::F16 => AttentionMode::PreparedF16,
            KvFormat::F32 => AttentionMode::F32Kv,
        },
        compensated_rms_norm: model.switches.compensated_rms_norm,
        // The F32 KV path sums the attention scores and values in the
        // CPU's order, so the whole forward agrees with the CPU bit for
        // bit. The F16 path does not need it: its reductions are already the
        // CPU's.
        f32_kv_cpu_reductions: kv_format == KvFormat::F32,
    }
}
fn dense_weights(model: &Qwen3Model) -> Result<DenseWeights<'_>, VulkanError> {
    let view = |name: &str,
                weight: &crate::ops::kernel::Weight<'_>|
     -> Result<DenseWeight<'_>, VulkanError> {
        let bytes = model
            .source
            .tensor_slice(name)
            .ok_or_else(|| VulkanError::UnsupportedShape(format!("missing Qwen3 tensor {name}")))?;
        Ok(DenseWeight {
            bytes,
            ggml_type: weight.ggml_type,
            n_in: weight.n_in,
            n_out: weight.n_out,
        })
    };
    let layers = model
        .layers
        .iter()
        .enumerate()
        .map(|(i, l)| {
            Ok(DenseLayer {
                attn_norm: &l.attn_norm,
                ffn_norm: &l.ffn_norm,
                q_norm: l.q_norm.as_deref(),
                k_norm: l.k_norm.as_deref(),
                wq: view(&format!("blk.{i}.attn_q.weight"), &l.wq)?,
                wk: view(&format!("blk.{i}.attn_k.weight"), &l.wk)?,
                wv: view(&format!("blk.{i}.attn_v.weight"), &l.wv)?,
                wo: view(&format!("blk.{i}.attn_output.weight"), &l.wo)?,
                w_gate: view(&format!("blk.{i}.ffn_gate.weight"), &l.w_gate)?,
                w_up: view(&format!("blk.{i}.ffn_up.weight"), &l.w_up)?,
                w_down: view(&format!("blk.{i}.ffn_down.weight"), &l.w_down)?,
            })
        })
        .collect::<Result<_, VulkanError>>()?;
    Ok(DenseWeights {
        layers,
        output_norm: &model.output_norm,
        output: view(output_tensor_name(model), &model.output)?,
        weight_only_projections: model.uses_weight_only_projections(),
    })
}

fn eligibility_facts(model: &Qwen3Model) -> Result<EligibilityFacts, String> {
    let mut weight_formats = Vec::with_capacity(model.config.n_layer * 7);
    let mut gate_up_formats = Vec::with_capacity(model.config.n_layer);
    for layer in 0..model.config.n_layer {
        for suffix in [
            "attn_q.weight",
            "attn_k.weight",
            "attn_v.weight",
            "attn_output.weight",
            "ffn_gate.weight",
            "ffn_up.weight",
            "ffn_down.weight",
        ] {
            let name = format!("blk.{layer}.{suffix}");
            let info = model
                .source
                .tensor_info(&name)
                .ok_or_else(|| format!("missing Qwen3 tensor {name}"))?;
            weight_formats.push(info.ggml_type);
        }
        gate_up_formats.push([
            model.layers[layer].w_gate.ggml_type,
            model.layers[layer].w_up.ggml_type,
        ]);
    }
    let output_name = output_tensor_name(model);
    let output_weight_format = model
        .source
        .tensor_info(output_name)
        .ok_or_else(|| format!("missing Qwen3 tensor {output_name}"))?
        .ggml_type;
    Ok(EligibilityFacts {
        architecture: model.config.architecture.clone(),
        has_moe: model.config.moe.is_some(),
        n_deepstack_layers: model.config.n_deepstack_layers,
        has_qkv_bias: model.config.has_qkv_bias,
        rope: model.config.rope,
        weight_formats,
        output_weight_format,
        gate_up_formats,
    })
}

fn output_tensor_name(model: &Qwen3Model) -> &'static str {
    if model.source.tensor_info("output.weight").is_some() {
        "output.weight"
    } else {
        "token_embd.weight"
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::scratchpad::{KvArch, KvCache, KvFormat, KvState};
    use crate::core::tensor::GGMLType;
    use crate::models::qwen3::trunk::Qwen3Rope;
    use std::sync::Arc;

    fn eligible_facts() -> EligibilityFacts {
        EligibilityFacts {
            architecture: "qwen3".into(),
            has_moe: false,
            n_deepstack_layers: 0,
            has_qkv_bias: false,
            rope: Qwen3Rope::Neox,
            weight_formats: vec![GGMLType::Q8_0; 196],
            output_weight_format: GGMLType::Q8_0,
            gate_up_formats: vec![[GGMLType::Q8_0, GGMLType::Q8_0]; 28],
        }
    }

    #[test]
    fn qwen3_q8_dense_is_eligible() {
        let facts = eligible_facts();
        assert_eq!(check_eligibility(&facts), Ok(()));
    }

    #[test]
    fn activation_contracts_follow_the_weight_formats() {
        assert_eq!(
            required_activation_contracts(&[GGMLType::Q4K, GGMLType::Q6K]).unwrap(),
            super::super::ops::ActivationContracts {
                q8_0: false,
                q8_k: true,
            }
        );
        assert_eq!(
            required_activation_contracts(&[GGMLType::Q4_0, GGMLType::Q4_1]).unwrap(),
            super::super::ops::ActivationContracts {
                q8_0: true,
                q8_k: false,
            }
        );
        assert_eq!(
            required_activation_contracts(&[GGMLType::Q4_0, GGMLType::Q6K]).unwrap(),
            super::super::ops::ActivationContracts {
                q8_0: true,
                q8_k: true,
            }
        );
        assert_eq!(
            required_activation_contracts(&[GGMLType::F16, GGMLType::BF16]).unwrap(),
            super::super::ops::ActivationContracts {
                q8_0: false,
                q8_k: false,
            }
        );
    }

    #[test]
    fn qwen3_full_model_requires_shader_float16() {
        assert!(check_device_eligibility(false)
            .expect_err("full-model Qwen3 must stay on CPU without shaderFloat16")
            .contains("shaderFloat16"));
    }

    #[test]
    fn heterogeneous_gate_up_stays_on_cpu_before_session_initialization() {
        let mut facts = eligible_facts();
        facts.gate_up_formats[7] = [GGMLType::Q4K, GGMLType::Q6K];

        assert!(check_eligibility(&facts)
            .expect_err("heterogeneous gate/up must be rejected by preflight")
            .contains("heterogeneous gate/up"));
    }

    #[test]
    fn unsupported_architecture_stays_on_cpu() {
        // qwen3vl and qwen3vlmoe share the dense decoder and are supported;
        // anything else still stays on the CPU.
        for architecture in ["qwen2", "llama", "gemma4"] {
            let mut facts = eligible_facts();
            facts.architecture = architecture.into();
            assert!(check_eligibility(&facts).is_err(), "{architecture}");
        }
    }

    #[test]
    fn qwen3vl_architecture_and_deepstack_are_eligible() {
        for architecture in ["qwen3vl", "qwen3vlmoe"] {
            let mut facts = eligible_facts();
            facts.architecture = architecture.into();
            facts.n_deepstack_layers = 4;
            assert_eq!(check_eligibility(&facts), Ok(()), "{architecture}");
        }
    }

    #[test]
    fn unsupported_dense_facts_stay_on_cpu() {
        let cases = [
            (
                "moe",
                EligibilityFacts {
                    has_moe: true,
                    ..eligible_facts()
                },
            ),
            (
                "qkv bias",
                EligibilityFacts {
                    has_qkv_bias: true,
                    ..eligible_facts()
                },
            ),
            (
                "weight format",
                EligibilityFacts {
                    // Q2_K and Q3_K gained vectorised device kernels, so they
                    // are eligible now; Q8K weights remain host-only.
                    weight_formats: vec![GGMLType::Q8K],
                    ..eligible_facts()
                },
            ),
            (
                "weight format",
                EligibilityFacts {
                    weight_formats: Vec::new(),
                    ..eligible_facts()
                },
            ),
        ];
        for (message, facts) in cases {
            assert!(check_eligibility(&facts)
                .expect_err("unsupported facts must be rejected")
                .contains(message));
        }
    }

    #[test]
    fn scalar_k_quant_dense_projections_go_resident() {
        // Q4_K/Q5_K/Q6_K dense projections used to be rejected because the
        // byte-wise matmul shaders made the resident decoder far slower than
        // the CPU. The word-wise kernels closed that gap, so a Q4_K dense
        // projection is now eligible (the blacklist test used to assert the
        // opposite).
        let mut facts = eligible_facts();
        facts.weight_formats[7] = GGMLType::Q4K;
        assert_eq!(check_eligibility(&facts), Ok(()));
    }

    #[test]
    fn scalar_output_head_does_not_block_resident_decode() {
        // UD-IQ1_S shape: vectorised IQ/Q2_K dense projections with a tied
        // Q5_K token_embd as the output head.
        let mut facts = eligible_facts();
        facts.weight_formats = vec![GGMLType::IQ1_S; 196];
        facts.weight_formats[56] = GGMLType::Q2K;
        facts.output_weight_format = GGMLType::Q5K;
        facts.gate_up_formats = vec![[GGMLType::IQ1_S, GGMLType::IQ1_S]; 28];
        assert_eq!(check_eligibility(&facts), Ok(()));
    }

    #[test]
    fn shadow_kv_chunk_commits_all_layers_and_rows_atomically() {
        for format in [KvFormat::F16, KvFormat::F32] {
            let arch = Arc::new(KvArch::new(2, 1, 2, 2, 4));
            let mut state = KvState::new(arch, format, 4);
            commit_shadow_kv_chunk(&mut state, 0, 1, &[31.0; 4], &[32.0; 4]).unwrap();
            let k = [
                1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0,
            ];
            let v = k.map(|value| value + 12.0);
            let snapshot = |state: &KvState| match &state.cache {
                KvCache::F16(cache) => (
                    cache.k.iter().map(|&v| v as u32).collect::<Vec<_>>(),
                    cache.v.iter().map(|&v| v as u32).collect::<Vec<_>>(),
                ),
                KvCache::F32(cache) => (
                    cache.k.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    cache.v.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                ),
            };
            let before = snapshot(&state);
            assert!(commit_shadow_kv_chunk(&mut state, 1, 3, &k[..11], &v).is_err());
            let mut nonfinite = k;
            nonfinite[11] = f32::NAN;
            assert!(commit_shadow_kv_chunk(&mut state, 1, 3, &nonfinite, &v).is_err());
            assert!(commit_shadow_kv_chunk(&mut state, 0, 3, &k, &v).is_err());
            assert_eq!(state.seq_len, 1);
            assert_eq!(snapshot(&state), before);
            commit_shadow_kv_chunk(&mut state, 1, 3, &k, &v).unwrap();
            let expected = |values: &[f32]| {
                values
                    .iter()
                    .map(|&value| match format {
                        KvFormat::F16 => crate::ops::f32_to_f16(value) as u32,
                        KvFormat::F32 => value.to_bits(),
                    })
                    .collect::<Vec<_>>()
            };
            let (keys, values) = snapshot(&state);
            assert_eq!(&keys[2..8], &expected(&k[..6]));
            assert_eq!(&keys[10..16], &expected(&k[6..]));
            assert_eq!(&values[2..8], &expected(&v[..6]));
            assert_eq!(&values[10..16], &expected(&v[6..]));
            assert_eq!(state.seq_len, 4);
        }
    }
}
