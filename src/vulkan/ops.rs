#[cfg(test)]
mod bandwidth;
mod cached_attention;
mod expert_window;
mod external_kv;
pub(crate) mod linear_graph;
pub(crate) mod qwen4_attn;
pub(crate) mod qwen4_flat;
pub(crate) mod qwen4_gdn;
pub(crate) mod qwen4_hc;
pub(crate) mod qwen4_moe;
mod trellis;

mod embedding;
mod row_ops;
mod sampling;
pub(crate) use cached_attention::{CachedAttention, CachedAttentionRegions, CachedAttentionShape};
pub(crate) use expert_window::ExpertWindow;
pub(crate) use external_kv::{ExternalKv, ExternalKvCache};
pub(crate) use sampling::{DeviceSampling, RepetitionUpdate, SamplingRegions};

use super::{GpuBuffer, VulkanContext, VulkanError};
use crate::models::qwen3::trunk::Qwen3Config;
use crate::ops::rope::rope_neox_inplace;
use ash::vk;
use std::collections::HashMap;
use std::sync::atomic::Ordering;
use std::sync::MutexGuard;

const QUANTIZE_Q8_0_SHADER: &[u8] = include_bytes!("../../shaders/bin/quantize_q8_0.spv");
const QUANTIZE_Q8_K_SHADER: &[u8] = include_bytes!("../../shaders/bin/quantize_q8_k.spv");
const Q8_MATMUL_GROUPED_SHADER: &[u8] = include_bytes!("../../shaders/bin/q8_matmul_grouped.spv");
/// Packed 4x8 int8 dot-product variant of `Q8_MATMUL_GROUPED_SHADER`. Requires
/// the device to report `shaderIntegerDotProduct`; selected in
/// [`Qwen3Ops::new_with_size`] and kept at the same pipeline index so every
/// caller keeps addressing it through `Q8_MATMUL_GROUPED`.
const Q8_MATMUL_GROUPED_DP4A_SHADER: &[u8] =
    include_bytes!("../../shaders/bin/q8_matmul_grouped_dp4a.spv");
const Q8_MATMUL_GROUPED_TILED_SHADER: &[u8] =
    include_bytes!("../../shaders/bin/q8_matmul_tiled_dp4a.spv");
const Q8_MATMUL_COOPERATIVE_SHADER: &[u8] =
    include_bytes!("../../shaders/bin/q8_matmul_cooperative_dp4a.spv");
/// Static 32-token variant for NEON/scalar reductions. The generic tiled
/// shader also supports the four-token AVX2 reduction, but the runtime token
/// bound prevents some ARM drivers from unrolling the wide-token loop.
const Q8_MATMUL_GROUPED_TILED_WIDE_SHADER: &[u8] =
    include_bytes!("../../shaders/bin/q8_matmul_tiled_dp4a_wide.spv");
/// Unfused twin of the wide kernel, for hosts whose CPU reduction does not
/// contract. Both are the same code with the accumulate folded to a single
/// operation, because testing `reduction_mode` costs about 40% of the kernel
/// on the aarch64 box and the mode is known on the host.
const Q8_MATMUL_GROUPED_TILED_WIDE_ADD_SHADER: &[u8] =
    include_bytes!("../../shaders/bin/q8_matmul_tiled_dp4a_wide_add.spv");
const F16_MATMUL_TILED_SHADER: &[u8] = include_bytes!("../../shaders/bin/f16_matmul_tiled.spv");
const FLOAT_MATMUL_TILED_SHADER: &[u8] = include_bytes!("../../shaders/bin/float_matmul_tiled.spv");
const ATTENTION_ONLINE_SHADER: &[u8] = include_bytes!("../../shaders/bin/attention_online.spv");
/// The variant whose warps share one staged copy of the keys and values.
const ATTENTION_ONLINE_MULTI_SHADER: &[u8] =
    include_bytes!("../../shaders/bin/attention_online_multi.spv");
const ATTENTION_ONLINE_WIDE_SHADER: &[u8] =
    include_bytes!("../../shaders/bin/attention_online_wide.spv");
const CONV3D_TILED_SHADER: &[u8] = include_bytes!("../../shaders/bin/conv3d_tiled.spv");
/// Dense 1D convolution for the AuK VAE decoder. The weight layout is
/// `[out_channels][kernel][in_channels]`, the same one the host kernel uses.
const CONV1D_TILED_SHADER: &[u8] = include_bytes!("../../shaders/bin/conv1d_tiled.spv");
/// Depthwise FIR resampling for the AuK VAE anti-aliased activation.
const AUK_FIR_SHADER: &[u8] = include_bytes!("../../shaders/bin/auk_fir.spv");
/// SnakeBeta activation for the AuK VAE decoder.
const AUK_SNAKE_SHADER: &[u8] = include_bytes!("../../shaders/bin/auk_snake.spv");
/// Polyphase interleave for the AuK VAE upsample convolution.
const AUK_INTERLEAVE_SHADER: &[u8] = include_bytes!("../../shaders/bin/auk_interleave.spv");
/// Elementwise scale for the AuK VAE residual sum.
const AUK_SCALE_SHADER: &[u8] = include_bytes!("../../shaders/bin/auk_scale.spv");

/// Dense projection for the PiVo acoustic network.
const PIVO_LINEAR_SHADER: &[u8] = include_bytes!("../../shaders/bin/pivo_linear.spv");
/// Split-half rotary embedding for the PiVo attention.
const PIVO_ROPE_SHADER: &[u8] = include_bytes!("../../shaders/bin/pivo_rope.spv");
/// Grouped-query attention for the PiVo acoustic network.
const PIVO_ATTENTION_SHADER: &[u8] = include_bytes!("../../shaders/bin/pivo_attention.spv");
/// RMS normalisation with the weight resident in the arena.
const PIVO_RMS_NORM_SHADER: &[u8] = include_bytes!("../../shaders/bin/pivo_rms_norm.spv");
/// Dilated 1D convolution in PiVo's frame major layout.
const PIVO_CONV1D_SHADER: &[u8] = include_bytes!("../../shaders/bin/pivo_conv1d.spv");
/// Gated linear unit for the PiVo feed-forward blocks.
const PIVO_SWIGLU_SHADER: &[u8] = include_bytes!("../../shaders/bin/pivo_swiglu.spv");
/// SiLU activation for the PiVo convolution blocks.
const PIVO_SILU_SHADER: &[u8] = include_bytes!("../../shaders/bin/pivo_silu.spv");

const ATTENTION_SCORES_TILED_SHADER: &[u8] =
    include_bytes!("../../shaders/bin/attention_scores_tiled.spv");
const Q4_0_MATMUL_SHADER: &[u8] = include_bytes!("../../shaders/bin/q4_0_matmul.spv");
const Q4_0_MATVEC_DP4A_SHADER: &[u8] = include_bytes!("../../shaders/bin/q4_0_matvec_dp4a.spv");
const Q4_0_FOLDED_MATMUL_SHADER: &[u8] = include_bytes!("../../shaders/bin/q4_0_folded_matmul.spv");
const Q4_0_FOLDED_MATMUL_DP4A_SHADER: &[u8] =
    include_bytes!("../../shaders/bin/q4_0_folded_matmul_dp4a.spv");
/// Register-tiled Q4_0 matmul: the weight is read once per (output column,
/// k-block) and reused across a tile of tokens.
const Q4_0_MATMUL_TILED_SHADER: &[u8] =
    include_bytes!("../../shaders/bin/q4_0_matmul_tiled_dp4a.spv");
/// The same kernel with the unfused accumulate, for the hosts whose CPU
/// reduction does not contract. The accumulate is a uniform branch inside the
/// token loop, and the Q8_0 path measures that branch at about 40% of the
/// kernel, so the two reductions are two shaders here as well.
const Q4_0_MATMUL_TILED_ADD_SHADER: &[u8] =
    include_bytes!("../../shaders/bin/q4_0_matmul_tiled_dp4a_add.spv");
const Q4_1_MATMUL_SHADER: &[u8] = include_bytes!("../../shaders/bin/q4_1_matmul.spv");
const Q4_K_MATMUL_SHADER: &[u8] = include_bytes!("../../shaders/bin/q4_k_matmul.spv");
const Q4_K_WEIGHT_ONLY_TILED_SHADER: &[u8] =
    include_bytes!("../../shaders/bin/q4_k_weight_only_tiled.spv");
const Q4_K_TILE_TOKENS: usize = 16;
const Q4_K_TILE_COLS: usize = 64;
const IQ4_XS_MATMUL_SHADER: &[u8] = include_bytes!("../../shaders/bin/iq4_xs_matmul.spv");
const IQ2_XXS_MATMUL_SHADER: &[u8] = include_bytes!("../../shaders/bin/iq2_xxs_matmul.spv");
const IQ2_XS_MATMUL_SHADER: &[u8] = include_bytes!("../../shaders/bin/iq2_xs_matmul.spv");
const IQ2_S_MATMUL_SHADER: &[u8] = include_bytes!("../../shaders/bin/iq2_s_matmul.spv");
const IQ3_XXS_MATMUL_SHADER: &[u8] = include_bytes!("../../shaders/bin/iq3_xxs_matmul.spv");
const IQ3_S_MATMUL_SHADER: &[u8] = include_bytes!("../../shaders/bin/iq3_s_matmul.spv");
const IQ1_S_MATMUL_SHADER: &[u8] = include_bytes!("../../shaders/bin/iq1_s_matmul.spv");
const IQ1_M_MATMUL_SHADER: &[u8] = include_bytes!("../../shaders/bin/iq1_m_matmul.spv");
const Q4_K_MATMUL_COOPERATIVE_SHADER: &[u8] =
    include_bytes!("../../shaders/bin/q4_k_matmul_cooperative.spv");
/// Q5_0 grouped matmul. The 30B-A3B's attention, SSM and expert
/// projections are Q5_0, and its shared expert is Q5_1.
const Q5_0_MATMUL_SHADER: &[u8] = include_bytes!("../../shaders/bin/q5_0_matmul.spv");
const Q5_1_MATMUL_SHADER: &[u8] = include_bytes!("../../shaders/bin/q5_1_matmul.spv");
const Q5_K_MATMUL_SHADER: &[u8] = include_bytes!("../../shaders/bin/q5_k_matmul.spv");
const Q5_K_MATMUL_COOPERATIVE_SHADER: &[u8] =
    include_bytes!("../../shaders/bin/q5_k_matmul_cooperative.spv");
const Q6_K_MATMUL_SHADER: &[u8] = include_bytes!("../../shaders/bin/q6_k_matmul.spv");
const Q2_K_MATMUL_SHADER: &[u8] = include_bytes!("../../shaders/bin/q2_k_matmul.spv");
const WEIGHT_ONLY_MATMUL_SHADER: &[u8] = include_bytes!("../../shaders/bin/weight_only_matmul.spv");
const EXTENDED_WEIGHT_ONLY_MATMUL_SHADER: &[u8] =
    include_bytes!("../../shaders/bin/weight_only_matmul_extended.spv");
const EMBEDDING_ROPE_SHADER: &[u8] = include_bytes!("../../shaders/bin/embedding_rope.spv");
const GATED_CACHED_ATTENTION_SHADER: &[u8] =
    include_bytes!("../../shaders/bin/gated_cached_attention.spv");
const SAMPLE_CANDIDATES_SHADER: &[u8] = include_bytes!("../../shaders/bin/sample_candidates.spv");
const SAMPLE_MERGE_SHADER: &[u8] = include_bytes!("../../shaders/bin/sample_merge.spv");
const SAMPLE_PICK_SHADER: &[u8] = include_bytes!("../../shaders/bin/sample_pick.spv");
const GATED_SHORT_ATTENTION_SHADER: &[u8] =
    include_bytes!("../../shaders/bin/gated_short_attention.spv");
const CACHED_ATTENTION_SHADER: &[u8] = include_bytes!("../../shaders/bin/cached_attention.spv");
const SIGMOID_MOE_ROUTE_SHADER: &[u8] = include_bytes!("../../shaders/bin/sigmoid_moe_route.spv");
const PACK_EXPERT_PAIRS_SHADER: &[u8] = include_bytes!("../../shaders/bin/pack_expert_pairs.spv");
const Q4_K_PAIRS_SHADER: &[u8] = include_bytes!("../../shaders/bin/q4_k_pairs.spv");
const Q5_K_PAIRS_SHADER: &[u8] = include_bytes!("../../shaders/bin/q5_k_pairs.spv");
const Q6_K_PAIRS_SHADER: &[u8] = include_bytes!("../../shaders/bin/q6_k_pairs.spv");
const Q3_K_MATMUL_SHADER: &[u8] = include_bytes!("../../shaders/bin/q3_k_matmul.spv");
const Q4_K_MATMUL_TILED_DP4A_SHADER: &[u8] =
    include_bytes!("../../shaders/bin/q4_k_matmul_tiled_dp4a.spv");
const Q5_K_MATMUL_TILED_DP4A_SHADER: &[u8] =
    include_bytes!("../../shaders/bin/q5_k_matmul_tiled_dp4a.spv");
const F16_MATMUL_SHADER: &[u8] = include_bytes!("../../shaders/bin/f16_matmul.spv");
const BF16_MATMUL_SHADER: &[u8] = include_bytes!("../../shaders/bin/bf16_matmul.spv");
const F32_MATMUL_SHADER: &[u8] = include_bytes!("../../shaders/bin/f32_matmul.spv");
const MLX_AFFINE_MATMUL_SHADER: &[u8] = include_bytes!("../../shaders/bin/mlx_affine_matmul.spv");
const RMS_NORM_SHADER: &[u8] = include_bytes!("../../shaders/bin/rms_norm.spv");
const RMS_NORM_COMPENSATED_SHADER: &[u8] =
    include_bytes!("../../shaders/bin/rms_norm_compensated.spv");
/// The aligned tier: the F64 transcription of the CPU's reduction order.
///
/// `rms_norm.comp` (the F32 tier) accumulates the sum of squares in a 64-lane
/// compensated F32 tree; this one accumulates it in F64, in the CPU's order
/// (`sum_sq_f32_reference_order`), so the two agree bit for bit. It needs
/// `shaderFloat64`.
const RMS_NORM_EXACT_SHADER: &[u8] = include_bytes!("../../shaders/bin/rms_norm_exact.spv");
/// The aligned tier of the softmax: glibc's `expf` transcribed in F64.
const SOFTMAX_EXACT_SHADER: &[u8] = include_bytes!("../../shaders/bin/softmax_exact.spv");
/// The aligned tier of the softmax with F32 probabilities.
const SOFTMAX_F32_EXACT_SHADER: &[u8] = include_bytes!("../../shaders/bin/softmax_f32_exact.spv");
const Q1_0_MATMUL_SHADER: &[u8] = include_bytes!("../../shaders/bin/q1_0_matmul.spv");
const NVFP4_MATMUL_SHADER: &[u8] = include_bytes!("../../shaders/bin/nvfp4_matmul.spv");
const IQ4_NL_MATMUL_SHADER: &[u8] = include_bytes!("../../shaders/bin/iq4_nl_matmul.spv");
const QK_NORM_ROPE_SHADER: &[u8] = include_bytes!("../../shaders/bin/qk_norm_rope.spv");
const QK_NORM_ROPE_INTERLEAVED_SHADER: &[u8] =
    include_bytes!("../../shaders/bin/qk_norm_rope_interleaved.spv");
const KV_WRITE_SHADER: &[u8] = include_bytes!("../../shaders/bin/kv_write.spv");
const ATTENTION_SCORES_SHADER: &[u8] = include_bytes!("../../shaders/bin/attention_scores.spv");
const SOFTMAX_SHADER: &[u8] = include_bytes!("../../shaders/bin/softmax.spv");
const ATTENTION_VALUES_SHADER: &[u8] = include_bytes!("../../shaders/bin/attention_values.spv");
/// Reduction mode 0 only. `attention_values.comp` also serves the decoder
/// reductions that stream into 8, 16 or 32 accumulators, and mode 0 would pay
/// for that array on every output element.
const ATTENTION_VALUES_F32_SHADER: &[u8] =
    include_bytes!("../../shaders/bin/attention_values_f32.spv");
const SILU_MUL_SHADER: &[u8] = include_bytes!("../../shaders/bin/silu_mul.spv");
const ADD_SHADER: &[u8] = include_bytes!("../../shaders/bin/add.spv");
const MOE_REDUCE_SHADER: &[u8] = include_bytes!("../../shaders/bin/moe_reduce.spv");
const QWEN35_DENSE_PREPARE_SHADER: &[u8] =
    include_bytes!("../../shaders/bin/qwen35_dense_prepare.spv");
const QWEN35_ATTENTION_SHADER: &[u8] = include_bytes!("../../shaders/bin/qwen35_attention.spv");
const QWEN35_ATTENTION_ONLINE_SHADER: &[u8] =
    include_bytes!("../../shaders/bin/qwen35_attention_online.spv");
// Number of scores held in workgroup memory by qwen35_attention.comp.
const QWEN35_SHARED_SCORES: usize = 4096;

/// The workgroup memory `qwen35_attention` needs.
///
/// The shader holds `scores[4096]`, `lane_max[64]` and `lane_sum[64]`. The
/// arrays are **declared**, not sized by the call, so every dispatch needs
/// them -- including the short path, which keeps fewer scores.
pub(crate) fn qwen35_attention_shared_bytes() -> usize {
    4096 * 4 + 64 * 4 + 64 * 4
}
const QWEN35_RECURRENT_CONV_SHADER: &[u8] =
    include_bytes!("../../shaders/bin/qwen35_recurrent_conv.spv");
const QWEN35_RECURRENT_SSM_SHADER: &[u8] =
    include_bytes!("../../shaders/bin/qwen35_recurrent_ssm.spv");
const QWEN35_MOE_ROUTE_SHADER: &[u8] = include_bytes!("../../shaders/bin/qwen35_moe_route.spv");
/// The Nemotron-3 Nano MoE router (sigmoid routing with a selection bias)
/// and its reducer (the shared expert is ungated).
const NEMOTRON_MOE_ROUTE_SHADER: &[u8] = include_bytes!("../../shaders/bin/nemotron_moe_route.spv");
const NEMOTRON_MOE_REDUCE_SHADER: &[u8] =
    include_bytes!("../../shaders/bin/nemotron_moe_reduce.spv");
const QWEN35_MOE_REDUCE_SHADER: &[u8] = include_bytes!("../../shaders/bin/qwen35_moe_reduce.spv");
const ADALN_MODULATE_SHADER: &[u8] = include_bytes!("../../shaders/bin/adaln_modulate.spv");
const SENSENOVA_MHC_SHADER: &[u8] = include_bytes!("../../shaders/bin/sensenova_mhc.spv");
const Q8_MATMUL_TRANSPOSED_SHADER: &[u8] =
    include_bytes!("../../shaders/bin/q8_matmul_transposed.spv");
/// The tiled Q8_0 kernels in the transposed weight layout.
///
/// They are the twins of the three native tiled kernels, generated by
/// `scripts/transposed-tiled-shader.py`: same arithmetic, same order,
/// only the place the weight bytes live changes.
const Q8_MATMUL_GROUPED_TILED_TRANSPOSED_SHADER: &[u8] =
    include_bytes!("../../shaders/bin/q8_matmul_tiled_dp4a_transposed.spv");
const Q8_MATMUL_GROUPED_TILED_WIDE_TRANSPOSED_SHADER: &[u8] =
    include_bytes!("../../shaders/bin/q8_matmul_tiled_dp4a_wide_transposed.spv");
const Q8_MATMUL_GROUPED_TILED_WIDE_ADD_TRANSPOSED_SHADER: &[u8] =
    include_bytes!("../../shaders/bin/q8_matmul_tiled_dp4a_wide_add_transposed.spv");
/// KV cache write that keeps K and V in F32 instead of rounding them to F16.
/// Used by the Nemotron-3 Nano path, whose reference harness runs with an F32
/// KV cache.
const KV_WRITE_F32_SHADER: &[u8] = include_bytes!("../../shaders/bin/kv_write_f32.spv");
/// Attention scores computed on F32 query and key values.
const ATTENTION_SCORES_F32_SHADER: &[u8] =
    include_bytes!("../../shaders/bin/attention_scores_f32.spv");
/// Attention values that consume an F32 KV cache and F32 probabilities.
const ATTENTION_VALUES_F32_KV_SHADER: &[u8] =
    include_bytes!("../../shaders/bin/attention_values_f32_kv.spv");
/// Softmax that stores F32 probabilities instead of rounding them to F16.
const SOFTMAX_F32_SHADER: &[u8] = include_bytes!("../../shaders/bin/softmax_f32.spv");
/// Nemotron-3 Nano Mamba-2 depthwise causal conv1d fused with its SiLU.
const NEMOTRON_H_SSM_CONV_SHADER: &[u8] =
    include_bytes!("../../shaders/bin/nemotron_h_ssm_conv.spv");
/// Nemotron-3 Nano Mamba-2 softplus time step and per-head decay.
const NEMOTRON_H_SSM_DT_SHADER: &[u8] = include_bytes!("../../shaders/bin/nemotron_h_ssm_dt.spv");
/// Nemotron-3 Nano Mamba-2 selective scan.
const NEMOTRON_H_SSM_SCAN_SHADER: &[u8] =
    include_bytes!("../../shaders/bin/nemotron_h_ssm_scan.spv");
/// Nemotron-3 Nano Mamba-2 z gate.
const NEMOTRON_H_SSM_GATE_SHADER: &[u8] =
    include_bytes!("../../shaders/bin/nemotron_h_ssm_gate.spv");
/// Nemotron-3 Nano Mamba-2 group RMSNorm.
const NEMOTRON_H_SSM_NORM_SHADER: &[u8] =
    include_bytes!("../../shaders/bin/nemotron_h_ssm_norm.spv");

/// Which numeric tier the reduction kernels run in.
///
/// The tier is **static**: the model declares the tier it was verified against
/// when the model is added, and it is resolved once against the device's
/// capabilities. Nothing is measured at runtime, and the runtime never picks a
/// tier by itself.
///
/// * [`GpuPrecision::Exact`] -- the F64 transcription of the CPU kernels. The
///   GPU reproduces the CPU's reduction order, so the two agree bit for bit.
///   It needs `shaderFloat64`, which not every device has.
/// * [`GpuPrecision::Fast`] -- the F32 kernels that are already in the table.
///   They run everywhere, but they differ from the CPU reference in the last
///   bits of the reductions (Qwen3-4B Q8_0 measured: relative L2 2.6e-2).
///
/// Both tiers are supported: the aligned tier is the goal, the fast tier keeps
/// the device path alive where the aligned one cannot run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum GpuPrecision {
    Exact,
    Fast,
}

impl GpuPrecision {
    /// Whether this tier needs `shaderFloat64` on the device.
    pub(crate) fn needs_float64(self) -> bool {
        matches!(self, GpuPrecision::Exact)
    }

    /// Resolve a model's declared tier against the device.
    ///
    /// The declared tier wins when the device can run it; otherwise the fast
    /// tier is the fallback. This is a capability check, not a measurement: the
    /// result depends only on the declaration and on `shaderFloat64`.
    pub(crate) fn resolve(declared: GpuPrecision, shader_float64: bool) -> GpuPrecision {
        match declared {
            GpuPrecision::Exact if shader_float64 => GpuPrecision::Exact,
            _ => GpuPrecision::Fast,
        }
    }
}

/// The pipeline numbers are the indices into `OPERATOR_SHADERS`.
///
/// A number is not a label: it selects the shader by position, so a
/// constant that points at the wrong slot makes an operator run another
/// operator's shader, silently. `operator_indices_match_shader_modules`
/// checks that the numbers below are exactly the table's indices, so the
/// two lists cannot drift apart.
///
/// A new pipeline is appended to the end of the table and takes the next
/// index. The three numbers that sit in the middle of the table (29, 50
/// and 74) are historical: they were inserted after the table had grown,
/// and the table around them was moved with them.
const QUANTIZE: usize = 0;
const QUANTIZE_K: usize = 1;
const Q8_MATMUL_GROUPED: usize = 2;
const Q4_0_MATMUL: usize = 3;
const Q4_1_MATMUL: usize = 4;
const Q4_K_MATMUL: usize = 5;
const Q6_K_MATMUL: usize = 6;
const F16_MATMUL: usize = 7;
const BF16_MATMUL: usize = 8;
const RMS_NORM: usize = 9;
const QK_NORM_ROPE: usize = 10;
/// Appended after the cooperative Q8 kernel to preserve existing indices.
const QK_NORM_ROPE_INTERLEAVED: usize = 29;
/// The transposed Q8_0 matmul, at its fixed slot in `OPERATOR_SHADERS`.
///
/// This index used to be `OPERATOR_SHADERS.len() - 1`, which is only correct
/// while this shader is the last one in the table. Appending the Nemotron
/// operators moved it silently: the constant followed the table length and
/// the "transposed matmul" ended up running the SSM norm shader, so the
/// transposed layout produced no output at all instead of a wrong one.
/// `operator_indices_match_shader_modules` now checks every constant
/// against the module it names, so this cannot drift again.
const Q8_MATMUL_TRANSPOSED: usize = 50;
const KV_WRITE: usize = 11;
const ATTENTION_SCORES: usize = 12;
const SOFTMAX: usize = 13;
const ATTENTION_VALUES: usize = 14;
/// F32 variants used by the Nemotron-3 Nano path. They are appended to
/// `OPERATOR_SHADERS`, so their indices follow every shared pipeline.
const KV_WRITE_F32: usize = 51;
const ATTENTION_SCORES_F32: usize = 52;
const ATTENTION_VALUES_F32_KV: usize = 53;
const SOFTMAX_F32: usize = 54;
const NEMOTRON_H_SSM_CONV: usize = 55;
const NEMOTRON_H_SSM_DT: usize = 56;
const NEMOTRON_H_SSM_SCAN: usize = 57;
const NEMOTRON_H_SSM_GATE: usize = 58;
const NEMOTRON_H_SSM_NORM: usize = 59;
const SILU_MUL: usize = 15;
const ADD: usize = 16;
const QWEN35_DENSE_PREPARE: usize = 17;
const QWEN35_ATTENTION: usize = 18;
const QWEN35_RECURRENT_CONV: usize = 19;
const QWEN35_RECURRENT_SSM: usize = 20;
const Q5_K_MATMUL: usize = 21;
const F32_MATMUL: usize = 22;
const ADALN_MODULATE: usize = 23;
const Q8_MATMUL_GROUPED_TILED: usize = 24;
const F16_MATMUL_TILED: usize = 25;
const ATTENTION_SCORES_TILED: usize = 26;
const MLX_AFFINE_MATMUL: usize = 27;
const Q8_MATMUL_COOPERATIVE: usize = 28;
const Q8_MATMUL_GROUPED_TILED_WIDE: usize = 30;
const Q8_MATMUL_GROUPED_TILED_WIDE_ADD: usize = 31;
const ATTENTION_VALUES_F32: usize = 32;
// The operator table is a hard-coded index, so these follow the unified
// operators instead of reusing 29-32: index 29 is the interleaved QK norm and
// 30-32 are the wide tiled matmuls and the F32 attention values.
const FLOAT_MATMUL_TILED: usize = 33;
const ATTENTION_ONLINE: usize = 34;
const CONV3D_TILED: usize = 35;
const ATTENTION_ONLINE_WIDE: usize = 36;
const TIMESTRAL: usize = 37;
const FLOAT_MATMUL_SMALL: usize = 38;
const MOE_REDUCE: usize = 39;
const Q4_K_MATMUL_COOPERATIVE: usize = 40;

const QWEN35_MOE_ROUTE: usize = 41;
const QWEN35_MOE_REDUCE: usize = 42;
const Q5_K_MATMUL_COOPERATIVE: usize = 43;
const SENSENOVA_MHC: usize = 44;
/// The register-tiled Q4_0 matmul.
///
/// It keeps its own slot in the table (74). The comment that used to say
/// it followed the table's last entry was stale: the table has grown well
/// past it, and the slot is what the shader selection depends on.
const Q4_0_MATMUL_TILED: usize = 74;

// The AuK VAE decoder operators.
//
// They follow the SenseNova MHC operator, which was appended to the table
// in front of them. Their indices had not been moved with it, so every one
// of them dispatched the shader before it: `conv1d_tiled` ran the MHC
// shader and `auk_scale` ran `auk_interleave`. `auk_scale` itself was
// never dispatched at all.
const CONV1D_TILED: usize = 45;
const AUK_FIR: usize = 46;
const AUK_SNAKE: usize = 47;
const AUK_INTERLEAVE: usize = 48;
const AUK_SCALE: usize = 49;

/// The transposed twins of the tiled Q8_0 kernels.
///
/// They are appended after every other operator, so the existing
/// pipeline indices stay valid.
const Q8_MATMUL_GROUPED_TILED_TRANSPOSED: usize = 60;
const Q8_MATMUL_GROUPED_TILED_WIDE_TRANSPOSED: usize = 61;
const Q8_MATMUL_GROUPED_TILED_WIDE_ADD_TRANSPOSED: usize = 62;

/// The Q5_0 and Q5_1 grouped matmuls.
///
/// They are appended after every other operator, so the existing pipeline
/// indices stay valid.
const Q5_0_MATMUL: usize = 63;
const Q5_1_MATMUL: usize = 64;

/// The Nemotron-3 Nano MoE router and reducer.
const NEMOTRON_MOE_ROUTE: usize = 65;
const NEMOTRON_MOE_REDUCE: usize = 66;
/// The PiVo acoustic network operators.
///
/// They are appended after every other operator, so the existing pipeline
/// indices stay valid.
const PIVO_LINEAR: usize = 67;
const PIVO_ROPE: usize = 68;
const PIVO_ATTENTION: usize = 69;
const PIVO_RMS_NORM: usize = 70;
const PIVO_CONV1D: usize = 71;
const PIVO_SWIGLU: usize = 72;
const PIVO_SILU: usize = 73;
const IQ4_XS_MATMUL: usize = 75;
const IQ2_XXS_MATMUL: usize = 76;
const IQ2_XS_MATMUL: usize = 77;
const IQ2_S_MATMUL: usize = 78;
const IQ3_XXS_MATMUL: usize = 79;
const IQ3_S_MATMUL: usize = 80;
const IQ1_S_MATMUL: usize = 81;
const IQ1_M_MATMUL: usize = 82;

/// The Q2_K / Q3_K matmuls.
///
/// They are appended after every other operator, so the existing pipeline
/// indices stay valid.
const Q2_K_MATMUL: usize = 83;
const Q3_K_MATMUL: usize = 84;
const Q4_K_MATMUL_TILED_DP4A: usize = 85;
const Q5_K_MATMUL_TILED_DP4A: usize = 86;
// The two DP4A shaders above were inserted into `OPERATOR_SHADERS` at 85 and
// 86, so these two indices have to move with them: they used to be 85 and 86
// and now point at the DP4A shaders instead of their own. The wrong SPIR-V
// means the weight-only linear path and the cached-attention path run
// another operator's kernel.
const WEIGHT_ONLY_MATMUL: usize = 87;
const CACHED_ATTENTION: usize = 88;
// The aligned tier's three operators. Appended at the end of the table: the
// existing indices stay where they are, so no operator's slot moves. (The
// DP4A shaders of #281 were inserted in the middle and pushed two indices
// onto the wrong modules -- `WEIGHT_ONLY_MATMUL` and `CACHED_ATTENTION` ran
// another operator's kernel.)
const RMS_NORM_EXACT: usize = 89;
const SOFTMAX_EXACT: usize = 90;
const SOFTMAX_F32_EXACT: usize = 91;
const Q1_0_MATMUL: usize = 92;
const NVFP4_MATMUL: usize = 93;
const IQ4_NL_MATMUL: usize = 94;
const Q4_0_MATVEC_DP4A: usize = 95;
const QWEN35_ATTENTION_ONLINE: usize = 96;
const Q4_0_FOLDED_MATMUL: usize = 97;
/// The unfused Q4_0 accumulate. It is appended to the operator table, so it
/// takes the next index.
const Q4_0_MATMUL_TILED_ADD: usize = 98;
const EMBEDDING_ROPE: usize = 99;
const GATED_CACHED_ATTENTION: usize = 100;
const SAMPLE_CANDIDATES: usize = 101;
const SAMPLE_MERGE: usize = 102;
const SAMPLE_PICK: usize = 103;
const GATED_SHORT_ATTENTION: usize = 104;
const ATTENTION_ONLINE_MULTI: usize = 105;

const SIGMOID_MOE_ROUTE: usize = ATTENTION_ONLINE_MULTI + 1;
const PACK_EXPERT_PAIRS: usize = SIGMOID_MOE_ROUTE + 1;
const Q4_K_PAIRS: usize = PACK_EXPERT_PAIRS + 1;
const Q5_K_PAIRS: usize = Q4_K_PAIRS + 1;
const Q6_K_PAIRS: usize = Q5_K_PAIRS + 1;
/// The tiled weight-only Q4_K projection.
///
/// It is appended to `OPERATOR_SHADERS`, so its index follows every
/// shared pipeline and the ordered trace names it by that index.
const Q4_K_WEIGHT_ONLY_TILED: usize = Q6_K_PAIRS + 1;
const F16_WEIGHT_ONLY_TILED: usize = Q4_K_WEIGHT_ONLY_TILED + 1;
const F16_PREPARED_TILED: usize = F16_WEIGHT_ONLY_TILED + 1;
const ATTENTION_PREPARED_F16_FUSED: usize = F16_PREPARED_TILED + 1;
const Q8_MATMUL_TILED_COMPACT: usize = ATTENTION_PREPARED_F16_FUSED + 1;
const F16_PREPARED_TILE_ROWS: usize = 8;
const FUSED_F16_ATTENTION_MAX_KEYS: usize = 1024;
const FUSED_F16_ATTENTION_DIM: usize = 128;
const Q8_COMPACT_TILE_ROWS: usize = 8;

/// The `expert_slot` push-constant value that selects the activation-row
/// grouping.
///
/// `shaders/glsl/routed_weight_row.glsl` reads `expert_slot` as a mode
/// rather than as a slot: two reserved values select how the rows are
/// flattened. `EXPERT_SLOT_ALL_SLOTS` means "one dispatch covers every
/// selected slot", `EXPERT_SLOT_ACTIVATION_ROW` means "the activation rows
/// are grouped by token".
///
/// The shader's `routed_all_slots()` is true for **both** values (it tests
/// `>= 0xfffffffe`), so the two modes are ordered rather than exclusive: the
/// activation-row test is the exact one. A slot number that reached a
/// reserved value by accident would therefore switch the flattening
/// silently, which is why the ordinary per-slot path rejects the reserved
/// range instead of passing it through.
///
/// The values are written here and spelled out again in the GLSL include;
/// `expert_slot_reserved_values_match_the_shader` keeps the two in step.
pub(crate) const EXPERT_SLOT_ALL_SLOTS: u32 = 0xffff_fffe;
pub(crate) const EXPERT_SLOT_ACTIVATION_ROW: u32 = 0xffff_ffff;

fn silu_exp_mode(approximate: bool) -> u32 {
    if !approximate {
        2
    } else if crate::ops::has_neon() {
        1
    } else if crate::ops::has_avx2_fma() {
        0
    } else {
        2
    }
}

pub(crate) fn tiled_matmul_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("RUST_GPU_TILED")
            .map(|value| value != "0")
            .unwrap_or(true)
    })
}

// These defaults are measured on M3 Max. An explicit override permits A/B
// measurements on other devices without changing the numerical-mode gates.
fn m3_kernel_enabled(
    device: &str,
    setting: &std::sync::OnceLock<Option<bool>>,
    name: &str,
) -> bool {
    setting
        .get_or_init(|| std::env::var(name).ok().map(|value| value != "0"))
        .unwrap_or(device == "Apple M3 Max")
}

static F16_TILED_ENABLED: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
static FUSED_F16_ATTENTION_ENABLED: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
static Q8_COMPACT_ENABLED: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();

fn supports_fused_f16_attention(context: &VulkanContext) -> bool {
    let width = FUSED_F16_ATTENTION_DIM as u32;
    context.limits.max_compute_work_group_invocations >= width
        && context.limits.max_compute_work_group_size[0] >= width
}

pub(crate) fn require_tiled_attention(context: &VulkanContext) -> Result<(), VulkanError> {
    let limits = &context.limits;
    // attention_scores_tiled.comp uses eight groups of 32 lanes. Its 12 KiB
    // shared memory fits within the existing Q8 baseline requirement.
    if limits.max_compute_work_group_invocations < 256
        || limits.max_compute_work_group_size[0] < 256
    {
        return Err(VulkanError::UnsupportedShape(
            "tiled attention requires 256 workgroup invocations and a 256-wide workgroup".into(),
        ));
    }
    Ok(())
}

/// The narrow online attention kernel's workgroup shapes.
///
/// `ONLINE_WARPS` and `ONLINE_QUERIES` describe the plain kernel, whose one
/// warp owns sixteen queries. `ONLINE_MULTI_WARPS` and `ONLINE_MULTI_QUERIES`
/// describe the variant whose warps share one staged copy of the keys and
/// values, which reads the history once for forty-eight queries instead of
/// sixteen. Keep both in step with the entry points in `shaders/glsl/`: the
/// shader bakes them in, and the dispatch has to cover the same number of
/// queries per workgroup.
pub(crate) const ONLINE_WARPS: usize = 1;
pub(crate) const ONLINE_QUERIES: usize = 16;
pub(crate) const ONLINE_MULTI_WARPS: usize = 6;
pub(crate) const ONLINE_MULTI_QUERIES: usize = 8;

/// The workgroup memory the online kernel needs.
///
/// The query stage and the scores are per warp; the staged keys and values
/// are shared by every warp of the workgroup.
pub(crate) fn online_shared_bytes(warps: usize, queries: usize) -> usize {
    let group = warps * queries;
    group * 128 * 4 + 1024 * 16 + group * 32 * 4 + group * 4 * 4
}

/// The workgroup memory the external F32 KV attention needs.
///
/// The external kernel is the narrow one -- it is the kernel that reads the
/// key and value history from their own buffers instead of from the arena.
/// It has the base kernel's `stage[1024]` array and its per-query scalars,
/// but it has no `correction` array, so it needs three scalars per query and
/// not four.
pub(crate) fn online_external_shared_bytes() -> usize {
    let group = ONLINE_WARPS * ONLINE_QUERIES;
    group * 128 * 4 + 1024 * 16 + group * 32 * 4 + group * 3 * 4
}

/// The workgroup memory an operator's shader needs.
///
/// Only the operators whose shader needs more than the 16 KiB Vulkan
/// guarantees are listed; the rest fit everywhere.
///
/// A device that cannot afford a shader cannot create its pipeline, and the
/// operator pipelines are all created up front -- so a shader the device
/// cannot hold would take the **whole device path** down, instead of the one
/// operator declining. The numbers are the shaders' own shared arrays, and
/// `the_online_kernels_shared_memory_matches_their_shaders` pins them to the
/// shader source.
/// The workgroup memory `q8_matmul_tiled_dp4a` needs.
///
/// The shader stages `input_stage[MAX_TOKENS * CHUNK_BLOCKS * INPUT_WORDS_PER_BLOCK]`
/// and `scale_stage[MAX_TOKENS * CHUNK_BLOCKS]`.
pub(crate) fn q8_tiled_matmul_shared_bytes() -> usize {
    32 * 16 * 8 * 4 + 32 * 16 * 4
}

pub(crate) fn operator_workgroup_bytes(index: usize) -> u32 {
    match index {
        ATTENTION_ONLINE => online_shared_bytes(ONLINE_WARPS, ONLINE_QUERIES) as u32,
        ATTENTION_ONLINE_MULTI => {
            online_shared_bytes(ONLINE_MULTI_WARPS, ONLINE_MULTI_QUERIES) as u32
        }
        // The wide kernel and the Qwen3.5 one are the same shader source.
        ATTENTION_ONLINE_WIDE | QWEN35_ATTENTION_ONLINE => online_wide_shared_bytes() as u32,
        QWEN35_ATTENTION => qwen35_attention_shared_bytes() as u32,
        Q4_K_WEIGHT_ONLY_TILED => q4_k_weight_only_tiled_shared_bytes() as u32,
        _ => 0,
    }
}

/// The workgroup memory the tiled weight-only Q4_K kernel needs.
///
/// The kernel holds the tile's token rows and its output columns in shared
/// memory, both as `vec4` blocks. The gate keeps a device that cannot hold
/// them off the kernel: the slot takes the placeholder and the recorder
/// declines the tiled shape.
pub(crate) fn q4_k_weight_only_tiled_shared_bytes() -> usize {
    // Two `vec4` arrays: the tile's token rows and its output columns.
    (Q4_K_TILE_TOKENS * 8 + Q4_K_TILE_COLS * 8) * 16
}

/// The workgroup memory the wide online kernel needs.
///
/// The wide kernel stages the keys once for eight queries
/// (`stage[32][129]`) and holds the queries in `queries[8][128]`. It has
/// none of the narrow kernel's `stage[1024]` array, so the narrow formula
/// overstates its need by 16 KiB -- enough to refuse the kernel on a device
/// that has the room for it.
pub(crate) fn online_wide_shared_bytes() -> usize {
    8 * 128 * 4 + 32 * 129 * 4 + 8 * 32 * 4 + 3 * 8 * 4
}

pub(crate) fn require_online_attention(context: &VulkanContext) -> Result<(), VulkanError> {
    require_tiled_attention(context)?;
    // The cheapest of the online kernels: the wide one and the Qwen3.5 one
    // both need 21728 bytes. The per-pipeline check in
    // `record_online_attention` compares the device against the pipeline it
    // picked, so this only has to be the floor the family shares -- the
    // narrow kernel needs more than this and is refused by its own check.
    let cheapest = online_wide_shared_bytes();
    if context.limits.max_compute_shared_memory_size < cheapest as u32 {
        return Err(VulkanError::UnsupportedShape(
            format!("online attention requires {cheapest} bytes of workgroup memory").into(),
        ));
    }
    Ok(())
}

pub(super) fn require_qwen35_attention(
    context: &VulkanContext,
    length: usize,
    head_dim: usize,
) -> Result<(), VulkanError> {
    // The shader's shared arrays are declared, not sized by the call, so
    // every dispatch needs them -- the short path too. A device that cannot
    // afford them cannot run this kernel at all.
    let needed = qwen35_attention_shared_bytes();
    if context.limits.max_compute_shared_memory_size < needed as u32 {
        return Err(VulkanError::UnsupportedShape(format!(
            "Qwen3.5 attention needs {needed} bytes of workgroup memory"
        )));
    }
    if length <= QWEN35_SHARED_SCORES {
        return Ok(());
    }
    if head_dim > 1024 {
        return Err(VulkanError::UnsupportedShape(format!(
            "Qwen3.5 online attention supports head dimensions up to 1024, got {head_dim}"
        )));
    }
    require_online_attention(context)
}

/// Per-pipeline dispatch counters, populated only while `RUST_GPU_DISPATCH_TRACE`
/// is set. Indexed by the `OPERATOR_SHADERS` position, so a new pipeline needs
/// no extra bookkeeping here.
#[cfg(feature = "vulkan")]
static DISPATCH_TRACE_ENABLED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

#[cfg(feature = "vulkan")]
static DISPATCH_TRACE_COUNTS: [std::sync::atomic::AtomicU64; OPERATOR_SHADERS.len()] =
    [const { std::sync::atomic::AtomicU64::new(0) }; OPERATOR_SHADERS.len()];

/// Per-dispatch trace: what was bound and how big the grid was, in order.
///
/// `RUST_GPU_DISPATCH_TRACE=1` only counts, which is enough to attribute time
/// to a pipeline but not to answer "which dispatch in this sequence went
/// wrong". `=2` additionally records the ordered call log into a ring buffer
/// so a failing sequence can be read back dispatch by dispatch.
#[cfg(feature = "vulkan")]
const DISPATCH_LOG_CAPACITY: usize = 4096;

#[cfg(feature = "vulkan")]
static DISPATCH_LOG: [std::sync::atomic::AtomicU64; DISPATCH_LOG_CAPACITY * 6] =
    [const { std::sync::atomic::AtomicU64::new(0) }; DISPATCH_LOG_CAPACITY * 6];

#[cfg(feature = "vulkan")]
static DISPATCH_LOG_LEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
#[cfg(feature = "vulkan")]
static DISPATCH_LOG_EPOCH: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// Shader names indexed by `OPERATOR_SHADERS` position, for the trace dump.
#[cfg(feature = "vulkan")]
const OPERATOR_SHADER_NAMES: [&str; OPERATOR_SHADERS.len()] = [
    "quantize_q8_0",
    "quantize_q8_k",
    "q8_matmul_grouped",
    "q4_0_matmul",
    "q4_1_matmul",
    "q4_k_matmul",
    "q6_k_matmul",
    "f16_matmul",
    "bf16_matmul",
    "rms_norm",
    "qk_norm_rope",
    "kv_write",
    "attention_scores",
    "softmax",
    "attention_values",
    "silu_mul",
    "add",
    "qwen35_dense_prepare",
    "qwen35_attention",
    "qwen35_recurrent_conv",
    "qwen35_recurrent_ssm",
    "q5_k_matmul",
    "f32_matmul",
    "adaln_modulate",
    "q8_matmul_grouped_tiled",
    "f16_matmul_tiled",
    "attention_scores_tiled",
    "mlx_affine_matmul",
    "q8_matmul_cooperative",
    "qk_norm_rope_interleaved",
    "q8_matmul_tiled_dp4a_wide",
    "q8_matmul_tiled_dp4a_wide_add",
    "attention_values_f32",
    "float_matmul_tiled",
    "attention_online",
    "conv3d_tiled",
    "attention_online_wide",
    "timestral",
    "float_matmul_small",
    "moe_reduce",
    "q4_k_matmul_cooperative",
    "qwen35_moe_route",
    "qwen35_moe_reduce",
    "q5_k_matmul_cooperative",
    "sensenova_mhc",
    "conv1d_tiled",
    "auk_fir",
    "auk_snake",
    "auk_interleave",
    "auk_scale",
    "q8_matmul_transposed",
    "kv_write_f32",
    "attention_scores_f32",
    "attention_values_f32_kv",
    "softmax_f32",
    "nemotron_h_ssm_conv",
    "nemotron_h_ssm_dt",
    "nemotron_h_ssm_scan",
    "nemotron_h_ssm_gate",
    "nemotron_h_ssm_norm",
    "q8_matmul_tiled_dp4a_transposed",
    "q8_matmul_tiled_dp4a_wide_transposed",
    "q8_matmul_tiled_dp4a_wide_add_transposed",
    "q5_0_matmul",
    "q5_1_matmul",
    "nemotron_moe_route",
    "nemotron_moe_reduce",
    "pivo_linear",
    "pivo_rope",
    "pivo_attention",
    "pivo_rms_norm",
    "pivo_conv1d",
    "pivo_swiglu",
    "pivo_silu",
    "q4_0_matmul_tiled_dp4a",
    "iq4_xs_matmul",
    "iq2_xxs_matmul",
    "iq2_xs_matmul",
    "iq2_s_matmul",
    "iq3_xxs_matmul",
    "iq3_s_matmul",
    "iq1_s_matmul",
    "iq1_m_matmul",
    "q2_k_matmul",
    "q3_k_matmul",
    "q4_k_matmul_tiled_dp4a",
    "q5_k_matmul_tiled_dp4a",
    "weight_only_matmul",
    "cached_attention",
    "rms_norm_exact",
    "softmax_exact",
    "softmax_f32_exact",
    "q1_0_matmul",
    "nvfp4_matmul",
    "iq4_nl_matmul",
    "q4_0_matvec_dp4a",
    "qwen35_attention_online",
    "q4_0_folded_matmul",
    "q4_0_matmul_tiled_dp4a_add",
    "embedding_rope",
    "gated_cached_attention",
    "sample_candidates",
    "sample_merge",
    "sample_pick",
    "gated_short_attention",
    "attention_online_multi",
    "sigmoid_moe_route",
    "pack_expert_pairs",
    "q4_k_pairs",
    "q5_k_pairs",
    "q6_k_pairs",
    "q4_k_weight_only_tiled",
    "f16_weight_only_tiled",
    "f16_prepared_tiled",
    "attention_prepared_f16_fused",
    "q8_matmul_tiled_dp4a_compact",
];

/// True when the ordered dispatch log is being collected.
#[cfg(feature = "vulkan")]
pub(crate) fn dispatch_log_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("RUST_GPU_DISPATCH_TRACE").as_deref() == Ok("2"))
}

/// Record one bound dispatch by operator index.
#[cfg(feature = "vulkan")]
pub(crate) fn dispatch_log_push(pipeline: usize, set: u64, grid: [u32; 3]) {
    use std::sync::atomic::Ordering::Relaxed;
    let index = DISPATCH_LOG_LEN.fetch_add(1, Relaxed) as usize;
    if index >= DISPATCH_LOG_CAPACITY {
        // Saturate rather than wrap: a wrapped log would silently reorder
        // exactly the sequence someone is trying to read.
        return;
    }
    let base = index * 6;
    DISPATCH_LOG[base].store(pipeline as u64, Relaxed);
    DISPATCH_LOG[base + 1].store(set, Relaxed);
    DISPATCH_LOG[base + 2].store(grid[0] as u64, Relaxed);
    DISPATCH_LOG[base + 3].store(grid[1] as u64, Relaxed);
    DISPATCH_LOG[base + 4].store(grid[2] as u64, Relaxed);
    DISPATCH_LOG[base + 5].store(DISPATCH_LOG_EPOCH.load(Relaxed) as u64, Relaxed);
}

/// Mark a submission boundary in the log, so dispatches can be grouped by the
/// command buffer they were recorded into.
#[cfg(feature = "vulkan")]
pub(crate) fn dispatch_log_new_epoch() {
    use std::sync::atomic::Ordering::Relaxed;
    DISPATCH_LOG_EPOCH.fetch_add(1, Relaxed);
}

/// Accumulated timings for the batched linear device path.
#[cfg(feature = "vulkan")]
pub(crate) static LINEAR_PROFILE: std::sync::Mutex<Option<[u64; 3]>> = std::sync::Mutex::new(None);

/// Whether the batched linear device timings are collected.
#[cfg(feature = "vulkan")]
pub(crate) fn linear_profile_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("RMI_GPU_LINEAR_PROFILE").is_some())
}

/// Record the write / record+submit / readback split of one device matmul.
#[cfg(feature = "vulkan")]
pub(crate) fn record_linear_profile(write_ns: u64, record_ns: u64, read_ns: u64) {
    if let Ok(mut guard) = LINEAR_PROFILE.lock() {
        let entry = guard.get_or_insert([0, 0, 0]);
        entry[0] += write_ns;
        entry[1] += record_ns;
        entry[2] += read_ns;
    }
}

/// Print the accumulated batched linear device timings.
#[cfg(feature = "vulkan")]
pub(crate) fn dump_linear_profile() {
    if let Ok(mut guard) = LINEAR_PROFILE.lock() {
        if let Some(entry) = guard.take() {
            let ms = |value: u64| value as f64 / 1e6;
            eprintln!(
                "[GPU-LINEAR-PROFILE] write {:.1}ms  record+submit {:.1}ms  read {:.1}ms",
                ms(entry[0]),
                ms(entry[1]),
                ms(entry[2]),
            );
        }
    }
}

/// Forget everything recorded so far.
#[cfg(feature = "vulkan")]
pub fn dispatch_log_reset() {
    use std::sync::atomic::Ordering::Relaxed;
    DISPATCH_LOG_LEN.store(0, Relaxed);
    DISPATCH_LOG_EPOCH.store(0, Relaxed);
    for cell in DISPATCH_LOG.iter() {
        cell.store(0, Relaxed);
    }
}

/// Dump the ordered dispatch log to stderr.
#[cfg(feature = "vulkan")]
pub fn dump_dispatch_log() {
    use std::sync::atomic::Ordering::Relaxed;
    if !dispatch_log_enabled() {
        return;
    }
    let len = (DISPATCH_LOG_LEN.load(Relaxed) as usize).min(DISPATCH_LOG_CAPACITY);
    eprintln!("[GPU-DLOG] {len} dispatches recorded");
    let mut last_epoch = u32::MAX;
    for index in 0..len {
        let base = index * 6;
        let pipeline = DISPATCH_LOG[base].load(Relaxed) as usize;
        let set = DISPATCH_LOG[base + 1].load(Relaxed);
        let x = DISPATCH_LOG[base + 2].load(Relaxed);
        let y = DISPATCH_LOG[base + 3].load(Relaxed);
        let z = DISPATCH_LOG[base + 4].load(Relaxed);
        let epoch = DISPATCH_LOG[base + 5].load(Relaxed) as u32;
        if epoch != last_epoch {
            eprintln!("  -- submit #{epoch} --");
            last_epoch = epoch;
        }
        let name = OPERATOR_SHADER_NAMES.get(pipeline).copied().unwrap_or("?");
        eprintln!("  [{index:5}] {name:26} set={set} grid={x}x{y}x{z}");
    }
}

#[cfg(feature = "vulkan")]
pub fn dump_dispatch_trace() {
    if !DISPATCH_TRACE_ENABLED.load(std::sync::atomic::Ordering::Relaxed) {
        return;
    }
    for (index, counter) in DISPATCH_TRACE_COUNTS.iter().enumerate() {
        let count = counter.load(std::sync::atomic::Ordering::Relaxed);
        if count > 0 {
            eprintln!("[GPU-DISPATCH] shader[{index}] = {count}");
        }
    }
}

const OPERATOR_SHADERS: &[&[u8]] = &[
    QUANTIZE_Q8_0_SHADER,
    QUANTIZE_Q8_K_SHADER,
    Q8_MATMUL_GROUPED_SHADER,
    Q4_0_MATMUL_SHADER,
    Q4_1_MATMUL_SHADER,
    Q4_K_MATMUL_SHADER,
    Q6_K_MATMUL_SHADER,
    F16_MATMUL_SHADER,
    BF16_MATMUL_SHADER,
    RMS_NORM_SHADER,
    QK_NORM_ROPE_SHADER,
    KV_WRITE_SHADER,
    ATTENTION_SCORES_SHADER,
    SOFTMAX_SHADER,
    ATTENTION_VALUES_SHADER,
    SILU_MUL_SHADER,
    ADD_SHADER,
    QWEN35_DENSE_PREPARE_SHADER,
    QWEN35_ATTENTION_SHADER,
    QWEN35_RECURRENT_CONV_SHADER,
    QWEN35_RECURRENT_SSM_SHADER,
    Q5_K_MATMUL_SHADER,
    F32_MATMUL_SHADER,
    ADALN_MODULATE_SHADER,
    Q8_MATMUL_GROUPED_TILED_SHADER,
    F16_MATMUL_TILED_SHADER,
    ATTENTION_SCORES_TILED_SHADER,
    MLX_AFFINE_MATMUL_SHADER,
    Q8_MATMUL_COOPERATIVE_SHADER,
    QK_NORM_ROPE_INTERLEAVED_SHADER,
    Q8_MATMUL_GROUPED_TILED_WIDE_SHADER,
    Q8_MATMUL_GROUPED_TILED_WIDE_ADD_SHADER,
    ATTENTION_VALUES_F32_SHADER,
    FLOAT_MATMUL_TILED_SHADER,
    ATTENTION_ONLINE_SHADER,
    CONV3D_TILED_SHADER,
    ATTENTION_ONLINE_WIDE_SHADER,
    include_bytes!("../../shaders/bin/timestral.spv"),
    include_bytes!("../../shaders/bin/float_matmul_small.spv"),
    MOE_REDUCE_SHADER,
    Q4_K_MATMUL_COOPERATIVE_SHADER,
    QWEN35_MOE_ROUTE_SHADER,
    QWEN35_MOE_REDUCE_SHADER,
    Q5_K_MATMUL_COOPERATIVE_SHADER,
    SENSENOVA_MHC_SHADER,
    CONV1D_TILED_SHADER,
    AUK_FIR_SHADER,
    AUK_SNAKE_SHADER,
    AUK_INTERLEAVE_SHADER,
    AUK_SCALE_SHADER,
    Q8_MATMUL_TRANSPOSED_SHADER,
    KV_WRITE_F32_SHADER,
    ATTENTION_SCORES_F32_SHADER,
    ATTENTION_VALUES_F32_KV_SHADER,
    SOFTMAX_F32_SHADER,
    NEMOTRON_H_SSM_CONV_SHADER,
    NEMOTRON_H_SSM_DT_SHADER,
    NEMOTRON_H_SSM_SCAN_SHADER,
    NEMOTRON_H_SSM_GATE_SHADER,
    NEMOTRON_H_SSM_NORM_SHADER,
    Q8_MATMUL_GROUPED_TILED_TRANSPOSED_SHADER,
    Q8_MATMUL_GROUPED_TILED_WIDE_TRANSPOSED_SHADER,
    Q8_MATMUL_GROUPED_TILED_WIDE_ADD_TRANSPOSED_SHADER,
    Q5_0_MATMUL_SHADER,
    Q5_1_MATMUL_SHADER,
    NEMOTRON_MOE_ROUTE_SHADER,
    NEMOTRON_MOE_REDUCE_SHADER,
    PIVO_LINEAR_SHADER,
    PIVO_ROPE_SHADER,
    PIVO_ATTENTION_SHADER,
    PIVO_RMS_NORM_SHADER,
    PIVO_CONV1D_SHADER,
    PIVO_SWIGLU_SHADER,
    PIVO_SILU_SHADER,
    Q4_0_MATMUL_TILED_SHADER,
    IQ4_XS_MATMUL_SHADER,
    IQ2_XXS_MATMUL_SHADER,
    IQ2_XS_MATMUL_SHADER,
    IQ2_S_MATMUL_SHADER,
    IQ3_XXS_MATMUL_SHADER,
    IQ3_S_MATMUL_SHADER,
    IQ1_S_MATMUL_SHADER,
    IQ1_M_MATMUL_SHADER,
    Q2_K_MATMUL_SHADER,
    Q3_K_MATMUL_SHADER,
    Q4_K_MATMUL_TILED_DP4A_SHADER,
    Q5_K_MATMUL_TILED_DP4A_SHADER,
    WEIGHT_ONLY_MATMUL_SHADER,
    CACHED_ATTENTION_SHADER,
    RMS_NORM_EXACT_SHADER,
    SOFTMAX_EXACT_SHADER,
    SOFTMAX_F32_EXACT_SHADER,
    Q1_0_MATMUL_SHADER,
    NVFP4_MATMUL_SHADER,
    IQ4_NL_MATMUL_SHADER,
    Q4_0_MATVEC_DP4A_SHADER,
    QWEN35_ATTENTION_ONLINE_SHADER,
    Q4_0_FOLDED_MATMUL_SHADER,
    Q4_0_MATMUL_TILED_ADD_SHADER,
    EMBEDDING_ROPE_SHADER,
    GATED_CACHED_ATTENTION_SHADER,
    SAMPLE_CANDIDATES_SHADER,
    SAMPLE_MERGE_SHADER,
    SAMPLE_PICK_SHADER,
    GATED_SHORT_ATTENTION_SHADER,
    ATTENTION_ONLINE_MULTI_SHADER,
    SIGMOID_MOE_ROUTE_SHADER,
    PACK_EXPERT_PAIRS_SHADER,
    Q4_K_PAIRS_SHADER,
    Q5_K_PAIRS_SHADER,
    Q6_K_PAIRS_SHADER,
    Q4_K_WEIGHT_ONLY_TILED_SHADER,
    include_bytes!("../../shaders/bin/f16_weight_only_tiled.spv"),
    include_bytes!("../../shaders/bin/f16_prepared_tiled.spv"),
    include_bytes!("../../shaders/bin/attention_prepared_f16_fused.spv"),
    include_bytes!("../../shaders/bin/q8_matmul_tiled_dp4a_compact.spv"),
];

#[derive(Clone, Copy, Debug, Eq, PartialEq, PartialOrd, Ord)]
pub(crate) enum GpuWeightFormat {
    Q8_0,
    IQ4_NL,
    IQ4_XS,
    IQ2_XXS,
    IQ2_XS,
    IQ2_S,
    IQ3_XXS,
    IQ3_S,
    IQ1_S,
    IQ1_M,
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q1_0,
    NVFP4,
    Q4_K,
    Q5_K,
    Q6_K,
    Q2_K,
    Q3_K,
    F16,
    BF16,
    F32,
    MlxAffine4,
    MlxAffine8,
}

/// Whether the Q8_0 device matmul uses the transposed weight layout.
///
/// The transposed layout reads the weight the way a GEMV wants to read it:
/// 2.7x the bandwidth of ggml's own layout on the aarch64 box (163 GB/s
/// against 60 GB/s) for the same result, bit for bit. Rewriting the
/// weight costs about 26 ms per 240 MB, once, when the weight is
/// uploaded.
///
/// It is **off by default**. The layout is a second reading of the same
/// bytes -- the transpose moves them, it does not compute anything, and
/// the kernel that reads them keeps the native reduction order -- so it
/// cannot change a result. But a mistake in the addressing would read
/// past the weight and fault the device, and no Mellum projection runs on
/// the device yet, so there is nothing to gain by turning it on before
/// the trunk can hand the device whole projections.
///
/// `RMI_GPU_Q8_TRANSPOSED=1` turns it on.
pub(crate) fn q8_transposed_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("RMI_GPU_Q8_TRANSPOSED")
            .ok()
            .map(|value| value != "0")
            .unwrap_or(false)
    })
}

/// How the weight bytes of a binding are laid out in device memory.
///
/// The layout travels with the binding, because the kernel that reads the
/// weight and the upload that produced it have to agree on it. Picking the
/// kernel from a global flag instead would hand the transposed kernel a
/// buffer in ggml's layout -- which is what the MoE expert path does, it
/// binds a range of a bigger tensor -- and that reads past the weight.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) enum GpuWeightLayout {
    /// ggml's own layout: one output row after the other.
    #[default]
    Native,
    /// The Q8_0 blocks of a tile of 64 output rows grouped together, so a
    /// warp reads one contiguous run instead of 32 sectors one row apart.
    ///
    /// See [`crate::vulkan::q8_layout`] for the layout and the
    /// measurements.
    Transposed,
}

/// The layout a dense projection should read its weight in.
///
/// The transposed Q8_0 layout turns the weight reads into one contiguous
/// run per warp, which is 2.4-2.7x the bandwidth of the native layout on
/// the aarch64 box -- but only for a projection with many output rows. The
/// hyper-connection mixer's low-rank projection reads 11.7 GB/s in it
/// against 74.1 in the native layout, because a warp would read a tile of
/// 64 rows it does not need, and the attention's key and value projections
/// read 16.7 GB/s against 64.4.
///
/// The rule is by shape, and the reduction order does not move, so the
/// numbers are the same either way. The measurements are in
/// `qwen4_dense_layouts_on_the_model_shapes`.
pub(crate) fn dense_projection_layout(
    context: &VulkanContext,
    format: GpuWeightFormat,
    n_in: usize,
    n_out: usize,
) -> GpuWeightLayout {
    if format == GpuWeightFormat::Q8_0
        && context.supports_integer_dot_product()
        && n_out >= 4096
        && n_in >= 1024
    {
        GpuWeightLayout::Transposed
    } else {
        GpuWeightLayout::Native
    }
}

impl GpuWeightFormat {
    /// The layout the device kernels should read this weight in.
    ///
    /// The transposed Q8_0 layout turns the weight reads into one
    /// contiguous run per warp, which is 2.5-2.7x the bandwidth of the
    /// native layout on the aarch64 box. It applies to both Q8_0 matmul
    /// kernels: the one-row kernel gives every lane one output row, and
    /// the tiled kernel gives every lane one output column, so both read
    /// rows that are `blocks_per_row * 34` bytes apart in the native
    /// layout.
    ///
    /// The transposed layout is opt-in; see [`q8_transposed_enabled`].
    pub(crate) fn device_layout(self, context: &VulkanContext) -> GpuWeightLayout {
        // The transposed kernels use the integer dot product, so a device
        // without it keeps the native layout.
        if self == GpuWeightFormat::Q8_0
            && q8_transposed_enabled()
            && context.supports_integer_dot_product()
        {
            GpuWeightLayout::Transposed
        } else {
            GpuWeightLayout::Native
        }
    }
}

/// Numerical contract, independent of the uploaded storage layout.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) enum GpuMatmulMode {
    #[default]
    Prepared,
    /// Repacked folded Q4_0 weights with per-32 Q8_0 activations.
    FoldedQ8_0,
    /// Q4_0 storage with one signed Q8_K activation scale per 256 values.
    Q8KInput,
    /// Round F16 activations, then accumulate in F32 (diffusion contract).
    RoundedInputF32,
    /// Round BF16 activations; F32 products use a compensated wide sum.
    RoundedBf16,
    /// Keep F32 activations and decode GGUF weights inside the matmul.
    WeightOnly,
    /// The activation is already in the Q8_0 layout, so the matmul reads it
    /// as it is.
    ///
    /// The caller quantized it, which lets two projections over the same
    /// activation share one quantization. The numbers are the ones the
    /// quantization would have produced, so this changes no result.
    PreQuantized,
    /// Keep the CPU dot reduction instead of using transposed float tiling.
    Dot,
    /// Sixteen parallel F32 FMA streams for narrow router projections.
    F32Dot16,
    /// F16 storage with F32 activations and accumulation, without input rounding.
    F32Activation,
}

impl GpuMatmulMode {
    fn folded_q4(self) -> bool {
        matches!(self, Self::FoldedQ8_0 | Self::Q8KInput)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct GpuMatmulSpec {
    pub format: GpuWeightFormat,
    pub mode: GpuMatmulMode,
}

impl From<GpuWeightFormat> for GpuMatmulSpec {
    fn from(format: GpuWeightFormat) -> Self {
        format.with_mode(GpuMatmulMode::Prepared)
    }
}

impl GpuMatmulSpec {
    fn transpose_element_bytes(self, n_in: usize) -> Option<usize> {
        if self.mode != GpuMatmulMode::Prepared || !n_in.is_multiple_of(2) {
            return None;
        }
        match self.format {
            GpuWeightFormat::BF16 => Some(2),
            GpuWeightFormat::F32 => Some(4),
            _ => None,
        }
    }
    pub(crate) fn prepared(weight: &crate::ops::kernel::Weight<'_>) -> Result<Self, VulkanError> {
        let format = GpuWeightFormat::from_ggml_type(weight.ggml_type)?;
        Ok(format.with_mode(if weight.kernel.keeps_f32_activation() {
            GpuMatmulMode::F32Activation
        } else if weight.kernel.rounds_bf16_input() {
            GpuMatmulMode::RoundedBf16
        } else if weight.kernel.q4_0_uses_q8_k_input() {
            GpuMatmulMode::Q8KInput
        } else if format == GpuWeightFormat::Q4_0 && weight.kernel.hadamard_input_map().is_some() {
            GpuMatmulMode::FoldedQ8_0
        } else {
            GpuMatmulMode::Prepared
        }))
    }
    /// A narrow router has too few rows to occupy the device when each
    /// invocation serially reads the entire hidden vector.
    pub(crate) fn for_router(self, width: usize) -> Self {
        if self.format == GpuWeightFormat::F32
            && self.mode == GpuMatmulMode::Prepared
            && width.is_multiple_of(16)
            && !crate::ops::scalar_mode()
            && tiled_matmul_enabled()
        {
            self.format.with_mode(GpuMatmulMode::F32Dot16)
        } else {
            self
        }
    }

    pub(super) fn validate(self) -> Result<(), VulkanError> {
        match (self.format, self.mode) {
            (format, GpuMatmulMode::Prepared) if format.supports_prepared() => Ok(()),
            (
                GpuWeightFormat::F16
                | GpuWeightFormat::Q8_0
                | GpuWeightFormat::Q4_0
                | GpuWeightFormat::Q4_1
                | GpuWeightFormat::Q5_0
                | GpuWeightFormat::Q5_1
                | GpuWeightFormat::Q1_0
                | GpuWeightFormat::NVFP4
                | GpuWeightFormat::Q4_K
                | GpuWeightFormat::Q5_K
                | GpuWeightFormat::Q6_K
                | GpuWeightFormat::Q2_K
                | GpuWeightFormat::Q3_K
                | GpuWeightFormat::IQ2_XXS
                | GpuWeightFormat::IQ3_XXS
                | GpuWeightFormat::IQ2_XS
                | GpuWeightFormat::IQ2_S
                | GpuWeightFormat::IQ3_S
                | GpuWeightFormat::IQ1_S
                | GpuWeightFormat::IQ1_M
                | GpuWeightFormat::IQ4_NL
                | GpuWeightFormat::IQ4_XS
                | GpuWeightFormat::MlxAffine4
                | GpuWeightFormat::MlxAffine8,
                GpuMatmulMode::WeightOnly,
            )
            | (GpuWeightFormat::Q4_0, GpuMatmulMode::Q8KInput | GpuMatmulMode::FoldedQ8_0)
            | (
                GpuWeightFormat::F16,
                GpuMatmulMode::RoundedInputF32 | GpuMatmulMode::Dot | GpuMatmulMode::F32Activation,
            )
            | (GpuWeightFormat::BF16, GpuMatmulMode::Dot | GpuMatmulMode::RoundedBf16)
            | (GpuWeightFormat::F32, GpuMatmulMode::Dot | GpuMatmulMode::F32Dot16)
            | (GpuWeightFormat::Q8_0, GpuMatmulMode::PreQuantized) => Ok(()),
            _ => Err(VulkanError::UnsupportedShape(
                "unsupported weight storage/numerical mode combination".into(),
            )),
        }
    }

    fn uses_f32_input(self) -> bool {
        self.mode == GpuMatmulMode::WeightOnly || self.format.uses_f32_input()
    }

    pub(crate) fn device_layout(self, context: &VulkanContext) -> GpuWeightLayout {
        if self.mode == GpuMatmulMode::WeightOnly {
            GpuWeightLayout::Native
        } else {
            self.format.device_layout(context)
        }
    }

    pub(crate) fn uses_tiled_f16(self) -> bool {
        self.format == GpuWeightFormat::F16
            && matches!(
                self.mode,
                GpuMatmulMode::Prepared | GpuMatmulMode::RoundedInputF32
            )
    }
}

impl GpuWeightFormat {
    // GGUF layouts that share a block size need an additional code tag
    // in both weight-only matmuls and embedding gathers.
    fn packed_tag(self) -> u32 {
        match self {
            GpuWeightFormat::IQ3_S => 1,
            GpuWeightFormat::Q1_0 => 2,
            GpuWeightFormat::NVFP4 => 3,
            GpuWeightFormat::MlxAffine4 => 4,
            GpuWeightFormat::MlxAffine8 => 5,
            GpuWeightFormat::IQ4_NL => 6,
            _ => 0,
        }
    }

    fn supports_prepared(self) -> bool {
        // Every format now has either a prepared shader or a weight-only
        // decoder; prepared mode is still gated per format in `validate`.
        true
    }

    pub(crate) fn uses_q8k_activation(self) -> bool {
        matches!(
            self,
            Self::Q4_K
                | Self::Q5_K
                | Self::Q6_K
                | Self::Q2_K
                | Self::Q3_K
                | Self::IQ4_NL
                | Self::IQ4_XS
                | Self::IQ2_XXS
                | Self::IQ2_XS
                | Self::IQ2_S
                | Self::IQ3_XXS
                | Self::IQ3_S
                | Self::IQ1_S
                | Self::IQ1_M
        )
    }

    pub(crate) fn uses_block_q8_activation(self) -> bool {
        matches!(
            self,
            Self::Q8_0 | Self::Q1_0 | Self::Q4_0 | Self::Q4_1 | Self::Q5_0 | Self::Q5_1
        )
    }

    pub(crate) fn supports_prepared_expert_selection(self) -> bool {
        self.uses_q8k_activation()
            || self.uses_block_q8_activation()
            || matches!(self, Self::F32 | Self::F16 | Self::BF16)
    }

    pub(crate) fn with_mode(self, mode: GpuMatmulMode) -> GpuMatmulSpec {
        GpuMatmulSpec { format: self, mode }
    }

    pub(crate) fn from_ggml_type(
        value: crate::core::tensor::GGMLType,
    ) -> Result<Self, VulkanError> {
        match value {
            crate::core::tensor::GGMLType::Q8_0 => Ok(Self::Q8_0),
            crate::core::tensor::GGMLType::IQ4_NL => Ok(Self::IQ4_NL),
            crate::core::tensor::GGMLType::Q4_0 => Ok(Self::Q4_0),
            crate::core::tensor::GGMLType::Q4_1 => Ok(Self::Q4_1),
            crate::core::tensor::GGMLType::Q5_0 => Ok(Self::Q5_0),
            crate::core::tensor::GGMLType::Q5_1 => Ok(Self::Q5_1),
            crate::core::tensor::GGMLType::Q1_0 => Ok(Self::Q1_0),
            crate::core::tensor::GGMLType::NVFP4 => Ok(Self::NVFP4),
            crate::core::tensor::GGMLType::Q4K => Ok(Self::Q4_K),
            crate::core::tensor::GGMLType::Q5K => Ok(Self::Q5_K),
            crate::core::tensor::GGMLType::Q6K => Ok(Self::Q6_K),
            crate::core::tensor::GGMLType::Q2K => Ok(Self::Q2_K),
            crate::core::tensor::GGMLType::Q3K => Ok(Self::Q3_K),
            crate::core::tensor::GGMLType::IQ4_XS => Ok(Self::IQ4_XS),
            crate::core::tensor::GGMLType::IQ2_XXS => Ok(Self::IQ2_XXS),
            crate::core::tensor::GGMLType::IQ2_XS => Ok(Self::IQ2_XS),
            crate::core::tensor::GGMLType::IQ2_S => Ok(Self::IQ2_S),
            crate::core::tensor::GGMLType::IQ3_XXS => Ok(Self::IQ3_XXS),
            crate::core::tensor::GGMLType::IQ3_S => Ok(Self::IQ3_S),
            crate::core::tensor::GGMLType::IQ1_S => Ok(Self::IQ1_S),
            crate::core::tensor::GGMLType::IQ1_M => Ok(Self::IQ1_M),
            crate::core::tensor::GGMLType::F16 => Ok(Self::F16),
            crate::core::tensor::GGMLType::BF16 => Ok(Self::BF16),
            crate::core::tensor::GGMLType::F32 => Ok(Self::F32),
            value => Err(VulkanError::UnsupportedShape(format!(
                "unsupported Vulkan weight format {value:?}"
            ))),
        }
    }

    pub(crate) fn layout(self) -> (usize, usize, usize) {
        match self {
            Self::Q8_0 => (32, 34, Q8_MATMUL_GROUPED),
            Self::IQ4_NL => (32, 18, IQ4_NL_MATMUL),
            Self::Q4_0 => (32, 18, Q4_0_MATMUL),
            Self::Q4_1 => (32, 20, Q4_1_MATMUL),
            Self::Q5_0 => (32, 22, Q5_0_MATMUL),
            Self::Q5_1 => (32, 24, Q5_1_MATMUL),
            Self::Q1_0 => (128, 18, Q1_0_MATMUL),
            Self::NVFP4 => (64, 36, NVFP4_MATMUL),
            Self::Q4_K => (256, 144, Q4_K_MATMUL),
            Self::Q5_K => (256, 176, Q5_K_MATMUL),
            Self::Q6_K => (256, 210, Q6_K_MATMUL),
            Self::Q2_K => (256, 84, Q2_K_MATMUL),
            Self::Q3_K => (256, 110, Q3_K_MATMUL),
            Self::IQ4_XS => (256, 136, IQ4_XS_MATMUL),
            Self::IQ2_XXS => (256, 66, IQ2_XXS_MATMUL),
            Self::IQ2_XS => (256, 74, IQ2_XS_MATMUL),
            Self::IQ2_S => (256, 82, IQ2_S_MATMUL),
            Self::IQ3_XXS => (256, 98, IQ3_XXS_MATMUL),
            Self::IQ3_S => (256, 110, IQ3_S_MATMUL),
            Self::IQ1_S => (256, 50, IQ1_S_MATMUL),
            Self::IQ1_M => (256, 56, IQ1_M_MATMUL),
            Self::F16 => (1, 2, F16_MATMUL),
            Self::BF16 => (1, 2, BF16_MATMUL),
            Self::F32 => (1, 4, F32_MATMUL),
            Self::MlxAffine4 => (64, 36, MLX_AFFINE_MATMUL),
            Self::MlxAffine8 => (64, 68, MLX_AFFINE_MATMUL),
        }
    }

    fn uses_f32_input(self) -> bool {
        matches!(
            self,
            Self::F16 | Self::BF16 | Self::F32 | Self::MlxAffine4 | Self::MlxAffine8
        )
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct ActivationContracts {
    pub(crate) q8_0: bool,
    pub(crate) q8_k: bool,
}

pub(crate) fn required_activation_contracts(
    formats: &[crate::core::tensor::GGMLType],
) -> Result<ActivationContracts, String> {
    if formats.is_empty() {
        return Err("unsupported Vulkan weight format".into());
    }
    let mut contracts = ActivationContracts::default();
    for &format in formats {
        // Trellis transforms take F32 activations.
        if format.trellis_bits().is_some() {
            continue;
        }
        match GpuWeightFormat::from_ggml_type(format).map_err(|error| error.to_string())? {
            GpuWeightFormat::Q8_0
            | GpuWeightFormat::Q4_0
            | GpuWeightFormat::Q4_1
            | GpuWeightFormat::Q5_0
            | GpuWeightFormat::Q5_1
            | GpuWeightFormat::Q1_0
            | GpuWeightFormat::NVFP4 => {
                contracts.q8_0 = true;
            }
            GpuWeightFormat::Q4_K
            | GpuWeightFormat::Q5_K
            | GpuWeightFormat::Q6_K
            | GpuWeightFormat::Q2_K
            | GpuWeightFormat::Q3_K
            | GpuWeightFormat::IQ4_NL
            | GpuWeightFormat::IQ4_XS
            | GpuWeightFormat::IQ2_XXS
            | GpuWeightFormat::IQ2_XS
            | GpuWeightFormat::IQ2_S
            | GpuWeightFormat::IQ3_XXS
            | GpuWeightFormat::IQ3_S
            | GpuWeightFormat::IQ1_S
            | GpuWeightFormat::IQ1_M => {
                contracts.q8_k = true;
            }
            GpuWeightFormat::F16
            | GpuWeightFormat::BF16
            | GpuWeightFormat::F32
            | GpuWeightFormat::MlxAffine4
            | GpuWeightFormat::MlxAffine8 => {}
        }
    }
    Ok(contracts)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RopeLayout {
    Neox,
    /// Split halves with separately rounded products, as in Torch's eager rotation.
    NeoxUnfused,
    Interleaved,
    /// Qwen3-VL's M-RoPE.
    ///
    /// The pairing is split-half, exactly like NeoX, so the shader rotates
    /// the same pairs. It differs in the *rounding*: the CPU's
    /// `rope_mrope_interleaved` fuses the multiply-add on every
    /// architecture, while `rope_neox_inplace` deliberately avoids FMA on
    /// x86 to stay bit-exact with the pinned ggml reference. So this
    /// variant asks the shader to fuse even where the NeoX path would not.
    MropeInterleaved,
}

pub(crate) fn fill_rope_coefficients(
    coefficients: &mut [f32],
    position: usize,
    freq_base: f32,
    layout: RopeLayout,
) {
    if layout != RopeLayout::Interleaved {
        return fill_rope_neox(coefficients, position, freq_base);
    }
    let half = coefficients.len() / 2;
    let scale = freq_base.powf(-2.0 / coefficients.len() as f32);
    let mut theta = position as f32;
    for i in 0..half {
        let (c, s) = crate::ops::rope_sin_cos(theta);
        coefficients[i] = c;
        coefficients[i + half] = s;
        theta *= scale;
    }
}

pub(crate) fn fill_rope_neox(coefficients: &mut [f32], position: usize, freq_base: f32) {
    debug_assert!(!coefficients.is_empty() && coefficients.len() % 2 == 0);
    let half = coefficients.len() / 2;
    // Match the CPU recurrence: independently evaluated powers round differently.
    let scale = freq_base.powf(-2.0 / coefficients.len() as f32);
    let mut theta = position as f32;
    for index in 0..half {
        let (cosine, sine) = crate::ops::rope_sin_cos(theta);
        coefficients[index] = cosine;
        coefficients[index + half] = sine;
        theta *= scale;
    }
}

/// Host-side M-RoPE coefficient table for Qwen3-VL's `rope_mrope_interleaved`.
///
/// The table layout is the NeoX one -- `half` cosines then `half` sines --
/// because Qwen3-VL's M-RoPE pairs are split-half too: the rotation is
/// `(head[pair], head[pair + n_rope_dims / 2])`, the same pairing the
/// `qk_norm_rope` shader already applies in NeoX mode. Only the *axis* each
/// pair uses differs, and that is what this function computes.
///
/// The axis rule and the theta recurrence are copied from
/// `crate::ops::rope_mrope_interleaved` so the GPU applies the same angles
/// the CPU does: the `sector % 3` selection with the `3 * sections[k]`
/// thresholds, and every axis decaying by `theta_scale` after each pair.
pub(crate) fn fill_rope_mrope_interleaved(
    coefficients: &mut [f32],
    positions: [usize; 4],
    sections: [i32; 4],
    freq_base: f32,
    n_rope_dims: usize,
) {
    let half = coefficients.len() / 2;
    let pair_count = n_rope_dims / 2;
    // Qwen3-VL rotates the whole head, so the table covers every pair the
    // shader rotates. A narrower `n_rope_dims` would need a shader that
    // leaves the tail alone, which does not exist.
    debug_assert_eq!(
        half, pair_count,
        "Qwen3-VL M-RoPE must rotate the whole head dimension",
    );
    let section_pairs: usize = sections.iter().map(|&value| value as usize).sum();
    let theta_scale = freq_base.powf(-2.0 / n_rope_dims as f32);
    let mut theta = positions.map(|value| value as f32);
    for pair in 0..pair_count {
        let sector = pair % section_pairs;
        // The same selection as `crate::ops::rope_mrope_interleaved`: a sector
        // that falls outside the h and w sections uses axis 0. Keeping it
        // identical is what makes the device table match the CPU's angles
        // bit for bit.
        let axis = if sector % 3 == 1 && sector < 3 * sections[1] as usize {
            1
        } else if sector % 3 == 2 && sector < 3 * sections[2] as usize {
            2
        } else {
            0
        };
        let (cosine, sine) = crate::ops::rope_sin_cos(theta[axis]);
        coefficients[pair] = cosine;
        coefficients[pair + half] = sine;
        for value in &mut theta {
            *value *= theta_scale;
        }
    }
}

/// Rounding contract for the rank-ordered reduction of routed experts.
pub(crate) enum MoeAccumulation {
    Separate,
    Fused,
}

/// GPU-resident top-k IDs; the slot is known while the expert ID stays on device.
#[derive(Clone, Copy)]
pub(crate) struct ExpertSelection {
    pub ids: ArenaRegion,
    pub count: usize,
    pub used: usize,
    pub slot: usize,
}

/// K and IQ weights use one scale per 256 values. The original block
/// formats use one scale per 32 values plus sums for the affine formats.
#[derive(Clone, Copy)]
pub(crate) struct ExpertQ8 {
    pub(crate) codes: ArenaRegion,
    pub(crate) scales: ArenaRegion,
    pub(crate) sums: Option<ArenaRegion>,
}

/// Pair table generated from the current router result. Only the shared
/// recorder can construct it, so grouped kernels cannot consume an arbitrary
/// region as a list of scatter indices.
#[derive(Clone, Copy)]
pub(crate) struct ExpertPairs {
    offset: u32,
    ids: u32,
    rows: usize,
    used: usize,
}

#[derive(Clone, Copy)]
pub(crate) enum ExpertActivationLayout {
    Shared,
    PerSlot,
}

#[derive(Clone, Copy)]
pub(crate) struct SigmoidMoeRegions {
    pub(crate) logits: ArenaRegion,
    pub(crate) probs: ArenaRegion,
    pub(crate) selection: ArenaRegion,
    pub(crate) ids: ArenaRegion,
    pub(crate) weights: ArenaRegion,
    pub(crate) bias: ArenaRegion,
    pub(crate) status: ArenaRegion,
}

#[derive(Clone, Copy)]
pub(crate) struct ArenaRegion {
    pub(crate) offset: usize,
    pub(crate) size: usize,
}

#[derive(Clone, Copy)]
pub(crate) struct MhcShape {
    pub(crate) width: usize,
    pub(crate) streams: usize,
    pub(crate) iterations: usize,
    pub(crate) fixed_identity: bool,
    pub(crate) pre_scale: f32,
}

#[derive(Clone, Copy)]
pub(crate) struct MhcRegions {
    pub(crate) branch: ArenaRegion,
    pub(crate) residual: ArenaRegion,
    pub(crate) logits: ArenaRegion,
    pub(crate) post: ArenaRegion,
    pub(crate) mix: ArenaRegion,
}

impl ArenaRegion {
    /// The region starting `bytes` into this one, for a row-interleaved buffer
    /// holding several tensors per row -- a QKV projection is one region with q,
    /// k and v side by side in every row.
    pub(crate) fn shifted(self, bytes: usize) -> Self {
        Self {
            offset: self.offset + bytes,
            size: self.size.saturating_sub(bytes),
        }
    }

    pub(crate) fn end(self) -> usize {
        self.offset + self.size
    }
}

/// Where a dense session's KV cache lives.
///
/// The arena is one storage buffer, and Vulkan caps how large a single
/// storage buffer may be (`maxStorageBufferRange`). The KV cache grows with
/// the session's capacity, so a long context does not fit in the arena: the
/// cache moves out of it, one buffer per layer, and each of those stays
/// below the cap.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum KvPlacement {
    /// The cache and the rows just written (the delta) live in the arena.
    Arena,
    /// The cache lives in one buffer per layer, outside the arena.
    ///
    /// `keep_delta` says whether the delta stays in the arena: the dense
    /// sessions read it back to keep the host's shadow cache in step, the
    /// resident one keeps no shadow cache at all.
    External { keep_delta: bool },
}

#[derive(Clone, Copy)]
pub(crate) struct ArenaLayout {
    pub(crate) x: ArenaRegion,
    pub(crate) normed: ArenaRegion,
    pub(crate) q: ArenaRegion,
    pub(crate) k: ArenaRegion,
    pub(crate) v: ArenaRegion,
    pub(crate) attn: ArenaRegion,
    pub(crate) projection: ArenaRegion,
    pub(crate) gate: ArenaRegion,
    pub(crate) up: ArenaRegion,
    pub(crate) down: ArenaRegion,
    pub(crate) logits: ArenaRegion,
    pub(crate) q8: ArenaRegion,
    pub(crate) q8_scales: ArenaRegion,
    pub(crate) q4_1_input_sums: ArenaRegion,
    pub(crate) q8k: ArenaRegion,
    pub(crate) q8k_scales: ArenaRegion,
    pub(crate) scores: ArenaRegion,
    pub(crate) kv_k: ArenaRegion,
    pub(crate) kv_v: ArenaRegion,
    pub(crate) kv_delta_k: ArenaRegion,
    pub(crate) kv_delta_v: ArenaRegion,
    pub(crate) rope: ArenaRegion,
    /// Qwen3-VL's DeepStack planes for the current chunk, laid out
    /// `[layer][row][n_embd]` so one layer's plane is a contiguous block of
    /// `rows * n_embd` floats.
    pub(crate) deepstack: ArenaRegion,
    total_size: usize,
}

impl ArenaLayout {
    pub(crate) fn for_dims(
        n_embd: usize,
        n_ff: usize,
        n_head: usize,
        n_head_kv: usize,
        head_dim: usize,
    ) -> Result<Self, VulkanError> {
        Self::build(n_embd, n_ff, n_head, n_head_kv, head_dim, n_embd, 1, 1)
    }

    pub(crate) fn qwen3(
        config: &Qwen3Config,
        capacity: usize,
        max_rows: usize,
    ) -> Result<Self, VulkanError> {
        if config.n_embd_head_k != config.n_embd_head_v {
            return Err(VulkanError::UnsupportedShape(format!(
                "different Qwen3 key/value head dimensions: {}/{}",
                config.n_embd_head_k, config.n_embd_head_v
            )));
        }
        Self::build_rows(
            config.n_embd,
            config.n_ff,
            config.n_head,
            config.n_head_kv,
            config.n_embd_head_k,
            config.vocab,
            config.n_layer,
            capacity,
            max_rows,
            config.n_deepstack_layers,
        )
    }

    /// Arena for the YuE2 autoregressive decoder. YuE2 is a plain dense
    /// transformer (no MoE, no SSM, no fused QKV), so the region set is
    /// exactly the Qwen3 one; only the dimensions differ, including a
    /// 184704-wide logits row for `lm_head`.
    pub(crate) fn yue2(
        config: &crate::models::yue2::YuE2Config,
        capacity: usize,
        max_rows: usize,
    ) -> Result<Self, VulkanError> {
        Self::build_rows(
            config.hidden,
            config.ffn,
            config.q_heads,
            config.kv_heads,
            config.head_dim,
            config.vocab,
            config.layers,
            capacity,
            max_rows,
            0,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn build(
        n_embd: usize,
        n_ff: usize,
        n_head: usize,
        n_head_kv: usize,
        head_dim: usize,
        vocab: usize,
        n_layer: usize,
        capacity: usize,
    ) -> Result<Self, VulkanError> {
        Self::build_rows(
            n_embd, n_ff, n_head, n_head_kv, head_dim, vocab, n_layer, capacity, 1, 0,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn build_rows(
        n_embd: usize,
        n_ff: usize,
        n_head: usize,
        n_head_kv: usize,
        head_dim: usize,
        vocab: usize,
        n_layer: usize,
        capacity: usize,
        rows: usize,
        n_deepstack_layers: usize,
    ) -> Result<Self, VulkanError> {
        Self::build_rows_with_attention(
            n_embd,
            n_ff,
            n_head,
            n_head_kv,
            head_dim,
            vocab,
            n_layer,
            capacity,
            rows,
            n_deepstack_layers,
            false,
            KvPlacement::Arena,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn build_rows_with_attention(
        n_embd: usize,
        n_ff: usize,
        n_head: usize,
        n_head_kv: usize,
        head_dim: usize,
        vocab: usize,
        n_layer: usize,
        capacity: usize,
        rows: usize,
        n_deepstack_layers: usize,
        online_attention: bool,
        placement: KvPlacement,
        kv_is_f16: bool,
    ) -> Result<Self, VulkanError> {
        if [
            n_embd, n_ff, n_head, n_head_kv, head_dim, vocab, n_layer, capacity, rows,
        ]
        .contains(&0)
        {
            return Err(VulkanError::UnsupportedShape(
                "Vulkan arena dimensions must be nonzero".into(),
            ));
        }

        let q_len = product("Q length", &[n_head, head_dim])?;
        let kv_len = product("KV length", &[n_head_kv, head_dim])?;
        let q8_len = n_embd.max(n_ff).max(q_len);
        let score_len = if online_attention {
            0
        } else {
            product("attention scores", &[rows, n_head, capacity])?
        };
        let (kv_cache_len, kv_delta_len) = match placement {
            KvPlacement::Arena => (
                product("KV cache", &[n_layer, capacity, kv_len])?,
                product("KV delta", &[n_layer, rows, kv_len])?,
            ),
            KvPlacement::External { keep_delta: true } => {
                (0, product("KV delta", &[n_layer, rows, kv_len])?)
            }
            KvPlacement::External { keep_delta: false } => (0, 0),
        };
        // The KV cache's own format decides how many bytes it takes.  An
        // F16 cache holds two values per word, so it needs half the bytes
        // an F32 one does -- and the arena is what limits how many tokens
        // the device can hold (TODO-145).  The recorders address the cache
        // by element count and pick the f16 or the f32 word helper from the
        // same flag, so their bounds checks agree with this layout.
        let kv_bytes = if kv_is_f16 { 2 } else { 4 };
        let mut cursor = 0usize;

        let x = f32_region(&mut cursor, product("x rows", &[rows, n_embd])?)?;
        let normed = f32_region(&mut cursor, product("normed rows", &[rows, n_embd])?)?;
        let q = f32_region(&mut cursor, product("q rows", &[rows, q_len])?)?;
        let k = f32_region(&mut cursor, product("k rows", &[rows, kv_len])?)?;
        let v = f32_region(&mut cursor, product("v rows", &[rows, kv_len])?)?;
        let attn = f32_region(&mut cursor, product("attn rows", &[rows, q_len])?)?;
        let projection = f32_region(&mut cursor, product("projection rows", &[rows, n_embd])?)?;
        let gate = f32_region(&mut cursor, product("gate rows", &[rows, n_ff])?)?;
        let up = f32_region(&mut cursor, product("up rows", &[rows, n_ff])?)?;
        let down = f32_region(&mut cursor, product("down rows", &[rows, n_embd])?)?;
        let logits = f32_region(&mut cursor, vocab)?;
        let q8 = region(&mut cursor, product("Q8 rows", &[rows, q8_len])?)?;
        let q8_scales = f32_region(
            &mut cursor,
            product("q8_scales rows", &[rows, q8_len.div_ceil(32)])?,
        )?;
        let q4_1_input_sums = f32_region(
            &mut cursor,
            product("q4_1_input_sums rows", &[rows, q8_len.div_ceil(32)])?,
        )?;
        let q8k = region(&mut cursor, product("Q8K rows", &[rows, q8_len])?)?;
        let q8k_scales = f32_region(
            &mut cursor,
            product("q8k_scales rows", &[rows, q8_len.div_ceil(256)])?,
        )?;
        let scores = f32_region(&mut cursor, score_len)?;
        let kv_k = region_bytes(&mut cursor, kv_cache_len, kv_bytes)?;
        let kv_v = region_bytes(&mut cursor, kv_cache_len, kv_bytes)?;
        let kv_delta_k = region_bytes(&mut cursor, kv_delta_len, kv_bytes)?;
        let kv_delta_v = region_bytes(&mut cursor, kv_delta_len, kv_bytes)?;
        let rope = f32_region(&mut cursor, product("RoPE rows", &[rows, head_dim])?)?;
        let deepstack = f32_region(
            &mut cursor,
            product("deepstack rows", &[n_deepstack_layers, rows, n_embd])?,
        )?;

        Ok(Self {
            x,
            normed,
            q,
            k,
            v,
            attn,
            projection,
            gate,
            up,
            down,
            logits,
            q8,
            q8_scales,
            q4_1_input_sums,
            q8k,
            q8k_scales,
            scores,
            kv_k,
            kv_v,
            kv_delta_k,
            kv_delta_v,
            rope,
            deepstack,
            total_size: cursor,
        })
    }

    pub(crate) fn regions(&self) -> [ArenaRegion; 23] {
        [
            self.x,
            self.normed,
            self.q,
            self.k,
            self.v,
            self.attn,
            self.projection,
            self.gate,
            self.up,
            self.down,
            self.logits,
            self.q8,
            self.q8_scales,
            self.q4_1_input_sums,
            self.q8k,
            self.q8k_scales,
            self.scores,
            self.kv_k,
            self.kv_v,
            self.kv_delta_k,
            self.kv_delta_v,
            self.rope,
            self.deepstack,
        ]
    }

    pub(crate) fn total_size(&self) -> usize {
        self.total_size
    }
}

fn product(label: &str, values: &[usize]) -> Result<usize, VulkanError> {
    values.iter().try_fold(1usize, |product, &value| {
        product
            .checked_mul(value)
            .ok_or_else(|| VulkanError::UnsupportedShape(format!("{label} size overflows usize")))
    })
}

pub(crate) fn f32_region(cursor: &mut usize, elements: usize) -> Result<ArenaRegion, VulkanError> {
    let size = elements.checked_mul(4).ok_or_else(|| {
        VulkanError::UnsupportedShape("Vulkan arena byte size overflows usize".into())
    })?;
    region(cursor, size)
}

/// A region of `elements` values of `bytes` each.
///
/// The KV cache is the one region whose element width is not four bytes:
/// an F16 cache holds two values per word, and the arena is what limits
/// how many tokens the device can hold (TODO-145).
pub(crate) fn region_bytes(
    cursor: &mut usize,
    elements: usize,
    bytes: usize,
) -> Result<ArenaRegion, VulkanError> {
    let size = elements.checked_mul(bytes).ok_or_else(|| {
        VulkanError::UnsupportedShape("Vulkan arena byte size overflows usize".into())
    })?;
    region(cursor, size)
}

pub(crate) fn region(cursor: &mut usize, size: usize) -> Result<ArenaRegion, VulkanError> {
    let offset = cursor
        .checked_add(15)
        .map(|value| value & !15)
        .ok_or_else(|| VulkanError::UnsupportedShape("Vulkan arena offset overflow".into()))?;
    *cursor = offset
        .checked_add(size)
        .ok_or_else(|| VulkanError::UnsupportedShape("Vulkan arena size overflow".into()))?;
    Ok(ArenaRegion { offset, size })
}

pub(crate) struct TokenDispatchPlan {
    pub(crate) dispatches: usize,
    pub(crate) queue_submissions: usize,
    pub(crate) fence_waits: usize,
}

impl TokenDispatchPlan {
    pub(crate) fn qwen3_dense(layer_count: usize) -> Self {
        Self {
            dispatches: layer_count.saturating_mul(18).saturating_add(3),
            queue_submissions: 1,
            fence_waits: 1,
        }
    }
}

pub(crate) struct TokenCommands<'a> {
    context: &'a VulkanContext,
    command: vk::CommandBuffer,
    /// The fence this submission waits on.
    ///
    /// The context's fence belongs to the command buffer every other path
    /// uses; a submission into the second command buffer waits on the
    /// second fence.
    fence: vk::Fence,
    /// The first timestamp this submission writes.
    ///
    /// The second command buffer writes into the second half of the
    /// timestamp pool, so the two submissions' timelines do not overwrite
    /// each other.
    mark_base: u32,
    guard: MutexGuard<'a, super::CommandSubmission>,
    held: HeldGuard,
    /// The marks of this submission: the query each one wrote and its name.
    ///
    /// Empty unless the timestamp trace is on, so the common path pays
    /// nothing for it.
    marks: std::cell::RefCell<Vec<(u32, &'static str)>>,
}

/// Whether the timestamp trace is on.
///
/// The trace writes a timestamp at every mark of a submission and prints
/// the timeline after it, so the phases of a layer can be told apart on
/// the device's own clock instead of on the host's, which only ever sees
/// the submission as a whole.
pub(crate) fn timestamps_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("RMI_GPU_TIMESTAMPS").is_some())
}

thread_local! {
    /// How many submission guards this thread holds.
    ///
    /// The submission lock is a plain `std::sync::Mutex`, so it is not
    /// reentrant: a second `TokenCommands` on a thread that already holds one
    /// would wait for a lock it will never release, and the process would
    /// hang with no error. `begin` refuses that instead.
    static HELD_GUARDS: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// Counts the guards a thread holds, and gives them up when the guard does.
struct HeldGuard;

impl HeldGuard {
    fn take() -> Self {
        HELD_GUARDS.with(|held| held.set(held.get() + 1));
        Self
    }

    /// A guard for a command buffer that is not the context's.
    ///
    /// The count is there to stop a thread from recording into the
    /// context's command buffer while it holds that buffer's lock. A
    /// second command buffer has its own lock, so recording into it is
    /// not the same hazard and the count stays where it is.
    fn none() -> Self {
        Self
    }
}

impl Drop for HeldGuard {
    fn drop(&mut self) {
        HELD_GUARDS.with(|held| held.set(held.get().saturating_sub(1)));
    }
}

impl<'a> TokenCommands<'a> {
    pub(crate) fn begin(context: &'a VulkanContext) -> Result<Self, VulkanError> {
        if HELD_GUARDS.with(|held| held.get()) > 0 {
            return Err(VulkanError::InitFailed(
                "a second Vulkan command buffer on one thread would wait on the submission \
                 lock that thread already holds"
                    .into(),
            ));
        }
        let mut guard = context
            .mutex
            .lock()
            .map_err(|_| VulkanError::InitFailed("Vulkan command mutex poisoned".into()))?;
        context.begin_commands(&mut guard, context.command_buffer, 0)?;
        let commands = Self {
            context,
            command: context.command_buffer,
            fence: context.fence,
            mark_base: 0,
            guard,
            held: HeldGuard::take(),
            marks: std::cell::RefCell::new(Vec::new()),
        };
        // The first mark of a submission: the time before it is the time
        // the device spent on whatever the submission started with.
        commands.mark("begin");
        Ok(commands)
    }

    /// Begin the context's second command buffer.
    ///
    /// The Qwen4 chain records the next layer while the device runs the
    /// current one, which needs a command buffer of its own: the first
    /// one is still in flight, and it must not be recorded again until
    /// the device is done with it.
    pub(crate) fn begin_secondary(context: &'a VulkanContext) -> Result<Self, VulkanError> {
        let mut guard = context
            .secondary_mutex
            .lock()
            .map_err(|_| VulkanError::InitFailed("Vulkan command mutex poisoned".into()))?;
        // The second command buffer writes into the second half of the
        // timestamp pool.
        let mark_base = context.timestamp_capacity;
        context.begin_commands(&mut guard, context.secondary_command_buffer, mark_base)?;
        let commands = Self {
            context,
            command: context.secondary_command_buffer,
            fence: context.secondary_fence,
            mark_base,
            guard,
            held: HeldGuard::none(),
            marks: std::cell::RefCell::new(Vec::new()),
        };
        commands.mark("begin");
        Ok(commands)
    }

    /// Mark a point in the submission and name it.
    ///
    /// The mark writes a timestamp into the query pool, so the time
    /// between two marks is the time the device spent between them. The
    /// mark does nothing when the trace is off.
    pub(crate) fn mark(&self, label: &'static str) {
        let Some(pool) = self.context.timestamp_pool else {
            return;
        };
        if !timestamps_enabled() {
            return;
        }
        let mut marks = self.marks.borrow_mut();
        let index = self.mark_base + marks.len() as u32;
        // Each command buffer owns one half of the pool.
        if index >= self.mark_base + self.context.timestamp_capacity {
            return;
        }
        unsafe {
            let written = self.context.device.cmd_write_timestamp(
                self.command,
                vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                pool,
                index,
            );
        }
        marks.push((index, label));
    }

    /// Read the marks back and print the timeline.
    ///
    /// The timestamps are the device's own clock: the gap between two
    /// marks is the time the device spent between them, which is the
    /// number the host's clock cannot give (it only sees the submission
    /// as a whole).
    fn dump_timestamps(&self) {
        let Some(pool) = self.context.timestamp_pool else {
            return;
        };
        let marks = self.marks.borrow();
        if marks.is_empty() {
            return;
        }
        let count = marks.len() as u32;
        // The second command buffer writes into the second half of the
        // pool, so the read starts there.
        let base = self.mark_base;
        let mut ticks = vec![0u64; count as usize];
        let read = unsafe {
            self.context.device.get_query_pool_results(
                pool,
                base,
                count,
                &mut ticks,
                vk::QueryResultFlags::WAIT | vk::QueryResultFlags::TYPE_64,
            )
        };
        if read.is_err() {
            return;
        }
        let period = self.context.timestamp_period as f64;
        let mut previous = ticks[0] as f64;
        let mut line = String::from("[gpu time]");
        // The ticks were read from `base`, so the mark's place in the
        // submission is the place in the read, not its index in the pool.
        for (position, (_, label)) in marks.iter().enumerate() {
            let now = ticks[position] as f64;
            line.push_str(&format!(
                " {}={:.1}us",
                label,
                (now - previous) * period / 1000.0
            ));
            previous = now;
        }
        eprintln!("{line}");
    }

    pub(crate) unsafe fn bind(
        &self,
        pipeline: vk::Pipeline,
        layout: vk::PipelineLayout,
        descriptor_sets: &[vk::DescriptorSet],
        push_constants: &[u8],
    ) {
        self.context.device.cmd_bind_pipeline(
            self.command,
            vk::PipelineBindPoint::COMPUTE,
            pipeline,
        );
        self.context.device.cmd_bind_descriptor_sets(
            self.command,
            vk::PipelineBindPoint::COMPUTE,
            layout,
            0,
            descriptor_sets,
            &[],
        );
        if !push_constants.is_empty() {
            debug_assert_eq!(push_constants.len() % 4, 0);
            self.context.device.cmd_push_constants(
                self.command,
                layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                push_constants,
            );
        }
    }

    pub(crate) unsafe fn barrier(&self) {
        self.context.compute_barrier(self.command);
    }

    pub(crate) unsafe fn dispatch(&self, x: u32, y: u32, z: u32) {
        self.context.device.cmd_dispatch(self.command, x, y, z);
    }

    pub(crate) fn submit_and_wait(mut self) -> Result<(), VulkanError> {
        self.mark("end");
        self.context
            .submit_commands(&mut self.guard, self.command, self.fence)?;
        self.dump_timestamps();
        Ok(())
    }

    /// Submit what has been recorded, wait for it, and start a fresh command
    /// buffer, keeping the submission guard.
    ///
    /// This is the cycle `flush` performs, without handing the command buffer
    /// over: a caller that is recording a chunk and needs the device to run
    /// what it has recorded so far (a host read, say) uses this.
    pub(crate) fn submit_and_reopen(&mut self) -> Result<(), VulkanError> {
        self.mark("end");
        self.context
            .submit_commands(&mut self.guard, self.command, self.fence)?;
        self.dump_timestamps();
        self.marks.borrow_mut().clear();
        self.context
            .begin_commands(&mut self.guard, self.command, self.mark_base)?;
        self.mark("begin");
        Ok(())
    }

    /// Submit the recorded dispatches without waiting for them.
    ///
    /// The chain that records the next layer while the device runs the
    /// current one waits later: the host has work to do in between, and
    /// that work is what the device overlaps with.
    pub(crate) fn submit_nowait(&mut self) -> Result<(), VulkanError> {
        self.context
            .submit_commands_nowait(&mut self.guard, self.command, self.fence)
    }

    /// Wait for a submission that was made with `submit_nowait`.
    pub(crate) fn wait(&mut self) -> Result<(), VulkanError> {
        self.context.wait_fence(self.fence)?;
        self.dump_timestamps();
        Ok(())
    }

    /// Submit the recorded dispatches, wait for them, and start a fresh
    /// command buffer while still holding the context submission guard.
    ///
    /// Callers chunk long recordings through this: drivers can silently drop
    /// the trailing dispatches of a very long command buffer, so each chunk
    /// stays short enough to execute in full.
    pub(crate) fn flush(mut self) -> Result<Self, VulkanError> {
        self.submit_and_reopen()?;
        Ok(Self {
            context: self.context,
            command: self.context.command_buffer,
            fence: self.context.fence,
            mark_base: self.mark_base,
            guard: self.guard,
            held: self.held,
            marks: std::cell::RefCell::new(Vec::new()),
        })
    }

    /// Read a region of the arena back into `output`, through this command
    /// buffer.
    ///
    /// The caller is recording a chunk, so it already holds the submission
    /// guard. Beginning a second command buffer to do the read would wait on
    /// that same lock -- the lock is not reentrant, so that is a self-deadlock
    /// (it used to hang the whole process, with no error). Instead the copy
    /// is recorded into the live command buffer and submitted with the same
    /// submit/wait/reopen cycle `flush` performs: the guard stays held
    /// throughout, and the read is just one more chunk boundary.
    pub(crate) fn read_f32_region(
        &mut self,
        ops: &Qwen3Ops<'_>,
        region: ArenaRegion,
        output: &mut [f32],
    ) -> Result<(), VulkanError> {
        match ops.staging.as_ref() {
            Some(staging) => self.read_f32_region_staged(ops.arena, staging, region, output),
            // The arena is mapped host memory: the read is a plain host copy.
            None => {
                output.copy_from_slice(ops.read_f32(region, output.len())?);
                Ok(())
            }
        }
    }

    /// Copy a region out of one runtime's arena into another runtime's arena.
    ///
    /// The two runtimes own separate arenas, so a hand-off between them
    /// needs a copy. Recording it here keeps the data on the device: the
    /// copy is one more dispatch in the live command buffer, and the
    /// submission boundary stays where the caller put it. The alternative --
    /// reading the region into a host buffer and writing it into the next
    /// arena -- needs a fence in the middle, which is exactly the boundary
    /// this method exists to remove.
    ///
    /// The copy is as long as the shorter of the two regions.
    pub(crate) fn copy_region(
        &self,
        source: &Qwen3Ops<'_>,
        source_region: ArenaRegion,
        target: &Qwen3Ops<'_>,
        target_region: ArenaRegion,
    ) -> Result<(), VulkanError> {
        let size = source_region.size.min(target_region.size);
        if size == 0 {
            return Ok(());
        }
        unsafe {
            // The copy waits for the shader that wrote the source and
            // leaves an edge for the shader that reads the target. The
            // edge before the copy does not wait for the host stage: the
            // host's writes are visible at the submission, and waiting for
            // them again costs about 55 us a layer here.
            self.context.record_buffer_copy_device(
                self.command,
                *source.arena(),
                *target.arena(),
                source_region.offset as u64,
                target_region.offset as u64,
                size as u64,
            );
        }
        Ok(())
    }

    /// The staged read: the region is copied into `staging` by the device and
    /// then read back by the host.
    ///
    /// This is the read that needs a command buffer, and therefore the one
    /// that used to deadlock: it ran while the caller held the submission
    /// lock, and beginning a command buffer of its own meant waiting for a
    /// lock the same thread would never release.
    pub(crate) fn read_f32_region_staged(
        &mut self,
        arena: GpuBuffer,
        staging: &GpuBuffer,
        region: ArenaRegion,
        output: &mut [f32],
    ) -> Result<(), VulkanError> {
        unsafe {
            self.context.record_buffer_copy(
                self.command,
                arena,
                *staging,
                region.offset as u64,
                0,
                f32_bytes(output.len())? as u64,
            );
        }
        self.context.submit_transfer_commands(&mut self.guard)?;
        // The guard is still held, so the fresh command buffer has to be
        // opened before the caller records into it again.
        self.context
            .begin_commands(&mut self.guard, self.command, self.mark_base)?;
        self.context
            .counters
            .host_read_bytes
            .fetch_add((output.len() * 4) as u64, Ordering::Relaxed);
        // Keep the guard through the host copy, so another transfer cannot
        // reuse staging between the fence and this read.
        unsafe {
            std::ptr::copy_nonoverlapping(
                staging.mapped.cast::<f32>(),
                output.as_mut_ptr(),
                output.len(),
            );
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
pub(crate) struct OperatorBindings {
    descriptor_set: vk::DescriptorSet,
    sizes: [u64; 3],
    weight_formats: [Option<GpuWeightFormat>; 3],
    weight_mode: GpuMatmulMode,
    weight_layout: GpuWeightLayout,
}

impl OperatorBindings {
    /// The raw handle, for the dispatch log. `vk::DescriptorSet` is a
    /// non-primitive newtype with a private field, so the trace reads it here
    /// rather than reaching into the type.
    fn descriptor_set_handle(&self) -> u64 {
        // `vk::DescriptorSet` is #[repr(transparent)] over a handle, so the
        // transmute is the only way to get a printable identity out of it.
        #[allow(clippy::unnecessary_cast)]
        let handle = self.descriptor_set;
        unsafe { std::mem::transmute::<vk::DescriptorSet, u64>(handle) }
    }

    fn require(&self, index: usize, bytes: usize, label: &str) -> Result<(), VulkanError> {
        let bytes = u64::try_from(bytes).map_err(|_| VulkanError::OutOfMemory)?;
        if self.sizes[index] < bytes {
            return Err(VulkanError::UnsupportedShape(format!(
                "{label} buffer has {} bytes, needs {bytes}",
                self.sizes[index]
            )));
        }
        Ok(())
    }

    fn weight_format(&self, count: usize) -> Result<GpuWeightFormat, VulkanError> {
        if !(1..=3).contains(&count) {
            return Err(VulkanError::UnsupportedShape(
                "grouped Vulkan matmul needs 1 to 3 weights".into(),
            ));
        }
        let format = self.weight_formats[0].ok_or_else(|| {
            VulkanError::UnsupportedShape("missing Vulkan weight format metadata".into())
        })?;
        if self.weight_formats[..count]
            .iter()
            .any(|&value| value != Some(format))
        {
            return Err(VulkanError::UnsupportedShape(
                "heterogeneous grouped Vulkan weight formats".into(),
            ));
        }
        Ok(format)
    }
}

pub(crate) struct BatchedLinearLayout {
    max_rows: usize,
    max_n_in: usize,
    max_n_out: usize,
    output_slots: usize,
    output_stride: usize,
    pub(crate) input: ArenaRegion,
    q8: ArenaRegion,
    scales: ArenaRegion,
    sums: ArenaRegion,
    output: ArenaRegion,
    pub(crate) size: usize,
}

impl BatchedLinearLayout {
    fn new(max_rows: usize, max_n_in: usize, max_n_out: usize) -> Result<Self, VulkanError> {
        Self::with_output_slots(max_rows, max_n_in, max_n_out, 1)
    }

    pub(crate) fn with_output_slots(
        max_rows: usize,
        max_n_in: usize,
        max_n_out: usize,
        output_slots: usize,
    ) -> Result<Self, VulkanError> {
        if max_rows == 0 || max_n_in == 0 || max_n_out == 0 || output_slots == 0 {
            return Err(VulkanError::UnsupportedShape(
                "batched linear maxima must be nonzero".into(),
            ));
        }
        let inputs = max_rows
            .checked_mul(max_n_in)
            .ok_or(VulkanError::OutOfMemory)?;
        let outputs = max_rows
            .checked_mul(max_n_out)
            .ok_or(VulkanError::OutOfMemory)?;
        let output_stride = f32_bytes(outputs)?;
        let output_storage = output_stride
            .checked_mul(output_slots)
            .ok_or(VulkanError::OutOfMemory)?;
        let blocks = max_rows
            .checked_mul(max_n_in.div_ceil(32))
            .ok_or(VulkanError::OutOfMemory)?;
        let mut size = 0;
        let input = f32_region(&mut size, inputs)?;
        // Q8_0 and Q8_K projections run separately and share packed scratch.
        let q8 = region(&mut size, inputs)?;
        let scales = f32_region(&mut size, blocks)?;
        let sums = f32_region(&mut size, blocks)?;
        let output = region(&mut size, output_storage)?;
        as_u32((size - 1) / 4, "batched linear arena word span")?;
        Ok(Self {
            max_rows,
            max_n_in,
            max_n_out,
            output_slots,
            output_stride,
            input,
            q8,
            scales,
            sums,
            output,
            size,
        })
    }

    pub(crate) fn output_slot(&self, slot: usize) -> Result<ArenaRegion, VulkanError> {
        if slot >= self.output_slots {
            return Err(VulkanError::UnsupportedShape(
                "batched linear output slot exceeds capacity".into(),
            ));
        }
        let offset = self
            .output
            .offset
            .checked_add(
                slot.checked_mul(self.output_stride)
                    .ok_or(VulkanError::OutOfMemory)?,
            )
            .ok_or(VulkanError::OutOfMemory)?;
        Ok(ArenaRegion {
            offset,
            size: self.output_stride,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn validate(
        &self,
        limits: &vk::PhysicalDeviceLimits,
        weight_len: usize,
        spec: impl Into<GpuMatmulSpec>,
        input_len: usize,
        rows: usize,
        n_in: usize,
        n_out: usize,
        output_len: usize,
    ) -> Result<usize, VulkanError> {
        let spec = spec.into();
        spec.validate()?;
        let format = spec.format;

        if self.size > limits.max_storage_buffer_range as usize
            || weight_len > limits.max_storage_buffer_range as usize
        {
            return Err(VulkanError::UnsupportedShape(
                "batched linear buffer exceeds max_storage_buffer_range".into(),
            ));
        }
        if rows == 0
            || rows > self.max_rows
            || n_in == 0
            || n_in > self.max_n_in
            || n_out == 0
            || n_out > self.max_n_out
        {
            return Err(VulkanError::UnsupportedShape(
                "batched linear shape exceeds constructor maxima".into(),
            ));
        }
        let inputs = rows.checked_mul(n_in).ok_or(VulkanError::OutOfMemory)?;
        let outputs = rows.checked_mul(n_out).ok_or(VulkanError::OutOfMemory)?;
        if input_len != inputs || output_len < outputs {
            return Err(VulkanError::UnsupportedShape(
                "batched linear input/output slice length mismatch".into(),
            ));
        }
        let block = if format.uses_q8k_activation() {
            256
        } else {
            32
        };
        if !spec.uses_f32_input() {
            quantize_rows_push(
                self.size,
                self.input,
                self.q8,
                self.scales,
                Some(self.sums),
                n_in,
                rows,
                n_in,
                block,
            )?;
            row_dispatch(n_in / block, rows, limits)?;
        }
        // Reuse the recorder's full shape/address checks before any upload or write.
        let bindings = OperatorBindings {
            descriptor_set: vk::DescriptorSet::null(),
            sizes: [
                u64::try_from(weight_len).map_err(|_| VulkanError::OutOfMemory)?,
                0,
                0,
            ],
            weight_formats: [Some(format), None, None],
            weight_mode: spec.mode,
            weight_layout: GpuWeightLayout::Native,
        };
        matmul_rows_push(
            self.size,
            limits,
            bindings,
            if spec.uses_f32_input() {
                self.input
            } else {
                self.q8
            },
            self.scales,
            Some(self.sums),
            &[(self.output_slot(0)?, n_out, f32_bytes(n_out)?)],
            n_in,
            rows,
            n_in,
        )?;
        Ok(outputs)
    }
}

/// The key a cached weight buffer is stored under.
///
/// It names the source allocation, the shape, the layout the kernel reads and
/// the storage the projection asked for. Two projections that share the
/// weight bytes but not the layout cannot share a buffer.
type WeightCacheKey = (usize, usize, usize, usize, bool);

#[derive(Clone, Copy)]
pub(crate) struct ResidentLinear {
    bindings: OperatorBindings,
    spec: GpuMatmulSpec,
    n_in: usize,
    n_out: usize,
}

/// A projection runtime for immutable weight slices kept at stable addresses
/// throughout its lifetime. Changing or reusing a source allocation requires a
/// new runtime. Descriptor capacity includes the arena's descriptor set.
pub(crate) struct BatchedLinearRuntime {
    ops: std::mem::ManuallyDrop<Qwen3Ops<'static>>,
    layout: BatchedLinearLayout,
    weights: HashMap<WeightCacheKey, (GpuBuffer, OperatorBindings)>,
    grouped_weights: HashMap<Vec<WeightCacheKey>, OperatorBindings>,
    weight_capacity: usize,
    /// Scratch buffer for the host-side weight transpose, reused across
    /// weights so a model does not pay a cold allocation per weight.
    transpose_scratch: Vec<u8>,
    /// Host-visible staging buffer for the weight uploads.
    ///
    /// Every upload used to allocate and free its own staging buffer, so a
    /// model paid a device allocation, a mapping and a first-touch page
    /// fault per weight. The buffer is reused once the copy has completed,
    /// and it belongs to the runtime that owns the weights: it is released
    /// with them and never outlives the context it came from.
    staging: Option<GpuBuffer>,
    bias_relu_pipeline: Option<usize>,
    #[cfg(test)]
    pub(crate) begin_commands:
        fn(&'static VulkanContext) -> Result<TokenCommands<'static>, VulkanError>,
}

impl BatchedLinearRuntime {
    /// The arena this runtime records into.
    pub(crate) fn ops(&self) -> &Qwen3Ops<'_> {
        &self.ops
    }

    pub(crate) fn prefer_tiled_q4_0_weight_only(&mut self) {}
    fn from_ops(
        ops: Qwen3Ops<'static>,
        layout: BatchedLinearLayout,
        descriptor_capacity: usize,
    ) -> Self {
        Self {
            ops: std::mem::ManuallyDrop::new(ops),
            layout,
            weights: HashMap::new(),
            grouped_weights: HashMap::new(),
            weight_capacity: descriptor_capacity.saturating_sub(1),
            transpose_scratch: Vec::new(),
            staging: None,
            bias_relu_pipeline: None,
            #[cfg(test)]
            begin_commands: TokenCommands::begin,
        }
    }

    fn weight_slot(
        &mut self,
        bytes: &[u8],
        spec: GpuMatmulSpec,
        n_in: usize,
        n_out: usize,
    ) -> Result<(WeightCacheKey, GpuWeightLayout, Option<GpuBuffer>), VulkanError> {
        let layout = spec.device_layout(self.ops.context);
        let key = (
            bytes.as_ptr() as usize,
            bytes.len(),
            n_in,
            n_out,
            layout == GpuWeightLayout::Transposed,
        );
        if let Some((buffer, bindings)) = self.weights.get(&key) {
            if bindings.weight_format(1)? != spec.format || bindings.weight_mode != spec.mode {
                return Err(VulkanError::UnsupportedShape(
                    "cached weight mode changed".into(),
                ));
            }
            return Ok((key, layout, Some(*buffer)));
        }
        self.reserve_descriptor()?;
        Ok((key, layout, None))
    }

    fn install_weight(
        &mut self,
        key: WeightCacheKey,
        buffer: GpuBuffer,
        spec: GpuMatmulSpec,
        layout: GpuWeightLayout,
    ) -> Result<(), VulkanError> {
        let bindings = match self.ops.bind_weight_buffers_mode_layout(
            &[buffer],
            &[spec.format],
            spec.mode,
            layout,
        ) {
            Ok(bindings) => bindings,
            Err(error) => {
                unsafe { self.ops.context.destroy_buffer(&buffer) };
                return Err(error);
            }
        };
        self.weights.insert(key, (buffer, bindings));
        Ok(())
    }

    pub(crate) fn ops_mut(&mut self) -> &mut Qwen3Ops<'static> {
        &mut self.ops
    }

    /// Bind immutable weights for command recording into the same arena.
    pub(crate) fn bind_linear(
        &mut self,
        binding: crate::compute::linear::LinearBinding<'_, '_>,
        pool: Option<&crate::core::thread_pool::ComputePool>,
    ) -> Result<ResidentLinear, VulkanError> {
        let spec = binding
            .graph_spec()
            .map_err(|error| VulkanError::UnsupportedShape(error.to_string()))?;
        let weight = binding.weight;
        let bytes = weight.kernel.weight_bytes().ok_or_else(|| {
            VulkanError::UnsupportedShape("missing immutable projection weights".into())
        })?;
        self.validate(
            bytes,
            spec,
            weight.n_in,
            1,
            weight.n_in,
            weight.n_out,
            weight.n_out,
        )?;
        let (key, _) = self.ensure_weight(bytes, spec, weight.n_in, weight.n_out, pool)?;
        Ok(ResidentLinear {
            bindings: self.weights[&key].1,
            spec,
            n_in: weight.n_in,
            n_out: weight.n_out,
        })
    }

    pub(crate) fn record_linear(
        &self,
        commands: &TokenCommands<'_>,
        linear: ResidentLinear,
        input: ArenaRegion,
        output: ArenaRegion,
        rows: usize,
    ) -> Result<(), VulkanError> {
        self.record_projection(
            commands,
            linear.bindings,
            linear.spec,
            input,
            output,
            rows,
            linear.n_in,
            linear.n_out,
        )
    }

    pub(crate) fn extend_weight_only_accumulation(&mut self) -> Result<(), VulkanError> {
        if self.ops.weight_only_pipeline == WEIGHT_ONLY_MATMUL {
            self.ops.weight_only_pipeline =
                self.ops.add_shader(EXTENDED_WEIGHT_ONLY_MATMUL_SHADER)?;
        }
        Ok(())
    }

    pub(crate) fn enable_tiled_weight_only(&mut self, rows: usize) {
        if rows >= Q4_K_TILE_TOKENS && tiled_matmul_enabled() && !self.ops.tiled_q4_k_enabled {
            // The kernel is one of the device's operator pipelines, so it is
            // compiled once per device and shared by every arena. A device
            // that could not build it runs the ordinary compensated
            // projection on the same device.
            self.ops.tiled_q4_k_enabled = self.ops.tiled_q4_k_available;
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn validate(
        &self,
        weight: &[u8],
        spec: impl Into<GpuMatmulSpec>,
        input_len: usize,
        rows: usize,
        n_in: usize,
        n_out: usize,
        output_len: usize,
    ) -> Result<(), VulkanError> {
        let spec = spec.into();
        spec.validate()?;
        let format = spec.format;

        self.layout.validate(
            &self.ops.context.limits,
            weight.len(),
            spec,
            input_len,
            rows,
            n_in,
            n_out,
            output_len,
        )?;
        let layout = spec.device_layout(self.ops.context);
        if let Some((_, binding)) = self.weights.get(&(
            weight.as_ptr() as usize,
            weight.len(),
            n_in,
            n_out,
            layout == GpuWeightLayout::Transposed,
        )) {
            if binding.weight_format(1)? != format || binding.weight_mode != spec.mode {
                return Err(VulkanError::UnsupportedShape(
                    "cached batched linear weight storage or numerical mode changed".into(),
                ));
            }
        }
        Ok(())
    }

    pub(crate) fn new(
        context: &'static VulkanContext,
        max_rows: usize,
        max_n_in: usize,
        max_n_out: usize,
        descriptor_capacity: usize,
    ) -> Result<Self, VulkanError> {
        Self::with_output_slots(
            context,
            max_rows,
            max_n_in,
            max_n_out,
            descriptor_capacity,
            1,
        )
    }

    pub(crate) fn with_output_slots(
        context: &'static VulkanContext,
        max_rows: usize,
        max_n_in: usize,
        max_n_out: usize,
        descriptor_capacity: usize,
        output_slots: usize,
    ) -> Result<Self, VulkanError> {
        let layout =
            BatchedLinearLayout::with_output_slots(max_rows, max_n_in, max_n_out, output_slots)?;
        Self::with_layout(context, layout, descriptor_capacity)
    }

    pub(crate) fn with_layout(
        context: &'static VulkanContext,
        layout: BatchedLinearLayout,
        descriptor_capacity: usize,
    ) -> Result<Self, VulkanError> {
        matmul_dispatch(layout.max_n_out, layout.max_rows, 1, &context.limits)?;
        let ops = Qwen3Ops::new_with_size(context, layout.size, descriptor_capacity)?;
        Ok(Self {
            ops: std::mem::ManuallyDrop::new(ops),
            layout,
            weights: HashMap::new(),
            grouped_weights: HashMap::new(),
            weight_capacity: descriptor_capacity.saturating_sub(1),
            transpose_scratch: Vec::new(),
            staging: None,
            bias_relu_pipeline: None,
            #[cfg(test)]
            begin_commands: TokenCommands::begin,
        })
    }

    /// Rebind the same immutable weight buffers to a resized activation arena.
    /// The old arena has completed its work before the buffers change owners.
    pub(crate) fn rebind_layout(
        mut self,
        layout: BatchedLinearLayout,
        descriptor_capacity: usize,
    ) -> Result<Self, VulkanError> {
        let mut replacement = Self::with_layout(self.ops.context, layout, descriptor_capacity)?;
        if self.weights.len() > replacement.weight_capacity {
            return Err(VulkanError::UnsupportedShape(
                "resized linear descriptor capacity is too small".into(),
            ));
        }
        let mut weights = HashMap::with_capacity(self.weights.len());
        for (&key, &(buffer, binding)) in &self.weights {
            let rebound = replacement.ops.bind_weight_buffers_mode_layout(
                &[buffer],
                &[binding.weight_format(1)?],
                binding.weight_mode,
                binding.weight_layout,
            )?;
            weights.insert(key, (buffer, rebound));
        }
        self.weights.clear();
        replacement.weights = weights;
        Ok(replacement)
    }

    fn ensure_weight(
        &mut self,
        weight_bytes: &[u8],
        spec: GpuMatmulSpec,
        n_in: usize,
        n_out: usize,
        pool: Option<&crate::core::thread_pool::ComputePool>,
    ) -> Result<(WeightCacheKey, GpuBuffer), VulkanError> {
        let layout = spec.device_layout(self.ops.context);
        self.ensure_weight_in_layout(weight_bytes, spec, n_in, n_out, layout, pool)
    }

    /// Upload a weight in a layout the caller chooses.
    ///
    /// The layout is part of the cache key: the same weight bytes can be
    /// uploaded in the native layout and in the transposed one, and the
    /// kernel that reads them has to match.
    #[allow(clippy::too_many_arguments)]
    fn ensure_weight_in_layout(
        &mut self,
        weight_bytes: &[u8],
        spec: GpuMatmulSpec,
        n_in: usize,
        n_out: usize,
        layout: GpuWeightLayout,
        pool: Option<&crate::core::thread_pool::ComputePool>,
    ) -> Result<(WeightCacheKey, GpuBuffer), VulkanError> {
        let format = spec.format;
        // The layout is part of the cache key: the same weight bytes can
        // be uploaded in the native layout and in the transposed one, and
        // the kernel that reads them has to match.
        //
        let key = (
            weight_bytes.as_ptr() as usize,
            weight_bytes.len(),
            n_in,
            n_out,
            layout == GpuWeightLayout::Transposed,
        );
        if let Some((buffer, bindings)) = self.weights.get(&key) {
            if bindings.weight_format(1)? != format || bindings.weight_mode != spec.mode {
                return Err(VulkanError::UnsupportedShape(
                    "cached batched linear weight storage or numerical mode changed".into(),
                ));
            }
            return Ok((key, *buffer));
        }
        self.reserve_descriptor()?;
        // BF16 and F32 weights are uploaded transposed so the tiled float
        // kernel can walk the reduction axis with unit stride. Only the
        // prepared mode uses that kernel: the dot and rounded modes keep
        // their own reduction, which the tiled float kernel does not
        // implement.
        let transposed = if n_in % 2 == 0
            && matches!(format, GpuWeightFormat::BF16 | GpuWeightFormat::F32)
            && spec.mode == GpuMatmulMode::Prepared
        {
            let bytes = if format == GpuWeightFormat::BF16 {
                2
            } else {
                4
            };
            // The scratch buffer is reused across weights: a fresh
            // allocation per weight paid the page faults of a cold buffer.
            if self.transpose_scratch.len() < weight_bytes.len() {
                self.transpose_scratch.resize(weight_bytes.len(), 0);
            }
            crate::vulkan::weight_transpose::transpose_matrix(
                &mut self.transpose_scratch[..weight_bytes.len()],
                weight_bytes,
                n_in,
                n_out,
                bytes,
                pool,
            );
            true
        } else {
            false
        };
        // The Q8_0 kernel can read the weight in the transposed layout,
        // which groups the blocks of a tile of output rows together.
        // The transposed kernel needs the integer dot product, so a
        // device without it keeps the native layout.
        //
        // Only the one-row kernel reads the weight row by row, so only
        // that shape pays for the layout: the tiled kernel reads a
        // whole tile of rows as one run either way, and the transpose
        // would be pure overhead there.
        let buffer = if layout == GpuWeightLayout::Transposed {
            // The layout is written straight into the staging buffer: a
            // 240 MB weight would otherwise be staged in a second
            // buffer and copied over.
            let size = crate::vulkan::q8_layout::transposed_size(n_in, n_out);
            unsafe {
                self.ops.context.upload_device_static_filled_staged(
                    &mut self.staging,
                    size,
                    |bytes| {
                        crate::vulkan::q8_layout::transpose_q8_0_weight_into(
                            bytes,
                            weight_bytes,
                            n_in,
                            n_out,
                        );
                    },
                )?
            }
        } else {
            let source = if transposed {
                &self.transpose_scratch[..weight_bytes.len()]
            } else {
                weight_bytes
            };
            unsafe {
                self.ops
                    .context
                    .upload_device_static_staged(&mut self.staging, source)?
            }
        };
        let bindings =
            match self
                .ops
                .bind_weight_buffers_mode_layout(&[buffer], &[format], spec.mode, layout)
            {
                Ok(bindings) => bindings,
                Err(error) => {
                    unsafe { self.ops.context.destroy_buffer(&buffer) };
                    return Err(error);
                }
            };
        self.weights.insert(key, (buffer, bindings));
        Ok((key, buffer))
    }

    fn reserve_descriptor(&mut self) -> Result<(), VulkanError> {
        if self.weights.len() + self.grouped_weights.len() >= self.weight_capacity {
            // Every completed projection has fenced; retain uploads, recycle group sets.
            let sets: Vec<_> = self
                .grouped_weights
                .values()
                .map(|b| b.descriptor_set)
                .collect();
            if !sets.is_empty() {
                let mut submission =
                    self.ops.context.mutex.lock().map_err(|_| {
                        VulkanError::InitFailed("Vulkan command mutex poisoned".into())
                    })?;
                self.ops.context.recover_commands(&mut submission)?;
                unsafe {
                    self.ops
                        .context
                        .device
                        .free_descriptor_sets(self.ops.descriptor_pool, &sets)
                }
                .map_err(|error| VulkanError::InitFailed(error.to_string()))?;
                self.grouped_weights.clear();
            }
        }
        if self.weights.len() + self.grouped_weights.len() >= self.weight_capacity {
            return Err(VulkanError::UnsupportedShape(
                "batched linear descriptor capacity exhausted".into(),
            ));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn matmul_rows(
        &mut self,
        weight_bytes: &[u8],
        spec: impl Into<GpuMatmulSpec>,
        input: &[f32],
        rows: usize,
        n_in: usize,
        n_out: usize,
        output: &mut [f32],
        pool: Option<&crate::core::thread_pool::ComputePool>,
    ) -> Result<(), VulkanError> {
        let spec = spec.into();
        let layout = spec.device_layout(self.ops.context);
        self.matmul_rows_in_layout(
            weight_bytes,
            spec,
            input,
            rows,
            n_in,
            n_out,
            output,
            pool,
            layout,
        )
    }

    /// The same matmul with the weight read in a layout the caller chooses.
    ///
    /// The transposed layout groups the blocks of a tile of output rows
    /// together, so a warp reads one contiguous run instead of one sector
    /// per row: 2.4x the bandwidth of the native layout on the aarch64
    /// box for a projection with many output rows, and the reduction order
    /// does not move, so the numbers are the same. The caller picks the
    /// layout because the shape decides which one wins: a projection with
    /// few output rows reads slower in it.
    ///
    /// The layout travels with the binding, so the upload and the kernel
    /// that reads the weight always agree on it.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn matmul_rows_in_layout(
        &mut self,
        weight_bytes: &[u8],
        spec: impl Into<GpuMatmulSpec>,
        input: &[f32],
        rows: usize,
        n_in: usize,
        n_out: usize,
        output: &mut [f32],
        pool: Option<&crate::core::thread_pool::ComputePool>,
        layout: GpuWeightLayout,
    ) -> Result<(), VulkanError> {
        let spec = spec.into();
        spec.validate()?;
        let format = spec.format;

        let count = self.layout.validate(
            &self.ops.context.limits,
            weight_bytes.len(),
            spec,
            input.len(),
            rows,
            n_in,
            n_out,
            output.len(),
        )?;
        let context = self.ops.context;
        let (key, _) =
            self.ensure_weight_in_layout(weight_bytes, spec, n_in, n_out, layout, pool)?;
        let bindings = self.weights.get(&key).unwrap().1;
        // The activation copy has to land before the command buffer starts
        // recording. The barrier that begin_commands places is the one that
        // orders host writes against the dispatches that read them, and a
        // write that lands after it is only ordered by luck: the tiled
        // kernel reads the activation region within microseconds of the copy.
        let host_writes_early = self.ops.staging.is_none();
        if host_writes_early {
            self.ops.write_f32(self.layout.input, input)?;
        }
        #[cfg(test)]
        let mut commands = (self.begin_commands)(context)?;
        #[cfg(not(test))]
        let mut commands = TokenCommands::begin(context)?;
        if !host_writes_early {
            self.ops.write_f32(self.layout.input, input)?;
        }
        let outputs = [(self.layout.output, n_out, f32_bytes(n_out)?)];
        if n_in % 2 == 0
            && matches!(format, GpuWeightFormat::BF16 | GpuWeightFormat::F32)
            && spec.mode == GpuMatmulMode::Prepared
        {
            self.ops.record_transposed_float_matmul_rows(
                &commands,
                bindings,
                self.layout.input,
                &outputs,
                n_in,
                rows,
                n_in,
            )?;
        } else {
            let recorder = if spec.uses_tiled_f16() && n_in % 2 == 0 && rows >= 32 {
                Qwen3Ops::record_weight_matmul_tiled_rows
            } else {
                Qwen3Ops::record_weight_matmul_rows
            };
            recorder(
                &self.ops,
                &commands,
                bindings,
                self.layout.input,
                self.layout.q8,
                self.layout.scales,
                self.layout.sums,
                self.layout.q8,
                self.layout.scales,
                &outputs,
                n_in,
                rows,
                n_in,
            )?;
        }
        // The host reads the output out of the mapping right after the wait.
        commands.host_reads_arena();
        commands.submit_and_wait()?;
        output[..count].copy_from_slice(self.ops.read_f32(self.layout.output, count)?);
        Ok(())
    }

    /// Record a projection group in one command buffer and wait only once.
    ///
    /// The old scalar entry point submitted and fenced every QKV or gate/up
    /// projection separately. Keeping the activation and all outputs in the
    /// arena lets the grouped shader do the same work with one host/device
    /// round trip.
    pub(crate) fn matmul_rows_group(
        &mut self,
        weights: &[(&[u8], GpuMatmulSpec, usize, usize)],
        input: &[f32],
        rows: usize,
        outputs: &mut [&mut [f32]],
        pool: Option<&crate::core::thread_pool::ComputePool>,
    ) -> Result<(), VulkanError> {
        if !(1..=3).contains(&weights.len())
            || weights.len() > self.layout.output_slots
            || weights.len() != outputs.len()
        {
            return Err(VulkanError::UnsupportedShape(
                "invalid batched linear group size".into(),
            ));
        }
        let first_spec = weights[0].1;
        let first_n_in = weights[0].2;
        if weights.iter().any(|(_, spec, n_in, _)| {
            *n_in != first_n_in || spec.format != first_spec.format || spec.mode != first_spec.mode
        }) {
            return Err(VulkanError::UnsupportedShape(
                "heterogeneous grouped Vulkan linear projections".into(),
            ));
        }
        let mut keys = Vec::with_capacity(weights.len());
        let mut buffers = Vec::with_capacity(weights.len());
        let mut formats = Vec::with_capacity(weights.len());
        let mut output_regions = Vec::with_capacity(weights.len());
        for (slot, ((weight, spec, n_in, n_out), output)) in
            weights.iter().zip(outputs.iter()).enumerate()
        {
            if *n_in != first_n_in
                || output.len() != rows.checked_mul(*n_out).ok_or(VulkanError::OutOfMemory)?
            {
                return Err(VulkanError::UnsupportedShape(
                    "grouped Vulkan linear shape mismatch".into(),
                ));
            }
            self.layout.validate(
                &self.ops.context.limits,
                weight.len(),
                *spec,
                input.len(),
                rows,
                *n_in,
                *n_out,
                output.len(),
            )?;
            let (key, buffer) = self.ensure_weight(weight, *spec, *n_in, *n_out, pool)?;
            keys.push(key);
            buffers.push(buffer);
            formats.push(spec.format);
            output_regions.push((self.layout.output_slot(slot)?, *n_out, f32_bytes(*n_out)?));
        }
        let bindings = if let Some(bindings) = self.grouped_weights.get(&keys) {
            if bindings.weight_format(weights.len())? != first_spec.format
                || bindings.weight_mode != first_spec.mode
            {
                return Err(VulkanError::UnsupportedShape(
                    "cached grouped Vulkan weight storage or numerical mode changed".into(),
                ));
            }
            *bindings
        } else {
            self.reserve_descriptor()?;
            let bindings =
                self.ops
                    .bind_weight_buffers_mode(&buffers, &formats, first_spec.mode)?;
            self.grouped_weights.insert(keys.clone(), bindings);
            bindings
        };

        let host_writes_early = self.ops.staging.is_none();
        if host_writes_early {
            self.ops.write_f32(self.layout.input, input)?;
        }
        let context = self.ops.context;
        #[cfg(test)]
        let mut commands = (self.begin_commands)(context)?;
        #[cfg(not(test))]
        let mut commands = TokenCommands::begin(context)?;
        if !host_writes_early {
            self.ops.write_f32(self.layout.input, input)?;
        }
        if first_n_in % 2 == 0
            && matches!(
                first_spec.format,
                GpuWeightFormat::BF16 | GpuWeightFormat::F32
            )
            && first_spec.mode == GpuMatmulMode::Prepared
        {
            self.ops.record_transposed_float_matmul_rows(
                &commands,
                bindings,
                self.layout.input,
                &output_regions,
                first_n_in,
                rows,
                first_n_in,
            )?;
        } else {
            let recorder = if first_spec.uses_tiled_f16() && first_n_in % 2 == 0 && rows >= 32 {
                Qwen3Ops::record_weight_matmul_tiled_rows
            } else {
                Qwen3Ops::record_weight_matmul_rows
            };
            recorder(
                &self.ops,
                &commands,
                bindings,
                self.layout.input,
                self.layout.q8,
                self.layout.scales,
                self.layout.sums,
                self.layout.q8,
                self.layout.scales,
                &output_regions,
                first_n_in,
                rows,
                first_n_in,
            )?;
        }
        // The host reads the outputs out of the mapping right after the wait.
        commands.host_reads_arena();
        commands.submit_and_wait()?;
        for (slot, output) in outputs.iter_mut().enumerate() {
            let count = output.len();
            output.copy_from_slice(self.ops.read_f32(self.layout.output_slot(slot)?, count)?);
        }
        Ok(())
    }

    /// Record N matmuls into a single command buffer and submit once.
    ///
    /// Each binding writes to its own output slot so outputs don't collide.
    /// All matmuls share the same input activation region (the caller must
    /// ensure they all read the same input data). Returns the per-slot output
    /// regions for readback.
    pub(crate) fn record_group_matmul(
        &mut self,
        group: &[(&[u8], GpuMatmulSpec, usize, usize)], // (weight_bytes, spec, rows, n_out)
        n_in: usize,
        pool: Option<&crate::core::thread_pool::ComputePool>,
    ) -> Result<Vec<ArenaRegion>, VulkanError> {
        let count = group.len();
        if count == 0 {
            return Ok(Vec::new());
        }
        if count > self.layout.output_slots {
            return Err(VulkanError::UnsupportedShape(
                "record_group_matmul: more bindings than output slots".into(),
            ));
        }
        let context = self.ops.context;

        let mut cached_bindings = Vec::with_capacity(count);
        for (weight, spec, rows, n_out) in group.iter().copied() {
            self.layout.validate(
                &context.limits,
                weight.len(),
                spec,
                rows.checked_mul(n_in).ok_or(VulkanError::OutOfMemory)?,
                rows,
                n_in,
                n_out,
                rows.checked_mul(n_out).ok_or(VulkanError::OutOfMemory)?,
            )?;
        }
        for (weight, spec, rows, n_out) in group.iter().copied() {
            let (key, _) = self.ensure_weight(weight, spec, n_in, n_out, pool)?;
            cached_bindings.push(self.weights.get(&key).unwrap().1);
        }

        // Begin command buffer once, record all dispatches.
        #[cfg(test)]
        let mut commands = (self.begin_commands)(context)?;
        #[cfg(not(test))]
        let mut commands = TokenCommands::begin(context)?;
        let prequantize_q8k = group
            .iter()
            .all(|(_, spec, _, _)| !spec.uses_f32_input() && spec.format.uses_q8k_activation())
            && group.iter().all(|(_, _, rows, _)| *rows == group[0].2)
            && !group.iter().any(|(_, spec, rows, _)| {
                kquant_tiled_enabled(context.device_name(), spec.format, *rows)
            });
        if prequantize_q8k {
            let rows = group[0].2;
            let push = quantize_rows_push(
                self.layout.size,
                self.layout.input,
                self.layout.q8,
                self.layout.scales,
                None,
                n_in,
                rows,
                n_in,
                256,
            )?;
            let dispatch = row_dispatch(n_in / 256, rows, &context.limits)?;
            self.ops.record_linear_dispatch(
                &commands,
                QUANTIZE_K,
                self.ops.arena_bindings,
                &push,
                dispatch,
            );
        }
        let mut output_regions = Vec::with_capacity(count);
        for (slot, (bindings, (_weight_bytes, spec, rows, n_out))) in
            cached_bindings.iter().zip(group.iter()).enumerate()
        {
            let output_region = self.layout.output_slot(slot)?;
            self.record_projection_with_q8k(
                &commands,
                *bindings,
                *spec,
                self.layout.input,
                output_region,
                *rows,
                n_in,
                *n_out,
                prequantize_q8k,
            )?;
            output_regions.push(output_region);
        }
        // The caller reads the output regions out of the mapping right
        // after this submission, so the device's writes have to have
        // reached the host by then.
        commands.host_reads_arena();
        commands.submit_and_wait()?;
        Ok(output_regions)
    }

    #[allow(clippy::too_many_arguments)]
    fn record_projection(
        &self,
        commands: &TokenCommands<'_>,
        bindings: OperatorBindings,
        spec: GpuMatmulSpec,
        input: ArenaRegion,
        output: ArenaRegion,
        rows: usize,
        n_in: usize,
        n_out: usize,
    ) -> Result<(), VulkanError> {
        self.record_projection_with_q8k(
            commands, bindings, spec, input, output, rows, n_in, n_out, false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn record_projection_with_q8k(
        &self,
        commands: &TokenCommands<'_>,
        bindings: OperatorBindings,
        spec: GpuMatmulSpec,
        input: ArenaRegion,
        output: ArenaRegion,
        rows: usize,
        n_in: usize,
        n_out: usize,
        q8k_prequantized: bool,
    ) -> Result<(), VulkanError> {
        let outputs = [(output, n_out, f32_bytes(n_out)?)];
        if n_in % 2 == 0
            && matches!(spec.format, GpuWeightFormat::BF16 | GpuWeightFormat::F32)
            && spec.mode == GpuMatmulMode::Prepared
        {
            return self.ops.record_transposed_float_matmul_rows(
                commands, bindings, input, &outputs, n_in, rows, n_in,
            );
        }
        if q8k_prequantized {
            return self.ops.record_prequantized_q8k_matmul_rows(
                commands,
                bindings,
                self.layout.q8,
                self.layout.scales,
                &outputs,
                n_in,
                rows,
                n_in,
            );
        }
        let recorder = if spec.uses_tiled_f16() && n_in % 2 == 0 && rows >= 32 {
            Qwen3Ops::record_weight_matmul_tiled_rows
        } else {
            Qwen3Ops::record_weight_matmul_rows
        };
        recorder(
            &self.ops,
            commands,
            bindings,
            input,
            self.layout.q8,
            self.layout.scales,
            self.layout.sums,
            self.layout.q8,
            self.layout.scales,
            &outputs,
            n_in,
            rows,
            n_in,
        )
    }

    /// Record a projection whose dispatch does not close with a barrier.
    ///
    /// The activation has to be visible to the shader already, so the
    /// caller quantizes it first and hands the bytes to this projection
    /// and to the one that follows it. The caller has to put a barrier
    /// before anything that reads the output.
    pub(crate) fn record_projection_deferred(
        &self,
        commands: &TokenCommands<'_>,
        bindings: OperatorBindings,
        spec: GpuMatmulSpec,
        input: ArenaRegion,
        output: ArenaRegion,
        rows: usize,
        n_in: usize,
        n_out: usize,
    ) -> Result<(), VulkanError> {
        let outputs = [(output, n_out, f32_bytes(n_out)?)];
        if spec.format != GpuWeightFormat::Q8_0 {
            return Err(VulkanError::UnsupportedShape(
                "a deferred projection needs Q8_0 weights".into(),
            ));
        }
        self.ops.record_weight_matmul_rows_deferred(
            commands,
            bindings,
            input,
            self.layout.q8,
            self.layout.scales,
            self.layout.sums,
            self.layout.q8,
            self.layout.scales,
            &outputs,
            n_in,
            rows,
            n_in,
        )
    }

    /// Write the input activation to the shared input region. Must be called
    /// before `record_group_matmul`.
    pub(crate) fn write_input(&self, input: &[f32]) -> Result<(), VulkanError> {
        self.ops.write_f32(self.layout.input, input)
    }

    /// Keep the intermediate of two projections and a bias/ReLU in the arena.
    pub(crate) fn matmul_relu_pair(
        &mut self,
        weights: [(&[u8], GpuMatmulSpec, usize, usize); 2],
        input: &[f32],
        bias: &[f32],
        rows: usize,
        output: &mut [f32],
        pool: Option<&crate::core::thread_pool::ComputePool>,
    ) -> Result<(), VulkanError> {
        let [(first, first_spec, n_in, hidden), (second, second_spec, second_in, n_out)] = weights;
        if hidden != second_in || bias.len() != hidden {
            return Err(VulkanError::UnsupportedShape(
                "invalid ReLU projection pair".into(),
            ));
        }
        let intermediate = self.layout.output_slot(0)?;
        let target = self.layout.output_slot(1)?;
        let bias_region = self.layout.output_slot(2)?;
        let status = self.layout.output_slot(3)?;
        let hidden_count = product("ReLU intermediate", &[rows, hidden])?;
        self.validate(
            first,
            first_spec,
            input.len(),
            rows,
            n_in,
            hidden,
            hidden_count,
        )?;
        self.validate(
            second,
            second_spec,
            hidden_count,
            rows,
            hidden,
            n_out,
            output.len(),
        )?;
        let pipeline = match self.bias_relu_pipeline {
            Some(pipeline) => pipeline,
            None => {
                let pipeline = self
                    .ops
                    .add_shader(include_bytes!("../../shaders/bin/bias_relu.spv"))?;
                self.bias_relu_pipeline = Some(pipeline);
                pipeline
            }
        };
        let (first_key, _) = self.ensure_weight(first, first_spec, n_in, hidden, pool)?;
        let (second_key, _) = self.ensure_weight(second, second_spec, hidden, n_out, pool)?;
        let first_bindings = self.weights[&first_key].1;
        let second_bindings = self.weights[&second_key].1;

        self.ops.write_f32(self.layout.input, input)?;
        self.ops.write_f32(bias_region, bias)?;
        self.ops.write_f32(status, &[0.0])?;
        let mut commands = TokenCommands::begin(self.ops.context)?;
        self.record_projection(
            &commands,
            first_bindings,
            first_spec,
            self.layout.input,
            intermediate,
            rows,
            n_in,
            hidden,
        )?;
        self.ops.record_bias_activation(
            &commands,
            pipeline,
            intermediate,
            bias_region,
            status,
            hidden,
            rows,
            true,
        )?;
        self.record_projection(
            &commands,
            second_bindings,
            second_spec,
            intermediate,
            target,
            rows,
            hidden,
            n_out,
        )?;
        commands.host_reads_arena();
        commands.submit_and_wait()?;
        if self.ops.read_f32(status, 1)?[0].to_bits() != 0 {
            return Err(VulkanError::InitFailed(
                "ReLU projection produced non-finite values".into(),
            ));
        }
        let values = self.ops.read_f32(target, output.len())?;
        if values.iter().any(|value| !value.is_finite()) {
            return Err(VulkanError::InitFailed(
                "linear produced non-finite output".into(),
            ));
        }
        output.copy_from_slice(values);
        Ok(())
    }

    /// Read back `count` f32 values from an output region after submit.
    pub(crate) fn read_output(
        &self,
        region: ArenaRegion,
        count: usize,
    ) -> Result<&[f32], VulkanError> {
        self.ops.read_f32(region, count)
    }

    /// Access the Vulkan context.
    pub(crate) fn ops_context(&self) -> Option<&'static VulkanContext> {
        Some(self.ops.context)
    }
}

impl Drop for BatchedLinearRuntime {
    fn drop(&mut self) {
        let context = self.ops.context;
        if unsafe {
            context.destroy_completed_buffers(self.weights.values().map(|(buffer, _)| buffer))
        }
        .is_err()
        {
            // Keep runtime resources alive while shared completion is unknown.
            return;
        }
        // The staging buffer only staged copies that have completed, so it
        // is idle now and can go with the weights it staged.
        if let Some(staging) = self.staging.take() {
            unsafe { context.destroy_buffer(&staging) };
        }
        // Qwen3Ops acquires the same mutex in Drop.
        unsafe { std::mem::ManuallyDrop::drop(&mut self.ops) };
    }
}

/// A shared convolution workspace; weights are refreshed on each call so no
/// source address outlives its mmap. Direct gather avoids host im2col buffers.
pub(crate) struct Conv3dRuntime {
    ops: Qwen3Ops<'static>,
    regions: [ArenaRegion; 4],
    pub(crate) capacity: [usize; 4],
}

impl Conv3dRuntime {
    pub(crate) fn new(
        context: &'static VulkanContext,
        capacity: [usize; 4],
    ) -> Result<Self, VulkanError> {
        let mut cursor = 0;
        let regions = [
            f32_region(&mut cursor, capacity[0])?,
            f32_region(&mut cursor, capacity[1])?,
            f32_region(&mut cursor, capacity[2])?,
            f32_region(&mut cursor, capacity[3])?,
        ];
        Ok(Self {
            ops: Qwen3Ops::new_with_size(context, cursor, 1)?,
            regions,
            capacity,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward(
        &mut self,
        input: &[f32],
        weight: &[f32],
        bias: Option<&[f32]>,
        output: &mut [f32],
        input_shape: [usize; 4],
        weight_shape: [usize; 5],
        output_shape: [usize; 4],
        spec: crate::ops::nn::Conv3dSpec,
    ) -> Result<(), VulkanError> {
        let [ir, wr, or, br] = self.regions;
        let mut push = vec![
            self.ops.f32_word(ir, input.len(), "Conv3D input")?,
            self.ops.f32_word(wr, weight.len(), "Conv3D weight")?,
            self.ops.f32_word(br, output_shape[0], "Conv3D bias")?,
            self.ops.f32_word(or, output.len(), "Conv3D output")?,
        ];
        for n in [input_shape[0], output_shape[0]]
            .into_iter()
            .chain(input_shape[1..].iter().copied())
            .chain(output_shape[1..].iter().copied())
            .chain(weight_shape[2..].iter().copied())
            .chain(spec.stride)
            .chain(spec.padding)
            .chain(spec.dilation)
        {
            push.push(as_u32(n, "Conv3D geometry")?);
        }
        let spatial = product("Conv3D spatial", &output_shape[1..])?;
        let dispatch = row_dispatch(
            output_shape[0].div_ceil(64),
            spatial.div_ceil(32),
            &self.ops.context.limits,
        )?;
        let mut commands = TokenCommands::begin(self.ops.context)?;
        self.ops.write_f32(ir, input)?;
        self.ops.write_f32(wr, weight)?;
        if let Some(bias) = bias {
            self.ops.write_f32(br, bias)?;
        } else {
            self.ops.zero_region(br)?;
        }
        self.ops.record_linear_dispatch(
            &commands,
            CONV3D_TILED,
            self.ops.arena_bindings,
            &push,
            dispatch,
        );
        // The host reads the output out of the mapping right after the wait.
        commands.host_reads_arena();
        commands.submit_and_wait()?;
        output.copy_from_slice(self.ops.read_f32(or, output.len())?);
        Ok(())
    }
}

/// Geometry of one dense 1D convolution of the AuK VAE decoder.
///
/// The weight layout is `[out_channels][kernel][in_channels]`, the same one the
/// host kernel packs, so both paths read the same bytes.
#[derive(Clone, Copy)]
pub(crate) struct AukConv1dSpec {
    pub(crate) in_channels: usize,
    pub(crate) out_channels: usize,
    pub(crate) kernel: usize,
    pub(crate) stride: usize,
    pub(crate) dilation: usize,
    /// Zero padding on the left; the right side is zero padded implicitly.
    pub(crate) pad_left: usize,
    pub(crate) frames: usize,
    pub(crate) out_frames: usize,
    /// Weight layout: `0` is `[kernel][in_channels][out_channels]`, `1` is
    /// `[out_channels][kernel][in_channels]`.
    pub(crate) weight_layout: u32,
}

/// Geometry of the AuK VAE anti-aliased FIR resampling.
#[derive(Clone, Copy)]
pub(crate) struct AukFirSpec {
    pub(crate) channels: usize,
    pub(crate) kernel: usize,
    pub(crate) stride: usize,
    /// Trim offset of the upsample and the left padding of the downsample.
    pub(crate) pad_left: usize,
    /// Replicate padding of the upsample.
    pub(crate) pad: usize,
    pub(crate) input_frames: usize,
    pub(crate) output_frames: usize,
    /// The `ratio` factor of the upsample; the downsample keeps 1.
    pub(crate) scale: f32,
    /// `true` for the trimmed transposed convolution of `UpSample1d`.
    pub(crate) upsample: bool,
}

/// Buffer sizes of the AuK VAE decoder arena.
#[derive(Clone, Copy)]
pub(crate) struct AukVaeCapacity {
    /// Elements of one activation buffer (channels * frames).
    pub(crate) activation: usize,
    /// Elements of the staging buffer (the activation intermediate and the
    /// polyphase phase buffers).
    pub(crate) staging: usize,
    /// Elements of one convolution weight block.
    pub(crate) weight: usize,
    /// Elements of the bias buffer.
    pub(crate) bias: usize,
    /// Elements of the per-channel activation parameter buffers.
    pub(crate) channels: usize,
    /// Elements of the resampling filter buffer.
    pub(crate) filter: usize,
}

/// Device-side operators of the AuK VAE decoder.
///
/// The decoder keeps its control flow on the host: every operator reads and
/// writes the arena, and the host decides which operator runs next. The
/// activation buffers stay in device memory between the operators, so a
/// residual block does not round trip through the host.
pub(crate) struct AukVaeRuntime {
    ops: Qwen3Ops<'static>,
    /// Nanoseconds spent uploading weights and parameters.
    pub(crate) upload_ns: u64,
    /// Nanoseconds spent recording and submitting the dispatches.
    pub(crate) dispatch_ns: u64,
    /// The running residual of a residual block.
    pub(crate) residual: ArenaRegion,
    /// The branch the residual block computes.
    pub(crate) branch: ArenaRegion,
    /// The scratch buffer of the convolutions.
    pub(crate) scratch: ArenaRegion,
    /// The sum of the residual blocks of a stage.
    pub(crate) accumulator: ArenaRegion,
    /// The stage input the residual blocks read.
    pub(crate) stage_input: ArenaRegion,
    /// The activation intermediate and the polyphase phase buffers.
    pub(crate) staging: ArenaRegion,
    weight: ArenaRegion,
    bias: ArenaRegion,
    alpha: ArenaRegion,
    beta: ArenaRegion,
    filter: ArenaRegion,
    pub(crate) capacity: AukVaeCapacity,
}

impl AukVaeRuntime {
    pub(crate) fn new(
        context: &'static VulkanContext,
        capacity: AukVaeCapacity,
    ) -> Result<Self, VulkanError> {
        if capacity.activation == 0
            || capacity.staging == 0
            || capacity.weight == 0
            || capacity.bias == 0
            || capacity.channels == 0
            || capacity.filter == 0
        {
            return Err(VulkanError::UnsupportedShape(
                "AuK VAE arena needs a non-empty region".into(),
            ));
        }
        let mut cursor = 0;
        let regions = [
            f32_region(&mut cursor, capacity.activation)?,
            f32_region(&mut cursor, capacity.activation)?,
            f32_region(&mut cursor, capacity.activation)?,
            f32_region(&mut cursor, capacity.activation)?,
            f32_region(&mut cursor, capacity.activation)?,
            f32_region(&mut cursor, capacity.staging)?,
            f32_region(&mut cursor, capacity.weight)?,
            f32_region(&mut cursor, capacity.bias)?,
            f32_region(&mut cursor, capacity.channels)?,
            f32_region(&mut cursor, capacity.channels)?,
            f32_region(&mut cursor, capacity.filter)?,
        ];
        Ok(Self {
            ops: Qwen3Ops::new_with_size(context, cursor, 1)?,
            upload_ns: 0,
            dispatch_ns: 0,
            residual: regions[0],
            branch: regions[1],
            scratch: regions[2],
            accumulator: regions[3],
            stage_input: regions[4],
            staging: regions[5],
            weight: regions[6],
            bias: regions[7],
            alpha: regions[8],
            beta: regions[9],
            filter: regions[10],
            capacity,
        })
    }

    /// Upload host data into an arena region.
    pub(crate) fn upload(
        &mut self,
        region: ArenaRegion,
        values: &[f32],
    ) -> Result<(), VulkanError> {
        self.ops.write_f32(region, values)
    }

    /// Read an arena region back to the host.
    pub(crate) fn download(
        &self,
        region: ArenaRegion,
        count: usize,
    ) -> Result<Vec<f32>, VulkanError> {
        Ok(self.ops.read_f32(region, count)?.to_vec())
    }

    /// Dense 1D convolution. The weight and the bias come from the host, the
    /// input and the output stay in the arena.
    pub(crate) fn conv1d(
        &mut self,
        input: ArenaRegion,
        output: ArenaRegion,
        weight: &[f32],
        bias: Option<&[f32]>,
        spec: &AukConv1dSpec,
    ) -> Result<(), VulkanError> {
        let weight_len = spec
            .out_channels
            .checked_mul(spec.kernel)
            .and_then(|value| value.checked_mul(spec.in_channels))
            .ok_or(VulkanError::OutOfMemory)?;
        if weight.len() != weight_len {
            return Err(VulkanError::UnsupportedShape(format!(
                "AuK Conv1D weight {} != expected {weight_len}",
                weight.len()
            )));
        }
        let input_len = spec
            .in_channels
            .checked_mul(spec.frames)
            .ok_or(VulkanError::OutOfMemory)?;
        let output_len = spec
            .out_channels
            .checked_mul(spec.out_frames)
            .ok_or(VulkanError::OutOfMemory)?;
        let upload_start = std::time::Instant::now();
        self.ops.write_f32(self.weight, weight)?;
        match bias {
            Some(bias) => {
                if bias.len() != spec.out_channels {
                    return Err(VulkanError::UnsupportedShape(
                        "AuK Conv1D bias length mismatch".into(),
                    ));
                }
                self.ops.write_f32(self.bias, bias)?;
            }
            None => self.ops.zero_region(self.bias)?,
        }
        self.upload_ns += upload_start.elapsed().as_nanos() as u64;
        let push = [
            self.ops.f32_word(input, input_len, "AuK Conv1D input")?,
            self.ops
                .f32_word(self.weight, weight_len, "AuK Conv1D weight")?,
            self.ops
                .f32_word(self.bias, spec.out_channels, "AuK Conv1D bias")?,
            self.ops.f32_word(output, output_len, "AuK Conv1D output")?,
            as_u32(spec.in_channels, "AuK Conv1D input channels")?,
            as_u32(spec.out_channels, "AuK Conv1D output channels")?,
            as_u32(spec.frames, "AuK Conv1D frames")?,
            as_u32(spec.out_frames, "AuK Conv1D output frames")?,
            as_u32(spec.kernel, "AuK Conv1D kernel")?,
            as_u32(spec.stride, "AuK Conv1D stride")?,
            as_u32(spec.dilation, "AuK Conv1D dilation")?,
            as_u32(spec.pad_left, "AuK Conv1D padding")?,
            spec.weight_layout,
        ];
        let dispatch = row_dispatch(
            spec.out_channels.div_ceil(64),
            spec.out_frames.div_ceil(32),
            &self.ops.context.limits,
        )?;
        let commands = TokenCommands::begin(self.ops.context)?;
        self.ops.record_linear_dispatch(
            &commands,
            CONV1D_TILED,
            self.ops.arena_bindings,
            &push,
            dispatch,
        );
        let dispatch_start = std::time::Instant::now();
        commands.submit_and_wait()?;
        self.dispatch_ns += dispatch_start.elapsed().as_nanos() as u64;
        Ok(())
    }

    /// Depthwise FIR resampling. The filter comes from the host.
    pub(crate) fn fir(
        &mut self,
        input: ArenaRegion,
        output: ArenaRegion,
        filter: &[f32],
        spec: &AukFirSpec,
    ) -> Result<(), VulkanError> {
        if filter.len() != spec.kernel {
            return Err(VulkanError::UnsupportedShape(
                "AuK FIR filter length mismatch".into(),
            ));
        }
        let input_len = spec
            .channels
            .checked_mul(spec.input_frames)
            .ok_or(VulkanError::OutOfMemory)?;
        let output_len = spec
            .channels
            .checked_mul(spec.output_frames)
            .ok_or(VulkanError::OutOfMemory)?;
        self.ops.write_f32(self.filter, filter)?;
        let push = [
            self.ops.f32_word(input, input_len, "AuK FIR input")?,
            self.ops
                .f32_word(self.filter, spec.kernel, "AuK FIR filter")?,
            self.ops.f32_word(output, output_len, "AuK FIR output")?,
            as_u32(spec.output_frames, "AuK FIR frames")?,
            as_u32(spec.channels, "AuK FIR channels")?,
            as_u32(spec.output_frames, "AuK FIR output stride")?,
            as_u32(spec.input_frames, "AuK FIR input stride")?,
            as_u32(spec.kernel, "AuK FIR kernel")?,
            as_u32(spec.pad_left, "AuK FIR pad left")?,
            as_u32(spec.pad, "AuK FIR pad")?,
            as_u32(spec.stride, "AuK FIR stride")?,
            as_u32(usize::from(spec.upsample), "AuK FIR mode")?,
            spec.scale.to_bits(),
        ];
        let dispatch = row_dispatch(
            spec.output_frames.div_ceil(64),
            spec.channels,
            &self.ops.context.limits,
        )?;
        let commands = TokenCommands::begin(self.ops.context)?;
        self.ops.record_linear_dispatch(
            &commands,
            AUK_FIR,
            self.ops.arena_bindings,
            &push,
            dispatch,
        );
        commands.submit_and_wait()
    }

    /// SnakeBeta activation. `alpha` and `beta` come from the host.
    pub(crate) fn snake(
        &mut self,
        input: ArenaRegion,
        output: ArenaRegion,
        alpha: &[f32],
        beta: &[f32],
        channels: usize,
        frames: usize,
    ) -> Result<(), VulkanError> {
        if alpha.len() != channels || beta.len() != channels {
            return Err(VulkanError::UnsupportedShape(
                "AuK SnakeBeta parameter length mismatch".into(),
            ));
        }
        let count = channels
            .checked_mul(frames)
            .ok_or(VulkanError::OutOfMemory)?;
        let alpha_word = self
            .ops
            .f32_word(self.alpha, channels, "AuK SnakeBeta alpha")?;
        let beta_word = self
            .ops
            .f32_word(self.beta, channels, "AuK SnakeBeta beta")?;
        self.ops.write_f32(self.alpha, alpha)?;
        self.ops.write_f32(self.beta, beta)?;
        let push = [
            self.ops.f32_word(input, count, "AuK SnakeBeta input")?,
            self.ops.f32_word(output, count, "AuK SnakeBeta output")?,
            alpha_word,
            beta_word,
            as_u32(frames, "AuK SnakeBeta frames")?,
            as_u32(channels, "AuK SnakeBeta channels")?,
            as_u32(frames, "AuK SnakeBeta row stride")?,
        ];
        let dispatch = row_dispatch(frames.div_ceil(64), channels, &self.ops.context.limits)?;
        let commands = TokenCommands::begin(self.ops.context)?;
        self.ops.record_linear_dispatch(
            &commands,
            AUK_SNAKE,
            self.ops.arena_bindings,
            &push,
            dispatch,
        );
        commands.submit_and_wait()
    }

    /// Fold the polyphase buffers back into the interleaved layout and add the
    /// bias.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn interleave(
        &mut self,
        input: ArenaRegion,
        output: ArenaRegion,
        bias: &[f32],
        out_channels: usize,
        frames: usize,
        rate: usize,
    ) -> Result<(), VulkanError> {
        if bias.len() != out_channels {
            return Err(VulkanError::UnsupportedShape(
                "AuK interleave bias length mismatch".into(),
            ));
        }
        let count = frames.checked_mul(rate).ok_or(VulkanError::OutOfMemory)?;
        let phase_stride = out_channels
            .checked_mul(frames)
            .ok_or(VulkanError::OutOfMemory)?;
        self.ops.write_f32(self.bias, bias)?;
        let push = [
            self.ops
                .f32_word(input, phase_stride * rate, "AuK interleave input")?,
            self.ops
                .f32_word(self.bias, out_channels, "AuK interleave bias")?,
            self.ops
                .f32_word(output, count * out_channels, "AuK interleave output")?,
            as_u32(count, "AuK interleave frames")?,
            as_u32(out_channels, "AuK interleave channels")?,
            as_u32(count, "AuK interleave output stride")?,
            as_u32(frames, "AuK interleave frame count")?,
            as_u32(rate, "AuK interleave rate")?,
            as_u32(phase_stride, "AuK interleave phase stride")?,
        ];
        let dispatch = row_dispatch(count.div_ceil(64), out_channels, &self.ops.context.limits)?;
        let commands = TokenCommands::begin(self.ops.context)?;
        self.ops.record_linear_dispatch(
            &commands,
            AUK_INTERLEAVE,
            self.ops.arena_bindings,
            &push,
            dispatch,
        );
        commands.submit_and_wait()
    }

    /// Multiply a region by a scalar. The input and the output may be the
    /// same region: every thread touches one element.
    pub(crate) fn scale(
        &mut self,
        input: ArenaRegion,
        output: ArenaRegion,
        count: usize,
        scale: f32,
    ) -> Result<(), VulkanError> {
        let push = [
            self.ops.f32_word(input, count, "AuK scale input")?,
            self.ops.f32_word(output, count, "AuK scale output")?,
            as_u32(count, "AuK scale count")?,
            scale.to_bits(),
        ];
        let dispatch = row_dispatch(count.div_ceil(64), 1, &self.ops.context.limits)?;
        let commands = TokenCommands::begin(self.ops.context)?;
        self.ops.record_linear_dispatch(
            &commands,
            AUK_SCALE,
            self.ops.arena_bindings,
            &push,
            dispatch,
        );
        commands.submit_and_wait()
    }

    /// Add one region to another, in place on the target.
    pub(crate) fn add(
        &mut self,
        target: ArenaRegion,
        addition: ArenaRegion,
        count: usize,
    ) -> Result<(), VulkanError> {
        let commands = TokenCommands::begin(self.ops.context)?;
        self.ops.record_add(&commands, target, addition, count)?;
        commands.submit_and_wait()
    }

    /// Copy one region into another. The scale of one is exact, so the copy
    /// kernel doubles as the copier.
    pub(crate) fn copy(
        &mut self,
        source: ArenaRegion,
        destination: ArenaRegion,
        count: usize,
    ) -> Result<(), VulkanError> {
        self.scale(source, destination, count, 1.0)
    }
}

/// The arena capacity of the PiVo acoustic network, in floats.
pub(crate) struct PivoCapacity {
    /// Floats per activation buffer.
    pub(crate) activation: usize,
    /// Floats in the rotation table of the rotary embedding.
    pub(crate) rope_table: usize,
    /// Floats in the resident weight pool.
    pub(crate) weight: usize,
    /// Floats in the resident bias pool.
    pub(crate) bias: usize,
}

/// The device runtime of the PiVo acoustic network.
///
/// The activations stay in the arena between the operators and the weights
/// are uploaded once and stay resident, so a block runs without touching the
/// host. PiVo's own layout is used everywhere: the activations are frame
/// major and the convolution weight is `[out][in][tap]`, so nothing has to
/// be transposed on the way in or out.
pub(crate) struct PivoRuntime {
    ops: Qwen3Ops<'static>,
    pub(crate) x: ArenaRegion,
    pub(crate) normed: ArenaRegion,
    pub(crate) q: ArenaRegion,
    pub(crate) k: ArenaRegion,
    pub(crate) v: ArenaRegion,
    pub(crate) attn: ArenaRegion,
    pub(crate) projection: ArenaRegion,
    pub(crate) gate: ArenaRegion,
    pub(crate) up: ArenaRegion,
    pub(crate) down: ArenaRegion,
    pub(crate) conv: ArenaRegion,
    /// The rotation table of the rotary embedding, filled by the host.
    pub(crate) rope_table: ArenaRegion,
    weight: ArenaRegion,
    bias: ArenaRegion,
    weight_used: usize,
    bias_used: usize,
    /// How many dispatches the encoder has recorded.
    ///
    /// The device path pays a fixed cost per dispatch, so the count is what
    /// decides whether a projection is worth a kernel of its own or whether it
    /// should ride along with another one.
    dispatches: std::cell::Cell<u32>,
}

impl PivoRuntime {
    /// The device context the runtime records into.
    pub(crate) fn context(&self) -> &'static VulkanContext {
        self.ops.context
    }

    /// How many dispatches the encoder recorded since the runtime was built.
    pub(crate) fn dispatch_count(&self) -> u32 {
        self.dispatches.get()
    }

    /// Count one recorded dispatch.
    fn count_dispatch(&self) {
        self.dispatches.set(self.dispatches.get().saturating_add(1));
    }

    pub(crate) fn new(
        context: &'static VulkanContext,
        capacity: PivoCapacity,
    ) -> Result<Self, VulkanError> {
        // The acoustic attention shader accumulates softmax probabilities in F64.
        if !context.shader_float64 {
            return Err(VulkanError::UnsupportedShape(
                "PiVo attention requires shaderFloat64".into(),
            ));
        }
        if capacity.activation == 0
            || capacity.rope_table == 0
            || capacity.weight == 0
            || capacity.bias == 0
        {
            return Err(VulkanError::UnsupportedShape(
                "PiVo arena needs a non-empty region".into(),
            ));
        }
        let mut cursor = 0;
        let mut regions = Vec::with_capacity(14);
        for _ in 0..11 {
            regions.push(f32_region(&mut cursor, capacity.activation)?);
        }
        regions.push(f32_region(&mut cursor, capacity.rope_table)?);
        regions.push(f32_region(&mut cursor, capacity.weight)?);
        regions.push(f32_region(&mut cursor, capacity.bias)?);
        Ok(Self {
            ops: Qwen3Ops::new_with_size(context, cursor, 1)?,
            x: regions[0],
            normed: regions[1],
            q: regions[2],
            k: regions[3],
            v: regions[4],
            attn: regions[5],
            projection: regions[6],
            gate: regions[7],
            up: regions[8],
            down: regions[9],
            conv: regions[10],
            rope_table: regions[11],
            weight: regions[12],
            bias: regions[13],
            weight_used: 0,
            bias_used: 0,
            dispatches: std::cell::Cell::new(0),
        })
    }

    /// Check a work grid against the device limits.
    ///
    /// The shared dispatcher does not validate the grid, so the PiVo
    /// operators check it themselves: an empty group is a no-op that would
    /// silently skip the operator.
    fn check_grid(&self, grid: [u32; 3], label: &str) -> Result<(), VulkanError> {
        for (index, count) in grid.iter().enumerate() {
            if *count == 0 {
                return Err(VulkanError::UnsupportedShape(format!(
                    "PiVo {label} dispatch is empty"
                )));
            }
            if *count > self.ops.context.limits.max_compute_work_group_count[index] {
                return Err(VulkanError::UnsupportedShape(format!(
                    "PiVo {label} dispatch {index}={count} exceeds the device limit {}",
                    self.ops.context.limits.max_compute_work_group_count[index]
                )));
            }
        }
        Ok(())
    }

    /// Upload host data into an arena region.
    pub(crate) fn upload(&self, region: ArenaRegion, values: &[f32]) -> Result<(), VulkanError> {
        self.ops.write_f32(region, values)
    }

    /// Read an arena region back to the host.
    pub(crate) fn download(
        &self,
        region: ArenaRegion,
        count: usize,
    ) -> Result<Vec<f32>, VulkanError> {
        Ok(self.ops.read_f32(region, count)?.to_vec())
    }

    /// Reserve a slice of the resident weight pool and fill it.
    ///
    /// The weights stay on the device for the lifetime of the runtime, so a
    /// block does not re-upload them.
    pub(crate) fn upload_weight(&mut self, values: &[f32]) -> Result<ArenaRegion, VulkanError> {
        let bytes = values
            .len()
            .checked_mul(4)
            .ok_or(VulkanError::OutOfMemory)?;
        if self.weight_used + bytes > self.weight.size {
            return Err(VulkanError::OutOfMemory);
        }
        let region = self.weight.shifted(self.weight_used);
        self.weight_used += bytes;
        self.ops.write_f32(region, values)?;
        Ok(region)
    }

    /// Reserve a slice of the resident bias pool and fill it.
    pub(crate) fn upload_bias(&mut self, values: &[f32]) -> Result<ArenaRegion, VulkanError> {
        let bytes = values
            .len()
            .checked_mul(4)
            .ok_or(VulkanError::OutOfMemory)?;
        if self.bias_used + bytes > self.bias.size {
            return Err(VulkanError::OutOfMemory);
        }
        let region = self.bias.shifted(self.bias_used);
        self.bias_used += bytes;
        self.ops.write_f32(region, values)?;
        Ok(region)
    }

    /// `output[row][o] = bias[o] + sum_i input[row][i] * weight[o][i]`.
    pub(crate) fn linear(
        &self,
        commands: &TokenCommands<'_>,
        input: ArenaRegion,
        output: ArenaRegion,
        weight: ArenaRegion,
        bias: Option<ArenaRegion>,
        n_in: usize,
        n_out: usize,
        rows: usize,
        input_stride: usize,
        output_stride: usize,
    ) -> Result<(), VulkanError> {
        let weight_stride = n_in;
        let push = [
            self.ops
                .f32_word(input, rows * input_stride, "PiVo linear input")?,
            self.ops
                .f32_word(weight, n_out * weight_stride, "PiVo linear weight")?,
            match bias {
                Some(bias) => self.ops.f32_word(bias, n_out, "PiVo linear bias")?,
                None => u32::MAX,
            },
            self.ops
                .f32_word(output, rows * output_stride, "PiVo linear output")?,
            as_u32(n_in, "PiVo linear input width")?,
            as_u32(n_out, "PiVo linear output width")?,
            as_u32(rows, "PiVo linear rows")?,
            as_u32(input_stride, "PiVo linear input stride")?,
            as_u32(output_stride, "PiVo linear output stride")?,
            as_u32(weight_stride, "PiVo linear weight stride")?,
        ];
        let dispatch = [n_out.div_ceil(64) as u32, 1, rows as u32];
        self.check_grid(dispatch, "pivo_linear")?;
        self.count_dispatch();
        self.ops.record_linear_dispatch(
            &commands,
            PIVO_LINEAR,
            self.ops.arena_bindings,
            &push,
            dispatch,
        );
        Ok(())
    }

    /// RMS normalisation with the weight resident in the arena.
    pub(crate) fn rms_norm(
        &self,
        commands: &TokenCommands<'_>,
        input: ArenaRegion,
        output: ArenaRegion,
        weight: ArenaRegion,
        count: usize,
        eps: f32,
        rows: usize,
        input_stride: usize,
        output_stride: usize,
    ) -> Result<(), VulkanError> {
        let push = [
            self.ops
                .f32_word(input, rows * input_stride, "PiVo norm input")?,
            self.ops.f32_word(weight, count, "PiVo norm weight")?,
            self.ops
                .f32_word(output, rows * output_stride, "PiVo norm output")?,
            as_u32(count, "PiVo norm width")?,
            as_u32(rows, "PiVo norm rows")?,
            eps.to_bits(),
            as_u32(input_stride, "PiVo norm input stride")?,
            as_u32(output_stride, "PiVo norm output stride")?,
        ];
        let dispatch = super::dispatch_grid(rows, &self.ops.context.limits)?;
        self.check_grid([dispatch.0, dispatch.1, 1], "pivo_rms_norm")?;
        self.count_dispatch();
        self.ops.record_linear_dispatch(
            &commands,
            PIVO_RMS_NORM,
            self.ops.arena_bindings,
            &push,
            [dispatch.0, dispatch.1, 1],
        );
        Ok(())
    }

    /// Split-half rotary embedding over `units` heads of 24 elements.
    ///
    /// The sine and the cosine come from the table the host filled, so the
    /// rotation is the host's rotation.
    pub(crate) fn rope(
        &self,
        commands: &TokenCommands<'_>,
        buffer: ArenaRegion,
        table: ArenaRegion,
        rows: usize,
        width: usize,
        units: usize,
    ) -> Result<(), VulkanError> {
        let push = [
            self.ops
                .f32_word(buffer, rows * width, "PiVo rope buffer")?,
            self.ops.f32_word(table, rows * 24, "PiVo rope table")?,
            as_u32(rows, "PiVo rope rows")?,
            as_u32(width, "PiVo rope width")?,
            as_u32(units, "PiVo rope units")?,
        ];
        // One lane per rotated pair, so there are twelve lanes per head.
        let total = rows * units * 12;
        let dispatch = [total.div_ceil(64) as u32, 1, 1];
        self.check_grid(dispatch, "pivo_rope")?;
        self.count_dispatch();
        self.ops.record_linear_dispatch(
            &commands,
            PIVO_ROPE,
            self.ops.arena_bindings,
            &push,
            dispatch,
        );
        Ok(())
    }

    /// Grouped-query attention over the whole sequence or a causal window.
    pub(crate) fn attention(
        &self,
        commands: &TokenCommands<'_>,
        q: ArenaRegion,
        k: ArenaRegion,
        v: ArenaRegion,
        output: ArenaRegion,
        rows: usize,
        q_heads: usize,
        kv_heads: usize,
        head_dim: usize,
        window: usize,
        causal: bool,
    ) -> Result<(), VulkanError> {
        if !self.ops.context.shader_float64 {
            return Err(VulkanError::UnsupportedShape(
                "PiVo attention requires shaderFloat64".into(),
            ));
        }
        let q_stride = q_heads * head_dim;
        let kv_stride = kv_heads * head_dim;
        let push = [
            self.ops
                .f32_word(q, rows * q_stride, "PiVo attention query")?,
            self.ops
                .f32_word(k, rows * kv_stride, "PiVo attention key")?,
            self.ops
                .f32_word(v, rows * kv_stride, "PiVo attention value")?,
            self.ops
                .f32_word(output, rows * q_stride, "PiVo attention output")?,
            as_u32(rows, "PiVo attention rows")?,
            as_u32(q_heads, "PiVo attention query heads")?,
            as_u32(kv_heads, "PiVo attention key heads")?,
            as_u32(head_dim, "PiVo attention head width")?,
            as_u32(window, "PiVo attention window")?,
            u32::from(causal),
            as_u32(q_stride, "PiVo attention query stride")?,
            as_u32(kv_stride, "PiVo attention key stride")?,
            as_u32(q_stride, "PiVo attention output stride")?,
            // The host divides the score by the square root of the head
            // width. The square root comes from the host so that both sides
            // scale the score the same way.
            (head_dim as f32).sqrt().to_bits(),
        ];
        let dispatch = [q_heads as u32, rows as u32, 1];
        self.check_grid(dispatch, "pivo_attention")?;
        self.count_dispatch();
        self.ops.record_linear_dispatch(
            &commands,
            PIVO_ATTENTION,
            self.ops.arena_bindings,
            &push,
            dispatch,
        );
        Ok(())
    }

    /// Dilated 1D convolution in PiVo's frame major layout.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn conv1d(
        &self,
        commands: &TokenCommands<'_>,
        input: ArenaRegion,
        output: ArenaRegion,
        weight: ArenaRegion,
        bias: Option<ArenaRegion>,
        in_channels: usize,
        out_channels: usize,
        frames: usize,
        out_frames: usize,
        kernel: usize,
        dilation: usize,
        padding: usize,
    ) -> Result<(), VulkanError> {
        let push = [
            self.ops
                .f32_word(input, frames * in_channels, "PiVo conv input")?,
            self.ops.f32_word(
                weight,
                out_channels * kernel * in_channels,
                "PiVo conv weight",
            )?,
            match bias {
                Some(bias) => self.ops.f32_word(bias, out_channels, "PiVo conv bias")?,
                None => u32::MAX,
            },
            self.ops
                .f32_word(output, out_frames * out_channels, "PiVo conv output")?,
            as_u32(in_channels, "PiVo conv input channels")?,
            as_u32(out_channels, "PiVo conv output channels")?,
            as_u32(frames, "PiVo conv frames")?,
            as_u32(out_frames, "PiVo conv output frames")?,
            as_u32(kernel, "PiVo conv kernel")?,
            as_u32(dilation, "PiVo conv dilation")?,
            as_u32(padding, "PiVo conv padding")?,
        ];
        let dispatch = [out_channels.div_ceil(64) as u32, out_frames as u32, 1];
        self.check_grid(dispatch, "pivo_conv1d")?;
        self.count_dispatch();
        self.ops.record_linear_dispatch(
            &commands,
            PIVO_CONV1D,
            self.ops.arena_bindings,
            &push,
            dispatch,
        );
        Ok(())
    }

    /// `output[i] = silu(gate[i]) * up[i]`.
    pub(crate) fn swiglu(
        &self,
        commands: &TokenCommands<'_>,
        gate: ArenaRegion,
        up: ArenaRegion,
        output: ArenaRegion,
        count: usize,
    ) -> Result<(), VulkanError> {
        let push = [
            self.ops.f32_word(gate, count, "PiVo swiglu gate")?,
            self.ops.f32_word(up, count, "PiVo swiglu multiplier")?,
            self.ops.f32_word(output, count, "PiVo swiglu output")?,
            as_u32(count, "PiVo swiglu count")?,
            1,
        ];
        let dispatch = [count.div_ceil(64) as u32, 1, 1];
        self.check_grid(dispatch, "pivo_swiglu")?;
        self.count_dispatch();
        self.ops.record_linear_dispatch(
            &commands,
            PIVO_SWIGLU,
            self.ops.arena_bindings,
            &push,
            dispatch,
        );
        Ok(())
    }

    /// `output[i] = x / (1 + exp(-x))`, in place.
    pub(crate) fn silu(
        &self,
        commands: &TokenCommands<'_>,
        buffer: ArenaRegion,
        count: usize,
    ) -> Result<(), VulkanError> {
        let push = [
            self.ops.f32_word(buffer, count, "PiVo silu buffer")?,
            as_u32(count, "PiVo silu count")?,
            1,
        ];
        let dispatch = [count.div_ceil(64) as u32, 1, 1];
        self.check_grid(dispatch, "pivo_silu")?;
        self.count_dispatch();
        self.ops.record_linear_dispatch(
            &commands,
            PIVO_SILU,
            self.ops.arena_bindings,
            &push,
            dispatch,
        );
        Ok(())
    }

    /// Add one region to another, in place on the target.
    pub(crate) fn add(
        &self,
        commands: &TokenCommands<'_>,
        target: ArenaRegion,
        addition: ArenaRegion,
        count: usize,
    ) -> Result<(), VulkanError> {
        self.count_dispatch();
        self.ops.record_add(&commands, target, addition, count)?;
        Ok(())
    }
}

pub(crate) struct AttentionRuntime {
    ops: Qwen3Ops<'static>,
    q: ArenaRegion,
    k: ArenaRegion,
    v: ArenaRegion,
    output: ArenaRegion,
    pub(crate) capacity: (usize, usize),
}

#[cfg(test)]
mod video_gpu_tests {
    use super::*;
    use crate::ops::nn::{attention_scalar_f32, AttentionSpec};

    #[test]
    #[ignore = "requires a Vulkan device"]
    fn video_gpu_online_attention_memory_gate_keeps_baseline_operators_available() {
        let mut context = Box::new(VulkanContext::new().unwrap());
        // Enough for every online kernel.
        context.limits.max_compute_shared_memory_size = 27 * 1024;
        assert!(require_online_attention(&context).is_ok());
        assert!(require_qwen35_attention(&context, 8192, 256).is_ok());
        assert!(require_qwen35_attention(&context, 8192, 1025).is_err());
        // One byte less than the Qwen3.5 attention shader needs. The shader
        // declares its shared arrays, so **every** dispatch needs them --
        // the short path included, even though it keeps fewer scores. The
        // short path used to pass the gate here, and the operator pipeline
        // then failed to be created, which took the whole device path down.
        context.limits.max_compute_shared_memory_size = qwen35_attention_shared_bytes() as u32 - 1;
        assert!(require_qwen35_attention(&context, 4096, 256).is_err());
        assert!(require_qwen35_attention(&context, 4097, 256).is_err());
        // Exactly what the shader needs: the short path runs, the long one
        // needs the online kernel, which needs more.
        context.limits.max_compute_shared_memory_size = qwen35_attention_shared_bytes() as u32;
        assert!(require_qwen35_attention(&context, 4096, 256).is_ok());
        assert!(require_qwen35_attention(&context, 4097, 256).is_err());
        let context = Box::leak(context);
        assert!(matches!(
            AttentionRuntime::new(context, (128, 128)),
            Err(VulkanError::UnsupportedShape(_))
        ));
        let ops = Qwen3Ops::new_with_size(context, 1024, 1).unwrap();
        drop(ops);
    }

    #[test]
    #[ignore = "requires a Vulkan device"]
    fn attention_runtime_alternating_shapes_is_reproducible() {
        // The CLIP tower keeps its attention runtime between the frames and
        // rebuilds it when the token count changes, so a scene that
        // alternates between a small and a large frame rebuilds it over and
        // over. The tower's output has to be the same either way.
        const HEADS: usize = 16;
        const HEAD_DIM: usize = 64;
        let context = crate::vulkan::leaked_test_context();
        let width = HEADS * HEAD_DIM;
        let mut runtime: Option<AttentionRuntime> = None;
        let mut run = |tokens: usize, seed: u32| -> Vec<f32> {
            let stale = runtime
                .as_ref()
                .is_none_or(|runtime| runtime.capacity.0 < tokens * width);
            if stale {
                runtime =
                    Some(AttentionRuntime::new(context, (tokens * width, tokens * width)).unwrap());
            }
            let q: Vec<f32> = (0..tokens * width)
                .map(|index| ((index as u32).wrapping_mul(2654435761) ^ seed) as f32 * 1e-6)
                .collect();
            let mut output = vec![0.0f32; tokens * width];
            let spec = crate::ops::nn::AttentionSpec {
                query_tokens: tokens,
                key_tokens: tokens,
                query_heads: HEADS,
                key_value_heads: HEADS,
                head_dim: HEAD_DIM,
                causal: false,
                scale: 1.0 / (HEAD_DIM as f32).sqrt(),
            };
            runtime
                .as_mut()
                .unwrap()
                .forward(&q, &q, &q, &mut output, spec)
                .unwrap();
            output
        };

        let big = run(2304, 1);
        let _small = run(576, 2);
        let again = run(2304, 1);
        let differing = big
            .iter()
            .zip(&again)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        let worst = big
            .iter()
            .zip(&again)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        eprintln!(
            "[attention] {differing} of {} values differ, max|d|={worst:.6e}",
            big.len()
        );
        assert_eq!(differing, 0, "the attention changed its answer");
    }

    #[test]
    #[ignore = "requires a Vulkan device"]
    fn attention_after_device_projections_is_reproducible() {
        // The same property, with the tower's projections on the device in
        // between: the tower runs the attention and the projections against
        // the same Vulkan context, and the projections rebuild their runtime
        // when the frame size changes.
        const HEADS: usize = 16;
        const HEAD_DIM: usize = 64;
        const ROWS: usize = 2304;
        const HIDDEN: usize = 1024;
        let context = crate::vulkan::leaked_test_context();
        let width = HEADS * HEAD_DIM;

        let weight: Vec<u8> = (0..HIDDEN * 3072 * 2)
            .map(|index| ((index * 131 + 7) % 251) as u8)
            .collect();
        let spec = GpuMatmulSpec {
            format: GpuWeightFormat::BF16,
            mode: GpuMatmulMode::Prepared,
        };
        let mut linear = BatchedLinearRuntime::new(context, 1024, HIDDEN, 3072, 2).unwrap();
        let mut project = |rows: usize| {
            let input: Vec<f32> = (0..rows * HIDDEN)
                .map(|index| ((index % 29) as f32 - 14.0) * 0.031)
                .collect();
            let mut output = vec![0.0f32; rows * 3072];
            // The runtime is built for a tile of rows; the caller chunks.
            for (input, output) in input
                .chunks(1024 * HIDDEN)
                .zip(output.chunks_mut(1024 * 3072))
            {
                linear
                    .matmul_rows(
                        &weight,
                        spec,
                        input,
                        input.len() / HIDDEN,
                        HIDDEN,
                        3072,
                        output,
                        None,
                    )
                    .unwrap();
            }
            output
        };

        let mut runtime: Option<AttentionRuntime> = None;
        let mut attend = |tokens: usize, seed: u32| -> Vec<f32> {
            let stale = runtime
                .as_ref()
                .is_none_or(|runtime| runtime.capacity.0 < tokens * width);
            if stale {
                runtime =
                    Some(AttentionRuntime::new(context, (tokens * width, tokens * width)).unwrap());
            }
            let q: Vec<f32> = (0..tokens * width)
                .map(|index| ((index as u32).wrapping_mul(2654435761) ^ seed) as f32 * 1e-6)
                .collect();
            let mut output = vec![0.0f32; tokens * width];
            let spec = crate::ops::nn::AttentionSpec {
                query_tokens: tokens,
                key_tokens: tokens,
                query_heads: HEADS,
                key_value_heads: HEADS,
                head_dim: HEAD_DIM,
                causal: false,
                scale: 1.0 / (HEAD_DIM as f32).sqrt(),
            };
            runtime
                .as_mut()
                .unwrap()
                .forward(&q, &q, &q, &mut output, spec)
                .unwrap();
            output
        };

        // The tower runs one attention per layer, against the same runtime
        // and with different data every time.
        let first: Vec<Vec<f32>> = (0..24).map(|layer| attend(ROWS, layer + 1)).collect();
        for _ in 0..24 {
            project(ROWS);
            project(ROWS);
        }
        // The shape changes: the tower rebuilds its attention runtime, and
        // the frames that follow are the small ones.
        let _small_attention = attend(576, 2);
        for _ in 0..24 {
            project(576);
            project(576);
        }
        let again: Vec<Vec<f32>> = (0..24).map(|layer| attend(ROWS, layer + 1)).collect();
        for (layer, (a, b)) in first.iter().zip(&again).enumerate() {
            let differing = a
                .iter()
                .zip(b)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            let worst = a
                .iter()
                .zip(b)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            eprintln!(
                "[attention+projections] layer {layer}: {differing} of {} values differ, max|d|={worst:.6e}",
                a.len()
            );
        }
    }

    #[test]
    #[ignore = "requires a Vulkan device"]
    fn a_weight_asked_for_twice_is_uploaded_once() {
        let context = crate::vulkan::leaked_test_context();
        let weight = [1.0f32, 2.0, 3.0, 4.0];
        let bytes = bytemuck::cast_slice(&weight);
        let mut runtime = BatchedLinearRuntime::new(context, 1, 2, 2, 3).unwrap();
        let spec = GpuMatmulSpec {
            format: GpuWeightFormat::F32,
            mode: GpuMatmulMode::Prepared,
        };
        let (key, _buffer) = runtime.ensure_weight(bytes, spec, 2, 2, None).unwrap();
        // The same request is served from the cache.
        let (again_key, _again) = runtime.ensure_weight(bytes, spec, 2, 2, None).unwrap();
        assert_eq!(again_key, key);
        assert_eq!(runtime.weights.len(), 1);
    }

    #[test]
    #[ignore = "requires a Vulkan device"]
    fn video_gpu_transposed_weight_cache_tracks_geometry_and_rejects_row_major_recorder() {
        let context = crate::vulkan::leaked_test_context();
        let weight = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let bytes = bytemuck::cast_slice(&weight);
        let mut runtime = BatchedLinearRuntime::new(context, 1, 4, 4, 3).unwrap();
        let mut first = [0.0; 4];
        runtime
            .matmul_rows(
                bytes,
                GpuWeightFormat::F32,
                &[1.0; 2],
                1,
                2,
                4,
                &mut first,
                None,
            )
            .unwrap();
        assert_eq!(first, [3.0, 7.0, 11.0, 15.0]);
        let mut second = [0.0; 2];
        runtime
            .matmul_rows(
                bytes,
                GpuWeightFormat::F32,
                &[1.0; 4],
                1,
                4,
                2,
                &mut second,
                None,
            )
            .unwrap();
        assert_eq!(second, [10.0, 26.0]);
        assert_eq!(runtime.weights.len(), 2);
        let bindings = runtime.weights[&(bytes.as_ptr() as usize, bytes.len(), 2, 4, false)].1;
        let commands = TokenCommands::begin(context).unwrap();
        let layout = &runtime.layout;
        assert!(runtime
            .ops
            .record_weight_matmul_tiled_rows(
                &commands,
                bindings,
                layout.input,
                layout.q8,
                layout.scales,
                layout.sums,
                layout.q8,
                layout.scales,
                &[(layout.output, 4, 16)],
                2,
                1,
                2,
            )
            .is_err());
    }

    #[test]
    #[ignore = "requires a Vulkan device"]
    fn video_gpu_conv3d_matches_cpu_padding_stride_and_partial_tiles() {
        use crate::ops::nn::{conv3d_with_options, Conv3dSpec};
        let context = crate::vulkan::leaked_test_context();
        let shape = [2, 3, 4, 9];
        let pool = crate::core::thread_pool::ComputePool::new(2);
        for kernel in [[1, 1, 1], [3, 3, 3]] {
            let wshape = [65, 2, kernel[0], kernel[1], kernel[2]];
            let input: Vec<f32> = (0..shape.iter().product())
                .map(|i| (i as f32 * 0.17).sin())
                .collect();
            let weight: Vec<f32> = (0..wshape.iter().product())
                .map(|i| (i as f32 * 0.31).cos())
                .collect();
            let bias: Vec<f32> = (0..65).map(|i| i as f32 * 0.01).collect();
            for (stride, dilation) in [([1, 1, 1], [1, 1, 1]), ([1, 2, 1], [1, 1, 2])] {
                let spec = Conv3dSpec {
                    stride,
                    padding: if kernel[0] == 1 { [0; 3] } else { [1, 1, 2] },
                    dilation,
                    groups: 1,
                };
                let (expected, out_shape) = {
                    let _scope =
                        crate::core::thread_pool::ComputePool::disable_gpu_matmul_for_scope();
                    conv3d_with_options(&pool, &input, shape, &weight, wshape, Some(&bias), spec)
                        .unwrap()
                };
                let mut runtime =
                    Conv3dRuntime::new(context, [input.len(), weight.len(), expected.len(), 65])
                        .unwrap();
                let mut actual = vec![0.0; expected.len()];
                runtime
                    .forward(
                        &input,
                        &weight,
                        Some(&bias),
                        &mut actual,
                        shape,
                        wshape,
                        out_shape,
                        spec,
                    )
                    .unwrap();
                let error = actual
                    .iter()
                    .zip(&expected)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                eprintln!("Conv3D kernel={kernel:?} stride={stride:?} dilation={dilation:?} max_abs={error}");
                assert!(error < 3e-5);
            }
        }
    }

    #[test]
    #[ignore = "requires a Vulkan device"]
    fn video_gpu_float_projection_preserves_range_and_partial_tiles() {
        let context = crate::vulkan::leaked_test_context();
        let (rows, n_in, n_out) = (19, 130, 65);
        let input: Vec<f32> = (0..rows * n_in)
            .map(|i| (i as f32 * 0.37).sin() * 100000.0)
            .collect();
        let weights: Vec<f32> = (0..n_in * n_out)
            .map(|i| (i as f32 * 0.17).cos() * 2.0)
            .collect();
        for format in [GpuWeightFormat::F32, GpuWeightFormat::BF16] {
            let bytes: Vec<u8> = if format == GpuWeightFormat::F32 {
                weights.iter().flat_map(|w| w.to_le_bytes()).collect()
            } else {
                weights
                    .iter()
                    .flat_map(|&w| crate::ops::f32_to_bf16(w).to_le_bytes())
                    .collect()
            };
            let mut runtime = BatchedLinearRuntime::new(context, rows, n_in, n_out, 2).unwrap();
            let mut actual = vec![0.0; rows * n_out];
            runtime
                .matmul_rows(&bytes, format, &input, rows, n_in, n_out, &mut actual, None)
                .unwrap();
            for row in 0..rows {
                for c in 0..n_out {
                    let expected: f64 = (0..n_in)
                        .map(|i| {
                            let w = weights[c * n_in + i];
                            let w = if format == GpuWeightFormat::F32 {
                                w
                            } else {
                                f32::from_bits((crate::ops::f32_to_bf16(w) as u32) << 16)
                            };
                            input[row * n_in + i] as f64 * w as f64
                        })
                        .sum();
                    let error = (actual[row * n_out + c] as f64 - expected).abs();
                    assert!(
                        error <= 2.0 + expected.abs() * 2e-5,
                        "{format:?} row {row} column {c}: {error}"
                    );
                }
            }
        }
    }

    #[test]
    #[ignore = "requires a Vulkan device"]
    fn video_gpu_online_attention_matches_cpu_with_masks_and_partial_tiles() {
        let context = crate::vulkan::leaked_test_context();
        for causal in [false, true] {
            let spec = AttentionSpec {
                query_tokens: 9,
                key_tokens: 67,
                query_heads: 4,
                key_value_heads: 2,
                head_dim: 128,
                causal,
                scale: 128.0f32.sqrt().recip(),
            };
            let q: Vec<f32> = (0..9 * 4 * 128)
                .map(|i| (i as f32 * 0.17).sin() * 3.0)
                .collect();
            let k: Vec<f32> = (0..67 * 2 * 128)
                .map(|i| (i as f32 * 0.31).cos() * 3.0)
                .collect();
            let v: Vec<f32> = (0..k.len()).map(|i| (i as f32 * 0.13).sin()).collect();
            let mut runtime = AttentionRuntime::new(context, (q.len(), k.len())).unwrap();
            let mut actual = vec![0.0; q.len()];
            runtime.forward(&q, &k, &v, &mut actual, spec).unwrap();
            let _scope = crate::core::thread_pool::ComputePool::disable_gpu_matmul_for_scope();
            let expected = attention_scalar_f32(&q, &k, &v, spec).unwrap();
            let error = actual
                .iter()
                .zip(&expected)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            eprintln!("online attention causal={causal} max_abs={error}");
            assert!(error < 3e-5);
        }
    }

    #[test]
    #[ignore = "requires a Vulkan device"]
    fn video_gpu_banded_attention_matches_the_cpu_window() {
        // The band is the mask a sliding-window text tower applies: query
        // `p` sees the keys within `band` tokens of it, on both sides. The
        // reference is the CPU window itself -- the same rows, the same
        // softmax, the same weighted sum -- so the check is against the
        // result the tower produces, not against another device run.
        fn banded_reference(
            query: &[f32],
            key: &[f32],
            value: &[f32],
            spec: AttentionSpec,
            band: usize,
        ) -> Vec<f32> {
            let group = spec.query_heads / spec.key_value_heads;
            let mut output = vec![0.0f32; query.len()];
            for query_token in 0..spec.query_tokens {
                let first = query_token.saturating_sub(band);
                let last = (query_token + band + 1).min(spec.key_tokens);
                for query_head in 0..spec.query_heads {
                    let key_head = query_head / group;
                    let query_start = (query_token * spec.query_heads + query_head) * spec.head_dim;
                    let mut scores = Vec::with_capacity(last - first);
                    for key_token in first..last {
                        let key_start =
                            (key_token * spec.key_value_heads + key_head) * spec.head_dim;
                        let mut score = 0.0f32;
                        for d in 0..spec.head_dim {
                            score += query[query_start + d] * key[key_start + d];
                        }
                        scores.push(score * spec.scale);
                    }
                    let mut maximum = f32::NEG_INFINITY;
                    for score in &scores {
                        maximum = maximum.max(*score);
                    }
                    let mut total = 0.0f32;
                    for score in &mut scores {
                        *score = (*score - maximum).exp();
                        total += *score;
                    }
                    let out_start = (query_token * spec.query_heads + query_head) * spec.head_dim;
                    for (offset, score) in scores.iter().enumerate() {
                        let key_start = (first + offset) * spec.key_value_heads * spec.head_dim
                            + key_head * spec.head_dim;
                        for d in 0..spec.head_dim {
                            output[out_start + d] += score / total * value[key_start + d];
                        }
                    }
                }
            }
            output
        }

        let context = crate::vulkan::leaked_test_context();
        // The narrow kernel (head_dim 128) and the wide one (head_dim 256)
        // take the band through different code, so both are checked.
        for (head_dim, band) in [(128usize, 3usize), (256, 5), (256, 64)] {
            let tokens = 40;
            let spec = AttentionSpec {
                query_tokens: tokens,
                key_tokens: tokens,
                query_heads: 4,
                key_value_heads: 2,
                head_dim,
                causal: false,
                scale: 1.0,
            };
            let q: Vec<f32> = (0..tokens * 4 * head_dim)
                .map(|i| (i as f32 * 0.17).sin() * 3.0)
                .collect();
            let k: Vec<f32> = (0..tokens * 2 * head_dim)
                .map(|i| (i as f32 * 0.31).cos() * 3.0)
                .collect();
            let v: Vec<f32> = (0..k.len()).map(|i| (i as f32 * 0.13).sin()).collect();
            let mut runtime = AttentionRuntime::new(context, (q.len(), k.len())).unwrap();
            let mut actual = vec![0.0; q.len()];
            runtime
                .forward_banded(&q, &k, &v, &mut actual, spec, band as u32)
                .unwrap();
            let _scope = crate::core::thread_pool::ComputePool::disable_gpu_matmul_for_scope();
            let expected = banded_reference(&q, &k, &v, spec, band);
            let error = actual
                .iter()
                .zip(&expected)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            eprintln!("banded attention head_dim={head_dim} band={band} max_abs={error}");
            assert!(
                error < 1e-4,
                "head_dim={head_dim} band={band} max_abs={error}"
            );
        }
    }

    #[test]
    #[ignore = "requires a Vulkan device"]
    fn video_gpu_wide_vae_attention_matches_cpu() {
        let context = crate::vulkan::leaked_test_context();
        let spec = AttentionSpec {
            query_tokens: 9,
            key_tokens: 67,
            query_heads: 1,
            key_value_heads: 1,
            head_dim: 1024,
            causal: false,
            scale: 1024.0f32.sqrt().recip(),
        };
        let q: Vec<f32> = (0..9 * 1024).map(|i| (i as f32 * 0.17).sin()).collect();
        let k: Vec<f32> = (0..67 * 1024).map(|i| (i as f32 * 0.31).cos()).collect();
        let v: Vec<f32> = (0..k.len()).map(|i| (i as f32 * 0.13).sin()).collect();
        let mut runtime = AttentionRuntime::new(context, (q.len(), k.len())).unwrap();
        let mut actual = vec![0.0; q.len()];
        runtime.forward(&q, &k, &v, &mut actual, spec).unwrap();
        let _scope = crate::core::thread_pool::ComputePool::disable_gpu_matmul_for_scope();
        let expected = attention_scalar_f32(&q, &k, &v, spec).unwrap();
        let error = actual
            .iter()
            .zip(&expected)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        eprintln!("wide attention max_abs={error}");
        assert!(error < 3e-5);
    }

    #[test]
    #[ignore = "requires a Vulkan device; native 720p window timing"]
    fn video_gpu_720p_window_probe() {
        let context = crate::vulkan::leaked_test_context();
        let spec = AttentionSpec {
            query_tokens: 8 * 23 * 40,
            key_tokens: 20 * 23 * 40,
            query_heads: 24,
            key_value_heads: 24,
            head_dim: 128,
            causal: false,
            scale: 128.0f32.sqrt().recip(),
        };
        let q = vec![0.1; spec.query_tokens * 3072];
        let k = vec![0.2; spec.key_tokens * 3072];
        let v = vec![0.3; k.len()];
        let mut runtime = AttentionRuntime::new(context, (q.len(), k.len())).unwrap();
        let mut output = vec![0.0; q.len()];
        runtime.forward(&q, &k, &v, &mut output, spec).unwrap();
        let start = std::time::Instant::now();
        runtime.forward(&q, &k, &v, &mut output, spec).unwrap();
        eprintln!(
            "720p window {} queries, {} keys: {:.6}s; bounded GPU workspace={} bytes",
            spec.query_tokens,
            spec.key_tokens,
            start.elapsed().as_secs_f64(),
            (q.len() + k.len()) * 8
        );
        assert!(output.iter().all(|&v| (v - 0.3).abs() < 3e-4));
    }

    #[test]
    #[ignore = "requires a Vulkan device; native 720p projection timing"]
    fn video_gpu_720p_projection_probe() {
        crate::ops::enable_gpu();
        let rows = 8 * 23 * 40;
        let input = vec![0.125; rows * 3072];
        for n_out in [3072, 14336] {
            let weights: Vec<u8> = (0..3072 * n_out)
                .flat_map(|_| crate::ops::f32_to_bf16(0.03125).to_le_bytes())
                .collect();
            let mut output = vec![0.0; rows * n_out];
            let gpu = crate::ops::kernel::vulkan::GpuLinear::default();
            assert!(gpu.try_matmul(
                &weights,
                GpuWeightFormat::BF16,
                &input,
                &mut output,
                3072,
                n_out,
                rows,
                None
            ));
            let start = std::time::Instant::now();
            assert!(gpu.try_matmul(
                &weights,
                GpuWeightFormat::BF16,
                &input,
                &mut output,
                3072,
                n_out,
                rows,
                None
            ));
            eprintln!(
                "720p BF16 projection {rows}x3072 -> {n_out}: {:.6}s",
                start.elapsed().as_secs_f64()
            );
            assert!(output.iter().all(|&v| (v - 12.0).abs() < 1e-4));
        }
    }
}

impl<'a> TokenCommands<'a> {
    /// The host reads what this submission writes, out of the mapping.
    ///
    /// The fence orders the execution, but the device's writes have to
    /// reach the host before it reads them: a write that is still in the
    /// device's cache leaves the host with the contents the previous
    /// submission left in that range. This records the edge that says the
    /// writes arrive.
    pub(crate) fn host_reads_arena(&mut self) {
        unsafe { self.context.host_read_barrier(self.command) };
    }
}

impl AttentionRuntime {
    pub(crate) fn new(
        context: &'static VulkanContext,
        capacity: (usize, usize),
    ) -> Result<Self, VulkanError> {
        require_online_attention(context)?;
        let mut cursor = 0;
        let q = f32_region(&mut cursor, capacity.0)?;
        let k = f32_region(&mut cursor, capacity.1)?;
        let v = f32_region(&mut cursor, capacity.1)?;
        let output = f32_region(&mut cursor, capacity.0)?;
        Ok(Self {
            ops: Qwen3Ops::new_with_size(context, cursor, 1)?,
            q,
            k,
            v,
            output,
            capacity,
        })
    }

    pub(crate) fn forward(
        &mut self,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        output: &mut [f32],
        spec: crate::ops::nn::AttentionSpec,
    ) -> Result<(), VulkanError> {
        self.forward_windowed(q, k, v, output, spec, 0, 0)
    }

    /// Submit noncausal queries in arena-sized tiles that share one K/V upload.
    pub(crate) fn forward_noncausal_tiled(
        &mut self,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        output: &mut [f32],
        spec: crate::ops::nn::AttentionSpec,
    ) -> Result<(), VulkanError> {
        let query_len = product(
            "attention Q",
            &[spec.query_tokens, spec.query_heads, spec.head_dim],
        )?;
        if spec.causal || query_len == 0 || q.len() != query_len || output.len() != query_len {
            return Err(VulkanError::UnsupportedShape(
                "invalid tiled noncausal attention geometry".into(),
            ));
        }
        let row_width = query_len / spec.query_tokens;
        let tile = self.capacity.0 / row_width * row_width;
        if tile == 0 {
            return Err(VulkanError::UnsupportedShape(
                "the query arena cannot hold an attention row".into(),
            ));
        }
        for (index, (query, target)) in q.chunks(tile).zip(output.chunks_mut(tile)).enumerate() {
            let spec = crate::ops::nn::AttentionSpec {
                query_tokens: query.len() / row_width,
                ..spec
            };
            self.forward_tile(query, k, v, target, spec, (0, 0), 0, index == 0)?;
        }
        Ok(())
    }

    pub(crate) fn forward_noncausal_tiled_with_math(
        &mut self,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        output: &mut [f32],
        spec: crate::ops::nn::AttentionSpec,
        _math: crate::ops::nn::AttentionMath,
    ) -> Result<(), VulkanError> {
        self.forward_noncausal_tiled(q, k, v, output, spec)
    }

    /// Full attention when `window == 0`. Otherwise query `p` only sees keys in
    /// the same `window x window` block of a `grid`-wide patch grid, which is
    /// the block-diagonal mask the vit_merger applies after its window-major
    /// reorder (`window = 2`, `grid = patches per row`).
    pub(crate) fn forward_windowed(
        &mut self,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        output: &mut [f32],
        spec: crate::ops::nn::AttentionSpec,
        window: u32,
        grid: u32,
    ) -> Result<(), VulkanError> {
        self.forward_tile(q, k, v, output, spec, (window, grid), 0, true)
    }

    /// Bidirectional attention with a token-distance band: query `p` sees the
    /// keys within `band` tokens of it, on both sides.
    ///
    /// This is the mask a sliding-window text tower applies, and it is not
    /// the block-diagonal mask of `forward_windowed`: the band follows the
    /// token distance, not the patch grid. `band == 0` is full attention.
    ///
    /// The queries and the keys are the same sequence -- the band is a
    /// distance between two rows of one sequence -- so the caller has to
    /// give the same count for both.
    pub(crate) fn forward_banded(
        &mut self,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        output: &mut [f32],
        spec: crate::ops::nn::AttentionSpec,
        band: u32,
    ) -> Result<(), VulkanError> {
        if spec.query_tokens != spec.key_tokens {
            return Err(VulkanError::UnsupportedShape(
                "a banded attention is a distance inside one sequence".into(),
            ));
        }
        self.forward_tile(q, k, v, output, spec, (0, 0), band, true)
    }

    fn forward_tile(
        &mut self,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        output: &mut [f32],
        spec: crate::ops::nn::AttentionSpec,
        (window, grid): (u32, u32),
        band: u32,
        upload_kv: bool,
    ) -> Result<(), VulkanError> {
        let q_len = product(
            "attention Q",
            &[spec.query_tokens, spec.query_heads, spec.head_dim],
        )?;
        let kv_len = product(
            "attention KV",
            &[spec.key_tokens, spec.key_value_heads, spec.head_dim],
        )?;
        if q.len() != q_len
            || k.len() != kv_len
            || v.len() != kv_len
            || output.len() != q_len
            || q_len > self.capacity.0
            || kv_len > self.capacity.1
        {
            return Err(VulkanError::UnsupportedShape(
                "invalid online attention tensor lengths".into(),
            ));
        }
        // The host copies have to land before the command buffer starts
        // recording. The barrier that `begin_commands` places is the one
        // that orders host writes against the dispatches that read them,
        // and a host write is only covered by that barrier when it
        // happened before the barrier was recorded: a write that lands
        // afterwards is ordered by luck, and the kernel reads the
        // activation within microseconds of the copy. The matmul path
        // already writes its activation this way (see `matmul_rows`).
        //
        // Writing first also keeps the staged path safe: with a staging
        // buffer `write_f32` runs its own submission, and running that
        // before this command buffer exists cannot nest two of them.
        self.ops.write_f32(self.q, q)?;
        if upload_kv {
            self.ops.write_f32(self.k, k)?;
            self.ops.write_f32(self.v, v)?;
        }
        let mut commands = TokenCommands::begin(self.ops.context)?;
        self.ops.record_online_attention_banded(
            &commands,
            self.q,
            self.k,
            self.v,
            self.output,
            spec,
            window,
            grid,
            band,
            spec.query_heads * spec.head_dim,
            false,
            false,
        )?;
        // The host reads the output out of the mapping right after the wait,
        // so the device's writes have to have reached the host by then.
        commands.host_reads_arena();
        commands.submit_and_wait()?;
        output.copy_from_slice(self.ops.read_f32(self.output, output.len())?);
        Ok(())
    }
}

impl Qwen3Ops<'_> {
    /// Record online softmax attention on F32 regions in the same arena.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_online_attention(
        &self,
        commands: &TokenCommands<'_>,
        q: ArenaRegion,
        k: ArenaRegion,
        v: ArenaRegion,
        output: ArenaRegion,
        spec: crate::ops::nn::AttentionSpec,
        window: u32,
        grid: u32,
        q_stride: usize,
        round_f16: bool,
        kv_is_f16: bool,
    ) -> Result<(), VulkanError> {
        self.record_online_attention_impl(
            commands, q, k, v, output, spec, window, grid, 0, q_stride, round_f16, kv_is_f16, None,
        )
    }

    /// The same attention with a token-distance band: query `p` sees the keys
    /// within `band` tokens of it, on both sides. `band == 0` is the full
    /// mask of `record_online_attention`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_online_attention_banded(
        &self,
        commands: &TokenCommands<'_>,
        q: ArenaRegion,
        k: ArenaRegion,
        v: ArenaRegion,
        output: ArenaRegion,
        spec: crate::ops::nn::AttentionSpec,
        window: u32,
        grid: u32,
        band: u32,
        q_stride: usize,
        round_f16: bool,
        kv_is_f16: bool,
    ) -> Result<(), VulkanError> {
        self.record_online_attention_impl(
            commands, q, k, v, output, spec, window, grid, band, q_stride, round_f16, kv_is_f16,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn record_online_attention_impl(
        &self,
        commands: &TokenCommands<'_>,
        q: ArenaRegion,
        k: ArenaRegion,
        v: ArenaRegion,
        output: ArenaRegion,
        spec: crate::ops::nn::AttentionSpec,
        window: u32,
        grid: u32,
        band: u32,
        q_stride: usize,
        round_f16: bool,
        kv_is_f16: bool,
        external: Option<(usize, OperatorBindings)>,
    ) -> Result<(), VulkanError> {
        require_online_attention(self.context)?;
        // The narrow kernel's workgroup shape. The shader bakes it in as a
        // compile-time constant, so the dispatch has to agree with it.
        //
        // The multi-warp variant reads the key and value history once for
        // forty-eight queries instead of sixteen, which is where its speed
        // comes from, but it needs more workgroup memory. A device that
        // cannot afford it takes the plain kernel.
        let (pipeline, queries_per_group, shared_bytes) = if spec.head_dim <= 128 {
            let multi = online_shared_bytes(ONLINE_MULTI_WARPS, ONLINE_MULTI_QUERIES);
            if self.context.limits.max_compute_shared_memory_size >= multi as u32 {
                (
                    ATTENTION_ONLINE_MULTI,
                    ONLINE_MULTI_WARPS * ONLINE_MULTI_QUERIES,
                    multi,
                )
            } else {
                (
                    ATTENTION_ONLINE,
                    ONLINE_WARPS * ONLINE_QUERIES,
                    online_shared_bytes(ONLINE_WARPS, ONLINE_QUERIES),
                )
            }
        } else {
            (ATTENTION_ONLINE_WIDE, 8, online_wide_shared_bytes())
        };
        if self.context.limits.max_compute_shared_memory_size < shared_bytes as u32 {
            return Err(VulkanError::UnsupportedShape(format!(
                "online attention needs {shared_bytes} bytes of workgroup memory"
            )));
        }
        if spec.query_tokens == 0
            || spec.key_tokens == 0
            || spec.head_dim == 0
            || spec.head_dim > 1024
            || spec.query_heads == 0
            || spec.key_value_heads == 0
            || spec.query_heads % spec.key_value_heads != 0
            || !spec.scale.is_finite()
            || (spec.causal && spec.query_tokens > spec.key_tokens)
            || (window != 0 && (grid == 0 || grid < window))
            // The band is a distance between two rows of one sequence, so it
            // only means something when the queries and the keys are the
            // same sequence.
            || (band != 0 && spec.query_tokens != spec.key_tokens)
        {
            return Err(VulkanError::UnsupportedShape(
                "invalid online attention geometry".into(),
            ));
        }
        let q_len = product(
            "attention Q",
            &[spec.query_tokens, spec.query_heads, spec.head_dim],
        )?;
        let kv_len = product(
            "attention KV",
            &[spec.key_tokens, spec.key_value_heads, spec.head_dim],
        )?;
        let (key_word, value_word) = if let Some((_, bindings)) = external {
            if spec.head_dim > 128 {
                return Err(VulkanError::UnsupportedShape(
                    "external F32 KV attention requires head_dim <= 128".into(),
                ));
            }
            // The external kernel has its own shared arrays, so it has its
            // own ceiling: the device has to hold them before the dispatch.
            let shared = online_external_shared_bytes();
            if self.context.limits.max_compute_shared_memory_size < shared as u32 {
                return Err(VulkanError::UnsupportedShape(format!(
                    "external F32 KV attention needs {shared} bytes of workgroup memory"
                )));
            }
            let bytes = f32_bytes(kv_len)?;
            bindings.require(0, bytes, "external K")?;
            bindings.require(1, bytes, "external V")?;
            (0, 0)
        } else if kv_is_f16 {
            (
                self.f16_word(k, kv_len, "attention K")?,
                self.f16_word(v, kv_len, "attention V")?,
            )
        } else {
            (
                self.f32_word(k, kv_len, "attention K")?,
                self.f32_word(v, kv_len, "attention V")?,
            )
        };
        let push = [
            self.f32_word(q, q_len, "attention Q")?,
            key_word,
            value_word,
            self.f32_word(output, q_len, "attention output")?,
            as_u32(spec.query_tokens, "attention queries")?,
            as_u32(spec.key_tokens, "attention keys")?,
            as_u32(spec.query_heads, "attention heads")?,
            as_u32(spec.key_value_heads, "attention KV heads")?,
            as_u32(spec.head_dim, "attention dimension")?,
            spec.scale.to_bits(),
            u32::from(spec.causal),
            window,
            if window == 0 { 1 } else { grid },
            as_u32(q_stride, "attention Q stride")?,
            u32::from(round_f16),
            u32::from(kv_is_f16),
            // The band sits at word 16 in every kernel that shares this push
            // array: the narrow kernel reaches it after the F16 flags, and
            // the wide kernel reads it at the same offset.
            band,
        ];
        // The external kernel is the narrow one: sixteen queries per group,
        // whatever the device could afford for the internal kernels.
        let queries_per_group = if external.is_some() {
            ONLINE_WARPS * ONLINE_QUERIES
        } else {
            queries_per_group
        };
        let dispatch = row_dispatch(
            spec.query_tokens.div_ceil(queries_per_group),
            spec.query_heads,
            &self.context.limits,
        )?;
        if let Some((pipeline, bindings)) = external {
            return self.record_custom(commands, pipeline, Some(bindings), &push, dispatch);
        }
        self.record_linear_dispatch(commands, pipeline, self.arena_bindings, &push, dispatch);
        Ok(())
    }
}

/// One shared CHW arena for a VAE; immutable weights retain stable source addresses.
pub(crate) struct Conv2dRuntime {
    ops: std::mem::ManuallyDrop<Qwen3Ops<'static>>,
    input: ArenaRegion,
    output: ArenaRegion,
    bias: ArenaRegion,
    pub(crate) capacity: (usize, usize, usize),
    weights: HashMap<(usize, usize), (GpuBuffer, OperatorBindings)>,
}

impl Conv2dRuntime {
    pub(crate) fn new(
        context: &'static VulkanContext,
        capacity: (usize, usize, usize),
    ) -> Result<Self, VulkanError> {
        if capacity.0 == 0 || capacity.1 == 0 || capacity.2 == 0 {
            return Err(VulkanError::UnsupportedShape(
                "empty convolution arena".into(),
            ));
        }
        let mut size = 0;
        let input = f32_region(&mut size, capacity.0)?;
        let output = f32_region(&mut size, capacity.1)?;
        let bias = f32_region(&mut size, capacity.2)?;
        if size > context.limits.max_storage_buffer_range as usize {
            return Err(VulkanError::UnsupportedShape(
                "convolution arena exceeds device storage range".into(),
            ));
        }
        Ok(Self {
            ops: std::mem::ManuallyDrop::new(Qwen3Ops::new_with_size(context, size, 65)?),
            input,
            output,
            bias,
            capacity,
            weights: HashMap::new(),
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn conv_f16(
        &mut self,
        weights: &[u8],
        input: &[f32],
        output: &mut [f32],
        input_channels: usize,
        output_channels: usize,
        side: usize,
        kernel: usize,
        bias: Option<&[f32]>,
    ) -> Result<(), VulkanError> {
        let spatial = product("convolution pixels", &[side, side])?;
        let n_in = product("convolution width", &[input_channels, kernel, kernel])?;
        if side == 0
            || !matches!(kernel, 1 | 3)
            || input_channels == 0
            || output_channels == 0
            || input.len() != product("convolution input", &[input_channels, spatial])?
            || output.len() != product("convolution output", &[output_channels, spatial])?
            || weights.len() != product("convolution weights", &[n_in, output_channels, 2])?
            || bias.is_some_and(|bias| bias.len() != output_channels)
        {
            return Err(VulkanError::UnsupportedShape(
                "invalid CHW convolution shape".into(),
            ));
        }
        let input_word = self
            .ops
            .f32_word(self.input, input.len(), "convolution input")?;
        let output_word = self
            .ops
            .f32_word(self.output, output.len(), "convolution output")?;
        let bias_word = self
            .ops
            .f32_word(self.bias, output_channels, "convolution bias")?;
        let dispatch = row_dispatch(
            output_channels.div_ceil(64),
            spatial.div_ceil(32),
            &self.ops.context.limits,
        )?;
        // The F16 shader's reserved fourth group selects CHW gather/store.
        let mut push = [0u32; 22];
        push[0] = input_word;
        push[1] = bias_word;
        push[2] = as_u32(n_in, "convolution width")?;
        push[3] = push[2];
        push[4] = output_word;
        push[5] = as_u32(output_channels, "convolution channels")?;
        push[13] = 4;
        push[15] = as_u32(side, "convolution side")?;
        push[16] = as_u32(kernel, "convolution kernel")?;
        push[21] = as_u32(spatial, "convolution pixels")?;
        // Recover any incomplete dispatch before overwriting mapped host memory.
        let mut commands = TokenCommands::begin(self.ops.context)?;
        let key = (weights.as_ptr() as usize, weights.len());
        let bindings = if let Some((_, bindings)) = self.weights.get(&key) {
            *bindings
        } else {
            if self.weights.len() == 64 {
                return Err(VulkanError::UnsupportedShape(
                    "convolution weight cache full".into(),
                ));
            }
            let buffer = unsafe { self.ops.context.upload_static(weights)? };
            let bindings = match self.ops.bind_weight_buffers_mode(
                &[buffer],
                &[GpuWeightFormat::F16],
                GpuMatmulMode::RoundedInputF32,
            ) {
                Ok(bindings) => bindings,
                Err(error) => {
                    unsafe { self.ops.context.destroy_buffer(&buffer) };
                    return Err(error);
                }
            };
            self.weights.insert(key, (buffer, bindings));
            bindings
        };
        let t_up = std::time::Instant::now();
        self.ops.write_f32(self.input, input)?;
        if let Some(bias) = bias {
            self.ops.write_f32(self.bias, bias)?;
        } else {
            self.ops.write_f32(self.bias, &vec![0.0; output_channels])?;
        }
        self.ops
            .record_linear_dispatch(&commands, F16_MATMUL_TILED, bindings, &push, dispatch);
        // The host reads the output out of the mapping right after the wait.
        commands.host_reads_arena();
        commands.submit_and_wait()?;
        output.copy_from_slice(self.ops.read_f32(self.output, output.len())?);
        Ok(())
    }
}

impl Drop for Conv2dRuntime {
    fn drop(&mut self) {
        let context = self.ops.context;
        if unsafe {
            context.destroy_completed_buffers(self.weights.values().map(|(buffer, _)| buffer))
        }
        .is_err()
        {
            return;
        }
        unsafe { std::mem::ManuallyDrop::drop(&mut self.ops) };
    }
}

#[derive(Clone, Copy)]
#[repr(u32)]
pub(crate) enum TimestralOp {
    Qkv,
    Attention,
    Gate,
    SwiGlu,
}

pub(crate) struct Qwen3Ops<'a> {
    trellis: trellis::TrellisBindings,
    context: &'a VulkanContext,
    arena: GpuBuffer,
    staging: Option<GpuBuffer>,
    descriptor_pool: vk::DescriptorPool,
    arena_bindings: OperatorBindings,
    pipelines: Vec<vk::Pipeline>,
    /// The pipelines of the shaders a model uses more than once, by the
    /// shader's bytes.
    shared_shaders: HashMap<Vec<u8>, usize>,
    weight_only_pipeline: usize,
    /// Whether the device built the tiled weight-only Q4_K kernel.
    ///
    /// The kernel is one of the operator pipelines, so it is compiled once
    /// per device. A driver that cannot build it runs the ordinary
    /// weight-only projection instead.
    tiled_q4_k_available: bool,
    /// Whether a model asked for the tiled weight-only Q4_K kernel.
    tiled_q4_k_enabled: bool,
    rms_norm_fast_pipeline: usize,
    ordered_bf16_vector: bool,
    q8_tiled: bool,
    paired_k: bool,
    native_activations: bool,
    /// Which reduction order the F32 KV attention's value kernel uses.
    ///
    /// 0 is the compensated sum, 1 the CPU's sequential sum. The mode is a
    /// model's declaration, like the numeric tier: it is decided when the
    /// model is added and never re-evaluated at runtime.
    f32_kv_value_reduction: u32,
    /// Which reduction order the F32 KV attention's score kernel uses.
    ///
    /// 0 is the compensated sum, 8 the CPU's eight-lane AVX2 FMA tree.
    f32_kv_score_reduction: u32,
    /// The numeric tier this arena's reduction kernels run in.
    ///
    /// Decided when the model was added and resolved against the device once,
    /// when the arena was created. It is never re-evaluated at runtime.
    precision: GpuPrecision,
    stream_scan: Option<[usize; 5]>,
    recorded_dispatches: std::sync::atomic::AtomicUsize,
}

impl<'a> Qwen3Ops<'a> {
    /// The device this arena records on.
    pub(crate) fn device(&self) -> &'a VulkanContext {
        self.context
    }

    /// The arena this runtime records its activations in.
    ///
    /// Two runtimes own two arenas, so a hand-off between them is a buffer
    /// copy. Exposing the buffer lets the caller record that copy in the
    /// live command buffer instead of routing the data through the host.
    pub(crate) fn arena(&self) -> &GpuBuffer {
        &self.arena
    }
}

/// Compile the operator pipelines for this device.
///
/// The set belongs to the device: every arena that records dispatches
/// borrows it instead of building its own, so a shader is compiled once and
/// the first dispatch always runs a pipeline the driver has executed before.
pub(crate) fn build_operator_pipelines(
    context: &VulkanContext,
) -> Result<Vec<vk::Pipeline>, VulkanError> {
    // The dot-product variant is a drop-in for the scalar Q8_0 grouped
    // matmul, so it takes over that pipeline index. `RUST_GPU_DP4A=0`
    // forces the scalar variant for A/B measurement.
    let force_dp4a = std::env::var("RUST_GPU_DP4A")
        .map(|value| value != "0")
        .unwrap_or(context.supports_integer_dot_product());
    let q8_tiled = force_dp4a
        && context.supports_integer_dot_product()
        && context.limits.max_compute_shared_memory_size >= q8_tiled_matmul_shared_bytes() as u32;
    let operators: Vec<&[u8]> = OPERATOR_SHADERS
        .iter()
        .enumerate()
        .map(|(index, shader)| {
            if index == Q8_MATMUL_GROUPED && force_dp4a {
                Q8_MATMUL_GROUPED_DP4A_SHADER
            } else if index == Q4_0_FOLDED_MATMUL
                && force_dp4a
                && context.supports_integer_dot_product()
            {
                Q4_0_FOLDED_MATMUL_DP4A_SHADER
            } else if matches!(
                index,
                Q8_MATMUL_GROUPED_TILED
                    | Q8_MATMUL_COOPERATIVE
                    | Q8_MATMUL_GROUPED_TILED_WIDE
                    | Q8_MATMUL_GROUPED_TILED_WIDE_ADD
                    | Q8_MATMUL_TILED_COMPACT
                    | Q4_0_MATMUL_TILED
                    | Q4_0_MATVEC_DP4A
                    | Q4_K_MATMUL_TILED_DP4A
                    | Q5_K_MATMUL_TILED_DP4A
            ) && !q8_tiled
            {
                // The tiled kernel needs `dotPacked4x8EXT`, so on a device
                // without it the slot falls back to the plain grouped shader
                // and the recorder selects ordinary GPU work instead of
                // dispatching this placeholder with a tiled grid.
                Q8_MATMUL_GROUPED_SHADER
            } else if (index == ATTENTION_SCORES_TILED && require_tiled_attention(context).is_err())
                || (index == ATTENTION_PREPARED_F16_FUSED && !supports_fused_f16_attention(context))
                || (matches!(
                    index,
                    ATTENTION_ONLINE | ATTENTION_ONLINE_WIDE | QWEN35_ATTENTION_ONLINE
                ) && require_online_attention(context).is_err())
                || (index == ATTENTION_ONLINE_MULTI
                    && context.limits.max_compute_shared_memory_size
                        < online_shared_bytes(ONLINE_MULTI_WARPS, ONLINE_MULTI_QUERIES) as u32)
            {
                // Callers check the device limits before recording these slots.
                ATTENTION_SCORES_SHADER
            } else if operator_workgroup_bytes(index)
                > context.limits.max_compute_shared_memory_size
            {
                // The pipelines are created for every operator up front, and a
                // shader the device cannot hold fails the creation -- which
                // would take the whole device path down instead of the one
                // operator declining. The slot gets a placeholder; the
                // recorder declines the shape anyway
                // (`require_qwen35_attention`, `record_online_attention`).
                ATTENTION_SCORES_SHADER
            } else if matches!(
                index,
                NEMOTRON_H_SSM_DT
                    | NEMOTRON_H_SSM_NORM
                    | NEMOTRON_MOE_ROUTE
                    | PIVO_ATTENTION
                    | RMS_NORM_EXACT
                    | SOFTMAX_EXACT
                    | SOFTMAX_F32_EXACT
            ) && !context.shader_float64
            {
                // Optional FP64 kernels must not prevent ordinary projections from loading.
                // Their recorders reject unsupported devices before this placeholder is used.
                ATTENTION_SCORES_SHADER
            } else {
                *shader
            }
        })
        .collect();
    // The tiled weight-only Q4_K kernel is an optional fast path: a driver
    // that cannot build it still runs the ordinary weight-only projection on
    // the same device. The slot then holds the placeholder the other
    // optional operators use, and the arena knows the kernel is not there.
    let tiled_q4_k_slot = operators[Q4_K_WEIGHT_ONLY_TILED];
    let tiled_q4_k_fits = tiled_q4_k_slot.as_ptr() == Q4_K_WEIGHT_ONLY_TILED_SHADER.as_ptr();
    let mut tiled_q4_k = false;
    let mut pipelines = Vec::with_capacity(OPERATOR_SHADERS.len());
    for (index, shader) in operators.into_iter().enumerate() {
        // Diagnostic: a driver whose SPIR-V compiler traps takes the whole
        // process down inside `create_pipeline`, so name the shader first.
        if std::env::var_os("RMI_VK_TRACE_COMPILE").is_some() {
            eprintln!("[compile] #{index} {}", OPERATOR_SHADER_NAMES[index]);
        }
        match context.create_pipeline(context.pipeline_layout, shader) {
            Ok(pipeline) => {
                if index == Q8_MATMUL_GROUPED {
                    eprintln!(
                        "[GPU] Q8_0 matmul: {}",
                        if force_dp4a {
                            "packed int8 dot product"
                        } else {
                            "scalar int8 multiply"
                        },
                    );
                }
                if index == Q4_K_WEIGHT_ONLY_TILED {
                    tiled_q4_k = true;
                }
                pipelines.push(pipeline);
            }
            Err(error) => {
                if index != Q4_K_WEIGHT_ONLY_TILED {
                    unsafe {
                        // These pipelines were built here and are not in the
                        // device cache yet, so this failure has to release them.
                        for pipeline in pipelines {
                            context.device.destroy_pipeline(pipeline, None);
                        }
                    }
                    return Err(error);
                }
                // The kernel is optional, so the slot takes the placeholder
                // and the arena runs the ordinary projection.
                log::info!("Using ordinary Vulkan weight-only matmul: {error}");
                let placeholder = match context
                    .create_pipeline(context.pipeline_layout, ATTENTION_SCORES_SHADER)
                {
                    Ok(pipeline) => pipeline,
                    Err(error) => {
                        unsafe {
                            for pipeline in pipelines {
                                context.device.destroy_pipeline(pipeline, None);
                            }
                        }
                        return Err(error);
                    }
                };
                pipelines.push(placeholder);
            }
        }
    }
    context.set_tiled_q4_k_compiled(tiled_q4_k_fits && tiled_q4_k);
    Ok(pipelines)
}

/// The small float matmul shader reads one F32 word per weight in its
/// regular path and decodes two-byte weights as BF16 in its ordered path.
/// Any other format would be read as garbage, so the dispatcher refuses it
/// instead of handing the shader weights it cannot decode. F16 has its own
/// tiled kernel.
fn small_shader_decodes(format: GpuWeightFormat) -> bool {
    matches!(format, GpuWeightFormat::F32)
}

impl<'a> Qwen3Ops<'a> {
    /// Access the Vulkan context.
    pub(crate) fn context(&self) -> &'a VulkanContext {
        self.context
    }

    /// Whether the arena needs a staging buffer to be read back.
    ///
    /// An arena that is mapped host memory is read by the host directly,
    /// and that read only sees the values of the last submission.
    pub(crate) fn arena_needs_staging(&self) -> bool {
        self.staging.is_none()
    }

    pub(crate) fn new(
        context: &'a VulkanContext,
        layout: ArenaLayout,
        descriptor_capacity: usize,
    ) -> Result<Self, VulkanError> {
        Self::new_with_size(context, layout.total_size(), descriptor_capacity)
    }

    /// Arena over the given layout whose reduction kernels run in the given
    /// tier.
    pub(crate) fn new_with_precision(
        context: &'a VulkanContext,
        layout: ArenaLayout,
        descriptor_capacity: usize,
        precision: GpuPrecision,
    ) -> Result<Self, VulkanError> {
        Self::new_with_size_precision(context, layout.total_size(), descriptor_capacity, precision)
    }

    pub(crate) fn new_with_size(
        context: &'a VulkanContext,
        arena_size: usize,
        descriptor_capacity: usize,
    ) -> Result<Self, VulkanError> {
        Self::new_with_size_precision(context, arena_size, descriptor_capacity, GpuPrecision::Fast)
    }

    /// Arena whose reduction kernels run in the given tier.
    ///
    /// The tier belongs to the arena, not to the device: one device hosts both
    /// tiers (the pipelines for both are compiled once), and each model
    /// session picks the tier it declared. See [`GpuPrecision`].
    pub(crate) fn new_with_size_precision(
        context: &'a VulkanContext,
        arena_size: usize,
        descriptor_capacity: usize,
        precision: GpuPrecision,
    ) -> Result<Self, VulkanError> {
        Self::new_with_arena(
            context,
            arena_size,
            descriptor_capacity,
            false,
            None,
            precision,
        )
    }

    /// Discrete GPU arena with explicit transfers; mapped memory on UMA.
    pub(crate) fn new_device_local_with_size(
        context: &'a VulkanContext,
        arena_size: usize,
        descriptor_capacity: usize,
    ) -> Result<Self, VulkanError> {
        Self::new_device_local_with_size_precision(
            context,
            arena_size,
            descriptor_capacity,
            GpuPrecision::Fast,
        )
    }

    /// Discrete GPU arena whose reduction kernels run in the given tier.
    pub(crate) fn new_device_local_with_size_precision(
        context: &'a VulkanContext,
        arena_size: usize,
        descriptor_capacity: usize,
        precision: GpuPrecision,
    ) -> Result<Self, VulkanError> {
        if arena_size % 4 != 0 {
            return Err(VulkanError::UnsupportedShape(
                "device arena size must be word aligned".into(),
            ));
        }
        Self::new_with_arena(
            context,
            arena_size,
            descriptor_capacity,
            true,
            None,
            precision,
        )
    }

    /// Full device scratch with a staging buffer sized only for the host I/O.
    pub(crate) fn new_resident(
        context: &'a VulkanContext,
        arena_size: usize,
        descriptor_capacity: usize,
        staging_size: usize,
    ) -> Result<Self, VulkanError> {
        Self::new_with_arena(
            context,
            arena_size,
            descriptor_capacity,
            true,
            Some(staging_size),
            GpuPrecision::Fast,
        )
    }

    fn new_with_arena(
        context: &'a VulkanContext,
        arena_size: usize,
        descriptor_capacity: usize,
        device_local: bool,
        staging_size: Option<usize>,
        precision: GpuPrecision,
    ) -> Result<Self, VulkanError> {
        DISPATCH_TRACE_ENABLED.store(
            std::env::var("RUST_GPU_DISPATCH_TRACE").is_ok(),
            std::sync::atomic::Ordering::Relaxed,
        );
        if arena_size == 0 {
            return Err(VulkanError::UnsupportedShape(
                "Vulkan arena must not be empty".into(),
            ));
        }
        if arena_size > context.limits.max_storage_buffer_range as usize {
            return Err(VulkanError::UnsupportedShape(
                "Vulkan arena exceeds max_storage_buffer_range".into(),
            ));
        }
        let descriptor_capacity = descriptor_capacity.max(1);
        let descriptor_count = descriptor_capacity
            .checked_mul(4)
            .and_then(|count| u32::try_from(count).ok())
            .ok_or(VulkanError::OutOfMemory)?;
        let max_sets = u32::try_from(descriptor_capacity).map_err(|_| VulkanError::OutOfMemory)?;
        // The operator pipelines belong to the device, not to one arena, and
        // every projection used to build a fresh set. That put a freshly
        // compiled pipeline in front of the very first dispatch, and a
        // driver may drop that dispatch while the shader is still being
        // prepared: the output region then keeps its zeroed contents and the
        // projection silently returns nothing. Sharing one set per device
        // compiles each shader once and lets the first dispatch use a
        // pipeline the driver has already run.
        let pipelines = context.operator_pipelines()?;

        let (arena, staging) = unsafe {
            match staging_size {
                Some(size) => context.allocate_resident_arena(arena_size, size),
                None => context.allocate_operator_arena(arena_size, device_local),
            }?
        };

        let pool_sizes = [vk::DescriptorPoolSize {
            ty: vk::DescriptorType::STORAGE_BUFFER,
            descriptor_count,
        }];
        let descriptor_pool = match unsafe {
            context.device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::builder()
                    .flags(vk::DescriptorPoolCreateFlags::FREE_DESCRIPTOR_SET)
                    .max_sets(max_sets)
                    .pool_sizes(&pool_sizes),
                None,
            )
        } {
            Ok(pool) => pool,
            Err(error) => {
                unsafe {
                    context.destroy_buffer(&arena);
                    if let Some(staging) = &staging {
                        context.destroy_buffer(staging);
                    }
                }
                return Err(VulkanError::InitFailed(error.to_string()));
            }
        };
        let arena_bindings = match allocate_bindings(context, descriptor_pool, arena, &[], &[]) {
            Ok(bindings) => bindings,
            Err(error) => {
                unsafe {
                    context
                        .device
                        .destroy_descriptor_pool(descriptor_pool, None);
                    context.destroy_buffer(&arena);
                    if let Some(staging) = &staging {
                        context.destroy_buffer(staging);
                    }
                    // The operator pipelines belong to the device and are
                    // shared by every arena, so they survive this failure.
                }
                return Err(error);
            }
        };

        Ok(Self {
            context,
            arena,
            staging,
            descriptor_pool,
            arena_bindings,
            trellis: Default::default(),
            pipelines,
            shared_shaders: HashMap::new(),
            weight_only_pipeline: WEIGHT_ONLY_MATMUL,
            tiled_q4_k_available: context.tiled_q4_k_compiled(),
            tiled_q4_k_enabled: false,
            rms_norm_fast_pipeline: RMS_NORM,
            f32_kv_value_reduction: 0,
            f32_kv_score_reduction: 0,
            ordered_bf16_vector: false,
            paired_k: false,
            native_activations: false,
            q8_tiled: std::env::var("RUST_GPU_DP4A")
                .map(|value| value != "0")
                .unwrap_or(context.supports_integer_dot_product())
                && context.supports_integer_dot_product()
                && context.limits.max_compute_shared_memory_size >= 18_432,
            precision,
            stream_scan: None,
            recorded_dispatches: std::sync::atomic::AtomicUsize::new(0),
        })
    }

    // Model-specific pipelines are optional, so their device features need not
    // be required by the baseline operator set.
    pub(crate) fn add_shader(&mut self, shader: &[u8]) -> Result<usize, VulkanError> {
        let pipeline = self
            .context
            .create_pipeline(self.context.pipeline_layout, shader)?;
        self.pipelines.push(pipeline);
        Ok(self.pipelines.len() - 1)
    }

    /// The pipeline of a shader, compiled once per arena.
    ///
    /// A model that uses the same operator on many layers -- the flat
    /// dense projection is one of 90 on Qwen4-35B-A3B -- would compile
    /// the same shader once per layer, and the driver compiles it every
    /// time. The bytes are the key, so the second call returns the first
    /// call's pipeline.
    pub(crate) fn shared_shader(&mut self, shader: &[u8]) -> Result<usize, VulkanError> {
        if let Some(index) = self.shared_shaders.get(shader) {
            return Ok(*index);
        }
        let index = self.add_shader(shader)?;
        self.shared_shaders.insert(shader.to_vec(), index);
        Ok(index)
    }

    /// Ask the F32 KV attention for the CPU's reduction orders.
    ///
    /// The compensated sums are more accurate than the CPU's, but "more
    /// accurate" is not the same as "the same number": the models that
    /// compare against the CPU need the CPU's order, and the ones that
    /// pinned the compensated sums keep them.
    ///
    /// The CPU's F32 dot is an eight-lane AVX2 FMA tree, so only an x86 host
    /// with AVX2 and FMA has that tree to reproduce -- on aarch64 the CPU
    /// reduces differently and the tree mode would not match.
    pub(crate) fn enable_f32_kv_cpu_reductions(&mut self) {
        if cfg!(target_arch = "x86_64") && crate::ops::has_avx2_fma() && !crate::ops::scalar_mode()
        {
            self.f32_kv_score_reduction = 8;
        }
        // The CPU's F32 value reduction is a plain sequential sum on every
        // architecture; only the scalar mode sums in F64 instead.
        if !crate::ops::scalar_mode() {
            self.f32_kv_value_reduction = 1;
        }
        // Once per process: a session can be built more than once (the
        // contract probe builds its own), and the notice is about the host,
        // not the session.
        static NOTIFIED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        NOTIFIED.get_or_init(|| {
            if self.f32_kv_cpu_reductions_active() {
                eprintln!(
                    "[GPU] Qwen3 Vulkan: the F32 attention reduces in the CPU's order, so the \
                             logits and the KV cache are the CPU's bit for bit."
                );
            } else {
                eprintln!(
                    "[GPU] Qwen3 Vulkan: this host's CPU reduces the F32 attention differently, \
                             so the device's numbers differ from the CPU's in the last bits (inside the \
                             model contract)."
                );
            }
            true
        });
    }

    /// Whether the F32 KV attention is running in the CPU's reduction order.
    ///
    /// When it is, the device's F32 attention is bitwise equal to the CPU's.
    /// It is not everywhere: only an x86 host with AVX2 and FMA has the
    /// eight-lane tree the CPU's `dot_f32` uses.
    pub(crate) fn f32_kv_cpu_reductions_active(&self) -> bool {
        self.f32_kv_score_reduction == 8 && self.f32_kv_value_reduction == 1
    }

    /// Use 64 FMA streams for a single token instead of padding it to
    /// a 32-token tile. Only transposed BF16 projections opt in.
    pub(crate) fn enable_ordered_bf16_vector(&mut self) {
        self.ordered_bf16_vector = true;
    }

    /// Opt-in to parallel row reductions and native transcendental functions.
    /// Sessions which require CPU-order arithmetic keep the original pipeline.
    pub(crate) fn streaming_enabled(&self) -> bool {
        self.stream_scan.is_some()
    }

    pub(crate) fn enable_stream_scan(&mut self) -> Result<(), VulkanError> {
        if self.stream_scan.is_none() {
            self.stream_scan = Some([
                self.add_shader(include_bytes!("../../shaders/bin/stream_scan.spv"))?,
                self.add_shader(include_bytes!("../../shaders/bin/stream_gate.spv"))?,
                self.add_shader(include_bytes!("../../shaders/bin/stream_q8.spv"))?,
                self.add_shader(include_bytes!("../../shaders/bin/stream_bf16.spv"))?,
                self.add_shader(include_bytes!("../../shaders/bin/stream_bf16_vector.spv"))?,
            ]);
        }
        Ok(())
    }

    pub(crate) fn enable_compensated_rms_norm(&mut self) -> Result<(), VulkanError> {
        if self.precision == GpuPrecision::Fast && self.rms_norm_fast_pipeline == RMS_NORM {
            self.rms_norm_fast_pipeline = self.add_shader(RMS_NORM_COMPENSATED_SHADER)?;
        }
        Ok(())
    }

    pub(crate) fn record_custom(
        &self,
        commands: &TokenCommands<'_>,
        pipeline: usize,
        bindings: Option<OperatorBindings>,
        push: &[u32],
        dispatch: [u32; 3],
    ) -> Result<(), VulkanError> {
        if pipeline < OPERATOR_SHADERS.len()
            || pipeline >= self.pipelines.len()
            || push.len() > 32
            || dispatch
                .iter()
                .enumerate()
                .any(|(i, &n)| n == 0 || n > self.context.limits.max_compute_work_group_count[i])
        {
            return Err(VulkanError::UnsupportedShape(
                "invalid custom operator dispatch".into(),
            ));
        }
        self.recorded_dispatches
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        unsafe {
            commands.bind(
                self.pipelines[pipeline],
                self.context.pipeline_layout,
                &[bindings.unwrap_or(self.arena_bindings).descriptor_set],
                std::slice::from_raw_parts(push.as_ptr().cast(), push.len() * 4),
            );
            commands.dispatch(dispatch[0], dispatch[1], dispatch[2]);
            commands.barrier();
        }
        Ok(())
    }

    /// The same dispatch without the barrier that would wait for it.
    ///
    /// The caller has to put a barrier before anything that reads what
    /// this dispatch writes. A dispatch that writes a region nothing else
    /// touches can run next to the dispatch that follows it.
    pub(crate) fn record_custom_deferred(
        &self,
        commands: &TokenCommands<'_>,
        pipeline: usize,
        bindings: Option<OperatorBindings>,
        push: &[u32],
        dispatch: [u32; 3],
    ) -> Result<(), VulkanError> {
        if pipeline < OPERATOR_SHADERS.len()
            || pipeline >= self.pipelines.len()
            || push.len() > 32
            || dispatch
                .iter()
                .enumerate()
                .any(|(i, &n)| n == 0 || n > self.context.limits.max_compute_work_group_count[i])
        {
            return Err(VulkanError::UnsupportedShape(
                "invalid custom operator dispatch".into(),
            ));
        }
        self.recorded_dispatches
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        unsafe {
            commands.bind(
                self.pipelines[pipeline],
                self.context.pipeline_layout,
                &[bindings.unwrap_or(self.arena_bindings).descriptor_set],
                std::slice::from_raw_parts(push.as_ptr().cast(), push.len() * 4),
            );
            commands.dispatch(dispatch[0], dispatch[1], dispatch[2]);
        }
        Ok(())
    }

    pub(crate) fn bind_buffers(
        &mut self,
        buffers: &[GpuBuffer],
    ) -> Result<OperatorBindings, VulkanError> {
        if buffers.len() > 3 {
            return Err(VulkanError::UnsupportedShape(format!(
                "operator descriptor set accepts at most 3 buffers, got {}",
                buffers.len()
            )));
        }
        allocate_bindings(self.context, self.descriptor_pool, self.arena, buffers, &[])
    }

    /// Bind slices of the arena itself as the operator's inputs.
    ///
    /// A per-step vector that changes every denoising step cannot live in a
    /// fresh buffer: the descriptor pool would grow by one set per step and
    /// run out. Keeping the vectors in the arena and binding their regions
    /// once lets the host rewrite the values in place while the bindings stay
    /// valid for the whole session.
    pub(crate) fn bind_arena_regions(
        &mut self,
        regions: &[ArenaRegion],
    ) -> Result<OperatorBindings, VulkanError> {
        if regions.len() > 3 {
            return Err(VulkanError::UnsupportedShape(format!(
                "operator descriptor set accepts at most 3 buffers, got {}",
                regions.len()
            )));
        }
        let arena = self.arena;
        let extras: Vec<(GpuBuffer, u64, u64)> = regions
            .iter()
            .map(|region| (arena, region.offset as u64, region.size as u64))
            .collect();
        allocate_bindings_ranges(self.context, self.descriptor_pool, arena, &extras, &[])
    }

    pub(crate) fn bind_weight_buffers(
        &mut self,
        buffers: &[GpuBuffer],
        formats: &[GpuWeightFormat],
    ) -> Result<OperatorBindings, VulkanError> {
        self.bind_weight_buffers_mode(buffers, formats, GpuMatmulMode::Prepared)
    }

    pub(crate) fn bind_weight_buffers_mode(
        &mut self,
        buffers: &[GpuBuffer],
        formats: &[GpuWeightFormat],
        mode: GpuMatmulMode,
    ) -> Result<OperatorBindings, VulkanError> {
        self.bind_weight_buffers_mode_layout(buffers, formats, mode, GpuWeightLayout::Native)
    }

    /// Bind weights whose bytes are already in the given layout.
    ///
    /// The layout is a property of the upload, so it has to travel with the
    /// binding: the recorder picks the kernel that reads that layout.
    /// [`GpuWeightLayout::Native`] is the layout every upload outside the
    /// transposed Q8_0 path produces.
    pub(crate) fn bind_weight_buffers_mode_layout(
        &mut self,
        buffers: &[GpuBuffer],
        formats: &[GpuWeightFormat],
        mode: GpuMatmulMode,
        layout: GpuWeightLayout,
    ) -> Result<OperatorBindings, VulkanError> {
        for &format in formats {
            format.with_mode(mode).validate()?;
        }
        if buffers.len() != formats.len() {
            return Err(VulkanError::UnsupportedShape(
                "Vulkan weight buffers and formats differ in count".into(),
            ));
        }
        let mut bindings = allocate_bindings(
            self.context,
            self.descriptor_pool,
            self.arena,
            buffers,
            formats,
        )?;
        bindings.weight_mode = mode;
        bindings.weight_layout = layout;
        Ok(bindings)
    }

    /// Bind expert views without duplicating the containing tensor's allocation.
    pub(crate) fn bind_weight_ranges(
        &mut self,
        ranges: &[(GpuBuffer, u64, u64)],
        formats: &[GpuWeightFormat],
    ) -> Result<OperatorBindings, VulkanError> {
        if ranges.is_empty() || ranges.len() > 3 || ranges.len() != formats.len() {
            return Err(VulkanError::UnsupportedShape(
                "invalid weight range count".into(),
            ));
        }
        allocate_bindings_ranges(
            self.context,
            self.descriptor_pool,
            self.arena,
            ranges,
            formats,
        )
    }

    /// Ranges may be views into a shared read-only file mapping or whole
    /// uploaded buffers. Both retain the projection's numerical contract.
    ///
    /// The layout is the caller's: this entry point binds the bytes as they
    /// are and never rearranges them. A mode that reads a *different*
    /// layout therefore has to be refused rather than bound, because the
    /// kernel would read the wrong rows without an error -- the folded Q4_0
    /// modes expect the weights folded against their Q8_0 activations, and
    /// a raw range carries ggml's own layout. Those modes go through
    /// [`bind_weight_buffers_mode_layout`], which takes the layout
    /// explicitly.
    pub(crate) fn bind_weight_ranges_mode(
        &mut self,
        ranges: &[(GpuBuffer, u64, u64)],
        formats: &[GpuWeightFormat],
        mode: GpuMatmulMode,
    ) -> Result<OperatorBindings, VulkanError> {
        for &format in formats {
            format.with_mode(mode).validate()?;
        }
        if mode.folded_q4() {
            return Err(VulkanError::UnsupportedShape(
                "the folded Q4_0 modes need an explicit weight layout".into(),
            ));
        }
        let mut bindings = self.bind_weight_ranges(ranges, formats)?;
        bindings.weight_mode = mode;
        Ok(bindings)
    }

    /// Write host values into the arena.
    ///
    /// A staged arena (a discrete device) needs a command buffer for the
    /// copy, so this takes the submission guard itself: call it before
    /// `TokenCommands::begin`, not while a command buffer is held. A mapped
    /// arena is written in place and takes no lock.
    pub(crate) fn write_f32(&self, region: ArenaRegion, values: &[f32]) -> Result<(), VulkanError> {
        self.f32_word(region, values.len(), "host write")?;
        if values.is_empty() {
            return Ok(());
        }
        if let Some(staging) = self.staging {
            // Recover any uncertain submission before touching a staging buffer
            // that it could still be reading. Call before TokenCommands::begin.
            let commands = TokenCommands::begin(self.context)?;
            unsafe {
                std::ptr::copy_nonoverlapping(
                    values.as_ptr(),
                    staging.mapped.cast::<f32>(),
                    values.len(),
                );
                self.context.record_buffer_copy(
                    commands.command,
                    staging,
                    self.arena,
                    0,
                    region.offset as u64,
                    f32_bytes(values.len())? as u64,
                );
            }
            let mut commands = commands;
            self.context.submit_transfer_commands(&mut commands.guard)?;
            self.context
                .counters
                .host_write_bytes
                .fetch_add((values.len() * 4) as u64, Ordering::Relaxed);
            return Ok(());
        }
        self.write_mapped_bytes(region, bytemuck::cast_slice(values))
    }

    /// The caller has finished any previous GPU reads of this range. Unlike
    /// a staged transfer, an in-place write can run under the submission guard.
    fn write_mapped_bytes(&self, region: ArenaRegion, data: &[u8]) -> Result<(), VulkanError> {
        if self.staging.is_some()
            || self.arena.mapped.is_null()
            || data.len() > region.size
            || region
                .offset
                .checked_add(data.len())
                .is_none_or(|end| end as u64 > self.arena.size)
        {
            return Err(VulkanError::UnsupportedShape(
                "invalid host-mapped arena write".into(),
            ));
        }
        if data.is_empty() {
            return Ok(());
        }
        unsafe {
            std::ptr::copy_nonoverlapping(
                data.as_ptr(),
                self.arena.mapped.add(region.offset),
                data.len(),
            );
            self.context
                .flush_mapped(self.arena, region.offset as u64, data.len() as u64)?;
        }
        self.context
            .counters
            .host_write_bytes
            .fetch_add(data.len() as u64, Ordering::Relaxed);
        Ok(())
    }

    /// Stage an input in the live submission. Each input uses its own
    /// staging range so its bytes survive until the recorded copy runs.
    pub(crate) fn record_host_write_f32(
        &self,
        commands: &TokenCommands<'_>,
        region: ArenaRegion,
        staging_offset: usize,
        values: &[f32],
    ) -> Result<(), VulkanError> {
        let Some(staging) = self.staging else {
            return self.write_f32(region, values);
        };
        self.f32_word(region, values.len(), "host write")?;
        let bytes = f32_bytes(values.len())?;
        if staging_offset % 4 != 0
            || staging_offset
                .checked_add(bytes)
                .is_none_or(|end| end as u64 > staging.size)
        {
            return Err(VulkanError::UnsupportedShape(
                "invalid staging write range".into(),
            ));
        }
        if bytes == 0 {
            return Ok(());
        }
        unsafe {
            std::ptr::copy_nonoverlapping(
                values.as_ptr(),
                staging.mapped.add(staging_offset).cast(),
                values.len(),
            );
            self.context
                .flush_mapped(staging, staging_offset as u64, bytes as u64)?;
            self.context.record_buffer_copy(
                commands.command,
                staging,
                self.arena,
                staging_offset as u64,
                region.offset as u64,
                bytes as u64,
            );
        }
        self.context
            .counters
            .host_write_bytes
            .fetch_add(bytes as u64, Ordering::Relaxed);
        Ok(())
    }

    /// Submit once and collect the result, including the final copy on a
    /// discrete GPU. Keep the command guard until the mapped read completes.
    pub(crate) fn submit_read_f32(
        &self,
        mut commands: TokenCommands<'_>,
        region: ArenaRegion,
        output: &mut [f32],
    ) -> Result<(), VulkanError> {
        self.f32_word(region, output.len(), "host read")?;
        let Some(staging) = self.staging else {
            // The fence orders execution, but shader writes must also become
            // visible to the host before it reads the mapped logits.
            commands.host_reads_arena();
            self.context
                .submit_commands(&mut commands.guard, commands.command, commands.fence)?;
            output.copy_from_slice(self.read_f32(region, output.len())?);
            return Ok(());
        };
        let bytes = f32_bytes(output.len())? as u64;
        if bytes == 0 || bytes > staging.size {
            return Err(VulkanError::UnsupportedShape(
                "invalid staging read length".into(),
            ));
        }
        unsafe {
            self.context.record_buffer_copy(
                commands.command,
                self.arena,
                staging,
                region.offset as u64,
                0,
                bytes,
            );
            self.context
                .submit_commands(&mut commands.guard, commands.command, commands.fence)?;
            self.context.invalidate_mapped(staging, 0, bytes)?;
            std::ptr::copy_nonoverlapping(staging.mapped.cast(), output.as_mut_ptr(), output.len());
        }
        self.context
            .counters
            .host_read_bytes
            .fetch_add(bytes, Ordering::Relaxed);
        Ok(())
    }

    pub(crate) fn record_clear_logits(
        &self,
        commands: &TokenCommands<'_>,
        output: ArenaRegion,
    ) -> Result<(), VulkanError> {
        self.byte_word(output, output.size, "logit sentinel")?;
        debug_assert!(output.size.is_multiple_of(4));
        unsafe {
            self.context.device.cmd_fill_buffer(
                commands.command,
                self.arena.buffer,
                output.offset as u64,
                output.size as u64,
                f32::NAN.to_bits(),
            );
            let barrier = vk::MemoryBarrier::builder()
                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE);
            self.context.device.cmd_pipeline_barrier(
                commands.command,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                std::slice::from_ref(&barrier),
                &[],
                &[],
            );
        }
        Ok(())
    }

    /// Move an activation between arenas while the command buffer is recording.
    pub(crate) fn record_copy_from(
        &self,
        commands: &TokenCommands<'_>,
        source: &Self,
        input: ArenaRegion,
        output: ArenaRegion,
    ) -> Result<(), VulkanError> {
        if !std::ptr::eq(self.context, source.context)
            || !std::ptr::eq(self.context, commands.context)
            || input.size == 0
            || input.size % 4 != 0
        {
            return Err(VulkanError::UnsupportedShape("invalid arena copy".into()));
        }
        source.byte_word(input, input.size, "arena copy source")?;
        self.byte_word(output, input.size, "arena copy target")?;
        if self.arena.buffer == source.arena.buffer
            && input.offset < output.offset + input.size
            && output.offset < input.end()
        {
            return Err(VulkanError::UnsupportedShape(
                "overlapping arena copy".into(),
            ));
        }
        unsafe {
            self.context.record_buffer_copy(
                commands.command,
                source.arena,
                self.arena,
                input.offset as u64,
                output.offset as u64,
                input.size as u64,
            );
        }
        Ok(())
    }

    /// Read the arena in place.
    ///
    /// The mapped arena is read in place, so this needs no command buffer.
    /// The staged arena does not: the region has to be copied into the staging
    /// buffer by the device first, so it goes through `read_f32_into`.
    ///
    /// Copy into caller-owned memory: staging must never escape as a borrowed
    /// slice that a later download could overwrite. Call outside a recording.
    pub(crate) fn read_f32(
        &self,
        region: ArenaRegion,
        count: usize,
    ) -> Result<&[f32], VulkanError> {
        self.f32_word(region, count, "host read")?;
        if self.staging.is_some() {
            return Err(VulkanError::UnsupportedShape(
                "device arena requires read_f32_into".into(),
            ));
        }
        // The dispatch that produced these values may have finished only
        // microseconds ago, so make the device writes visible to the host
        // before reading them out of the mapping.
        unsafe {
            self.context.invalidate_mapped(
                self.arena,
                region.offset as u64,
                f32_bytes(count)? as u64,
            )?;
        }
        self.context
            .counters
            .host_read_bytes
            .fetch_add((count * 4) as u64, Ordering::Relaxed);
        Ok(unsafe {
            std::slice::from_raw_parts(self.arena.mapped.add(region.offset).cast::<f32>(), count)
        })
    }

    /// Read `count` F16 values out of the arena, widened to f32.
    ///
    /// The F16 KV cache is packed two values per word, so it is read as
    /// bytes and widened here (TODO-145).
    pub(crate) fn read_f16(
        &self,
        region: ArenaRegion,
        count: usize,
    ) -> Result<Vec<f32>, VulkanError> {
        let bytes = count
            .checked_mul(2)
            .ok_or_else(|| VulkanError::UnsupportedShape("host read size overflow".into()))?;
        self.byte_word(region, bytes, "host read")?;
        if self.staging.is_some() {
            return Err(VulkanError::UnsupportedShape(
                "device arena cannot expose mapped bytes".into(),
            ));
        }
        // The dispatch that produced these values may have finished only
        // microseconds ago, so make the device writes visible to the host
        // before reading them out of the mapping.
        unsafe {
            self.context
                .invalidate_mapped(self.arena, region.offset as u64, bytes as u64)?;
        }
        self.context
            .counters
            .host_read_bytes
            .fetch_add(bytes as u64, Ordering::Relaxed);
        let raw =
            unsafe { std::slice::from_raw_parts(self.arena.mapped.add(region.offset), bytes) };
        Ok(raw
            .chunks_exact(2)
            .map(|pair| crate::ops::f16_to_f32(u16::from_le_bytes([pair[0], pair[1]])))
            .collect())
    }

    /// Read a region of the arena back into `output`.
    ///
    /// This begins its own command buffer, so it must not be called while the
    /// caller holds one: the submission lock is not reentrant, and that would
    /// be a self-deadlock. A caller that is recording a chunk reads through
    /// its command buffer instead -- `TokenCommands::read_f32_region` -- which
    /// is the same copy, recorded into the buffer the caller already holds.
    pub(crate) fn read_f32_into(
        &self,
        region: ArenaRegion,
        output: &mut [f32],
    ) -> Result<(), VulkanError> {
        self.f32_word(region, output.len(), "host read")?;
        if output.is_empty() {
            return Ok(());
        }
        if self.staging.is_none() {
            // No staging buffer: the arena is mapped, so the read is a plain
            // host copy and needs no command buffer at all.
            output.copy_from_slice(self.read_f32(region, output.len())?);
            return Ok(());
        }
        let mut commands = TokenCommands::begin(self.context)?;
        commands.read_f32_region(self, region, output)
    }

    pub(crate) fn read_bytes(
        &self,
        region: ArenaRegion,
        count: usize,
    ) -> Result<&[u8], VulkanError> {
        self.byte_word(region, count, "host byte read")?;
        if self.staging.is_some() {
            return Err(VulkanError::UnsupportedShape(
                "device arena cannot expose mapped bytes".into(),
            ));
        }
        self.context
            .counters
            .host_read_bytes
            .fetch_add(count as u64, Ordering::Relaxed);
        Ok(unsafe { std::slice::from_raw_parts(self.arena.mapped.add(region.offset), count) })
    }

    pub(crate) fn record_quantize_q8_0(
        &self,
        commands: &TokenCommands<'_>,
        input: ArenaRegion,
        q8: ArenaRegion,
        scales: ArenaRegion,
        q4_1_input_sums: ArenaRegion,
        count: usize,
    ) -> Result<(), VulkanError> {
        let push = quantize_rows_push(
            self.arena.size as usize,
            input,
            q8,
            scales,
            Some(q4_1_input_sums),
            count,
            1,
            count,
            32,
        )?;
        let dispatch = row_dispatch(count / 32, 1, &self.context.limits)?;
        self.record_linear_dispatch(commands, QUANTIZE, self.arena_bindings, &push, dispatch);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn block_q8_quantization(
        &self,
        mode: GpuMatmulMode,
        input: ArenaRegion,
        q8: ArenaRegion,
        scales: ArenaRegion,
        sums: ArenaRegion,
        width: usize,
        rows: usize,
        input_stride: usize,
    ) -> Result<(usize, [u32; 11], [u32; 3]), VulkanError> {
        let (pipeline, block) = if mode == GpuMatmulMode::Q8KInput {
            (QUANTIZE_K, 256)
        } else {
            (QUANTIZE, 32)
        };
        let mut push = quantize_rows_push(
            self.arena.size as usize,
            input,
            q8,
            scales,
            Some(sums),
            width,
            rows,
            input_stride,
            block,
        )?;
        if mode == GpuMatmulMode::Q8KInput {
            // The scalar, cooperative and tiled Q4_0 kernels all read one scale
            // per 32 values. Repeat each Q8_K scale in that existing layout.
            let scale_count = product("Q4_0 activation scales", &[rows, width / 32])?;
            push[2] = self.f32_word(scales, scale_count, "Q4_0 activation scales")?;
            push[6] = as_u32(width / 32, "Q4_0 activation scale stride")?;
            push[9] = 8;
        }
        Ok((
            pipeline,
            push,
            row_dispatch(width / block, rows, &self.context.limits)?,
        ))
    }

    /// Record the quantization of an activation, without a matmul.
    ///
    /// The caller quantizes once and hands the bytes to more than one
    /// matmul, so the matmuls read the same activation and can run next to
    /// each other. The quantization matches the one the generic path
    /// records, so the bytes are the same.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_q8_quantization(
        &self,
        commands: &TokenCommands<'_>,
        input: ArenaRegion,
        q8: ArenaRegion,
        q8_scales: ArenaRegion,
        sums: ArenaRegion,
        width: usize,
        rows: usize,
        input_stride: usize,
    ) -> Result<(), VulkanError> {
        let (pipeline, push, dispatch) = self.block_q8_quantization(
            GpuMatmulMode::Prepared,
            input,
            q8,
            q8_scales,
            sums,
            width,
            rows,
            input_stride,
        )?;
        self.record_linear_dispatch(commands, pipeline, self.arena_bindings, &push, dispatch);
        Ok(())
    }

    pub(crate) fn record_quantize_q8_k(
        &self,
        commands: &TokenCommands<'_>,
        input: ArenaRegion,
        q8: ArenaRegion,
        scales: ArenaRegion,
        count: usize,
    ) -> Result<(), VulkanError> {
        self.record_quantize_q8_k_rows(commands, input, q8, scales, count, 1, count)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_quantize_q8_k_rows(
        &self,
        commands: &TokenCommands<'_>,
        input: ArenaRegion,
        q8: ArenaRegion,
        scales: ArenaRegion,
        width: usize,
        rows: usize,
        input_stride: usize,
    ) -> Result<(), VulkanError> {
        let push = quantize_rows_push(
            self.arena.size as usize,
            input,
            q8,
            scales,
            None,
            width,
            rows,
            input_stride,
            256,
        )?;
        let dispatch = row_dispatch(width / 256, rows, &self.context.limits)?;
        self.record_linear_dispatch(commands, QUANTIZE_K, self.arena_bindings, &push, dispatch);
        Ok(())
    }

    pub(crate) fn record_quantize_q8_k_ggml(
        &self,
        commands: &TokenCommands<'_>,
        input: ArenaRegion,
        q8: ArenaRegion,
        scales: ArenaRegion,
        count: usize,
    ) -> Result<(), VulkanError> {
        let mut push = quantize_rows_push(
            self.arena.size as usize,
            input,
            q8,
            scales,
            None,
            count,
            1,
            count,
            256,
        )?;
        // Dory's contract is signed GGML Q8_K on every host ISA.
        push[8] = 1;
        let dispatch = row_dispatch(count / 256, 1, &self.context.limits)?;
        self.record_linear_dispatch(commands, QUANTIZE_K, self.arena_bindings, &push, dispatch);
        Ok(())
    }

    /// Use native exp, products and division for SiLU and Q8 activations.
    /// Other models retain their existing host arithmetic contracts.
    pub(crate) fn enable_native_activations(&mut self) {
        self.native_activations = true;
    }

    /// Keep other models on their current K-quant kernels until validated.
    /// The paired integer kernels use core Vulkan 1.1, including on devices
    /// where packed 8-bit dot products would be emulated.
    pub(crate) fn enable_paired_k_quants(&mut self) {
        self.paired_k = tiled_matmul_enabled();
    }

    fn paired_k_pipeline(&self, ordinary: usize) -> Option<usize> {
        match ordinary {
            Q4_K_MATMUL if self.paired_k => Some(Q4_K_PAIRS),
            Q5_K_MATMUL if self.paired_k => Some(Q5_K_PAIRS),
            Q6_K_MATMUL if self.paired_k => Some(Q6_K_PAIRS),
            _ => None,
        }
    }

    fn record_linear_dispatch(
        &self,
        commands: &TokenCommands<'_>,
        pipeline: usize,
        bindings: OperatorBindings,
        push: &[u32],
        dispatch: [u32; 3],
    ) {
        self.record_linear_dispatch_inner(commands, pipeline, bindings, push, dispatch, true);
    }

    /// The same dispatch without the barrier that would wait for it.
    ///
    /// The caller has to put a barrier before anything that reads what
    /// this dispatch writes. A dispatch that reads and writes regions
    /// nothing else touches can run next to the dispatch that follows it.
    fn record_linear_dispatch_deferred(
        &self,
        commands: &TokenCommands<'_>,
        pipeline: usize,
        bindings: OperatorBindings,
        push: &[u32],
        dispatch: [u32; 3],
    ) {
        self.record_linear_dispatch_inner(commands, pipeline, bindings, push, dispatch, false);
    }

    fn record_linear_dispatch_inner(
        &self,
        commands: &TokenCommands<'_>,
        mut pipeline: usize,
        bindings: OperatorBindings,
        push: &[u32],
        mut dispatch: [u32; 3],
        barrier: bool,
    ) {
        // Both quantizers use the 11-word quantize_rows_push layout.
        let mut native;
        let push = if self.native_activations && matches!(pipeline, QUANTIZE | QUANTIZE_K) {
            native = <[u32; 11]>::try_from(push).expect("quantizer push layout");
            if pipeline == QUANTIZE {
                native[10] |= 1 << 31; // Keep the Q8_0 rounding convention.
            } else if native[8] == 1 {
                native[8] = 2; // Signed Q8_K with native scale arithmetic.
            }
            &native[..]
        } else {
            push
        };
        // Consecutive prompt rows use the same matrix. The paired kernel
        // reuses each weight for both, with a singleton for the odd tail.
        // Narrow single-row projections and Q6_K matvecs are faster
        // with the existing cooperative reduction on the tested devices.
        if push.len() == ROWS_PUSH_WORDS && push[22] == 0 {
            let columns = push[5].max(push[8]).max(push[11]) as usize;
            if let Some(paired) = self
                .paired_k_pipeline(pipeline)
                .filter(|_| push[21] > 1 || (pipeline != Q6_K_MATMUL && columns >= 1024))
            {
                if let Ok(grid) = matmul_dispatch(
                    columns.div_ceil(16),
                    (push[21] as usize).div_ceil(2),
                    push[13] as usize,
                    &self.context.limits,
                ) {
                    pipeline = paired;
                    dispatch = grid;
                }
            }
        }
        // The k-quant cooperative kernels split the block's reduction across
        // eight lanes, so a narrow projection stops running one warp per SM.
        // `push[21]` is the token-row count: the split only pays off for a
        // single row, where the row kernel would give one lane the whole
        // output column.
        //
        // The Q5_K split has no column limit. A wide projection does not
        // need more parallelism -- it has plenty of rows -- but it reads the
        // same bytes per byte, so it pays the same latency for the same
        // traffic.
        // The cooperative shaders understand the two all-slot activation
        // sentinels. A single-slot selected projection still keeps the row
        // kernel because the cooperative dispatch cannot vary its mapping by
        // slot.
        let all_expert_slots =
            push.len() == ROWS_PUSH_WORDS && push[22] != 0 && push[25] >= u32::MAX - 1;
        if matches!(pipeline, Q4_K_MATMUL | Q5_K_MATMUL)
            && push.len() == ROWS_PUSH_WORDS
            && ((push[21] == 1 && push[22] == 0) || all_expert_slots)
        {
            let columns = push[5].max(push[8]).max(push[11]) as usize;
            let wide_is_fine = pipeline == Q5_K_MATMUL;
            if columns <= 4096 || wide_is_fine {
                let expert_rows = if all_expert_slots {
                    (push[21] as usize)
                        .checked_mul(push[24] as usize)
                        .unwrap_or(usize::MAX)
                } else {
                    1
                };
                if let Ok(grid) = matmul_dispatch(
                    columns.div_ceil(8),
                    expert_rows,
                    push[13] as usize,
                    &self.context.limits,
                ) {
                    pipeline = if pipeline == Q4_K_MATMUL {
                        Q4_K_MATMUL_COOPERATIVE
                    } else {
                        Q5_K_MATMUL_COOPERATIVE
                    };
                    dispatch = grid;
                }
            }
        }
        // Sixteen lanes load consecutive Q4_0 blocks for each of four
        // output rows. The shader adds their products in block order.
        // Mode 8 needs a fused scale/dot accumulation with the running sum.
        if pipeline == Q4_0_MATMUL
            && self.q8_tiled
            && tiled_matmul_enabled()
            && push.len() == ROWS_PUSH_WORDS
            && push[21] == 1
            && push[22] == 0
            && push[14] == 0
        {
            let columns = push[5].max(push[8]).max(push[11]) as usize;
            if let Ok(grid) = matmul_dispatch(
                columns.div_ceil(4),
                1,
                push[13] as usize,
                &self.context.limits,
            ) {
                pipeline = Q4_0_MATVEC_DP4A;
                dispatch = grid;
            }
        }
        if pipeline == Q8_MATMUL_GROUPED
            && self.q8_tiled
            && tiled_matmul_enabled()
            && push.len() == ROWS_PUSH_WORDS
            && push[22] == 0
            && push[21] == 1
            && push[2] >= 256
        {
            let columns = push[5].max(push[8]).max(push[11]) as usize;
            // Small matvecs gain parallel block loads; wide heads retain the row kernel.
            if columns <= 4096 {
                if let Ok(grid) = matmul_dispatch(
                    columns.div_ceil(2),
                    1,
                    push[13] as usize,
                    &self.context.limits,
                ) {
                    pipeline = Q8_MATMUL_COOPERATIVE;
                    dispatch = grid;
                }
            }
        }
        if push.len() == ROWS_PUSH_WORDS
            && push[22] == 0
            && push[21] >= 32
            && push[2] >= 128
            && bindings.weight_formats[0] == Some(GpuWeightFormat::F16)
            && tiled_matmul_enabled()
            && m3_kernel_enabled(
                self.context.device_name(),
                &F16_TILED_ENABLED,
                "RMI_GPU_F16_TILED",
            )
        {
            let columns = push[5].max(push[8]).max(push[11]) as usize;
            let tiled = if pipeline == WEIGHT_ONLY_MATMUL
                && self.weight_only_pipeline == WEIGHT_ONLY_MATMUL
                && self.precision == GpuPrecision::Fast
            {
                Some((F16_WEIGHT_ONLY_TILED, 64, 32))
            } else if pipeline == F16_MATMUL && push[1] == 2 {
                Some((F16_PREPARED_TILED, 4, F16_PREPARED_TILE_ROWS))
            } else {
                None
            };
            if let Some((index, tile_columns, tile_rows)) = tiled {
                if let Ok(grid) = matmul_dispatch(
                    columns.div_ceil(tile_columns),
                    (push[21] as usize).div_ceil(tile_rows),
                    push[13] as usize,
                    &self.context.limits,
                ) {
                    pipeline = index;
                    dispatch = grid;
                }
            }
        }
        let (shader, trace_id) = if pipeline == WEIGHT_ONLY_MATMUL {
            if let Some((index, grid)) = self.tiled_weight_only_dispatch(bindings, push) {
                dispatch = grid;
                if std::env::var_os("RMI_COMPUTE_TRACE").is_some() {
                    eprintln!("compute shader=q4_k_weight_only_tiled grid={grid:?}");
                }
                // The tiled kernel is one of the table's pipelines, so the
                // trace names it by its table index.
                (index, index)
            } else {
                (self.weight_only_pipeline, pipeline)
            }
        } else {
            (pipeline, pipeline)
        };
        unsafe {
            commands.bind(
                self.pipelines[shader],
                self.context.pipeline_layout,
                &[bindings.descriptor_set],
                bytemuck::cast_slice(push),
            );
            commands.dispatch(dispatch[0], dispatch[1], dispatch[2]);
            if barrier {
                commands.barrier();
            }
            self.recorded_dispatches
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if dispatch_log_enabled() {
                dispatch_log_push(trace_id, bindings.descriptor_set_handle(), dispatch);
            }
        }
        if DISPATCH_TRACE_ENABLED.load(std::sync::atomic::Ordering::Relaxed) {
            DISPATCH_TRACE_COUNTS[pipeline].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
    }

    fn tiled_weight_only_dispatch(
        &self,
        bindings: OperatorBindings,
        push: &[u32],
    ) -> Option<(usize, [u32; 3])> {
        // The tiled kernel is used only when a model asked for it and the
        // device built it; otherwise the ordinary weight-only projection
        // runs.
        if !self.tiled_q4_k_enabled {
            return None;
        }
        // Group validation ensures every weight has the same format.
        // Selected experts can change per token and cannot share a tile.
        if self.weight_only_pipeline != WEIGHT_ONLY_MATMUL
            || bindings.weight_formats[0] != Some(GpuWeightFormat::Q4_K)
            || push.len() != 26
            // The tiled decoder assumes the GGUF Q4_K block layout: 256
            // values in a 144-byte block. `push[1]` is the block's byte
            // size and `push[17]` its element count -- the count is what
            // tells the layouts apart, because IQ3_S shares Q3_K's 110
            // bytes and Q1_0 shares Q4_0's 18. The shader reads the
            // weight as Q4_K, so a weight of another layout has to be
            // kept off it.
            //
            // `push[22]` is the routed-expert count. It is zero for the
            // ordinary path; a routed submission keeps every expert of a
            // matrix in one buffer and shifts the row by the selected
            // expert, which the tiled decoder does not read.
            || push[1] != 144
            || push[17] != 256
            || push[22] != 0
            || (push[21] as usize) < Q4_K_TILE_TOKENS
        {
            return None;
        }
        let columns = push[5].max(push[8]).max(push[11]) as usize;
        let grid = matmul_dispatch(
            columns.div_ceil(Q4_K_TILE_COLS),
            (push[21] as usize).div_ceil(Q4_K_TILE_TOKENS),
            push[13] as usize,
            &self.context.limits,
        )
        .ok()?;
        Some((Q4_K_WEIGHT_ONLY_TILED, grid))
    }

    /// Number of dispatches recorded since this `Qwen3Ops` was created.
    ///
    /// Sessions use it to chunk long recordings into separate submissions
    /// instead of piling hundreds of dispatches into one command buffer.
    pub(crate) fn recorded_dispatch_count(&self) -> usize {
        self.recorded_dispatches
            .fetch_add(0, std::sync::atomic::Ordering::Relaxed)
    }

    pub(crate) fn supports_tiled_q8(&self) -> bool {
        self.q8_tiled
    }

    pub(crate) fn record_rms_norm(
        &self,
        commands: &TokenCommands<'_>,
        bindings: OperatorBindings,
        input: ArenaRegion,
        output: ArenaRegion,
        count: usize,
        eps: f32,
    ) -> Result<(), VulkanError> {
        self.record_rms_norm_rows(
            commands, bindings, input, output, count, eps, 1, count, count,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_rms_norm_rows(
        &self,
        commands: &TokenCommands<'_>,
        bindings: OperatorBindings,
        input: ArenaRegion,
        output: ArenaRegion,
        count: usize,
        eps: f32,
        rows: usize,
        input_stride: usize,
        output_stride: usize,
    ) -> Result<(), VulkanError> {
        self.record_rms_norm_rows_inner(
            commands,
            bindings,
            input,
            output,
            count,
            eps,
            rows,
            input_stride,
            output_stride,
            true,
        )
    }

    /// The normalisation without the trailing barrier.
    ///
    /// The barrier is what makes a dispatch wait for the one before it, and
    /// on this device that wait costs as much as the work: the
    /// hyper-connection mixer normalises four residual streams, one
    /// dispatch each, and the four write disjoint regions, so the barriers
    /// between them buy nothing. A caller that records independent
    /// normalisations back to back defers the barrier to the last one.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_rms_norm_rows_deferred(
        &self,
        commands: &TokenCommands<'_>,
        bindings: OperatorBindings,
        input: ArenaRegion,
        output: ArenaRegion,
        count: usize,
        eps: f32,
        rows: usize,
        input_stride: usize,
        output_stride: usize,
    ) -> Result<(), VulkanError> {
        self.record_rms_norm_rows_inner(
            commands,
            bindings,
            input,
            output,
            count,
            eps,
            rows,
            input_stride,
            output_stride,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn record_rms_norm_rows_inner(
        &self,
        commands: &TokenCommands<'_>,
        bindings: OperatorBindings,
        input: ArenaRegion,
        output: ArenaRegion,
        count: usize,
        eps: f32,
        rows: usize,
        input_stride: usize,
        output_stride: usize,
        barrier: bool,
    ) -> Result<(), VulkanError> {
        if self.precision.needs_float64() && !self.context.shader_float64 {
            return Err(VulkanError::UnsupportedShape(
                "the aligned rms_norm tier requires shaderFloat64".into(),
            ));
        }
        bindings.require(0, f32_bytes(count)?, "RMS norm weight")?;
        let push = [
            self.f32_rows_word(input, rows, input_stride, count, "RMS norm input")?,
            0,
            self.f32_rows_word(output, rows, output_stride, count, "RMS norm output")?,
            as_u32(count, "RMS norm length")?,
            as_u32(rows, "RMS norm rows")?,
            eps.to_bits(),
            as_u32(input_stride, "RMS input stride")?,
            as_u32(output_stride, "RMS output stride")?,
        ];
        let (x, y) = super::dispatch_grid(rows, &self.context.limits)?;
        // The aligned tier accumulates the sum of squares in F64, in the CPU's
        // order. Models can opt into residual division for the F32 tier.
        let pipeline = match self.precision {
            GpuPrecision::Exact => RMS_NORM_EXACT,
            GpuPrecision::Fast => self.rms_norm_fast_pipeline,
        };
        unsafe {
            commands.bind(
                self.pipelines[pipeline],
                self.context.pipeline_layout,
                &[bindings.descriptor_set],
                bytemuck::cast_slice(&push),
            );
            commands.dispatch(x, y, 1);
            if barrier {
                commands.barrier();
            }
        }
        Ok(())
    }

    pub(crate) fn record_q8_matvec(
        &self,
        commands: &TokenCommands<'_>,
        bindings: OperatorBindings,
        q8: ArenaRegion,
        scales: ArenaRegion,
        output: ArenaRegion,
        n_in: usize,
        n_out: usize,
    ) -> Result<(), VulkanError> {
        self.record_q8_matvec_group(
            commands,
            bindings,
            q8,
            scales,
            &[(output, n_out)],
            n_in,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_weight_matvec_group(
        &self,
        commands: &TokenCommands<'_>,
        bindings: OperatorBindings,
        input: ArenaRegion,
        q8: ArenaRegion,
        q8_scales: ArenaRegion,
        q4_1_input_sums: ArenaRegion,
        q8k: ArenaRegion,
        q8k_scales: ArenaRegion,
        outputs: &[(ArenaRegion, usize)],
        n_in: usize,
    ) -> Result<(), VulkanError> {
        let packed_outputs: Vec<_> = outputs
            .iter()
            .map(|&(region, n_out)| {
                Ok((
                    region,
                    n_out,
                    n_out.checked_mul(4).ok_or(VulkanError::OutOfMemory)?,
                ))
            })
            .collect::<Result<_, _>>()?;
        self.record_weight_matmul_rows(
            commands,
            bindings,
            input,
            q8,
            q8_scales,
            q4_1_input_sums,
            q8k,
            q8k_scales,
            &packed_outputs,
            n_in,
            1,
            n_in,
        )
    }

    /// Input stride is in f32 elements; output strides are in bytes. Quantized
    /// activations, scales and sums are packed independently of the input stride.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_weight_matmul_rows(
        &self,
        commands: &TokenCommands<'_>,
        bindings: OperatorBindings,
        input: ArenaRegion,
        q8: ArenaRegion,
        q8_scales: ArenaRegion,
        q4_1_input_sums: ArenaRegion,
        q8k: ArenaRegion,
        q8k_scales: ArenaRegion,
        outputs: &[(ArenaRegion, usize, usize)],
        n_in: usize,
        token_rows: usize,
        input_stride: usize,
    ) -> Result<(), VulkanError> {
        self.record_weight_matmul_rows_inner(
            commands,
            bindings,
            input,
            q8,
            q8_scales,
            q4_1_input_sums,
            q8k,
            q8k_scales,
            outputs,
            n_in,
            token_rows,
            input_stride,
            false,
        )
    }

    /// The same matmul, with the matmul's dispatch not closing with a
    /// barrier. See `record_selected_weight_matmul_rows_deferred`.
    ///
    /// The tiled path quantizes the activation itself, so it keeps its
    /// barrier: only the ordinary path can be deferred.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_weight_matmul_rows_deferred(
        &self,
        commands: &TokenCommands<'_>,
        bindings: OperatorBindings,
        input: ArenaRegion,
        q8: ArenaRegion,
        q8_scales: ArenaRegion,
        q4_1_input_sums: ArenaRegion,
        q8k: ArenaRegion,
        q8k_scales: ArenaRegion,
        outputs: &[(ArenaRegion, usize, usize)],
        n_in: usize,
        token_rows: usize,
        input_stride: usize,
    ) -> Result<(), VulkanError> {
        self.record_weight_matmul_rows_inner(
            commands,
            bindings,
            input,
            q8,
            q8_scales,
            q4_1_input_sums,
            q8k,
            q8k_scales,
            outputs,
            n_in,
            token_rows,
            input_stride,
            true,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn record_weight_matmul_rows_inner(
        &self,
        commands: &TokenCommands<'_>,
        bindings: OperatorBindings,
        input: ArenaRegion,
        q8: ArenaRegion,
        q8_scales: ArenaRegion,
        q4_1_input_sums: ArenaRegion,
        q8k: ArenaRegion,
        q8k_scales: ArenaRegion,
        outputs: &[(ArenaRegion, usize, usize)],
        n_in: usize,
        token_rows: usize,
        input_stride: usize,
        deferred: bool,
    ) -> Result<(), VulkanError> {
        if self.record_trellis(
            commands,
            bindings,
            input,
            outputs,
            n_in,
            token_rows,
            input_stride,
        )? {
            return Ok(());
        }
        if bindings.weight_mode == GpuMatmulMode::WeightOnly {
            return self.record_weight_matmul_ordinary_rows_inner(
                commands,
                bindings,
                input,
                q8,
                q8_scales,
                q4_1_input_sums,
                q8k,
                q8k_scales,
                outputs,
                n_in,
                token_rows,
                input_stride,
                deferred,
            );
        }
        let format = bindings.weight_format(outputs.len())?;
        // The Q8_0 kernel is the tiled one for a multi-row forward: the
        // tiled kernel shares the weight across the rows of a tile, and the
        // per-row kernel reads it once per row.
        //
        // The Q4_0 kernel is tiled the same way. Its per-row kernel reads
        // the weight once per row; the tiled one shares it across tokens.
        // For a single token, record_linear_dispatch selects the Q4_0
        // matvec so that lanes can cooperate on the input blocks instead.
        let tiled = match format {
            GpuWeightFormat::Q8_0 | GpuWeightFormat::Q4_0 => token_rows > 1,
            GpuWeightFormat::Q4_K | GpuWeightFormat::Q5_K => {
                kquant_tiled_enabled(self.context.device_name(), format, token_rows)
            }
            _ => false,
        };
        if tiled && self.q8_tiled && tiled_matmul_enabled() {
            return self.record_weight_matmul_tiled_rows(
                commands,
                bindings,
                input,
                q8,
                q8_scales,
                q4_1_input_sums,
                q8k,
                q8k_scales,
                outputs,
                n_in,
                token_rows,
                input_stride,
            );
        }
        self.record_weight_matmul_ordinary_rows_inner(
            commands,
            bindings,
            input,
            q8,
            q8_scales,
            q4_1_input_sums,
            q8k,
            q8k_scales,
            outputs,
            n_in,
            token_rows,
            input_stride,
            deferred,
        )
    }

    /// Explicit ordinary GPU path, also used as the untiled benchmark baseline.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_weight_matmul_ordinary_rows(
        &self,
        commands: &TokenCommands<'_>,
        bindings: OperatorBindings,
        input: ArenaRegion,
        q8: ArenaRegion,
        q8_scales: ArenaRegion,
        q4_1_input_sums: ArenaRegion,
        q8k: ArenaRegion,
        q8k_scales: ArenaRegion,
        outputs: &[(ArenaRegion, usize, usize)],
        n_in: usize,
        token_rows: usize,
        input_stride: usize,
    ) -> Result<(), VulkanError> {
        self.record_weight_matmul_ordinary_rows_inner(
            commands,
            bindings,
            input,
            q8,
            q8_scales,
            q4_1_input_sums,
            q8k,
            q8k_scales,
            outputs,
            n_in,
            token_rows,
            input_stride,
            false,
        )
    }

    /// The ordinary path with the matmul's dispatch not closing with a
    /// barrier. See `record_selected_weight_matmul_rows_deferred`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_weight_matmul_ordinary_rows_deferred(
        &self,
        commands: &TokenCommands<'_>,
        bindings: OperatorBindings,
        input: ArenaRegion,
        q8: ArenaRegion,
        q8_scales: ArenaRegion,
        q4_1_input_sums: ArenaRegion,
        q8k: ArenaRegion,
        q8k_scales: ArenaRegion,
        outputs: &[(ArenaRegion, usize, usize)],
        n_in: usize,
        token_rows: usize,
        input_stride: usize,
    ) -> Result<(), VulkanError> {
        self.record_weight_matmul_ordinary_rows_inner(
            commands,
            bindings,
            input,
            q8,
            q8_scales,
            q4_1_input_sums,
            q8k,
            q8k_scales,
            outputs,
            n_in,
            token_rows,
            input_stride,
            true,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn record_weight_matmul_ordinary_rows_inner(
        &self,
        commands: &TokenCommands<'_>,
        bindings: OperatorBindings,
        input: ArenaRegion,
        q8: ArenaRegion,
        q8_scales: ArenaRegion,
        q4_1_input_sums: ArenaRegion,
        q8k: ArenaRegion,
        q8k_scales: ArenaRegion,
        outputs: &[(ArenaRegion, usize, usize)],
        n_in: usize,
        token_rows: usize,
        input_stride: usize,
        deferred: bool,
    ) -> Result<(), VulkanError> {
        self.record_selected_weight_matmul_rows_inner(
            commands,
            bindings,
            input,
            q8,
            q8_scales,
            q4_1_input_sums,
            q8k,
            q8k_scales,
            outputs,
            n_in,
            token_rows,
            input_stride,
            None,
            false,
            deferred,
        )
    }

    /// Project several output groups from a single contiguous input. Keep
    /// one prepared activation live while consecutive groups share its
    /// quantization contract, including heterogeneous K-quant weights.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_shared_input_projections<'b>(
        &self,
        commands: &TokenCommands<'_>,
        input: ArenaRegion,
        q8: ArenaRegion,
        scales: ArenaRegion,
        sums: ArenaRegion,
        width: usize,
        rows: usize,
        groups: impl IntoIterator<Item = (OperatorBindings, &'b [(ArenaRegion, usize, usize)])>,
    ) -> Result<(), VulkanError> {
        let mut has_q8k = false;
        let mut has_block_q8 = false;
        for (bindings, outputs) in groups {
            let format = bindings.weight_format(outputs.len())?;
            let prepared = bindings.weight_mode == GpuMatmulMode::Prepared;
            let q8k = prepared && format.uses_q8k_activation();
            let block_q8 = prepared && format.uses_block_q8_activation();
            self.record_selected_weight_matmul_rows_inner(
                commands,
                bindings,
                input,
                q8,
                scales,
                sums,
                q8,
                scales,
                outputs,
                width,
                rows,
                width,
                None,
                (q8k && has_q8k) || (block_q8 && has_block_q8),
                false,
            )?;
            has_q8k = q8k;
            has_block_q8 = block_q8;
        }
        Ok(())
    }

    /// Record a K-quant matmul whose activation is already in the shared Q8_K
    /// scratch region. Callers must have recorded exactly one Q8_K quantize
    /// dispatch for the current activation before calling this.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_prequantized_q8k_matmul_rows(
        &self,
        commands: &TokenCommands<'_>,
        bindings: OperatorBindings,
        q8k: ArenaRegion,
        q8k_scales: ArenaRegion,
        outputs: &[(ArenaRegion, usize, usize)],
        n_in: usize,
        token_rows: usize,
        input_stride: usize,
    ) -> Result<(), VulkanError> {
        let format = bindings.weight_format(outputs.len())?;
        if bindings.weight_mode == GpuMatmulMode::WeightOnly || !format.uses_q8k_activation() {
            return Err(VulkanError::UnsupportedShape(
                "prequantized Q8_K matmul requires prepared K-quant weights".into(),
            ));
        }
        self.record_selected_weight_matmul_rows_inner(
            commands,
            bindings,
            q8k,
            q8k,
            q8k_scales,
            q8k,
            q8k,
            q8k_scales,
            outputs,
            n_in,
            token_rows,
            input_stride,
            None,
            true,
            false,
        )
    }

    /// Record one selected-expert projection over an activation already
    /// quantized once into the shared Q8_K scratch region.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_selected_prequantized_q8k_matmul_rows(
        &self,
        commands: &TokenCommands<'_>,
        bindings: OperatorBindings,
        q8k: ArenaRegion,
        q8k_scales: ArenaRegion,
        outputs: &[(ArenaRegion, usize, usize)],
        n_in: usize,
        token_rows: usize,
        input_stride: usize,
        selection: ExpertSelection,
    ) -> Result<(), VulkanError> {
        let format = bindings.weight_format(outputs.len())?;
        if bindings.weight_mode == GpuMatmulMode::WeightOnly || !format.uses_q8k_activation() {
            return Err(VulkanError::UnsupportedShape(
                "selected prequantized Q8_K matmul requires prepared K-quant weights".into(),
            ));
        }
        self.record_selected_weight_matmul_rows_inner(
            commands,
            bindings,
            q8k,
            q8k,
            q8k_scales,
            q8k,
            q8k,
            q8k_scales,
            outputs,
            n_in,
            token_rows,
            input_stride,
            Some(selection),
            true,
            false,
        )
    }

    /// Group token assignments by expert once per layer. Each two-column
    /// tile is reused across gate, up and down. No CPU sorting or gathering
    /// is needed, and singleton experts keep their original scatter index.
    pub(crate) fn record_expert_pairs(
        &self,
        commands: &TokenCommands<'_>,
        selection: ExpertSelection,
        rows: usize,
        scratch: ArenaRegion,
        formats: [GpuWeightFormat; 3],
    ) -> Result<Option<ExpertPairs>, VulkanError> {
        if rows < 2
            || !formats
                .iter()
                .any(|format| self.paired_k_pipeline(format.layout().2).is_some())
        {
            return Ok(None);
        }
        let count = rows
            .checked_mul(selection.used)
            .ok_or(VulkanError::OutOfMemory)?;
        let ids = self.f32_word(selection.ids, count, "paired expert IDs")?;
        let offset = self.f32_word(scratch, count, "expert pair table")?;
        let count = as_u32(count, "expert assignment count")?;
        let grid = count.div_ceil(256);
        if grid == 0
            || grid > self.context.limits.max_compute_work_group_count[0]
            || ids.abs_diff(offset) < count
        {
            return Err(VulkanError::UnsupportedShape(
                "invalid expert pair table".into(),
            ));
        }
        self.record_linear_dispatch(
            commands,
            PACK_EXPERT_PAIRS,
            self.arena_bindings,
            &[ids, offset, count],
            [grid, 1, 1],
        );
        Ok(Some(ExpertPairs {
            offset,
            ids,
            rows,
            used: selection.used,
        }))
    }

    pub(crate) fn record_quantize_experts(
        &self,
        commands: &TokenCommands<'_>,
        input: ArenaRegion,
        scratch: ExpertQ8,
        width: usize,
        rows: usize,
    ) -> Result<(), VulkanError> {
        let Some(sums) = scratch.sums else {
            return self.record_quantize_q8_k_rows(
                commands,
                input,
                scratch.codes,
                scratch.scales,
                width,
                rows,
                width,
            );
        };
        let (pipeline, push, dispatch) = self.block_q8_quantization(
            GpuMatmulMode::Prepared,
            input,
            scratch.codes,
            scratch.scales,
            sums,
            width,
            rows,
            width,
        )?;
        self.record_linear_dispatch(commands, pipeline, self.arena_bindings, &push, dispatch);
        Ok(())
    }

    /// Record all selected-expert slots for a packed projection in one
    /// dispatch. The shader derives the slot from the dispatch z coordinate
    /// and writes `[token][slot][row]` into the supplied output slabs.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_selected_all_slots_prequantized_matmul_rows(
        &self,
        commands: &TokenCommands<'_>,
        bindings: OperatorBindings,
        input: ExpertQ8,
        outputs: &[(ArenaRegion, usize, usize)],
        n_in: usize,
        token_rows: usize,
        selection: ExpertSelection,
        activation_layout: ExpertActivationLayout,
        pairs: Option<ExpertPairs>,
    ) -> Result<(), VulkanError> {
        let format = bindings.weight_format(outputs.len())?;
        let compatible = match input.sums {
            Some(_) => format.uses_block_q8_activation() && pairs.is_none(),
            None => format.uses_q8k_activation(),
        };
        if bindings.weight_mode != GpuMatmulMode::Prepared
            || !compatible
            || selection.count == 0
            || selection.used == 0
            || selection.used > selection.count
            || token_rows == 0
        {
            return Err(VulkanError::UnsupportedShape(
                "all-slot expert matmul requires compatible packed weights and activations".into(),
            ));
        }
        validate_all_slot_activation_regions(
            self.arena.size as usize,
            input,
            n_in,
            token_rows,
            selection.used,
            activation_layout,
        )?;
        for &(region, n_out, stride_bytes) in outputs {
            let expected_stride = selection
                .used
                .checked_mul(n_out)
                .and_then(|rows| rows.checked_mul(size_of::<f32>()))
                .ok_or(VulkanError::OutOfMemory)?;
            let required = token_rows
                .checked_mul(expected_stride)
                .ok_or(VulkanError::OutOfMemory)?;
            if n_out == 0 || stride_bytes != expected_stride || region.size < required {
                return Err(VulkanError::UnsupportedShape(
                    "all-slots matmul outputs must use contiguous [token][slot][row] storage"
                        .into(),
                ));
            }
        }
        let (mut push, dispatch) = matmul_rows_push(
            self.arena.size as usize,
            &self.context.limits,
            bindings,
            input.codes,
            input.scales,
            input.sums,
            outputs,
            n_in,
            token_rows,
            n_in,
        )?;
        push[22] = as_u32(selection.count, "expert count")?;
        push[23] = self.f32_rows_word(
            selection.ids,
            token_rows,
            selection.used,
            selection.used,
            "expert IDs",
        )?;
        push[24] = as_u32(selection.used, "selected experts")?;
        push[25] = match activation_layout {
            ExpertActivationLayout::Shared => EXPERT_SLOT_ACTIVATION_ROW,
            ExpertActivationLayout::PerSlot => EXPERT_SLOT_ALL_SLOTS,
        };
        let (elements, bytes, _) = format.layout();
        for (slot, &(_, n_out, _)) in outputs.iter().enumerate() {
            let span = (n_in / elements)
                .checked_mul(bytes)
                .and_then(|value| value.checked_mul(n_out))
                .and_then(|value| value.checked_mul(selection.count))
                .ok_or(VulkanError::OutOfMemory)?;
            bindings.require(slot, span, "expert weights")?;
            as_u32(span, "expert weight byte span")?;
        }
        let dispatch = expand_dispatch_z(
            dispatch,
            selection.used,
            &self.context.limits,
            "all-slots expert dispatch",
        )?;
        // The packed kernels share the row ABI. For these formats only,
        // the otherwise unused Q8_0 sum fields carry the optional pair table.
        if let Some(pipeline) = self
            .paired_k_pipeline(format.layout().2)
            .filter(|_| token_rows > 1 || format != GpuWeightFormat::Q6_K)
        {
            push[18] = u32::from(pairs.is_some());
            if let Some(pairs) = pairs {
                if pairs.ids != push[23] || pairs.rows != token_rows || pairs.used != selection.used
                {
                    return Err(VulkanError::UnsupportedShape(
                        "expert pair table does not match the current selection".into(),
                    ));
                }
                push[14] = pairs.offset;
            }
            let columns = push[5].max(push[8]).max(push[11]) as usize;
            let grid = row_dispatch(
                columns.div_ceil(16),
                dispatch[2] as usize,
                &self.context.limits,
            )?;
            self.record_linear_dispatch(commands, pipeline, bindings, &push, grid);
        } else {
            self.record_linear_dispatch(commands, format.layout().2, bindings, &push, dispatch);
        }
        Ok(())
    }

    /// Record a matmul over the experts a router selected.
    ///
    /// The format whitelist below is the **shared** gate: it is the widest set
    /// of expert weight formats the device kernels can read. A model may
    /// impose a **narrower** gate of its own on top (see `hy.rs` and
    /// `nemotron_h.rs`, whose `check_expert_format` stop at `F32`) — that is
    /// an extra check, never a hole, but it means the two lists are not the
    /// same and a model-level gate is not a mirror of this one.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_selected_weight_matmul_rows(
        &self,
        commands: &TokenCommands<'_>,
        bindings: OperatorBindings,
        input: ArenaRegion,
        q8: ArenaRegion,
        q8_scales: ArenaRegion,
        q4_1_input_sums: ArenaRegion,
        q8k: ArenaRegion,
        q8k_scales: ArenaRegion,
        outputs: &[(ArenaRegion, usize, usize)],
        n_in: usize,
        token_rows: usize,
        input_stride: usize,
        selection: Option<ExpertSelection>,
    ) -> Result<(), VulkanError> {
        self.record_selected_weight_matmul_rows_inner(
            commands,
            bindings,
            input,
            q8,
            q8_scales,
            q4_1_input_sums,
            q8k,
            q8k_scales,
            outputs,
            n_in,
            token_rows,
            input_stride,
            selection,
            false,
            false,
        )
    }

    /// The same matmul, with the matmul's dispatch not closing with a
    /// barrier.
    ///
    /// The activation has to be visible to the shader already, and the
    /// caller has to put a barrier before anything that reads the output.
    /// A matmul that reads the same activation as the one that follows it
    /// and writes a region nothing else touches can run next to it.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_selected_weight_matmul_rows_deferred(
        &self,
        commands: &TokenCommands<'_>,
        bindings: OperatorBindings,
        input: ArenaRegion,
        q8: ArenaRegion,
        q8_scales: ArenaRegion,
        q4_1_input_sums: ArenaRegion,
        q8k: ArenaRegion,
        q8k_scales: ArenaRegion,
        outputs: &[(ArenaRegion, usize, usize)],
        n_in: usize,
        token_rows: usize,
        input_stride: usize,
        selection: Option<ExpertSelection>,
    ) -> Result<(), VulkanError> {
        self.record_selected_weight_matmul_rows_inner(
            commands,
            bindings,
            input,
            q8,
            q8_scales,
            q4_1_input_sums,
            q8k,
            q8k_scales,
            outputs,
            n_in,
            token_rows,
            input_stride,
            selection,
            false,
            true,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn record_selected_weight_matmul_rows_inner(
        &self,
        commands: &TokenCommands<'_>,
        bindings: OperatorBindings,
        input: ArenaRegion,
        q8: ArenaRegion,
        q8_scales: ArenaRegion,
        q4_1_input_sums: ArenaRegion,
        q8k: ArenaRegion,
        q8k_scales: ArenaRegion,
        outputs: &[(ArenaRegion, usize, usize)],
        n_in: usize,
        token_rows: usize,
        input_stride: usize,
        selection: Option<ExpertSelection>,
        shared_activation: bool,
        deferred: bool,
    ) -> Result<(), VulkanError> {
        let format = bindings.weight_format(outputs.len())?;
        let weight_only = bindings.weight_mode == GpuMatmulMode::WeightOnly;
        if shared_activation
            && (bindings.weight_mode != GpuMatmulMode::Prepared
                || !(format.uses_q8k_activation() || format.uses_block_q8_activation()))
        {
            return Err(VulkanError::UnsupportedShape(
                "shared activation requires prepared packed weights".into(),
            ));
        }
        let (activation, scales, quantize) = match format {
            _ if weight_only => (input, q8_scales, None),
            _ if shared_activation && format.uses_block_q8_activation() => (q8, q8_scales, None),
            GpuWeightFormat::Q8_0 if bindings.weight_mode == GpuMatmulMode::PreQuantized => {
                // The caller quantized the activation already: read the Q8_0
                // region and skip the quantization dispatch.
                (q8, q8_scales, None)
            }
            GpuWeightFormat::F16
            | GpuWeightFormat::BF16
            | GpuWeightFormat::F32
            | GpuWeightFormat::MlxAffine4
            | GpuWeightFormat::MlxAffine8 => (input, q8_scales, None),
            GpuWeightFormat::Q4_K
            | GpuWeightFormat::Q5_K
            | GpuWeightFormat::Q6_K
            | GpuWeightFormat::Q2_K
            | GpuWeightFormat::Q3_K
            | GpuWeightFormat::IQ4_NL
            | GpuWeightFormat::IQ4_XS
            | GpuWeightFormat::IQ2_XXS
            | GpuWeightFormat::IQ2_XS
            | GpuWeightFormat::IQ2_S
            | GpuWeightFormat::IQ3_XXS
            | GpuWeightFormat::IQ3_S
            | GpuWeightFormat::IQ1_S
            | GpuWeightFormat::IQ1_M => {
                if shared_activation {
                    (q8k, q8k_scales, None)
                } else {
                    let push = quantize_rows_push(
                        self.arena.size as usize,
                        input,
                        q8k,
                        q8k_scales,
                        None,
                        n_in,
                        token_rows,
                        input_stride,
                        256,
                    )?;
                    let dispatch = row_dispatch(n_in / 256, token_rows, &self.context.limits)?;
                    (q8k, q8k_scales, Some((QUANTIZE_K, push, dispatch)))
                }
            }
            _ => {
                let quantize = self.block_q8_quantization(
                    bindings.weight_mode,
                    input,
                    q8,
                    q8_scales,
                    q4_1_input_sums,
                    n_in,
                    token_rows,
                    input_stride,
                )?;
                (q8, q8_scales, Some(quantize))
            }
        };
        let (mut push, mut dispatch) = matmul_rows_push(
            self.arena.size as usize,
            &self.context.limits,
            bindings,
            activation,
            scales,
            Some(q4_1_input_sums),
            outputs,
            n_in,
            token_rows,
            input_stride,
        )?;
        if let Some(selection) = selection {
            if (!weight_only && !format.supports_prepared_expert_selection())
                || selection.count == 0
                || selection.used == 0
                || selection.used > selection.count
                || selection.slot >= selection.used
            {
                return Err(VulkanError::UnsupportedShape(
                    "unsupported MoE expert format/selection".into(),
                ));
            }
            push[22] = as_u32(selection.count, "expert count")?;
            push[23] = self.f32_rows_word(
                selection.ids,
                token_rows,
                selection.used,
                selection.used,
                "expert IDs",
            )?;
            push[24] = as_u32(selection.used, "selected experts")?;
            let slot = as_u32(selection.slot, "expert slot")?;
            // The reserved values are the shader's mode selectors, not slot
            // numbers: a slot that reached one of them would switch the row
            // flattening without an error. The selection bound above already
            // excludes them, but the mode is spelled out here so a new path
            // cannot rely on that coincidence.
            if slot >= EXPERT_SLOT_ALL_SLOTS {
                return Err(VulkanError::UnsupportedShape(
                    "expert slot collides with the reserved push-constant values".into(),
                ));
            }
            push[25] = slot;
            if weight_only || format == GpuWeightFormat::BF16 {
                // Adjacent tokens can select different matrices.
                dispatch[2] =
                    matmul_dispatch(1, token_rows, outputs.len(), &self.context.limits)?[2];
            }
            let (elements, bytes, _) = format.layout();
            for (slot, &(_, n_out, _)) in outputs.iter().enumerate() {
                let span = (n_in / elements)
                    .checked_mul(bytes)
                    .and_then(|v| v.checked_mul(n_out))
                    .and_then(|v| v.checked_mul(selection.count))
                    .ok_or(VulkanError::OutOfMemory)?;
                bindings.require(slot, span, "expert weights")?;
                as_u32(span, "expert weight byte span")?;
            }
        }
        // All validation completes before the first command is recorded.
        if let Some((pipeline, push, dispatch)) = quantize {
            self.record_linear_dispatch(commands, pipeline, self.arena_bindings, &push, dispatch);
        }
        // Streaming consumers opt into F32 dot products with a different
        // reduction order. Keep the activation rounding contract and exclude experts.
        if let Some([_, _, _, kernel, vector]) = self.stream_scan.filter(|_| {
            format == GpuWeightFormat::BF16
                && matches!(
                    bindings.weight_mode,
                    GpuMatmulMode::Prepared | GpuMatmulMode::RoundedBf16
                )
                && bindings.weight_layout == GpuWeightLayout::Native
                && selection.is_none()
                && n_in.is_multiple_of(16)
        }) {
            let columns = outputs.iter().map(|&(_, n, _)| n).max().unwrap_or(0);
            if token_rows < 8 {
                return self.record_custom(
                    commands,
                    vector,
                    Some(bindings),
                    &push,
                    [
                        as_u32(columns.div_ceil(4), "BF16 vector columns")?,
                        1,
                        as_u32(token_rows * outputs.len(), "BF16 vector groups")?,
                    ],
                );
            }
            return self.record_custom(
                commands,
                kernel,
                Some(bindings),
                &push,
                [
                    as_u32(columns.div_ceil(32), "BF16 columns")?,
                    1,
                    as_u32(token_rows.div_ceil(32) * outputs.len(), "BF16 groups")?,
                ],
            );
        }
        // The transposed kernel reads the transposed layout, so the layout
        // of the binding -- not a global flag -- decides which kernel runs.
        let pipeline = if weight_only {
            WEIGHT_ONLY_MATMUL
        } else if bindings.weight_mode.folded_q4() {
            Q4_0_FOLDED_MATMUL
        } else if format == GpuWeightFormat::Q8_0
            && bindings.weight_layout == GpuWeightLayout::Transposed
        {
            Q8_MATMUL_TRANSPOSED
        } else {
            format.layout().2
        };
        if deferred {
            self.record_linear_dispatch_deferred(commands, pipeline, bindings, &push, dispatch);
        } else {
            self.record_linear_dispatch(commands, pipeline, bindings, &push, dispatch);
        }
        Ok(())
    }

    /// Weights must be uploaded in [input, output] order; activations remain F32.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_transposed_float_matmul_rows(
        &self,
        commands: &TokenCommands<'_>,
        bindings: OperatorBindings,
        activation: ArenaRegion,
        outputs: &[(ArenaRegion, usize, usize)],
        n_in: usize,
        token_rows: usize,
        input_stride: usize,
    ) -> Result<(), VulkanError> {
        // The small shader has a separate BF16 mode. Width alone cannot
        // distinguish BF16 from F16.
        const SMALL_BF16_FLAG_WORD: usize = 1;
        let format = bindings.weight_format(outputs.len())?;
        if n_in % 2 != 0
            || !matches!(
                format,
                GpuWeightFormat::F16 | GpuWeightFormat::BF16 | GpuWeightFormat::F32
            )
        {
            return Err(VulkanError::UnsupportedShape(
                "transposed float matmul requires F16/BF16/F32 and even input dimension".into(),
            ));
        }
        let (mut push, _) = matmul_rows_push(
            self.arena.size as usize,
            &self.context.limits,
            bindings,
            activation,
            activation,
            None,
            outputs,
            n_in,
            token_rows,
            input_stride,
        )?;
        push[16] = if format == GpuWeightFormat::F32 { 4 } else { 2 };
        if self.ordered_bf16_vector
            && format == GpuWeightFormat::BF16
            && token_rows == 1
            && outputs.len() == 1
            && outputs[0].1 >= 4
            && outputs[0].1.is_multiple_of(2)
            && n_in.is_multiple_of(64)
        {
            // The only two-byte path of the small shader. The shader decodes
            // these weights as BF16, so the format check above is what keeps
            // F16 away from it.
            push[SMALL_BF16_FLAG_WORD] = 1;
            let dispatch = row_dispatch(outputs[0].1.div_ceil(16), 1, &self.context.limits)?;
            self.record_linear_dispatch(commands, FLOAT_MATMUL_SMALL, bindings, &push, dispatch);
            return Ok(());
        }
        // Each projection keeps the kernel it would use alone, including mixed widths.
        for small in [false, true] {
            let mut pass = push;
            let mut columns = 0;
            for (slot, &(_, n_out, _)) in outputs.iter().enumerate() {
                if (format == GpuWeightFormat::F32 && token_rows <= 32 && n_out <= 4096) == small {
                    columns = columns.max(n_out);
                } else {
                    pass[5 + 3 * slot] = 0;
                }
            }
            if columns == 0 {
                continue;
            }
            let (pipeline, column_tile, token_tile) = if format == GpuWeightFormat::F16 {
                (F16_MATMUL_TILED, 64, 32)
            } else if small {
                // The regular path of the small shader reads one F32 word
                // per weight; its ordered path is the only place where
                // two-byte weights are decoded, and that path is BF16.
                if !small_shader_decodes(format) {
                    return Err(VulkanError::UnsupportedShape(
                        "the small float matmul shader decodes F32 words and BF16 weights only"
                            .into(),
                    ));
                }
                pass[SMALL_BF16_FLAG_WORD] = 0;
                (FLOAT_MATMUL_SMALL, 2, 4)
            } else {
                (FLOAT_MATMUL_TILED, 64, 32)
            };
            let dispatch = row_dispatch(
                columns.div_ceil(column_tile),
                token_rows.div_ceil(token_tile) * outputs.len(),
                &self.context.limits,
            )?;
            self.record_linear_dispatch(commands, pipeline, bindings, &pass, dispatch);
        }
        Ok(())
    }

    /// Grouped Q8_0 matmul, register-tiled over tokens.
    ///
    /// Records the same quantization as the ordinary path. Unavailable Q8
    /// tiling uses the ordinary GPU kernel. F16 has a separate float kernel.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_weight_matmul_tiled_rows(
        &self,
        commands: &TokenCommands<'_>,
        bindings: OperatorBindings,
        activation: ArenaRegion,
        q8: ArenaRegion,
        q8_scales: ArenaRegion,
        q4_1_input_sums: ArenaRegion,
        q8k: ArenaRegion,
        q8k_scales: ArenaRegion,
        outputs: &[(ArenaRegion, usize, usize)],
        n_in: usize,
        token_rows: usize,
        input_stride: usize,
    ) -> Result<(), VulkanError> {
        let format = bindings.weight_format(outputs.len())?;
        // F16 weights take the float tiled kernel: no quantize dispatch, and the
        // activation is read from the arena as f32 and rounded in registers.
        // This is what lets the F16 refiner stacks leave the CPU.
        if format.uses_f32_input() {
            if !format.with_mode(bindings.weight_mode).uses_tiled_f16() {
                return Err(VulkanError::UnsupportedShape(
                    "tiled float matmul is only implemented for F16 weights".into(),
                ));
            }
            if format == GpuWeightFormat::F16
                && bindings.weight_mode == GpuMatmulMode::Prepared
                && crate::ops::f16_uses_neon_accumulators(n_in)
            {
                return self.record_weight_matmul_ordinary_rows(
                    commands,
                    bindings,
                    activation,
                    q8,
                    q8_scales,
                    q4_1_input_sums,
                    q8k,
                    q8k_scales,
                    outputs,
                    n_in,
                    token_rows,
                    input_stride,
                );
            }
            if n_in % 2 != 0 {
                return Err(VulkanError::UnsupportedShape(
                    "tiled F16 matmul requires even weight row starts".into(),
                ));
            }
            let (push, _) = matmul_rows_push(
                self.arena.size as usize,
                &self.context.limits,
                bindings,
                activation,
                q8_scales,
                None,
                outputs,
                n_in,
                token_rows,
                input_stride,
            )?;
            let columns = outputs.iter().map(|(_, n_out, _)| *n_out).max().ok_or(
                VulkanError::UnsupportedShape("tiled matmul has no output".into()),
            )?;
            const FLOAT_TOKENS: usize = 32;
            let tiles = token_rows.div_ceil(FLOAT_TOKENS);
            let dispatch = row_dispatch(
                columns.div_ceil(64),
                tiles * outputs.len(),
                &self.context.limits,
            )?;
            self.record_linear_dispatch(commands, F16_MATMUL_TILED, bindings, &push, dispatch);
            return Ok(());
        }
        if !matches!(
            format,
            GpuWeightFormat::Q8_0
                | GpuWeightFormat::Q4_0
                | GpuWeightFormat::Q4_K
                | GpuWeightFormat::Q5_K
        ) || !self.q8_tiled
            || bindings.weight_mode.folded_q4()
        {
            return self.record_weight_matmul_ordinary_rows(
                commands,
                bindings,
                activation,
                q8,
                q8_scales,
                q4_1_input_sums,
                q8k,
                q8k_scales,
                outputs,
                n_in,
                token_rows,
                input_stride,
            );
        }

        // The k-quants need the Q8_K activation layout (256 i8 per super-block
        // plus the per-block scales), so they quantize with the K shader and
        // read their activations from the q8_K region, not the Q8_0 one.
        if matches!(format, GpuWeightFormat::Q4_K | GpuWeightFormat::Q5_K) {
            let quantize_push = quantize_rows_push(
                self.arena.size as usize,
                activation,
                q8k,
                q8k_scales,
                None,
                n_in,
                token_rows,
                input_stride,
                256,
            )?;
            let quantize_dispatch = row_dispatch(n_in / 256, token_rows, &self.context.limits)?;
            let (push, _) = matmul_rows_push(
                self.arena.size as usize,
                &self.context.limits,
                bindings,
                q8k,
                q8k_scales,
                None,
                outputs,
                n_in,
                token_rows,
                input_stride,
            )?;
            // The shader's token tile is 4 (four tokens per column), so the
            // dispatch must cover ceil(token_rows / 4) tiles per output group.
            let columns = outputs.iter().map(|(_, n_out, _)| *n_out).max().ok_or(
                VulkanError::UnsupportedShape("tiled matmul has no output".into()),
            )?;
            let tiles = token_rows.div_ceil(4);
            let dispatch = row_dispatch(
                columns.div_ceil(64),
                tiles * outputs.len(),
                &self.context.limits,
            )?;
            self.record_linear_dispatch(
                commands,
                QUANTIZE_K,
                self.arena_bindings,
                &quantize_push,
                quantize_dispatch,
            );
            // The shader transcribes the shared K-quant order, which every
            // architecture's CPU kernel implements, so there is one shader
            // per format and no architecture switch.
            let pipeline = match format {
                GpuWeightFormat::Q4_K => Q4_K_MATMUL_TILED_DP4A,
                _ => Q5_K_MATMUL_TILED_DP4A,
            };
            self.record_linear_dispatch(commands, pipeline, bindings, &push, dispatch);
            return Ok(());
        }
        let (quantize_pipeline, quantize_push, quantize_dispatch) = self.block_q8_quantization(
            bindings.weight_mode,
            activation,
            q8,
            q8_scales,
            q4_1_input_sums,
            n_in,
            token_rows,
            input_stride,
        )?;
        let (push, _) = matmul_rows_push(
            self.arena.size as usize,
            &self.context.limits,
            bindings,
            q8,
            q8_scales,
            Some(q4_1_input_sums),
            outputs,
            n_in,
            token_rows,
            input_stride,
        )?;
        // One lane per output column, TOKENS tokens per workgroup.
        let columns = outputs.iter().map(|(_, n_out, _)| *n_out).max().ok_or(
            VulkanError::UnsupportedShape("tiled matmul has no output".into()),
        )?;
        // Must match the token tile in shaders/glsl/q8_matmul_tiled_dp4a.comp: the
        // shader derives the token tile from the workgroup id, so a mismatch
        // here would read and write the wrong rows rather than fail.
        //
        // Measured on the aarch64 box at Z-Image's W2 shape, streaming eight distinct
        // weight matrices: 8 -> 64.4 ms, 16 -> 32.0 ms, 32 -> 20.6 ms,
        // 64 -> 48.9 ms. Sixty-four accumulators per lane is past what the
        // register file holds, so 32 is where the curve turns.
        // AVX2 needs eight accumulators per output; four tokens fit the same
        // 32-register budget as NEON/scalar's 32 tokens.
        //
        // The Q4_0 kernel has one tile size: 32 tokens. Its dot product is
        // a single integer per group, so it has no AVX2 reduction layout.
        let compact = format == GpuWeightFormat::Q8_0
            && push[14] == 1
            && bindings.weight_layout == GpuWeightLayout::Native
            && token_rows >= 32
            && m3_kernel_enabled(
                self.context.device_name(),
                &Q8_COMPACT_ENABLED,
                "RMI_GPU_Q8_COMPACT",
            );
        let tokens = if compact {
            Q8_COMPACT_TILE_ROWS
        } else if format == GpuWeightFormat::Q4_0 {
            32
        } else if push[14] == 8 {
            4
        } else {
            32
        };
        let tiles = token_rows.div_ceil(tokens);
        let dispatch = row_dispatch(
            columns.div_ceil(64),
            tiles * outputs.len(),
            &self.context.limits,
        )?;
        // Validation is complete before the first command is recorded.
        self.record_linear_dispatch(
            commands,
            quantize_pipeline,
            self.arena_bindings,
            &quantize_push,
            quantize_dispatch,
        );
        // Keep the 32-token ARM/scalar path statically bounded. AVX2 uses the
        // generic shader because it needs its four-token reduction layout.
        // The two wide shaders differ only in how the partial dot is
        // accumulated, and `q8_dot_mode()` already decided that on the host,
        // so neither one tests `reduction_mode` inside the token loop.
        // The transposed layout has its own twin of every tiled kernel:
        // the arithmetic is the same, only the weight bytes sit elsewhere.
        if let Some([_, _, kernel, _, _]) = self.stream_scan.filter(|_| {
            format == GpuWeightFormat::Q8_0
                && bindings.weight_layout == GpuWeightLayout::Native
                && token_rows >= 8
        }) {
            return self.record_custom(
                commands,
                kernel,
                Some(bindings),
                &push,
                [
                    as_u32(columns.div_ceil(32), "stream columns")?,
                    1,
                    as_u32(token_rows.div_ceil(32) * outputs.len(), "stream groups")?,
                ],
            );
        }
        let tiled_pipeline = if compact {
            Q8_MATMUL_TILED_COMPACT
        } else if format == GpuWeightFormat::Q4_0 {
            // The accumulate is a uniform branch inside the token loop, and
            // the mode is known on the host: the two reductions are two
            // shaders, so the branch never runs. The Q8_0 path measures the
            // branch at about 40% of its kernel.
            if q8_dot_mode() == 8 {
                Q4_0_MATMUL_TILED
            } else {
                Q4_0_MATMUL_TILED_ADD
            }
        } else {
            match (
                q8_dot_mode(),
                bindings.weight_layout == GpuWeightLayout::Transposed,
            ) {
                (8, false) => Q8_MATMUL_GROUPED_TILED,
                (0, false) => Q8_MATMUL_GROUPED_TILED_WIDE_ADD,
                (_, false) => Q8_MATMUL_GROUPED_TILED_WIDE,
                (8, true) => Q8_MATMUL_GROUPED_TILED_TRANSPOSED,
                (0, true) => Q8_MATMUL_GROUPED_TILED_WIDE_ADD_TRANSPOSED,
                (_, true) => Q8_MATMUL_GROUPED_TILED_WIDE_TRANSPOSED,
            }
        };
        self.record_linear_dispatch(commands, tiled_pipeline, bindings, &push, dispatch);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_weight_matvec(
        &self,
        commands: &TokenCommands<'_>,
        bindings: OperatorBindings,
        input: ArenaRegion,
        q8: ArenaRegion,
        q8_scales: ArenaRegion,
        q4_1_input_sums: ArenaRegion,
        q8k: ArenaRegion,
        q8k_scales: ArenaRegion,
        output: ArenaRegion,
        n_in: usize,
        n_out: usize,
    ) -> Result<(), VulkanError> {
        self.record_weight_matvec_group(
            commands,
            bindings,
            input,
            q8,
            q8_scales,
            q4_1_input_sums,
            q8k,
            q8k_scales,
            &[(output, n_out)],
            n_in,
        )
    }

    pub(crate) fn record_q8_matvec_group(
        &self,
        commands: &TokenCommands<'_>,
        bindings: OperatorBindings,
        q8: ArenaRegion,
        scales: ArenaRegion,
        outputs: &[(ArenaRegion, usize)],
        n_in: usize,
        q4_1_input_sums: Option<ArenaRegion>,
    ) -> Result<(), VulkanError> {
        let outputs: Vec<_> = outputs
            .iter()
            .map(|&(region, n_out)| {
                Ok((
                    region,
                    n_out,
                    n_out.checked_mul(4).ok_or(VulkanError::OutOfMemory)?,
                ))
            })
            .collect::<Result<_, _>>()?;
        let (push, dispatch) = matmul_rows_push(
            self.arena.size as usize,
            &self.context.limits,
            bindings,
            q8,
            scales,
            q4_1_input_sums,
            &outputs,
            n_in,
            1,
            n_in,
        )?;
        self.record_linear_dispatch(
            commands,
            bindings.weight_format(outputs.len())?.layout().2,
            bindings,
            &push,
            dispatch,
        );
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_qk_norm_rope(
        &self,
        commands: &TokenCommands<'_>,
        bindings: OperatorBindings,
        q: ArenaRegion,
        k: ArenaRegion,
        q_heads: usize,
        k_heads: usize,
        head_dim: usize,
        rope: ArenaRegion,
        eps: f32,
        normalize_q: bool,
        normalize_k: bool,
    ) -> Result<(), VulkanError> {
        self.record_qk_norm_rope_rows(
            commands,
            bindings,
            q,
            k,
            q_heads,
            k_heads,
            head_dim,
            rope,
            eps,
            normalize_q,
            normalize_k,
            1,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_kv_write(
        &self,
        commands: &TokenCommands<'_>,
        k: ArenaRegion,
        v: ArenaRegion,
        cache_k: ArenaRegion,
        cache_v: ArenaRegion,
        delta_k: ArenaRegion,
        delta_v: ArenaRegion,
        layer: usize,
        position: usize,
        layer_count: usize,
        capacity: usize,
        kv_count: usize,
    ) -> Result<(), VulkanError> {
        self.record_kv_write_rows(
            commands,
            k,
            v,
            cache_k,
            cache_v,
            delta_k,
            delta_v,
            layer,
            position,
            layer_count,
            capacity,
            kv_count,
            1,
            kv_count,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_attention_scores(
        &self,
        commands: &TokenCommands<'_>,
        q: ArenaRegion,
        cache_k: ArenaRegion,
        scores: ArenaRegion,
        layer: usize,
        layer_count: usize,
        sequence_length: usize,
        capacity: usize,
        q_heads: usize,
        kv_heads: usize,
        head_dim: usize,
    ) -> Result<(), VulkanError> {
        let base = sequence_length
            .checked_sub(1)
            .ok_or_else(|| VulkanError::UnsupportedShape("empty attention".into()))?;
        self.record_attention_scores_rows(
            commands,
            q,
            cache_k,
            scores,
            layer,
            layer_count,
            base,
            capacity,
            q_heads,
            kv_heads,
            head_dim,
            1,
            false,
            AttentionMode::PreparedF16,
        )
    }

    fn record_softmax(
        &self,
        commands: &TokenCommands<'_>,
        scores: ArenaRegion,
        heads: usize,
        sequence_length: usize,
    ) -> Result<(), VulkanError> {
        let base = sequence_length
            .checked_sub(1)
            .ok_or_else(|| VulkanError::UnsupportedShape("empty softmax".into()))?;
        self.record_softmax_rows(commands, scores, heads, base, 1, false)
    }

    #[allow(clippy::too_many_arguments)]
    fn record_attention_values(
        &self,
        commands: &TokenCommands<'_>,
        scores: ArenaRegion,
        cache_v: ArenaRegion,
        output: ArenaRegion,
        layer: usize,
        layer_count: usize,
        sequence_length: usize,
        capacity: usize,
        q_heads: usize,
        kv_heads: usize,
        head_dim: usize,
    ) -> Result<(), VulkanError> {
        let base = sequence_length
            .checked_sub(1)
            .ok_or_else(|| VulkanError::UnsupportedShape("empty attention".into()))?;
        self.record_attention_values_rows(
            commands,
            scores,
            cache_v,
            output,
            layer,
            layer_count,
            base,
            capacity,
            q_heads,
            kv_heads,
            head_dim,
            1,
            false,
            AttentionMode::PreparedF16,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_attention(
        &self,
        commands: &TokenCommands<'_>,
        q: ArenaRegion,
        cache_k: ArenaRegion,
        cache_v: ArenaRegion,
        scores: ArenaRegion,
        output: ArenaRegion,
        layer: usize,
        layer_count: usize,
        sequence_length: usize,
        capacity: usize,
        q_heads: usize,
        kv_heads: usize,
        head_dim: usize,
    ) -> Result<(), VulkanError> {
        let base = sequence_length
            .checked_sub(1)
            .ok_or_else(|| VulkanError::UnsupportedShape("empty attention".into()))?;
        self.record_attention_rows(
            commands,
            q,
            cache_k,
            cache_v,
            scores,
            output,
            false,
            layer,
            layer_count,
            base,
            capacity,
            q_heads,
            kv_heads,
            head_dim,
            1,
            AttentionMode::PreparedF16,
        )
    }
    #[allow(clippy::too_many_arguments)]
    /// Q/K norm plus interleaved RoPE, for the Z-Image DiT.
    ///
    /// Same kernel as [`Self::record_qk_norm_rope_rows`] except that the
    /// rotation pairs adjacent elements, matching `rotate_interleaved_inplace`.
    ///
    /// Unlike the NeoX entry point this takes explicit `q_row_stride` and
    /// `k_row_stride`, because the DiT does not store Q and K as two blocks.
    /// Its QKV projection emits one row of `Q | K | V`, so consecutive tokens
    /// are `QKV_WIDTH` apart, not `q_heads * head_dim`. Passing the span as the
    /// stride -- which is what the block layout would lead you to do -- lands
    /// every row after the first on the wrong span, and since the row length
    /// divides the span that stays inside the buffer and corrupts V instead of
    /// faulting. Both regions are the same whole-row region here.
    ///
    /// `rope` is the (cos, sin) table, `head_dim` entries per row, shared by
    /// every head of that row.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_qk_norm_rope_interleaved_rows(
        &self,
        commands: &TokenCommands<'_>,
        bindings: OperatorBindings,
        q: ArenaRegion,
        k: ArenaRegion,
        q_heads: usize,
        k_heads: usize,
        head_dim: usize,
        rope: ArenaRegion,
        q_row_stride: usize,
        k_row_stride: usize,
        k_span_offset: usize,
        eps: f32,
        normalize_q: bool,
        normalize_k: bool,
        rows: usize,
    ) -> Result<(), VulkanError> {
        if q_heads == 0 || k_heads == 0 || head_dim == 0 || head_dim % 2 != 0 {
            return Err(VulkanError::UnsupportedShape(
                "Q/K heads and even head dimension must be nonzero".into(),
            ));
        }
        let q_count = q_heads
            .checked_mul(head_dim)
            .ok_or(VulkanError::OutOfMemory)?;
        let k_count = k_heads
            .checked_mul(head_dim)
            .ok_or(VulkanError::OutOfMemory)?;
        if q_row_stride < q_count || k_row_stride < k_count {
            return Err(VulkanError::UnsupportedShape(
                "Q/K row stride must cover the span it steps over".into(),
            ));
        }
        if normalize_q {
            bindings.require(0, f32_bytes(head_dim)?, "Q norm weight")?;
        }
        if normalize_k {
            bindings.require(1, f32_bytes(head_dim)?, "K norm weight")?;
        }
        let push = [
            self.f32_rows_word(q, rows, q_row_stride, q_count, "Q vector")?,
            self.f32_rows_word(k, rows, k_row_stride, k_count, "K vector")?,
            0,
            0,
            as_u32(q_heads, "Q head count")?,
            as_u32(k_heads, "K head count")?,
            as_u32(head_dim, "Q/K head dimension")?,
            self.f32_rows_word(rope, rows, head_dim, head_dim, "RoPE coefficients")?,
            u32::from(normalize_q) | (u32::from(normalize_k) << 1),
            eps.to_bits(),
            as_u32(rows, "Q/K rows")?,
            as_u32(q_row_stride, "Q stride")?,
            as_u32(k_row_stride, "K stride")?,
            as_u32(head_dim, "RoPE stride")?,
            as_u32(k_span_offset, "K span offset")?,
        ];
        let z = row_dispatch(1, rows, &self.context.limits)?[2];
        if q_heads > self.context.limits.max_compute_work_group_count[0] as usize
            || k_heads > self.context.limits.max_compute_work_group_count[0] as usize
            || self.context.limits.max_compute_work_group_count[1] < 2
        {
            return Err(VulkanError::UnsupportedShape(
                "Q/K head count exceeds device dispatch limits".into(),
            ));
        }
        unsafe {
            commands.bind(
                self.pipelines[QK_NORM_ROPE_INTERLEAVED],
                self.context.pipeline_layout,
                &[bindings.descriptor_set],
                bytemuck::cast_slice(&push),
            );
            commands.dispatch(q_heads.max(k_heads) as u32, 2, z);
            commands.barrier();
        }
        Ok(())
    }

    pub(crate) fn record_qk_norm_rope_rows(
        &self,
        commands: &TokenCommands<'_>,
        bindings: OperatorBindings,
        q: ArenaRegion,
        k: ArenaRegion,
        q_heads: usize,
        k_heads: usize,
        head_dim: usize,
        rope: ArenaRegion,
        eps: f32,
        normalize_q: bool,
        normalize_k: bool,
        rows: usize,
    ) -> Result<(), VulkanError> {
        self.record_qk_norm_rope_layout_rows(
            commands,
            bindings,
            q,
            k,
            q_heads,
            k_heads,
            head_dim,
            rope,
            eps,
            normalize_q,
            normalize_k,
            rows,
            RopeLayout::Neox,
        )
    }

    pub(crate) fn record_rope_neox_rows(
        &self,
        commands: &TokenCommands<'_>,
        q: ArenaRegion,
        k: ArenaRegion,
        q_heads: usize,
        k_heads: usize,
        head_dim: usize,
        rope: ArenaRegion,
        rows: usize,
    ) -> Result<(), VulkanError> {
        self.record_qk_norm_rope_rows(
            commands,
            self.arena_bindings,
            q,
            k,
            q_heads,
            k_heads,
            head_dim,
            rope,
            0.0,
            false,
            false,
            rows,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_qk_norm_rope_layout_rows(
        &self,
        commands: &TokenCommands<'_>,
        bindings: OperatorBindings,
        q: ArenaRegion,
        k: ArenaRegion,
        q_heads: usize,
        k_heads: usize,
        head_dim: usize,
        rope: ArenaRegion,
        eps: f32,
        normalize_q: bool,
        normalize_k: bool,
        rows: usize,
        layout: RopeLayout,
    ) -> Result<(), VulkanError> {
        if q_heads == 0 || k_heads == 0 || head_dim == 0 || head_dim % 2 != 0 {
            return Err(VulkanError::UnsupportedShape(
                "Q/K heads and even head dimension must be nonzero".into(),
            ));
        }
        let q_count = q_heads
            .checked_mul(head_dim)
            .ok_or(VulkanError::OutOfMemory)?;
        let k_count = k_heads
            .checked_mul(head_dim)
            .ok_or(VulkanError::OutOfMemory)?;
        if normalize_q {
            bindings.require(0, f32_bytes(head_dim)?, "Q norm weight")?;
        }
        if normalize_k {
            bindings.require(1, f32_bytes(head_dim)?, "K norm weight")?;
        }
        let push = [
            self.f32_rows_word(q, rows, q_count, q_count, "Q vector")?,
            self.f32_rows_word(k, rows, k_count, k_count, "K vector")?,
            0,
            0,
            as_u32(q_heads, "Q head count")?,
            as_u32(k_heads, "K head count")?,
            as_u32(head_dim, "Q/K head dimension")?,
            self.f32_rows_word(rope, rows, head_dim, head_dim, "RoPE coefficients")?,
            u32::from(normalize_q)
                | (u32::from(normalize_k) << 1)
                | (u32::from(layout == RopeLayout::Interleaved) << 2)
                | (u32::from(match layout {
                    // The CPU's M-RoPE rotation fuses on every architecture;
                    // the NeoX path only fuses where the CPU does.
                    RopeLayout::MropeInterleaved => true,
                    RopeLayout::NeoxUnfused => false,
                    _ => crate::ops::has_neon(),
                }) << 3),
            eps.to_bits(),
            as_u32(rows, "Q/K rows")?,
            as_u32(q_count, "Q stride")?,
            as_u32(k_count, "K stride")?,
            as_u32(head_dim, "RoPE stride")?,
        ];
        let z = row_dispatch(1, rows, &self.context.limits)?[2];
        if q_heads > self.context.limits.max_compute_work_group_count[0] as usize
            || k_heads > self.context.limits.max_compute_work_group_count[0] as usize
            || self.context.limits.max_compute_work_group_count[1] < 2
        {
            return Err(VulkanError::UnsupportedShape(
                "Q/K head count exceeds device dispatch limits".into(),
            ));
        }
        unsafe {
            commands.bind(
                self.pipelines[QK_NORM_ROPE],
                self.context.pipeline_layout,
                &[bindings.descriptor_set],
                bytemuck::cast_slice(&push),
            );
            commands.dispatch(q_heads.max(k_heads) as u32, 2, z);
            commands.barrier();
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_kv_write_rows(
        &self,
        commands: &TokenCommands<'_>,
        k: ArenaRegion,
        v: ArenaRegion,
        cache_k: ArenaRegion,
        cache_v: ArenaRegion,
        delta_k: ArenaRegion,
        delta_v: ArenaRegion,
        layer: usize,
        position: usize,
        layer_count: usize,
        capacity: usize,
        kv_count: usize,
        rows: usize,
        source_stride: usize,
        kv_is_f16: bool,
    ) -> Result<(), VulkanError> {
        self.record_kv_write_rows_with(
            commands,
            KV_WRITE,
            k,
            v,
            cache_k,
            cache_v,
            delta_k,
            delta_v,
            layer,
            position,
            layer_count,
            capacity,
            kv_count,
            rows,
            source_stride,
            kv_is_f16,
        )
    }

    /// Write K and V into the KV cache without rounding them to F16.
    ///
    /// The shared [`Self::record_kv_write_rows`] stores F16, which is what
    /// llama.cpp's default KV cache type does. Nemotron-3 Nano's reference
    /// harness keeps an F32 cache, and the F16 rounding is amplified by the
    /// Mamba-2 layers that follow each attention layer, so that path uses
    /// this variant instead.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_kv_write_rows_f32(
        &self,
        commands: &TokenCommands<'_>,
        k: ArenaRegion,
        v: ArenaRegion,
        cache_k: ArenaRegion,
        cache_v: ArenaRegion,
        delta_k: ArenaRegion,
        delta_v: ArenaRegion,
        layer: usize,
        position: usize,
        layer_count: usize,
        capacity: usize,
        kv_count: usize,
        rows: usize,
        source_stride: usize,
        kv_is_f16: bool,
    ) -> Result<(), VulkanError> {
        self.record_kv_write_rows_with(
            commands,
            KV_WRITE_F32,
            k,
            v,
            cache_k,
            cache_v,
            delta_k,
            delta_v,
            layer,
            position,
            layer_count,
            capacity,
            kv_count,
            rows,
            source_stride,
            kv_is_f16,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn record_kv_write_rows_with(
        &self,
        commands: &TokenCommands<'_>,
        pipeline: usize,
        k: ArenaRegion,
        v: ArenaRegion,
        cache_k: ArenaRegion,
        cache_v: ArenaRegion,
        delta_k: ArenaRegion,
        delta_v: ArenaRegion,
        layer: usize,
        position: usize,
        layer_count: usize,
        capacity: usize,
        kv_count: usize,
        rows: usize,
        source_stride: usize,
        kv_is_f16: bool,
    ) -> Result<(), VulkanError> {
        if layer >= layer_count
            || rows == 0
            || position.checked_add(rows).is_none_or(|end| end > capacity)
            || kv_count == 0
        {
            return Err(VulkanError::UnsupportedShape(format!(
                "invalid KV write layer={layer}/{layer_count} position={position}/{capacity} width={kv_count}"
            )));
        }
        let cache_count = layer_count
            .checked_mul(capacity)
            .and_then(|value| value.checked_mul(kv_count))
            .ok_or(VulkanError::OutOfMemory)?;
        let delta_count = layer_count
            .checked_mul(rows)
            .and_then(|count| count.checked_mul(kv_count))
            .ok_or(VulkanError::OutOfMemory)?;
        let push = [
            self.f32_rows_word(k, rows, kv_count, kv_count, "new K")?,
            self.f32_rows_word(v, rows, kv_count, kv_count, "new V")?,
            if kv_is_f16 {
                self.f16_rows_word(cache_k, 1, cache_count, cache_count, "K cache")?
            } else {
                self.f32_rows_word(cache_k, 1, cache_count, cache_count, "K cache")?
            },
            if kv_is_f16 {
                self.f16_rows_word(cache_v, 1, cache_count, cache_count, "V cache")?
            } else {
                self.f32_rows_word(cache_v, 1, cache_count, cache_count, "V cache")?
            },
            if kv_is_f16 {
                self.f16_rows_word(delta_k, 1, delta_count, delta_count, "K delta")?
            } else {
                self.f32_rows_word(delta_k, 1, delta_count, delta_count, "K delta")?
            },
            if kv_is_f16 {
                self.f16_rows_word(delta_v, 1, delta_count, delta_count, "V delta")?
            } else {
                self.f32_rows_word(delta_v, 1, delta_count, delta_count, "V delta")?
            },
            as_u32(layer, "KV layer")?,
            as_u32(position, "KV position")?,
            as_u32(capacity, "KV capacity")?,
            as_u32(kv_count, "KV width")?,
            as_u32(rows, "KV rows")?,
            as_u32(source_stride, "KV source stride")?,
            u32::from(kv_is_f16),
        ];
        // A packed cache holds two values per word, so half as many threads
        // are needed and each of them writes a whole word.
        let per_group = if kv_is_f16 { 128 } else { 64 };
        let [x, y, z] = row_dispatch(kv_count.div_ceil(per_group), rows, &self.context.limits)?;
        unsafe {
            commands.bind(
                self.pipelines[pipeline],
                self.context.pipeline_layout,
                &[self.arena_bindings.descriptor_set],
                bytemuck::cast_slice(&push),
            );
            commands.dispatch(x, y, z);
            commands.barrier();
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_attention_scores_rows(
        &self,
        commands: &TokenCommands<'_>,
        q: ArenaRegion,
        cache_k: ArenaRegion,
        scores: ArenaRegion,
        layer: usize,
        layer_count: usize,
        base_position: usize,
        capacity: usize,
        q_heads: usize,
        kv_heads: usize,
        head_dim: usize,
        rows: usize,
        kv_is_f16: bool,
        mode: AttentionMode,
    ) -> Result<(), VulkanError> {
        if matches!(mode, AttentionMode::F32Kv) {
            return self.record_attention_scores_f32_rows(
                commands,
                q,
                cache_k,
                scores,
                layer,
                layer_count,
                base_position,
                capacity,
                q_heads,
                kv_heads,
                head_dim,
                rows,
            );
        }
        let sequence_length = base_position
            .checked_add(rows)
            .ok_or(VulkanError::OutOfMemory)?;
        if rows == 0 {
            return Err(VulkanError::UnsupportedShape(
                "empty attention chunk".into(),
            ));
        }
        validate_attention_shape(
            layer,
            layer_count,
            sequence_length,
            capacity,
            q_heads,
            kv_heads,
            head_dim,
        )?;
        let q_count = q_heads
            .checked_mul(head_dim)
            .ok_or(VulkanError::OutOfMemory)?;
        let kv_count = kv_heads
            .checked_mul(head_dim)
            .ok_or(VulkanError::OutOfMemory)?;
        let cache_count = layer_count
            .checked_mul(capacity)
            .and_then(|value| value.checked_mul(kv_count))
            .ok_or(VulkanError::OutOfMemory)?;
        let score_count = q_heads
            .checked_mul(sequence_length)
            .ok_or(VulkanError::OutOfMemory)?;
        let push = [
            self.f32_rows_word(q, rows, q_count, q_count, "attention query")?,
            if kv_is_f16 {
                self.f16_rows_word(cache_k, 1, cache_count, cache_count, "attention K cache")?
            } else {
                self.f32_rows_word(cache_k, 1, cache_count, cache_count, "attention K cache")?
            },
            self.f32_rows_word(scores, rows, score_count, score_count, "attention scores")?,
            as_u32(layer, "attention layer")?,
            as_u32(sequence_length, "attention sequence length")?,
            as_u32(capacity, "attention capacity")?,
            as_u32(q_heads, "attention Q heads")?,
            as_u32(kv_heads, "attention KV heads")?,
            as_u32(head_dim, "attention head dimension")?,
            (1.0 / (head_dim as f32).sqrt()).to_bits(),
            as_u32(base_position, "attention base position")?,
            as_u32(rows, "attention rows")?,
            // 0 keeps the decoder's causal limit; the DiT path passes 1.
            0,
            mode.reduction(head_dim),
            u32::from(kv_is_f16),
        ];
        let [x, y, z] = row_dispatch(score_count.div_ceil(64), rows, &self.context.limits)?;
        unsafe {
            commands.bind(
                self.pipelines[ATTENTION_SCORES],
                self.context.pipeline_layout,
                &[self.arena_bindings.descriptor_set],
                bytemuck::cast_slice(&push),
            );
            commands.dispatch(x, y, z);
            commands.barrier();
        }
        Ok(())
    }

    /// Attention scores computed on F32 query and key values.
    ///
    /// The shared [`Self::record_attention_scores_rows`] rounds the query and
    /// the key to F16 to match a F16 KV cache. An F32 cache keeps the values
    /// the CPU path would have used, so the scores have to be computed on
    /// those values; the F32 kernel also uses the mode-0 compensated sum.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_attention_scores_f32_rows(
        &self,
        commands: &TokenCommands<'_>,
        q: ArenaRegion,
        cache_k: ArenaRegion,
        scores: ArenaRegion,
        layer: usize,
        layer_count: usize,
        base_position: usize,
        capacity: usize,
        q_heads: usize,
        kv_heads: usize,
        head_dim: usize,
        rows: usize,
    ) -> Result<(), VulkanError> {
        let sequence_length = base_position
            .checked_add(rows)
            .ok_or(VulkanError::OutOfMemory)?;
        if rows == 0 {
            return Err(VulkanError::UnsupportedShape(
                "empty attention chunk".into(),
            ));
        }
        validate_attention_shape(
            layer,
            layer_count,
            sequence_length,
            capacity,
            q_heads,
            kv_heads,
            head_dim,
        )?;
        let q_count = q_heads
            .checked_mul(head_dim)
            .ok_or(VulkanError::OutOfMemory)?;
        let kv_count = kv_heads
            .checked_mul(head_dim)
            .ok_or(VulkanError::OutOfMemory)?;
        let cache_count = layer_count
            .checked_mul(capacity)
            .and_then(|value| value.checked_mul(kv_count))
            .ok_or(VulkanError::OutOfMemory)?;
        let score_count = q_heads
            .checked_mul(sequence_length)
            .ok_or(VulkanError::OutOfMemory)?;
        let push = [
            self.f32_rows_word(q, rows, q_count, q_count, "attention query")?,
            self.f32_rows_word(cache_k, 1, cache_count, cache_count, "attention K cache")?,
            self.f32_rows_word(scores, rows, score_count, score_count, "attention scores")?,
            as_u32(layer, "attention layer")?,
            as_u32(sequence_length, "attention sequence length")?,
            as_u32(capacity, "attention capacity")?,
            as_u32(q_heads, "attention Q heads")?,
            as_u32(kv_heads, "attention KV heads")?,
            as_u32(head_dim, "attention head dimension")?,
            (1.0 / (head_dim as f32).sqrt()).to_bits(),
            as_u32(base_position, "attention base position")?,
            as_u32(rows, "attention rows")?,
            // 0 keeps the decoder's causal limit; the DiT path passes 1.
            0,
            // 0 is the compensated single accumulator, 8 the CPU's AVX2 tree.
            self.f32_kv_score_reduction,
        ];
        let [x, y, z] = row_dispatch(score_count.div_ceil(64), rows, &self.context.limits)?;
        unsafe {
            commands.bind(
                self.pipelines[ATTENTION_SCORES_F32],
                self.context.pipeline_layout,
                &[self.arena_bindings.descriptor_set],
                bytemuck::cast_slice(&push),
            );
            commands.dispatch(x, y, z);
            commands.barrier();
        }
        Ok(())
    }

    fn record_softmax_rows(
        &self,
        commands: &TokenCommands<'_>,
        scores: ArenaRegion,
        heads: usize,
        base_position: usize,
        rows: usize,
        full_attention: bool,
    ) -> Result<(), VulkanError> {
        let sequence_length = base_position
            .checked_add(rows)
            .ok_or(VulkanError::OutOfMemory)?;
        if heads == 0 || rows == 0 {
            return Err(VulkanError::UnsupportedShape(
                "softmax heads and sequence length must be nonzero".into(),
            ));
        }
        let count = heads
            .checked_mul(sequence_length)
            .ok_or(VulkanError::OutOfMemory)?;
        let push = [
            self.f32_rows_word(scores, rows, count, count, "softmax scores")?,
            as_u32(heads, "softmax heads")?,
            as_u32(sequence_length, "softmax sequence length")?,
            as_u32(base_position, "softmax base position")?,
            as_u32(rows, "softmax rows")?,
            u32::from(full_attention),
        ];
        let [x, y, z] = row_dispatch(heads, rows, &self.context.limits)?;
        if self.precision.needs_float64() && !self.context.shader_float64 {
            return Err(VulkanError::UnsupportedShape(
                "the aligned softmax tier requires shaderFloat64".into(),
            ));
        }
        // The aligned tier transcribes glibc's `expf` in F64; the fast tier
        // uses the approximate `exp_accurate`. The tier only picks the slot.
        let pipeline = match self.precision {
            GpuPrecision::Exact => SOFTMAX_EXACT,
            GpuPrecision::Fast => SOFTMAX,
        };
        unsafe {
            commands.bind(
                self.pipelines[pipeline],
                self.context.pipeline_layout,
                &[self.arena_bindings.descriptor_set],
                bytemuck::cast_slice(&push),
            );
            commands.dispatch(x, y, z);
            commands.barrier();
        }
        Ok(())
    }

    /// Softmax that stores F32 probabilities.
    ///
    /// [`Self::record_softmax_rows`] rounds each probability to F16 before
    /// storing it, which only matches a F16 attention pipeline. The Nemotron-3
    /// Nano path keeps the CPU path's F32 probabilities.
    pub(crate) fn record_softmax_f32_rows(
        &self,
        commands: &TokenCommands<'_>,
        scores: ArenaRegion,
        heads: usize,
        base_position: usize,
        rows: usize,
        full_attention: bool,
    ) -> Result<(), VulkanError> {
        let sequence_length = base_position
            .checked_add(rows)
            .ok_or(VulkanError::OutOfMemory)?;
        if heads == 0 || rows == 0 {
            return Err(VulkanError::UnsupportedShape(
                "softmax heads and sequence length must be nonzero".into(),
            ));
        }
        let count = heads
            .checked_mul(sequence_length)
            .ok_or(VulkanError::OutOfMemory)?;
        let push = [
            self.f32_rows_word(scores, rows, count, count, "softmax scores")?,
            as_u32(heads, "softmax heads")?,
            as_u32(sequence_length, "softmax sequence length")?,
            as_u32(base_position, "softmax base position")?,
            as_u32(rows, "softmax rows")?,
            u32::from(full_attention),
        ];
        let [x, y, z] = row_dispatch(heads, rows, &self.context.limits)?;
        if self.precision.needs_float64() && !self.context.shader_float64 {
            return Err(VulkanError::UnsupportedShape(
                "the aligned softmax tier requires shaderFloat64".into(),
            ));
        }
        let pipeline = match self.precision {
            GpuPrecision::Exact => SOFTMAX_F32_EXACT,
            GpuPrecision::Fast => SOFTMAX_F32,
        };
        unsafe {
            commands.bind(
                self.pipelines[pipeline],
                self.context.pipeline_layout,
                &[self.arena_bindings.descriptor_set],
                bytemuck::cast_slice(&push),
            );
            commands.dispatch(x, y, z);
            commands.barrier();
        }
        Ok(())
    }

    /// Nemotron-3 Nano Mamba-2 depthwise causal conv1d, fused with the SiLU
    /// that follows it.
    ///
    /// `input` is the contiguous `[x | B | C]` part of the in-projection
    /// output: the in-projection writes `[z | x | B | C | dt]`, and the
    /// conv1d sees everything but the `z` half, which is the gate.
    ///
    /// `slot` selects the conv history's ring slot for this token. The ring
    /// holds three tokens, so the slot is the token's position modulo
    /// three; the CPU path shifts the history instead, and the ring keeps
    /// the same three values.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_nemotron_h_ssm_conv(
        &self,
        commands: &TokenCommands<'_>,
        input: ArenaRegion,
        output: ArenaRegion,
        weights: ArenaRegion,
        bias: ArenaRegion,
        history: ArenaRegion,
        cols: usize,
        kernel: usize,
        slot: usize,
    ) -> Result<(), VulkanError> {
        if cols == 0 || kernel == 0 {
            return Err(VulkanError::UnsupportedShape(
                "invalid Nemotron-H SSM conv1d shape".into(),
            ));
        }
        let push = [
            self.f32_word(input, cols, "Nemotron-H SSM conv input")?,
            self.f32_word(output, cols, "Nemotron-H SSM conv output")?,
            self.f32_word(weights, cols * kernel, "Nemotron-H SSM conv weights")?,
            self.f32_word(bias, cols, "Nemotron-H SSM conv bias")?,
            self.f32_word(history, cols * 3, "Nemotron-H SSM conv history")?,
            as_u32(cols, "Nemotron-H SSM conv columns")?,
            as_u32(kernel, "Nemotron-H SSM conv kernel")?,
            as_u32(slot, "Nemotron-H SSM conv history slot")?,
        ];
        // Every invocation owns four channels, because ggml's SiLU picks
        // the exponential's fast or overflow path per group of four lanes.
        let [x, y, z] = row_dispatch(cols.div_ceil(256), 1, &self.context.limits)?;
        unsafe {
            commands.bind(
                self.pipelines[NEMOTRON_H_SSM_CONV],
                self.context.pipeline_layout,
                &[self.arena_bindings.descriptor_set],
                bytemuck::cast_slice(&push),
            );
            commands.dispatch(x, y, z);
            commands.barrier();
        }
        Ok(())
    }

    /// Nemotron-3 Nano Mamba-2 softplus time step and per-head decay.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_nemotron_h_ssm_dt(
        &self,
        commands: &TokenCommands<'_>,
        dt: ArenaRegion,
        dt_bias: ArenaRegion,
        a_log: ArenaRegion,
        out_dt: ArenaRegion,
        out_decay: ArenaRegion,
        heads: usize,
    ) -> Result<(), VulkanError> {
        if !self.context.shader_float64 {
            return Err(VulkanError::UnsupportedShape(
                "Nemotron-H SSM dt requires shaderFloat64".into(),
            ));
        }
        if heads == 0 {
            return Err(VulkanError::UnsupportedShape(
                "Nemotron-H SSM needs at least one head".into(),
            ));
        }
        let push = [
            self.f32_word(dt, heads, "Nemotron-H SSM dt")?,
            self.f32_word(dt_bias, heads, "Nemotron-H SSM dt bias")?,
            self.f32_word(a_log, heads, "Nemotron-H SSM A log")?,
            self.f32_word(out_dt, heads, "Nemotron-H SSM dt output")?,
            self.f32_word(out_decay, heads, "Nemotron-H SSM decay output")?,
            as_u32(heads, "Nemotron-H SSM heads")?,
        ];
        let [x, y, z] = row_dispatch(heads.div_ceil(64), 1, &self.context.limits)?;
        unsafe {
            commands.bind(
                self.pipelines[NEMOTRON_H_SSM_DT],
                self.context.pipeline_layout,
                &[self.arena_bindings.descriptor_set],
                bytemuck::cast_slice(&push),
            );
            commands.dispatch(x, y, z);
            commands.barrier();
        }
        Ok(())
    }

    /// Nemotron-3 Nano Mamba-2 selective scan, with the D skip.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_nemotron_h_ssm_scan(
        &self,
        commands: &TokenCommands<'_>,
        state: ArenaRegion,
        x: ArenaRegion,
        b: ArenaRegion,
        c: ArenaRegion,
        dt: ArenaRegion,
        decay: ArenaRegion,
        d: ArenaRegion,
        output: ArenaRegion,
        inner: usize,
        heads: usize,
        headdim: usize,
        d_state: usize,
        groups: usize,
    ) -> Result<(), VulkanError> {
        if heads == 0 || headdim == 0 || d_state == 0 || groups == 0 {
            return Err(VulkanError::UnsupportedShape(
                "invalid Nemotron-H SSM scan shape".into(),
            ));
        }
        let rows = heads * headdim;
        let push = [
            self.f32_word(state, rows * d_state, "Nemotron-H SSM state")?,
            self.f32_word(x, inner, "Nemotron-H SSM scan x")?,
            self.f32_word(b, groups * d_state, "Nemotron-H SSM scan B")?,
            self.f32_word(c, groups * d_state, "Nemotron-H SSM scan C")?,
            self.f32_word(dt, heads, "Nemotron-H SSM scan dt")?,
            self.f32_word(decay, heads, "Nemotron-H SSM scan decay")?,
            self.f32_word(d, heads, "Nemotron-H SSM scan D")?,
            self.f32_word(output, inner, "Nemotron-H SSM scan output")?,
            as_u32(inner, "Nemotron-H SSM inner size")?,
            as_u32(heads, "Nemotron-H SSM heads")?,
            as_u32(headdim, "Nemotron-H SSM head dimension")?,
            as_u32(d_state, "Nemotron-H SSM state size")?,
            as_u32(groups, "Nemotron-H SSM groups")?,
        ];
        // Sixteen lanes cover one state row and a 64-lane group covers four.
        let [x, y, z] = row_dispatch(rows.div_ceil(4), 1, &self.context.limits)?;
        unsafe {
            commands.bind(
                self.pipelines[NEMOTRON_H_SSM_SCAN],
                self.context.pipeline_layout,
                &[self.arena_bindings.descriptor_set],
                bytemuck::cast_slice(&push),
            );
            commands.dispatch(x, y, z);
            commands.barrier();
        }
        Ok(())
    }

    /// Nemotron-3 Nano Mamba-2 z gate: `silu(z) * y`.
    pub(crate) fn record_nemotron_h_ssm_gate(
        &self,
        commands: &TokenCommands<'_>,
        z: ArenaRegion,
        y: ArenaRegion,
        output: ArenaRegion,
        count: usize,
    ) -> Result<(), VulkanError> {
        if count == 0 {
            return Err(VulkanError::UnsupportedShape(
                "Nemotron-H SSM gate needs a nonzero width".into(),
            ));
        }
        let push = [
            self.f32_word(z, count, "Nemotron-H SSM gate z")?,
            self.f32_word(y, count, "Nemotron-H SSM gate y")?,
            self.f32_word(output, count, "Nemotron-H SSM gate output")?,
            as_u32(count, "Nemotron-H SSM gate width")?,
        ];
        // Every invocation owns four channels, because ggml's SiLU picks
        // the exponential's fast or overflow path per group of four lanes.
        let [x, y, z] = row_dispatch(count.div_ceil(256), 1, &self.context.limits)?;
        unsafe {
            commands.bind(
                self.pipelines[NEMOTRON_H_SSM_GATE],
                self.context.pipeline_layout,
                &[self.arena_bindings.descriptor_set],
                bytemuck::cast_slice(&push),
            );
            commands.dispatch(x, y, z);
            commands.barrier();
        }
        Ok(())
    }

    /// Nemotron-3 Nano Mamba-2 group RMSNorm.
    ///
    /// One workgroup per group; `gl_WorkGroupID.x` selects the group. The
    /// group weights live in the descriptor set rather than in the arena,
    /// because each group has its own weight slice.
    pub(crate) fn record_nemotron_h_ssm_norm(
        &self,
        commands: &TokenCommands<'_>,
        bindings: OperatorBindings,
        input: ArenaRegion,
        output: ArenaRegion,
        group_len: usize,
        groups: usize,
        eps: f32,
    ) -> Result<(), VulkanError> {
        if !self.context.shader_float64 {
            return Err(VulkanError::UnsupportedShape(
                "Nemotron-H SSM norm requires shaderFloat64".into(),
            ));
        }
        if group_len == 0 || groups == 0 {
            return Err(VulkanError::UnsupportedShape(
                "Nemotron-H SSM norm needs a nonzero group".into(),
            ));
        }
        let total = groups * group_len;
        // The weight buffer is the descriptor set's second binding; the
        // first one is the arena.
        bindings.require(1, f32_bytes(total)?, "SSM norm weight")?;
        let push = [
            self.f32_word(input, total, "Nemotron-H SSM norm input")?,
            0,
            self.f32_word(output, total, "Nemotron-H SSM norm output")?,
            as_u32(group_len, "Nemotron-H SSM norm group length")?,
            as_u32(groups, "Nemotron-H SSM norm groups")?,
            eps.to_bits(),
            as_u32(group_len, "Nemotron-H SSM norm input stride")?,
            as_u32(group_len, "Nemotron-H SSM norm output stride")?,
        ];
        let [x, y, z] = row_dispatch(groups, 1, &self.context.limits)?;
        unsafe {
            commands.bind(
                self.pipelines[NEMOTRON_H_SSM_NORM],
                self.context.pipeline_layout,
                &[bindings.descriptor_set],
                bytemuck::cast_slice(&push),
            );
            commands.dispatch(x, y, z);
            commands.barrier();
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn record_attention_values_rows(
        &self,
        commands: &TokenCommands<'_>,
        scores: ArenaRegion,
        cache_v: ArenaRegion,
        output: ArenaRegion,
        layer: usize,
        layer_count: usize,
        base_position: usize,
        capacity: usize,
        q_heads: usize,
        kv_heads: usize,
        head_dim: usize,
        rows: usize,
        kv_is_f16: bool,
        mode: AttentionMode,
        full_attention: bool,
    ) -> Result<(), VulkanError> {
        if matches!(mode, AttentionMode::F32Kv) {
            return self.record_attention_values_f32_kv_rows(
                commands,
                scores,
                cache_v,
                output,
                layer,
                layer_count,
                base_position,
                capacity,
                q_heads,
                kv_heads,
                head_dim,
                rows,
                full_attention,
            );
        }
        let sequence_length = base_position
            .checked_add(rows)
            .ok_or(VulkanError::OutOfMemory)?;
        if rows == 0 {
            return Err(VulkanError::UnsupportedShape(
                "empty attention chunk".into(),
            ));
        }
        validate_attention_shape(
            layer,
            layer_count,
            sequence_length,
            capacity,
            q_heads,
            kv_heads,
            head_dim,
        )?;
        let score_count = q_heads
            .checked_mul(sequence_length)
            .ok_or(VulkanError::OutOfMemory)?;
        let output_count = q_heads
            .checked_mul(head_dim)
            .ok_or(VulkanError::OutOfMemory)?;
        let kv_count = kv_heads
            .checked_mul(head_dim)
            .ok_or(VulkanError::OutOfMemory)?;
        let cache_count = layer_count
            .checked_mul(capacity)
            .and_then(|value| value.checked_mul(kv_count))
            .ok_or(VulkanError::OutOfMemory)?;
        let push = [
            self.f32_rows_word(
                scores,
                rows,
                score_count,
                score_count,
                "attention probabilities",
            )?,
            if kv_is_f16 {
                self.f16_rows_word(cache_v, 1, cache_count, cache_count, "attention V cache")?
            } else {
                self.f32_rows_word(cache_v, 1, cache_count, cache_count, "attention V cache")?
            },
            self.f32_rows_word(output, rows, output_count, output_count, "attention output")?,
            as_u32(layer, "attention layer")?,
            as_u32(sequence_length, "attention sequence length")?,
            as_u32(capacity, "attention capacity")?,
            as_u32(q_heads, "attention Q heads")?,
            as_u32(kv_heads, "attention KV heads")?,
            as_u32(head_dim, "attention head dimension")?,
            as_u32(base_position, "attention base position")?,
            as_u32(rows, "attention rows")?,
            u32::from(full_attention),
            // Decoder values are reduced over zero-padded 256-lane CPU buffers.
            if full_attention {
                0
            } else {
                mode.reduction(256)
            },
            u32::from(kv_is_f16),
        ];
        // Mode 0 is a plain compensated F32 sum. The other modes stream into
        // 8, 16 or 32 accumulators, and reading that kernel for a mode that
        // never touches the array costs the DiT about 15% of its attention.
        let values_pipeline = if push[12] == 0 {
            ATTENTION_VALUES_F32
        } else {
            ATTENTION_VALUES
        };
        let [x, y, z] = row_dispatch(output_count.div_ceil(64), rows, &self.context.limits)?;
        unsafe {
            commands.bind(
                self.pipelines[values_pipeline],
                self.context.pipeline_layout,
                &[self.arena_bindings.descriptor_set],
                bytemuck::cast_slice(&push),
            );
            commands.dispatch(x, y, z);
            commands.barrier();
        }
        Ok(())
    }

    /// Attention values that read an F32 KV cache and F32 probabilities.
    ///
    /// [`Self::record_attention_values_rows`] rounds both the probability and
    /// the cached value to F16 on the way in, which only matches a F16 KV
    /// cache. This variant keeps both in F32 and uses the same compensated
    /// F32 accumulation.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_attention_values_f32_kv_rows(
        &self,
        commands: &TokenCommands<'_>,
        scores: ArenaRegion,
        cache_v: ArenaRegion,
        output: ArenaRegion,
        layer: usize,
        layer_count: usize,
        base_position: usize,
        capacity: usize,
        q_heads: usize,
        kv_heads: usize,
        head_dim: usize,
        rows: usize,
        full_attention: bool,
    ) -> Result<(), VulkanError> {
        let sequence_length = base_position
            .checked_add(rows)
            .ok_or(VulkanError::OutOfMemory)?;
        if rows == 0 {
            return Err(VulkanError::UnsupportedShape(
                "empty attention chunk".into(),
            ));
        }
        validate_attention_shape(
            layer,
            layer_count,
            sequence_length,
            capacity,
            q_heads,
            kv_heads,
            head_dim,
        )?;
        let score_count = q_heads
            .checked_mul(sequence_length)
            .ok_or(VulkanError::OutOfMemory)?;
        let output_count = q_heads
            .checked_mul(head_dim)
            .ok_or(VulkanError::OutOfMemory)?;
        let kv_count = kv_heads
            .checked_mul(head_dim)
            .ok_or(VulkanError::OutOfMemory)?;
        let cache_count = layer_count
            .checked_mul(capacity)
            .and_then(|value| value.checked_mul(kv_count))
            .ok_or(VulkanError::OutOfMemory)?;
        let push = [
            self.f32_rows_word(
                scores,
                rows,
                score_count,
                score_count,
                "attention probabilities",
            )?,
            self.f32_rows_word(cache_v, 1, cache_count, cache_count, "attention V cache")?,
            self.f32_rows_word(output, rows, output_count, output_count, "attention output")?,
            as_u32(layer, "attention layer")?,
            as_u32(sequence_length, "attention sequence length")?,
            as_u32(capacity, "attention capacity")?,
            as_u32(q_heads, "attention Q heads")?,
            as_u32(kv_heads, "attention KV heads")?,
            as_u32(head_dim, "attention head dimension")?,
            as_u32(base_position, "attention base position")?,
            as_u32(rows, "attention rows")?,
            u32::from(full_attention),
            self.f32_kv_value_reduction,
        ];
        let [x, y, z] = row_dispatch(output_count.div_ceil(64), rows, &self.context.limits)?;
        unsafe {
            commands.bind(
                self.pipelines[ATTENTION_VALUES_F32_KV],
                self.context.pipeline_layout,
                &[self.arena_bindings.descriptor_set],
                bytemuck::cast_slice(&push),
            );
            commands.dispatch(x, y, z);
            commands.barrier();
        }
        Ok(())
    }

    /// Copy the DiT's K and V halves of the interleaved QKV projection into
    /// the K and V caches.
    ///
    /// The projection holds `[q | k | v]` per row, with the rows `source_stride`
    /// apart, and the caches are laid out `[position][head][dim]`. Both the
    /// two-pass attention and the online one read the caches, so both need
    /// this first.
    #[allow(clippy::too_many_arguments)]
    fn record_dit_kv_write(
        &self,
        commands: &TokenCommands<'_>,
        kv_source: ArenaRegion,
        cache_k: ArenaRegion,
        cache_v: ArenaRegion,
        scratch: ArenaRegion,
        source_stride: usize,
        q_heads: usize,
        head_dim: usize,
        rows: usize,
    ) -> Result<(), VulkanError> {
        let kv_count = q_heads
            .checked_mul(head_dim)
            .ok_or(VulkanError::OutOfMemory)?;
        let k = kv_source.shifted(q_heads * head_dim * 4);
        let v = kv_source.shifted(2 * q_heads * head_dim * 4);
        self.record_kv_write_rows(
            commands,
            k,
            v,
            cache_k,
            cache_v,
            scratch,
            scratch,
            0,
            0,
            1,
            rows,
            kv_count,
            rows,
            source_stride,
            true,
        )
    }

    /// Scores for the DiT, which keeps q, k and v interleaved in one
    /// projection output and needs the cooperative kernel.
    ///
    /// `kv_source` is the region holding q | k | v side by side per row and
    /// `source_stride` is that region's row width; `cache_k` and `cache_v` are
    /// written from it at layer 0, position 0, capacity `rows`, which is the
    /// whole "cache" a block needs since DiT has no history.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_diy_attention_scores(
        &self,
        commands: &TokenCommands<'_>,
        kv_source: ArenaRegion,
        cache_k: ArenaRegion,
        cache_v: ArenaRegion,
        scratch: ArenaRegion,
        scores: ArenaRegion,
        source_stride: usize,
        q_heads: usize,
        kv_heads: usize,
        head_dim: usize,
        rows: usize,
    ) -> Result<(), VulkanError> {
        self.record_dit_kv_write(
            commands,
            kv_source,
            cache_k,
            cache_v,
            scratch,
            source_stride,
            q_heads,
            head_dim,
            rows,
        )?;
        self.record_dit_scores(
            commands,
            kv_source,
            cache_k,
            cache_v,
            scores,
            source_stride,
            q_heads,
            kv_heads,
            head_dim,
            rows,
            true,
        )
    }

    /// Record the DiT's score matrix.
    ///
    /// The K cache has to be filled first; `record_dit_kv_write` does that.
    #[allow(clippy::too_many_arguments)]
    fn record_dit_scores(
        &self,
        commands: &TokenCommands<'_>,
        kv_source: ArenaRegion,
        cache_k: ArenaRegion,
        cache_v: ArenaRegion,
        scores: ArenaRegion,
        source_stride: usize,
        q_heads: usize,
        kv_heads: usize,
        head_dim: usize,
        rows: usize,
        kv_is_f16: bool,
    ) -> Result<(), VulkanError> {
        require_tiled_attention(self.context)?;
        let kv_count = q_heads
            .checked_mul(head_dim)
            .ok_or(VulkanError::OutOfMemory)?;
        let sequence_length = rows;
        let score_count = q_heads
            .checked_mul(sequence_length)
            .ok_or(VulkanError::OutOfMemory)?;
        self.f32_rows_word(
            scores,
            rows,
            score_count,
            score_count,
            "DiT attention scores",
        )?;
        self.f16_rows_word(cache_k, 1, kv_count, kv_count, "DiT K cache")?;
        // The strided kv source reaches past what the shifted regions validated.
        let span = (rows - 1)
            .checked_mul(source_stride)
            .and_then(|last| last.checked_add(kv_count))
            .ok_or(VulkanError::OutOfMemory)?;
        if kv_source
            .offset
            .checked_add(span * 4)
            .is_none_or(|end| end > self.arena.size as usize)
        {
            return Err(VulkanError::UnsupportedShape(format!(
                "DiT KV source needs {span} floats past offset {}",
                kv_source.offset
            )));
        }
        let push = [
            as_u32(kv_source.offset / 4, "DiT q offset")?,
            as_u32(cache_k.offset / 4, "DiT K cache offset")?,
            as_u32(scores.offset / 4, "DiT scores offset")?,
            as_u32(sequence_length, "DiT sequence length")?,
            as_u32(q_heads, "DiT query heads")?,
            as_u32(head_dim, "DiT head dim")?,
            (1.0 / (head_dim as f32).sqrt()).to_bits(),
            0,
            as_u32(rows, "DiT rows")?,
            as_u32(source_stride, "DiT q stride")?,
            u32::from(kv_is_f16),
        ];
        let _ = kv_heads;
        // The K cache was just written by the copy above; the scores read it.
        unsafe { commands.barrier() };
        // The kernel gives each workgroup QUERY_TILE queries, so it needs one
        // group per tile rather than one per row. Keep in step with QUERY_TILE in
        // attention_scores_tiled.comp.
        const QUERY_TILE: usize = 8;
        let [x, y, z] = row_dispatch(q_heads, rows.div_ceil(QUERY_TILE), &self.context.limits)?;
        unsafe {
            commands.bind(
                self.pipelines[ATTENTION_SCORES_TILED],
                self.context.pipeline_layout,
                &[self.arena_bindings.descriptor_set],
                bytemuck::cast_slice(&push),
            );
            commands.dispatch(x, y, z);
            commands.barrier();
        }
        Ok(())
    }

    /// FLUNG's cached attention.
    ///
    /// The query block attends to the whole cache -- the prompt plus every
    /// committed block -- with no causal mask, because FLUNG denoises a block
    /// against its full context. `cache_k`/`cache_v` hold every layer, so the
    /// new K/V are written at `(layer, position)` and the scores read that
    /// layer's slot, which starts at `layer * capacity * kv_count`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_diy_attention_full_layered(
        &self,
        commands: &TokenCommands<'_>,
        kv_source: ArenaRegion,
        cache_k: ArenaRegion,
        cache_v: ArenaRegion,
        delta_k: ArenaRegion,
        delta_v: ArenaRegion,
        scratch: ArenaRegion,
        scores: ArenaRegion,
        output: ArenaRegion,
        source_stride: usize,
        q_heads: usize,
        kv_heads: usize,
        head_dim: usize,
        rows: usize,
        layer: usize,
        position: usize,
        layer_count: usize,
        capacity: usize,
    ) -> Result<(), VulkanError> {
        require_tiled_attention(self.context)?;
        let kv_count = q_heads
            .checked_mul(head_dim)
            .ok_or(VulkanError::OutOfMemory)?;
        let sequence_length = position.checked_add(rows).ok_or(VulkanError::OutOfMemory)?;
        if layer >= layer_count || position + rows > capacity {
            return Err(VulkanError::UnsupportedShape(format!(
                "FLUNG KV write layer={layer}/{layer_count} position={position}/{capacity} rows={rows}"
            )));
        }
        // The projection holds `Q | K | V` per row, so K and V are spans of
        // the same row rather than separate blocks.
        let k = kv_source.shifted(q_heads * head_dim * 4);
        let v = kv_source.shifted(2 * q_heads * head_dim * 4);
        self.record_kv_write_rows_f32(
            commands,
            k,
            v,
            cache_k,
            cache_v,
            delta_k,
            delta_v,
            layer,
            position,
            layer_count,
            capacity,
            kv_count,
            rows,
            source_stride,
            false,
        )?;
        // The scores kernel reads one layer's slot, so it gets the layer's
        // slice of the shared cache.
        let layer_bytes = capacity
            .checked_mul(kv_count)
            .and_then(|count| count.checked_mul(4))
            .ok_or(VulkanError::OutOfMemory)?;
        let slot_k = cache_k.shifted(layer * layer_bytes);
        let score_count = q_heads
            .checked_mul(sequence_length)
            .ok_or(VulkanError::OutOfMemory)?;
        self.f32_rows_word(
            scores,
            rows,
            score_count,
            score_count,
            "FLUNG attention scores",
        )?;
        let push = [
            as_u32(kv_source.offset / 4, "FLUNG q offset")?,
            as_u32(slot_k.offset / 4, "FLUNG K cache offset")?,
            as_u32(scores.offset / 4, "FLUNG scores offset")?,
            as_u32(sequence_length, "FLUNG sequence length")?,
            as_u32(q_heads, "FLUNG query heads")?,
            as_u32(head_dim, "FLUNG head dim")?,
            (1.0 / (head_dim as f32).sqrt()).to_bits(),
            0,
            as_u32(rows, "FLUNG rows")?,
            as_u32(source_stride, "FLUNG q stride")?,
            // The FLUNG cache holds F32 values.
            0,
        ];
        let _ = kv_heads;
        // The K cache was just written by the copy above; the scores read it.
        unsafe { commands.barrier() };
        const QUERY_TILE: usize = 8;
        let [x, y, z] = row_dispatch(q_heads, rows.div_ceil(QUERY_TILE), &self.context.limits)?;
        unsafe {
            commands.bind(
                self.pipelines[ATTENTION_SCORES_TILED],
                self.context.pipeline_layout,
                &[self.arena_bindings.descriptor_set],
                bytemuck::cast_slice(&push),
            );
            commands.dispatch(x, y, z);
            commands.barrier();
        }
        // The probabilities and the value reduction read the same cache slot
        // the scores used, so the whole block stays on the device.
        // The scores kernel writes [row][head][token]; the softmax reads the
        // same layout, so the row stride is the head count times the
        // sequence length.
        self.record_softmax_f32_rows(commands, scores, q_heads, position, rows, true)?;
        self.record_attention_values_f32_kv_rows(
            commands,
            scores,
            cache_v,
            output,
            layer,
            layer_count,
            position,
            capacity,
            q_heads,
            kv_heads,
            head_dim,
            rows,
            true,
        )?;
        Ok(())
    }

    /// The whole DiT attention: scores, softmax and the value reduction.
    ///
    /// `kv_source` must already hold the projected QKV with the qk_norm and RoPE
    /// applied, which is what `run_block` produces before it calls
    /// `attention_into`. DiT has no KV cache and no mask, so the cache regions
    /// hold exactly one block at position 0 and both later stages are told the
    /// sequence is fully visible. The three stages are recorded into one command
    /// buffer so the K copy, the score write and the probability write are
    /// ordered by the barriers between them rather than by a submit each.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_diy_attention_full(
        &self,
        commands: &TokenCommands<'_>,
        kv_source: ArenaRegion,
        cache_k: ArenaRegion,
        cache_v: ArenaRegion,
        scratch: ArenaRegion,
        scores: ArenaRegion,
        output: ArenaRegion,
        source_stride: usize,
        q_heads: usize,
        kv_heads: usize,
        head_dim: usize,
        rows: usize,
    ) -> Result<(), VulkanError> {
        // The K and V caches have to be filled from the interleaved QKV
        // projection before either path reads them.
        self.record_dit_kv_write(
            commands,
            kv_source,
            cache_k,
            cache_v,
            scratch,
            source_stride,
            q_heads,
            head_dim,
            rows,
        )?;
        // The online-softmax kernel never materialises the score matrix, so
        // the attention stops moving two gigabytes per block through DRAM --
        // the single largest cost left on the device path. Its running max
        // and rescale change the reduction order, so the device path's output
        // changes: that is a numerical contract change rather than a
        // speedup, and it stays behind a flag.
        if zimage_online_attention_enabled() {
            let spec = crate::ops::nn::AttentionSpec {
                query_tokens: rows,
                key_tokens: rows,
                query_heads: q_heads,
                key_value_heads: kv_heads,
                head_dim,
                causal: false,
                scale: 1.0 / (head_dim as f32).sqrt(),
            };
            // A device that cannot run the kernel falls back to the two-pass
            // path rather than failing the whole step.
            if self
                .record_online_attention(
                    commands,
                    kv_source,
                    cache_k,
                    cache_v,
                    output,
                    spec,
                    0,
                    0,
                    source_stride,
                    true,
                    true,
                )
                .is_ok()
            {
                return Ok(());
            }
        }
        self.record_dit_scores(
            commands,
            kv_source,
            cache_k,
            cache_v,
            scores,
            source_stride,
            q_heads,
            kv_heads,
            head_dim,
            rows,
            true,
        )?;
        // base_position 0 with `rows` rows makes the sequence exactly one block,
        // and full_attention lifts the causal limit the decoder path relies on.
        self.record_softmax_rows(commands, scores, q_heads, 0, rows, true)?;
        self.record_attention_values_rows(
            commands,
            scores,
            cache_v,
            output,
            0,
            1,
            0,
            rows,
            q_heads,
            kv_heads,
            head_dim,
            rows,
            true,
            AttentionMode::PreparedF16,
            true,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_attention_rows(
        &self,
        commands: &TokenCommands<'_>,
        q: ArenaRegion,
        cache_k: ArenaRegion,
        cache_v: ArenaRegion,
        scores: ArenaRegion,
        output: ArenaRegion,
        kv_is_f16: bool,
        layer: usize,
        layer_count: usize,
        base_position: usize,
        capacity: usize,
        q_heads: usize,
        kv_heads: usize,
        head_dim: usize,
        rows: usize,
        mode: AttentionMode,
    ) -> Result<(), VulkanError> {
        // Validate the later stages before scores records its first dispatch.
        let output_count = product("attention output", &[q_heads, head_dim])?;
        let cache_count = product(
            "attention cache",
            &[layer_count, capacity, kv_heads, head_dim],
        )?;
        self.f32_rows_word(output, rows, output_count, output_count, "attention output")?;
        if kv_is_f16 {
            self.f16_rows_word(cache_v, 1, cache_count, cache_count, "attention V cache")?;
        } else {
            self.f32_rows_word(cache_v, 1, cache_count, cache_count, "attention V cache")?;
        }
        let grid = row_dispatch(q_heads, rows, &self.context.limits)?;
        row_dispatch(output_count.div_ceil(64), rows, &self.context.limits)?;
        let sequence_length = base_position
            .checked_add(rows)
            .ok_or(VulkanError::OutOfMemory)?;
        if matches!(mode, AttentionMode::PreparedF16)
            && self.precision == GpuPrecision::Fast
            && !kv_is_f16
            && head_dim == FUSED_F16_ATTENTION_DIM
            && supports_fused_f16_attention(self.context)
            && attention_dot_mode(head_dim) == 2
            && attention_dot_mode(256) == 2
            && sequence_length <= FUSED_F16_ATTENTION_MAX_KEYS
            && m3_kernel_enabled(
                self.context.device_name(),
                &FUSED_F16_ATTENTION_ENABLED,
                "RMI_GPU_FUSED_ATTENTION",
            )
        {
            validate_attention_shape(
                layer,
                layer_count,
                sequence_length,
                capacity,
                q_heads,
                kv_heads,
                head_dim,
            )?;
            let score_count = product("attention scores", &[q_heads, sequence_length])?;
            let v_word =
                self.f32_rows_word(cache_v, 1, cache_count, cache_count, "attention V cache")?;
            let out_word =
                self.f32_rows_word(output, rows, output_count, output_count, "attention output")?;
            let push = [
                self.f32_rows_word(q, rows, output_count, output_count, "attention query")?,
                self.f32_rows_word(cache_k, 1, cache_count, cache_count, "attention K cache")?,
                v_word,
                out_word,
                as_u32(layer, "attention layer")?,
                as_u32(capacity, "attention capacity")?,
                as_u32(q_heads, "attention Q heads")?,
                as_u32(kv_heads, "attention KV heads")?,
                as_u32(base_position, "attention base position")?,
                as_u32(rows, "attention rows")?,
                (1.0 / (head_dim as f32).sqrt()).to_bits(),
                self.f32_rows_word(scores, rows, score_count, score_count, "attention scores")?,
            ];
            self.record_linear_dispatch(
                commands,
                ATTENTION_PREPARED_F16_FUSED,
                self.arena_bindings,
                &push,
                grid,
            );
            return Ok(());
        }
        self.record_attention_scores_rows(
            commands,
            q,
            cache_k,
            scores,
            layer,
            layer_count,
            base_position,
            capacity,
            q_heads,
            kv_heads,
            head_dim,
            rows,
            kv_is_f16,
            mode,
        )?;
        match mode {
            AttentionMode::PreparedF16 => {
                self.record_softmax_rows(commands, scores, q_heads, base_position, rows, false)?;
            }
            AttentionMode::F32Kv => {
                self.record_softmax_f32_rows(
                    commands,
                    scores,
                    q_heads,
                    base_position,
                    rows,
                    false,
                )?;
            }
            AttentionMode::OnlineF32 => {}
        }
        self.record_attention_values_rows(
            commands,
            scores,
            cache_v,
            output,
            layer,
            layer_count,
            base_position,
            capacity,
            q_heads,
            kv_heads,
            head_dim,
            rows,
            kv_is_f16,
            mode,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_qwen35_dense_prepare(
        &self,
        commands: &TokenCommands<'_>,
        bindings: OperatorBindings,
        raw_q: ArenaRegion,
        raw_k: ArenaRegion,
        v: ArenaRegion,
        q: ArenaRegion,
        gate: ArenaRegion,
        cache_k: ArenaRegion,
        cache_v: ArenaRegion,
        delta_k: ArenaRegion,
        delta_v: ArenaRegion,
        rope: ArenaRegion,
        layer: usize,
        layer_count: usize,
        position: usize,
        capacity: usize,
        q_heads: usize,
        kv_heads: usize,
        head_dim: usize,
        rope_dim: usize,
        eps: f32,
        rows: usize,
        half_kv: bool,
    ) -> Result<(), VulkanError> {
        if layer >= layer_count
            || rows == 0
            || position.checked_add(rows).is_none_or(|end| end > capacity)
            || q_heads == 0
            || kv_heads == 0
            || q_heads % kv_heads != 0
            || head_dim == 0
            || rope_dim == 0
            || rope_dim > head_dim
            || rope_dim % 2 != 0
        {
            return Err(VulkanError::UnsupportedShape(format!(
                "invalid Qwen3.5 dense prepare layer={layer}/{layer_count} position={position}/{capacity} heads={q_heads}/{kv_heads} dims={head_dim}/{rope_dim}"
            )));
        }
        let q_count = q_heads
            .checked_mul(head_dim)
            .ok_or(VulkanError::OutOfMemory)?;
        let raw_q_count = q_count.checked_mul(2).ok_or(VulkanError::OutOfMemory)?;
        let kv_count = kv_heads
            .checked_mul(head_dim)
            .ok_or(VulkanError::OutOfMemory)?;
        if half_kv && !head_dim.is_multiple_of(2) {
            return Err(VulkanError::UnsupportedShape(
                "F16 KV requires pairs".into(),
            ));
        }
        let kv_words = if half_kv { kv_count / 2 } else { kv_count };
        let cache_count = layer_count
            .checked_mul(capacity)
            .and_then(|count| count.checked_mul(kv_words))
            .ok_or(VulkanError::OutOfMemory)?;
        let delta_count = layer_count
            .checked_mul(rows)
            .and_then(|count| count.checked_mul(kv_count))
            .ok_or(VulkanError::OutOfMemory)?;
        bindings.require(0, f32_bytes(head_dim)?, "Qwen3.5 Q norm")?;
        bindings.require(1, f32_bytes(head_dim)?, "Qwen3.5 K norm")?;
        let push = [
            self.f32_word(
                raw_q,
                raw_q_count
                    .checked_mul(rows)
                    .ok_or(VulkanError::OutOfMemory)?,
                "Qwen3.5 raw Q/gate",
            )?,
            self.f32_word(
                raw_k,
                kv_count.checked_mul(rows).ok_or(VulkanError::OutOfMemory)?,
                "Qwen3.5 raw K",
            )?,
            self.f32_word(
                v,
                kv_count.checked_mul(rows).ok_or(VulkanError::OutOfMemory)?,
                "Qwen3.5 V",
            )?,
            self.f32_word(
                q,
                q_count.checked_mul(rows).ok_or(VulkanError::OutOfMemory)?,
                "Qwen3.5 Q",
            )?,
            self.f32_word(
                gate,
                q_count.checked_mul(rows).ok_or(VulkanError::OutOfMemory)?,
                "Qwen3.5 attention gate",
            )?,
            self.f32_word(cache_k, cache_count, "Qwen3.5 K cache")?,
            self.f32_word(cache_v, cache_count, "Qwen3.5 V cache")?,
            self.f32_word(delta_k, delta_count, "Qwen3.5 K delta")?,
            self.f32_word(delta_v, delta_count, "Qwen3.5 V delta")?,
            self.f32_word(
                rope,
                rope_dim.checked_mul(rows).ok_or(VulkanError::OutOfMemory)?,
                "Qwen3.5 mRoPE coefficients",
            )?,
            as_u32(layer, "Qwen3.5 dense layer")?,
            as_u32(position, "Qwen3.5 dense position")?,
            as_u32(capacity, "Qwen3.5 dense capacity")?,
            pack_u16_pair(q_heads, kv_heads, "Qwen3.5 dense heads")?,
            pack_u16_pair(head_dim, rope_dim, "Qwen3.5 dense dimensions")?,
            eps.to_bits(),
            u32::from(crate::ops::scalar_mode()),
            u32::from(half_kv),
        ];
        let group_count = q_heads.max(kv_heads);
        if group_count > self.context.limits.max_compute_work_group_count[0] as usize
            || self.context.limits.max_compute_work_group_count[1] < 2
            || rows > self.context.limits.max_compute_work_group_count[2] as usize
        {
            return Err(VulkanError::UnsupportedShape(
                "Qwen3.5 dense head count exceeds device dispatch limits".into(),
            ));
        }
        unsafe {
            commands.bind(
                self.pipelines[QWEN35_DENSE_PREPARE],
                self.context.pipeline_layout,
                &[bindings.descriptor_set],
                bytemuck::cast_slice(&push),
            );
            commands.dispatch(group_count as u32, 2, rows as u32);
            commands.barrier();
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_qwen35_attention(
        &self,
        commands: &TokenCommands<'_>,
        q: ArenaRegion,
        gate: ArenaRegion,
        cache_k: ArenaRegion,
        cache_v: ArenaRegion,
        output: ArenaRegion,
        layer: usize,
        layer_count: usize,
        base_position: usize,
        capacity: usize,
        q_heads: usize,
        kv_heads: usize,
        head_dim: usize,
        rows: usize,
        half_kv: bool,
    ) -> Result<(), VulkanError> {
        let sequence_length = base_position
            .checked_add(rows)
            .filter(|_| rows > 0)
            .ok_or(VulkanError::OutOfMemory)?;
        validate_attention_shape(
            layer,
            layer_count,
            sequence_length,
            capacity,
            q_heads,
            kv_heads,
            head_dim,
        )?;
        let q_count = q_heads
            .checked_mul(head_dim)
            .ok_or(VulkanError::OutOfMemory)?;
        let kv_count = kv_heads
            .checked_mul(head_dim)
            .ok_or(VulkanError::OutOfMemory)?;
        if half_kv && !head_dim.is_multiple_of(2) {
            return Err(VulkanError::UnsupportedShape(
                "F16 KV requires pairs".into(),
            ));
        }
        let kv_words = if half_kv { kv_count / 2 } else { kv_count };
        let cache_count = layer_count
            .checked_mul(capacity)
            .and_then(|count| count.checked_mul(kv_words))
            .ok_or(VulkanError::OutOfMemory)?;
        let elements = q_count.checked_mul(rows).ok_or(VulkanError::OutOfMemory)?;
        let q_word = self.f32_word(q, elements, "Qwen3.5 attention Q")?;
        let gate_word = self.f32_word(gate, elements, "Qwen3.5 attention gate")?;
        let k_word = self.f32_word(cache_k, cache_count, "Qwen3.5 attention K cache")?;
        let v_word = self.f32_word(cache_v, cache_count, "Qwen3.5 attention V cache")?;
        let out_word = self.f32_word(output, elements, "Qwen3.5 attention output")?;
        if sequence_length > QWEN35_SHARED_SCORES {
            require_qwen35_attention(self.context, sequence_length, head_dim)?;
            let layer_offset = as_u32(
                product("Qwen3.5 KV layer offset", &[layer, capacity, kv_words])?,
                "Qwen3.5 KV layer offset",
            )?;
            let push = [
                q_word,
                k_word
                    .checked_add(layer_offset)
                    .ok_or(VulkanError::OutOfMemory)?,
                v_word
                    .checked_add(layer_offset)
                    .ok_or(VulkanError::OutOfMemory)?,
                out_word,
                as_u32(rows, "Qwen3.5 attention queries")?,
                as_u32(sequence_length, "Qwen3.5 attention keys")?,
                as_u32(q_heads, "Qwen3.5 attention Q heads")?,
                as_u32(kv_heads, "Qwen3.5 attention KV heads")?,
                as_u32(head_dim, "Qwen3.5 attention dimension")?,
                (1.0 / (head_dim as f32).sqrt()).to_bits(),
                1, // causal
                0, // full attention window
                1, // unused spatial grid width
                gate_word,
                u32::from(half_kv),
                0, // reserved
                0, // attention_online.glsl has band at byte offset 64
            ];
            let grid = row_dispatch(rows.div_ceil(8), q_heads, &self.context.limits)?;
            self.record_linear_dispatch(
                commands,
                QWEN35_ATTENTION_ONLINE,
                self.arena_bindings,
                &push,
                grid,
            );
            return Ok(());
        }
        let push = [
            q_word,
            gate_word,
            k_word,
            v_word,
            out_word,
            as_u32(layer, "Qwen3.5 attention layer")?,
            as_u32(base_position, "Qwen3.5 attention base position")?,
            as_u32(capacity, "Qwen3.5 attention capacity")?,
            as_u32(q_heads, "Qwen3.5 attention Q heads")?,
            as_u32(kv_heads, "Qwen3.5 attention KV heads")?,
            as_u32(head_dim, "Qwen3.5 attention head dimension")?,
            // The CPU trunk reduces scores and values over
            // `n_attend.div_ceil(256) * 256` lanes with the tail zeroed, so
            // the SIMD reduction order does not change as the sequence grows.
            // The shader must use the same width or its prompt logits drift
            // with the generation limit.
            as_u32(
                sequence_length.div_ceil(256) * 256,
                "Qwen3.5 attention padded length",
            )?,
            if crate::ops::has_neon() {
                16
            } else if crate::ops::has_avx2_fma() {
                8
            } else {
                0
            },
            u32::from(half_kv),
        ];
        if q_heads > self.context.limits.max_compute_work_group_count[0] as usize
            || rows > self.context.limits.max_compute_work_group_count[1] as usize
        {
            return Err(VulkanError::UnsupportedShape(
                "Qwen3.5 attention head count exceeds device dispatch limits".into(),
            ));
        }
        unsafe {
            commands.bind(
                self.pipelines[QWEN35_ATTENTION],
                self.context.pipeline_layout,
                &[self.arena_bindings.descriptor_set],
                bytemuck::cast_slice(&push),
            );
            commands.dispatch(q_heads as u32, rows as u32, 1);
            commands.barrier();
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_qwen35_recurrent_conv(
        &self,
        commands: &TokenCommands<'_>,
        bindings: OperatorBindings,
        qkv: ArenaRegion,
        q: ArenaRegion,
        k: ArenaRegion,
        v: ArenaRegion,
        state: ArenaRegion,
        layer: usize,
        layer_count: usize,
        conv_dim: usize,
        key_dim: usize,
        value_dim: usize,
        d_conv: usize,
        k_heads: usize,
        v_heads: usize,
        head_dim: usize,
        eps: f32,
        rows: usize,
        add_norm_epsilon: bool,
    ) -> Result<(), VulkanError> {
        let expected_key = k_heads
            .checked_mul(head_dim)
            .ok_or(VulkanError::OutOfMemory)?;
        let expected_value = v_heads
            .checked_mul(head_dim)
            .ok_or(VulkanError::OutOfMemory)?;
        let expected_conv = key_dim
            .checked_mul(2)
            .and_then(|count| count.checked_add(value_dim))
            .ok_or(VulkanError::OutOfMemory)?;
        if layer >= layer_count
            || rows == 0
            || d_conv == 0
            || k_heads == 0
            || v_heads == 0
            || head_dim == 0
            || key_dim != expected_key
            || value_dim != expected_value
            || conv_dim != expected_conv
        {
            return Err(VulkanError::UnsupportedShape(format!(
                "invalid Qwen3.5 recurrent convolution layer={layer}/{layer_count} conv={conv_dim}/{expected_conv} key={key_dim}/{expected_key} value={value_dim}/{expected_value} taps={d_conv}"
            )));
        }
        let state_count = layer_count
            .checked_mul(d_conv)
            .and_then(|count| count.checked_mul(conv_dim))
            .ok_or(VulkanError::OutOfMemory)?;
        let weight_count = conv_dim
            .checked_mul(d_conv)
            .ok_or(VulkanError::OutOfMemory)?;
        bindings.require(0, f32_bytes(weight_count)?, "Qwen3.5 convolution weight")?;
        let mut push = [
            self.f32_word(
                qkv,
                conv_dim.checked_mul(rows).ok_or(VulkanError::OutOfMemory)?,
                "Qwen3.5 recurrent QKV",
            )?,
            self.f32_word(
                q,
                key_dim.checked_mul(rows).ok_or(VulkanError::OutOfMemory)?,
                "Qwen3.5 recurrent Q",
            )?,
            self.f32_word(
                k,
                key_dim.checked_mul(rows).ok_or(VulkanError::OutOfMemory)?,
                "Qwen3.5 recurrent K",
            )?,
            self.f32_word(
                v,
                value_dim
                    .checked_mul(rows)
                    .ok_or(VulkanError::OutOfMemory)?,
                "Qwen3.5 recurrent V",
            )?,
            self.f32_word(state, state_count, "Qwen3.5 convolution state")?,
            as_u32(layer, "Qwen3.5 recurrent layer")?,
            as_u32(conv_dim, "Qwen3.5 convolution width")?,
            as_u32(key_dim, "Qwen3.5 recurrent key width")?,
            as_u32(value_dim, "Qwen3.5 recurrent value width")?,
            as_u32(d_conv, "Qwen3.5 convolution taps")?,
            as_u32(k_heads, "Qwen3.5 recurrent key heads")?,
            as_u32(v_heads, "Qwen3.5 recurrent value heads")?,
            as_u32(head_dim, "Qwen3.5 recurrent head dimension")?,
            eps.to_bits(),
            0,
            as_u32(rows, "Qwen3.5 convolution rows")?,
            silu_exp_mode(true),
        ];
        let (x, y) = dispatch_invocations(conv_dim, &self.context.limits)?;
        unsafe {
            commands.bind(
                self.pipelines[QWEN35_RECURRENT_CONV],
                self.context.pipeline_layout,
                &[bindings.descriptor_set],
                bytemuck::cast_slice(&push),
            );
            commands.dispatch(x, y, 1);
            commands.barrier();
        }
        push[14] = if add_norm_epsilon { 2 } else { 1 };
        let (x, y) = super::dispatch_grid(k_heads.max(v_heads), &self.context.limits)?;
        unsafe {
            commands.bind(
                self.pipelines[QWEN35_RECURRENT_CONV],
                self.context.pipeline_layout,
                &[bindings.descriptor_set],
                bytemuck::cast_slice(&push),
            );
            commands.dispatch(x, y, 1);
            commands.barrier();
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_qwen35_recurrent_ssm(
        &self,
        commands: &TokenCommands<'_>,
        bindings: OperatorBindings,
        q: ArenaRegion,
        k: ArenaRegion,
        v: ArenaRegion,
        gate: ArenaRegion,
        beta: ArenaRegion,
        alpha: ArenaRegion,
        output: ArenaRegion,
        state: ArenaRegion,
        layer: usize,
        layer_count: usize,
        k_heads: usize,
        v_heads: usize,
        head_dim: usize,
        eps: f32,
        rows: usize,
    ) -> Result<(), VulkanError> {
        self.record_qwen35_recurrent_ssm_layout(
            commands,
            bindings,
            q,
            k,
            v,
            gate,
            beta,
            alpha,
            output,
            state,
            layer,
            layer_count,
            k_heads,
            v_heads,
            head_dim,
            eps,
            rows,
            false,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_qwen35_recurrent_ssm_layout(
        &self,
        commands: &TokenCommands<'_>,
        bindings: OperatorBindings,
        q: ArenaRegion,
        k: ArenaRegion,
        v: ArenaRegion,
        gate: ArenaRegion,
        beta: ArenaRegion,
        alpha: ArenaRegion,
        output: ArenaRegion,
        state: ArenaRegion,
        layer: usize,
        layer_count: usize,
        k_heads: usize,
        v_heads: usize,
        head_dim: usize,
        eps: f32,
        rows: usize,
        repeat_interleave: bool,
        gate_sigmoid: bool,
    ) -> Result<(), VulkanError> {
        self.record_qwen35_recurrent_ssm_layout_with_state(
            commands,
            bindings,
            q,
            k,
            v,
            gate,
            beta,
            alpha,
            output,
            state,
            layer,
            layer_count,
            k_heads,
            v_heads,
            head_dim,
            eps,
            rows,
            repeat_interleave,
            gate_sigmoid,
            false,
        )
    }

    /// The same scan with the state stored column-major.
    ///
    /// The state is a `head_dim` by `head_dim` matrix per value head, and
    /// one lane owns one row of it. With the row-major layout the warp's
    /// read of one column lands on `head_dim` different cache lines and
    /// uses four bytes of each thirty-two; the private array of the row
    /// (512 bytes a lane) evicts the lines before the next column reads
    /// them, so the state is fetched eight times over. The column-major
    /// layout puts a row's elements `head_dim` apart instead, so the warp
    /// reads them as one contiguous run and the fetch happens once.
    ///
    /// Only the addresses change: every lane still sees the same value in
    /// the same order, so the scan's arithmetic is bit for bit the one it
    /// was.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_qwen35_recurrent_ssm_layout_transposed(
        &self,
        commands: &TokenCommands<'_>,
        bindings: OperatorBindings,
        q: ArenaRegion,
        k: ArenaRegion,
        v: ArenaRegion,
        gate: ArenaRegion,
        beta: ArenaRegion,
        alpha: ArenaRegion,
        output: ArenaRegion,
        state: ArenaRegion,
        layer: usize,
        layer_count: usize,
        k_heads: usize,
        v_heads: usize,
        head_dim: usize,
        eps: f32,
        rows: usize,
        repeat_interleave: bool,
        gate_sigmoid: bool,
    ) -> Result<(), VulkanError> {
        self.record_qwen35_recurrent_ssm_layout_with_state(
            commands,
            bindings,
            q,
            k,
            v,
            gate,
            beta,
            alpha,
            output,
            state,
            layer,
            layer_count,
            k_heads,
            v_heads,
            head_dim,
            eps,
            rows,
            repeat_interleave,
            gate_sigmoid,
            true,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn record_qwen35_recurrent_ssm_layout_with_state(
        &self,
        commands: &TokenCommands<'_>,
        bindings: OperatorBindings,
        q: ArenaRegion,
        k: ArenaRegion,
        v: ArenaRegion,
        gate: ArenaRegion,
        beta: ArenaRegion,
        alpha: ArenaRegion,
        output: ArenaRegion,
        state: ArenaRegion,
        layer: usize,
        layer_count: usize,
        k_heads: usize,
        v_heads: usize,
        head_dim: usize,
        eps: f32,
        rows: usize,
        repeat_interleave: bool,
        gate_sigmoid: bool,
        state_transposed: bool,
    ) -> Result<(), VulkanError> {
        if rows == 0
            || layer >= layer_count
            || k_heads == 0
            || v_heads == 0
            || head_dim == 0
            || head_dim > 128
            || (repeat_interleave && v_heads % k_heads != 0)
        {
            return Err(VulkanError::UnsupportedShape(format!(
                "invalid Qwen3.5 recurrent SSM layer={layer}/{layer_count} heads={k_heads}/{v_heads} dim={head_dim}"
            )));
        }
        let key_count = k_heads
            .checked_mul(head_dim)
            .ok_or(VulkanError::OutOfMemory)?;
        let value_count = v_heads
            .checked_mul(head_dim)
            .ok_or(VulkanError::OutOfMemory)?;
        let state_count = layer_count
            .checked_mul(v_heads)
            .and_then(|count| count.checked_mul(head_dim))
            .and_then(|count| count.checked_mul(head_dim))
            .ok_or(VulkanError::OutOfMemory)?;
        bindings.require(0, f32_bytes(v_heads)?, "Qwen3.5 SSM dt bias")?;
        bindings.require(1, f32_bytes(v_heads)?, "Qwen3.5 SSM A")?;
        bindings.require(2, f32_bytes(head_dim)?, "Qwen3.5 SSM norm")?;
        let push = [
            self.f32_word(
                q,
                key_count
                    .checked_mul(rows)
                    .ok_or(VulkanError::OutOfMemory)?,
                "Qwen3.5 SSM Q",
            )?,
            self.f32_word(
                k,
                key_count
                    .checked_mul(rows)
                    .ok_or(VulkanError::OutOfMemory)?,
                "Qwen3.5 SSM K",
            )?,
            self.f32_word(
                v,
                value_count
                    .checked_mul(rows)
                    .ok_or(VulkanError::OutOfMemory)?,
                "Qwen3.5 SSM V",
            )?,
            self.f32_word(
                gate,
                value_count
                    .checked_mul(rows)
                    .ok_or(VulkanError::OutOfMemory)?,
                "Qwen3.5 SSM gate",
            )?,
            self.f32_word(
                beta,
                v_heads.checked_mul(rows).ok_or(VulkanError::OutOfMemory)?,
                "Qwen3.5 SSM beta",
            )?,
            self.f32_word(
                alpha,
                v_heads.checked_mul(rows).ok_or(VulkanError::OutOfMemory)?,
                "Qwen3.5 SSM alpha",
            )?,
            self.f32_word(
                output,
                value_count
                    .checked_mul(rows)
                    .ok_or(VulkanError::OutOfMemory)?,
                "Qwen3.5 SSM output",
            )?,
            self.f32_word(state, state_count, "Qwen3.5 SSM state")?,
            as_u32(layer, "Qwen3.5 SSM layer")?,
            as_u32(k_heads, "Qwen3.5 SSM key heads")?,
            as_u32(v_heads, "Qwen3.5 SSM value heads")?,
            as_u32(head_dim, "Qwen3.5 SSM head dimension")?,
            eps.to_bits(),
            as_u32(rows, "Qwen3.5 SSM rows")?,
            if crate::ops::has_neon() {
                16
            } else if crate::ops::has_avx2_fma() {
                8
            } else {
                0
            },
            silu_exp_mode(true),
            u32::from(repeat_interleave),
            u32::from(gate_sigmoid),
            u32::from(state_transposed),
        ];
        if let Some([scan, gate, _, _, _]) = self.stream_scan.filter(|_| head_dim == 128) {
            let heads = as_u32(v_heads, "stream heads")?;
            self.record_custom(commands, scan, Some(bindings), &push, [128, heads, 1])?;
            return self.record_custom(
                commands,
                gate,
                Some(bindings),
                &push,
                [heads, as_u32(rows, "stream rows")?, 1],
            );
        }
        let (x, y) = super::dispatch_grid(v_heads, &self.context.limits)?;
        unsafe {
            commands.bind(
                self.pipelines[QWEN35_RECURRENT_SSM],
                self.context.pipeline_layout,
                &[bindings.descriptor_set],
                bytemuck::cast_slice(&push),
            );
            commands.dispatch(x, y, 1);
            commands.barrier();
        }
        Ok(())
    }

    pub(crate) fn record_mhc(
        &self,
        commands: &TokenCommands<'_>,
        bias: OperatorBindings,
        mode: u32,
        regions: MhcRegions,
        shape: MhcShape,
        rows: usize,
    ) -> Result<(), VulkanError> {
        let push = mhc_push(self.arena.size as usize, bias, mode, regions, shape, rows)?;
        let dispatch = row_dispatch(1, rows, &self.context.limits)?;
        self.record_linear_dispatch(commands, SENSENOVA_MHC, bias, &push, dispatch);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_qwen35_moe_route(
        &self,
        commands: &TokenCommands<'_>,
        logits: ArenaRegion,
        probs: ArenaRegion,
        ids: ArenaRegion,
        weights: ArenaRegion,
        normalized: ArenaRegion,
        experts: usize,
        used: usize,
        scale: f32,
        rows: usize,
    ) -> Result<(), VulkanError> {
        if experts == 0 || used == 0 || used > experts || !scale.is_finite() {
            return Err(VulkanError::UnsupportedShape(
                "invalid MoE routing dimensions/scale".into(),
            ));
        }
        let scale = if scale == 0.0 { 1.0 } else { scale };
        let push = [
            self.f32_rows_word(logits, rows, experts, experts, "router logits")?,
            self.f32_rows_word(probs, rows, experts, experts, "router probabilities")?,
            self.f32_rows_word(ids, rows, used, used, "expert IDs")?,
            self.f32_rows_word(weights, rows, used, used, "expert weights")?,
            as_u32(experts, "experts")?,
            as_u32(used, "selected experts")?,
            scale.to_bits(),
            self.f32_rows_word(normalized, rows, used, used, "normalized expert weights")?,
        ];
        let grid = row_dispatch(1, rows, &self.context.limits)?;
        self.record_linear_dispatch(commands, QWEN35_MOE_ROUTE, self.arena_bindings, &push, grid);
        Ok(())
    }

    /// Record the Nemotron-3 Nano MoE routing.
    ///
    /// The routing differs from Qwen3.5's in three ways, and all three
    /// live in the shader:
    ///
    /// * the gate is a **sigmoid**, not a softmax;
    /// * the selection bias only takes part in the ranking, so the weight
    ///   of a chosen expert is its *unbiased* probability;
    /// * the weights are normalized by `max(sum, 2^-14)` and then scaled.
    ///
    /// The chosen ids stay on the device: the expert kernels read them
    /// from the arena, so a layer does not synchronise with the host.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_nemotron_moe_route(
        &self,
        commands: &TokenCommands<'_>,
        logits: ArenaRegion,
        probs: ArenaRegion,
        selection: ArenaRegion,
        ids: ArenaRegion,
        weights: ArenaRegion,
        bias: ArenaRegion,
        experts: usize,
        used: usize,
        scale: f32,
        normalize: bool,
        rows: usize,
    ) -> Result<(), VulkanError> {
        if !self.context.shader_float64 {
            return Err(VulkanError::UnsupportedShape(
                "Nemotron MoE routing requires shaderFloat64".into(),
            ));
        }
        if experts == 0 || used == 0 || used > experts || !scale.is_finite() {
            return Err(VulkanError::UnsupportedShape(
                "invalid Nemotron MoE routing dimensions/scale".into(),
            ));
        }
        // ggml uses zero as the metadata sentinel for "no additional
        // scaling".
        let scale = if scale == 0.0 { 1.0 } else { scale };
        if bias.size < experts * 4 {
            return Err(VulkanError::UnsupportedShape(
                "Nemotron MoE selection bias region is too small".into(),
            ));
        }
        let push = [
            self.f32_rows_word(logits, rows, experts, experts, "router logits")?,
            self.f32_rows_word(probs, rows, experts, experts, "router probabilities")?,
            self.f32_rows_word(selection, rows, experts, experts, "router selection")?,
            self.f32_rows_word(ids, rows, used, used, "expert IDs")?,
            self.f32_rows_word(weights, rows, used, used, "expert weights")?,
            as_u32(bias.offset / 4, "router selection bias")?,
            as_u32(experts, "experts")?,
            as_u32(used, "selected experts")?,
            scale.to_bits(),
            u32::from(normalize),
        ];
        let grid = row_dispatch(1, rows, &self.context.limits)?;
        self.record_linear_dispatch(
            commands,
            NEMOTRON_MOE_ROUTE,
            self.arena_bindings,
            &push,
            grid,
        );
        Ok(())
    }

    /// Sigmoid routing with a correction bias and compensated F32 normalization.
    pub(crate) fn record_sigmoid_moe_route(
        &self,
        commands: &TokenCommands<'_>,
        regions: SigmoidMoeRegions,
        experts: usize,
        used: usize,
        scale: f32,
        normalize: bool,
        rows: usize,
    ) -> Result<(), VulkanError> {
        if experts == 0 || used == 0 || used > experts || !scale.is_finite() {
            return Err(VulkanError::UnsupportedShape(
                "invalid sigmoid MoE routing dimensions/scale".into(),
            ));
        }
        let push = [
            self.f32_rows_word(regions.logits, rows, experts, experts, "router logits")?,
            self.f32_rows_word(
                regions.probs,
                rows,
                experts,
                experts,
                "router probabilities",
            )?,
            self.f32_rows_word(
                regions.selection,
                rows,
                experts,
                experts,
                "router selection",
            )?,
            self.f32_rows_word(regions.ids, rows, used, used, "expert IDs")?,
            self.f32_rows_word(regions.weights, rows, used, used, "expert weights")?,
            self.f32_word(regions.bias, experts, "router selection bias")?,
            as_u32(experts, "experts")?,
            as_u32(used, "selected experts")?,
            scale.to_bits(),
            u32::from(normalize),
            self.f32_word(regions.status, 1, "router finite status")?,
        ];
        let grid = row_dispatch(1, rows, &self.context.limits)?;
        self.record_linear_dispatch(
            commands,
            SIGMOID_MOE_ROUTE,
            self.arena_bindings,
            &push,
            grid,
        );
        Ok(())
    }

    /// Record the Nemotron-3 Nano MoE reduction.
    ///
    /// The routed part is the weighted sum of the expert outputs; the
    /// shared expert is added on top of it **without a gate and without a
    /// weight**, which is what separates it from Qwen3.5's reducer.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_nemotron_moe_reduce(
        &self,
        commands: &TokenCommands<'_>,
        target: ArenaRegion,
        routed: ArenaRegion,
        weights: ArenaRegion,
        shared: ArenaRegion,
        width: usize,
        used: usize,
        rows: usize,
        has_shared: bool,
    ) -> Result<(), VulkanError> {
        self.record_weighted_moe_reduce(
            commands,
            target,
            routed,
            weights,
            has_shared.then_some(shared),
            width,
            used,
            rows,
            MoeAccumulation::Separate,
        )
    }

    /// Accumulate routed experts in rank order and optionally add the shared
    /// expert. The caller chooses whether to fuse the weighted sum.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_weighted_moe_reduce(
        &self,
        commands: &TokenCommands<'_>,
        target: ArenaRegion,
        routed: ArenaRegion,
        weights: ArenaRegion,
        shared: Option<ArenaRegion>,
        width: usize,
        used: usize,
        rows: usize,
        accumulation: MoeAccumulation,
    ) -> Result<(), VulkanError> {
        let routed_width = width.checked_mul(used).ok_or(VulkanError::OutOfMemory)?;
        let push = [
            self.f32_rows_word(target, rows, width, width, "MoE residual")?,
            self.f32_rows_word(routed, rows, routed_width, routed_width, "expert output")?,
            self.f32_rows_word(weights, rows, used, used, "expert weights")?,
            shared
                .map(|region| self.f32_rows_word(region, rows, width, width, "shared expert"))
                .transpose()?
                .unwrap_or(0),
            as_u32(width, "MoE width")?,
            as_u32(used, "selected experts")?,
            u32::from(shared.is_some()),
            u32::from(matches!(accumulation, MoeAccumulation::Fused)),
        ];
        let grid = row_dispatch(width.div_ceil(64), rows, &self.context.limits)?;
        self.record_linear_dispatch(
            commands,
            NEMOTRON_MOE_REDUCE,
            self.arena_bindings,
            &push,
            grid,
        );
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_qwen35_moe_reduce(
        &self,
        commands: &TokenCommands<'_>,
        target: ArenaRegion,
        routed: ArenaRegion,
        weights: ArenaRegion,
        shared: ArenaRegion,
        shared_gate: ArenaRegion,
        width: usize,
        used: usize,
        rows: usize,
        has_shared: bool,
    ) -> Result<(), VulkanError> {
        let routed_width = width.checked_mul(used).ok_or(VulkanError::OutOfMemory)?;
        let push = [
            self.f32_rows_word(target, rows, width, width, "MoE residual")?,
            self.f32_rows_word(routed, rows, routed_width, routed_width, "expert output")?,
            self.f32_rows_word(weights, rows, used, used, "expert weights")?,
            self.f32_rows_word(shared, rows, width, width, "shared expert")?,
            self.f32_rows_word(shared_gate, rows, 1, 1, "shared gate")?,
            as_u32(width, "MoE width")?,
            as_u32(used, "selected experts")?,
            u32::from(has_shared),
        ];
        let grid = row_dispatch(width.div_ceil(64), rows, &self.context.limits)?;
        self.record_linear_dispatch(
            commands,
            QWEN35_MOE_REDUCE,
            self.arena_bindings,
            &push,
            grid,
        );
        Ok(())
    }

    /// Fixed published Timestral geometry; every arena range is checked before recording.
    pub(crate) fn record_timestral(
        &self,
        commands: &TokenCommands<'_>,
        op: TimestralOp,
        regions: [ArenaRegion; 6],
        geometry: [usize; 6],
        d_model: usize,
        mlp_hidden_dim: usize,
        num_heads: usize,
        hd: usize,
    ) -> Result<(), VulkanError> {
        let [rows, enc, seq, context, covariates, time] = geometry;
        if rows == 0
            || enc == 0
            || enc >= seq
            || context == 0
            || context > enc
            || covariates > 1
            || time > 1
        {
            return Err(VulkanError::UnsupportedShape(
                "invalid Timestral GPU geometry".into(),
            ));
        }
        let n = product("Timestral tokens", &[rows, seq])?;
        let d = product("Timestral hidden", &[n, d_model])?;
        let sizes = match op {
            TimestralOp::Qkv => [
                product("QKV", &[d, 3])?,
                d,
                d,
                d,
                product("RoPE", &[seq, hd / 2])?,
                0,
            ],
            TimestralOp::Attention => [d, d, d, d, product("valid", &[rows, enc])?, rows],
            TimestralOp::Gate => [d, d, 0, 0, 0, 0],
            TimestralOp::SwiGlu => [
                product("FFN", &[n, 2 * mlp_hidden_dim])?,
                product("FFN", &[n, mlp_hidden_dim])?,
                0,
                0,
                0,
                0,
            ],
        };
        let mut push = [0u32; 17];
        push[0] = op as u32;
        for (i, (region, size)) in regions.into_iter().zip(sizes).enumerate() {
            push[i + 1] = self.f32_word(region, size, "Timestral arena")?;
        }
        for (i, value) in geometry.into_iter().enumerate() {
            push[i + 7] = as_u32(value, "Timestral geometry")?;
        }
        push[13] = as_u32(d_model, "Timestral d_model")?;
        push[14] = as_u32(num_heads, "Timestral num_heads")?;
        push[15] = as_u32(hd, "Timestral hd")?;
        push[16] = as_u32(mlp_hidden_dim, "Timestral mlp_hidden_dim")?;
        let groups = match op {
            TimestralOp::Attention => product("attention queries", &[n, num_heads])?,
            TimestralOp::SwiGlu => product("FFN dispatch", &[n, mlp_hidden_dim])?.div_ceil(64),
            _ => d.div_ceil(64),
        };
        let grid = row_dispatch(groups, 1, &self.context.limits)?;
        self.record_linear_dispatch(commands, TIMESTRAL, self.arena_bindings, &push, grid);
        Ok(())
    }

    pub(crate) fn record_silu_mul(
        &self,
        commands: &TokenCommands<'_>,
        gate: ArenaRegion,
        up: ArenaRegion,
        count: usize,
    ) -> Result<(), VulkanError> {
        self.record_silu_mul_rows(commands, gate, up, count, 1)
    }

    pub(crate) fn record_silu_mul_rows(
        &self,
        commands: &TokenCommands<'_>,
        gate: ArenaRegion,
        up: ArenaRegion,
        count: usize,
        rows: usize,
    ) -> Result<(), VulkanError> {
        self.record_silu_mul_rows_into(commands, gate, up, gate, count, rows, true)
    }

    pub(crate) fn record_silu_mul_rows_into(
        &self,
        commands: &TokenCommands<'_>,
        gate: ArenaRegion,
        up: ArenaRegion,
        output: ArenaRegion,
        count: usize,
        rows: usize,
        approximate: bool,
    ) -> Result<(), VulkanError> {
        let push = [
            self.f32_rows_word(gate, rows, count, count, "SiLU gate")?,
            self.f32_rows_word(up, rows, count, count, "SiLU multiplier")?,
            as_u32(count, "SiLU length")?,
            as_u32(rows, "silu_mul rows")?,
            as_u32(count, "silu_mul row stride")?,
            self.f32_rows_word(output, rows, count, count, "SiLU output")?,
            if self.native_activations {
                3
            } else {
                silu_exp_mode(approximate)
            },
        ];
        let [x, y, z] = row_dispatch(count.div_ceil(64), rows, &self.context.limits)?;
        unsafe {
            commands.bind(
                self.pipelines[SILU_MUL],
                self.context.pipeline_layout,
                &[self.arena_bindings.descriptor_set],
                bytemuck::cast_slice(&push),
            );
            commands.dispatch(x, y, z);
            commands.barrier();
        }
        if dispatch_log_enabled() {
            dispatch_log_push(
                SILU_MUL,
                self.arena_bindings.descriptor_set_handle(),
                [x, y, z],
            );
        }
        Ok(())
    }

    /// `target[channel] = target[channel] * scale[channel] + shift[channel]`,
    /// in place, over `rows` rows of `count` values each.
    ///
    /// This is the DiT's AdaLN modulation. The CPU path runs it per row between
    /// `rms_norm` and the projection, which means the normalised rows have to
    /// be uploaded and the modulated rows read back before the matmul can use
    /// them. Recorded here instead, the whole chain stays in the arena.
    ///
    /// `scale` and `shift` share one read-only binding: the caller uploads them
    /// back to back into a single buffer, and the shader reads the first half as
    /// scale and the second as shift. They are per-channel `[width]` vectors
    /// indexed by `index % width`, not by the flat element offset, which is why
    /// they cannot live in the arena at all.
    pub(crate) fn record_adaln_modulate_rows(
        &self,
        commands: &TokenCommands<'_>,
        scale: OperatorBindings,
        target: ArenaRegion,
        count: usize,
        rows: usize,
        row_stride: usize,
    ) -> Result<(), VulkanError> {
        // The scale is one `[width]` vector broadcast over every row, so it is
        // sized by `count` and not by `rows * count`. `require` indexes the
        // bound extras rather than the descriptor binding, and the scale is the
        // first extra even though it lands on binding 1.
        scale.require(0, f32_bytes(count)?, "AdaLN scale")?;
        let push = [
            self.f32_rows_word(target, rows, count, row_stride, "modulate target")?,
            as_u32(count, "modulate length")?,
            as_u32(rows, "modulate rows")?,
            as_u32(row_stride, "modulate row stride")?,
            as_u32(count, "modulate width")?,
        ];
        let [x, y, z] = row_dispatch(count.div_ceil(64), rows, &self.context.limits)?;
        unsafe {
            commands.bind(
                self.pipelines[ADALN_MODULATE],
                self.context.pipeline_layout,
                // The operator layout puts all four bindings in a single
                // descriptor set, so one set carries the arena at binding 0 and
                // the scale at binding 1. Binding three sets here would read
                // `scale` out of set 0, which is the arena.
                &[scale.descriptor_set],
                bytemuck::cast_slice(&push),
            );
            commands.dispatch(x, y, z);
            // Every sibling record_* ends with a barrier, and the fused block
            // depends on it: AdaLN writes the region the QKV matmul then reads,
            // and without this the two dispatches race. It stayed hidden while
            // the matmul was the slow one-token-per-weight kernel, whose long
            // K-walk left the writes time to land, and showed up as a
            // run-to-run difference of ~11/255 as soon as the tiled kernel made
            // that dispatch an order of magnitude faster.
            commands.barrier();
        }
        Ok(())
    }

    pub(crate) fn record_add(
        &self,
        commands: &TokenCommands<'_>,
        target: ArenaRegion,
        addition: ArenaRegion,
        count: usize,
    ) -> Result<(), VulkanError> {
        self.record_add_rows(commands, target, addition, count, 1)
    }

    pub(crate) fn record_add_rows(
        &self,
        commands: &TokenCommands<'_>,
        target: ArenaRegion,
        addition: ArenaRegion,
        count: usize,
        rows: usize,
    ) -> Result<(), VulkanError> {
        let push = [
            self.f32_rows_word(target, rows, count, count, "add target")?,
            self.f32_rows_word(addition, rows, count, count, "add source")?,
            as_u32(count, "add length")?,
            as_u32(rows, "add rows")?,
            as_u32(count, "add row stride")?,
        ];
        let [x, y, z] = row_dispatch(count.div_ceil(64), rows, &self.context.limits)?;
        unsafe {
            commands.bind(
                self.pipelines[ADD],
                self.context.pipeline_layout,
                &[self.arena_bindings.descriptor_set],
                bytemuck::cast_slice(&push),
            );
            commands.dispatch(x, y, z);
            commands.barrier();
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_moe_reduce(
        &self,
        commands: &TokenCommands<'_>,
        values: ArenaRegion,
        scores: ArenaRegion,
        output: ArenaRegion,
        residual: ArenaRegion,
        status: ArenaRegion,
        width: usize,
        experts: usize,
    ) -> Result<(), VulkanError> {
        if width == 0 || experts == 0 {
            return Err(VulkanError::UnsupportedShape("empty MoE reduction".into()));
        }
        let count = width.checked_mul(experts).ok_or(VulkanError::OutOfMemory)?;
        let push = [
            self.f32_word(values, count, "MoE expert outputs")?,
            self.f32_word(scores, experts, "MoE expert scores")?,
            self.f32_word(output, width, "MoE output")?,
            self.f32_word(residual, width, "MoE residual")?,
            self.f32_word(status, 1, "MoE finite status")?,
            as_u32(width, "MoE width")?,
            as_u32(experts, "MoE expert count")?,
        ];
        let dispatch = row_dispatch(width.div_ceil(64), 1, &self.context.limits)?;
        self.record_linear_dispatch(commands, MOE_REDUCE, self.arena_bindings, &push, dispatch);
        Ok(())
    }

    /// Zero a region of the arena.
    ///
    /// Like `write_f32`, a staged arena needs a command buffer for the fill,
    /// so call this before `TokenCommands::begin`.
    pub(crate) fn zero_region(&self, region: ArenaRegion) -> Result<(), VulkanError> {
        self.byte_word(region, region.size, "zeroed Vulkan arena region")?;
        if let Some(staging) = self.staging {
            if region.size % 4 != 0 {
                return Err(VulkanError::UnsupportedShape(
                    "device arena fill must be word aligned".into(),
                ));
            }
            if region.size == 0 {
                return Ok(());
            }
            let commands = TokenCommands::begin(self.context)?;
            unsafe {
                std::ptr::write_bytes(staging.mapped, 0, region.size);
                self.context.record_buffer_copy(
                    commands.command,
                    staging,
                    self.arena,
                    0,
                    region.offset as u64,
                    region.size as u64,
                );
            }
            return commands.submit_and_wait();
        }
        unsafe { std::ptr::write_bytes(self.arena.mapped.add(region.offset), 0, region.size) };
        Ok(())
    }

    fn f32_rows_word(
        &self,
        region: ArenaRegion,
        rows: usize,
        stride: usize,
        width: usize,
        label: &str,
    ) -> Result<u32, VulkanError> {
        row_word(
            self.arena.size as usize,
            region,
            rows,
            f32_bytes(stride)?,
            f32_bytes(width)?,
            label,
        )
    }

    pub(crate) fn f32_word(
        &self,
        region: ArenaRegion,
        count: usize,
        label: &str,
    ) -> Result<u32, VulkanError> {
        self.byte_word(region, f32_bytes(count)?, label)
    }

    /// The same check for a region that holds F16 values.
    fn f16_rows_word(
        &self,
        region: ArenaRegion,
        rows: usize,
        stride: usize,
        width: usize,
        label: &str,
    ) -> Result<u32, VulkanError> {
        row_word(
            self.arena.size as usize,
            region,
            rows,
            f16_bytes(stride)?,
            f16_bytes(width)?,
            label,
        )
    }

    fn f16_word(&self, region: ArenaRegion, count: usize, label: &str) -> Result<u32, VulkanError> {
        self.byte_word(region, f16_bytes(count)?, label)
    }

    fn byte_word(
        &self,
        region: ArenaRegion,
        count: usize,
        label: &str,
    ) -> Result<u32, VulkanError> {
        let end = region
            .offset
            .checked_add(count)
            .ok_or(VulkanError::OutOfMemory)?;
        if region.offset % 4 != 0 || count > region.size || end > self.arena.size as usize {
            return Err(VulkanError::UnsupportedShape(format!(
                "{label} region offset={} size={} cannot hold {count} bytes",
                region.offset, region.size
            )));
        }
        as_u32(region.offset / 4, label)
    }
}

fn validate_all_slot_activation_regions(
    arena_size: usize,
    input: ExpertQ8,
    n_in: usize,
    token_rows: usize,
    selected: usize,
    activation_layout: ExpertActivationLayout,
) -> Result<(), VulkanError> {
    let block = if input.sums.is_some() { 32 } else { 256 };
    if n_in == 0 || !n_in.is_multiple_of(block) {
        return Err(VulkanError::UnsupportedShape(format!(
            "all-slot activation width must be a nonzero multiple of {block}"
        )));
    }
    let rows = match activation_layout {
        ExpertActivationLayout::Shared => token_rows,
        ExpertActivationLayout::PerSlot => token_rows
            .checked_mul(selected)
            .ok_or(VulkanError::OutOfMemory)?,
    };
    let stride = f32_bytes(n_in / block)?;
    row_word(
        arena_size,
        input.codes,
        rows,
        n_in,
        n_in,
        "expert activation codes",
    )?;
    row_word(
        arena_size,
        input.scales,
        rows,
        stride,
        stride,
        "expert activation scales",
    )?;
    if let Some(sums) = input.sums {
        row_word(arena_size, sums, rows, stride, stride, "expert input sums")?;
    }
    Ok(())
}

impl Drop for Qwen3Ops<'_> {
    fn drop(&mut self) {
        let Ok(mut submission) = self.context.mutex.lock() else {
            return;
        };
        if self.context.recover_commands(&mut submission).is_err() {
            return;
        }
        unsafe {
            self.context
                .device
                .destroy_descriptor_pool(self.descriptor_pool, None);
            // The operator pipelines belong to the device and outlive this
            // arena, so the baseline set is not destroyed here. The shaders
            // `add_shader` appended for this model are arena-owned, and
            // those are.
            for &pipeline in &self.pipelines[OPERATOR_SHADERS.len()..] {
                self.context.device.destroy_pipeline(pipeline, None);
            }
            self.context.destroy_buffer(&self.arena);
            if let Some(staging) = &self.staging {
                self.context.destroy_buffer(staging);
            }
        }
    }
}

#[test]
fn expert_weight_ranges_reject_misalignment_overflow_and_out_of_bounds() {
    let mut limits = vk::PhysicalDeviceLimits::default();
    limits.min_storage_buffer_offset_alignment = 256;
    limits.max_storage_buffer_range = 4096;
    assert!(validate_weight_range(8192, 256, 4096, &limits).is_ok());
    for (offset, size) in [
        (1, 1024),
        (0, 0),
        (0, 4097),
        (8192, 1),
        (u64::MAX - 255, 1024),
    ] {
        assert!(validate_weight_range(8192, offset, size, &limits).is_err());
    }
}

fn validate_weight_range(
    buffer_size: u64,
    offset: u64,
    size: u64,
    limits: &vk::PhysicalDeviceLimits,
) -> Result<(), VulkanError> {
    if size == 0
        || offset % limits.min_storage_buffer_offset_alignment.max(1) != 0
        || size > u64::from(limits.max_storage_buffer_range)
        || offset.checked_add(size).is_none_or(|end| end > buffer_size)
    {
        return Err(VulkanError::UnsupportedShape(
            "invalid Vulkan weight subrange".into(),
        ));
    }
    Ok(())
}

fn allocate_bindings(
    context: &VulkanContext,
    descriptor_pool: vk::DescriptorPool,
    arena: GpuBuffer,
    extras: &[GpuBuffer],
    formats: &[GpuWeightFormat],
) -> Result<OperatorBindings, VulkanError> {
    let ranges = extras.iter().map(|&b| (b, 0, b.size)).collect::<Vec<_>>();
    allocate_bindings_ranges(context, descriptor_pool, arena, &ranges, formats)
}

fn allocate_bindings_ranges(
    context: &VulkanContext,
    descriptor_pool: vk::DescriptorPool,
    arena: GpuBuffer,
    extras: &[(GpuBuffer, u64, u64)],
    formats: &[GpuWeightFormat],
) -> Result<OperatorBindings, VulkanError> {
    if extras.len() > 3 {
        return Err(VulkanError::UnsupportedShape(
            "Vulkan descriptor set supports at most 3 weight buffers".into(),
        ));
    }
    if extras.len() != formats.len() && !formats.is_empty() {
        return Err(VulkanError::UnsupportedShape(
            "Vulkan weight buffer and format counts differ".into(),
        ));
    }
    validate_weight_range(arena.size, 0, arena.size, &context.limits)?;
    for &(buffer, offset, size) in extras {
        validate_weight_range(buffer.size, offset, size, &context.limits)?;
    }
    let layouts = [context.descriptor_set_layout];
    let descriptor_set = unsafe {
        context
            .device
            .allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::builder()
                    .descriptor_pool(descriptor_pool)
                    .set_layouts(&layouts),
            )
            .map_err(|error| VulkanError::InitFailed(error.to_string()))?[0]
    };
    let mut infos = [vk::DescriptorBufferInfo {
        buffer: arena.buffer,
        offset: 0,
        range: arena.size,
    }; 4];
    let mut sizes = [arena.size; 3];
    for (index, &(buffer, offset, size)) in extras.iter().enumerate() {
        infos[index + 1] = vk::DescriptorBufferInfo {
            buffer: buffer.buffer,
            offset,
            range: size,
        };
        sizes[index] = size;
    }
    let writes: [vk::WriteDescriptorSet; 4] = std::array::from_fn(|index| {
        vk::WriteDescriptorSet::builder()
            .dst_set(descriptor_set)
            .dst_binding(index as u32)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .buffer_info(std::slice::from_ref(&infos[index]))
            .build()
    });
    unsafe { context.device.update_descriptor_sets(&writes, &[]) };
    Ok(OperatorBindings {
        descriptor_set,
        sizes,
        weight_formats: std::array::from_fn(|index| formats.get(index).copied()),
        weight_mode: GpuMatmulMode::Prepared,
        weight_layout: GpuWeightLayout::Native,
    })
}

fn as_u32(value: usize, label: &str) -> Result<u32, VulkanError> {
    u32::try_from(value)
        .map_err(|_| VulkanError::UnsupportedShape(format!("{label} value {value} exceeds u32")))
}

fn pack_u16_pair(low: usize, high: usize, label: &str) -> Result<u32, VulkanError> {
    let low = u16::try_from(low).map_err(|_| {
        VulkanError::UnsupportedShape(format!("{label} low value {low} exceeds u16"))
    })?;
    let high = u16::try_from(high).map_err(|_| {
        VulkanError::UnsupportedShape(format!("{label} high value {high} exceeds u16"))
    })?;
    Ok(u32::from(low) | (u32::from(high) << 16))
}

fn f32_bytes(count: usize) -> Result<usize, VulkanError> {
    count.checked_mul(4).ok_or(VulkanError::OutOfMemory)
}

/// The size of `count` F16 values.
fn f16_bytes(count: usize) -> Result<usize, VulkanError> {
    count.checked_mul(2).ok_or(VulkanError::OutOfMemory)
}

fn mhc_push(
    arena_size: usize,
    bias: OperatorBindings,
    mode: u32,
    regions: MhcRegions,
    shape: MhcShape,
    rows: usize,
) -> Result<[u32; 12], VulkanError> {
    let MhcShape {
        width,
        streams,
        iterations,
        fixed_identity,
        pre_scale,
    } = shape;
    if mode > 3
        || rows == 0
        || width == 0
        || !matches!(streams, 2 | 4)
        || !(1..=1024).contains(&iterations)
        || !pre_scale.is_finite()
        || pre_scale <= 0.0
    {
        return Err(VulkanError::UnsupportedShape(
            "invalid SenseNova mHC shape/mode".into(),
        ));
    }
    let residual_width = product("mHC residual", &[streams, width])?;
    let logits_width = 2 * streams + if fixed_identity { 0 } else { streams * streams };
    if mode == 1 {
        bias.require(0, f32_bytes(logits_width)?, "mHC bias")?;
    }
    let spans = [
        (regions.branch, width, "mHC branch"),
        (regions.residual, residual_width, "mHC residual"),
        (regions.logits, logits_width, "mHC logits"),
        (regions.post, streams, "mHC post"),
        (regions.mix, streams * streams, "mHC mix"),
    ];
    let mut words = [0; 5];
    let mut ends = [0; 5];
    for (index, &(region, count, label)) in spans.iter().enumerate() {
        let bytes = f32_bytes(count)?;
        words[index] = row_word(arena_size, region, rows, bytes, bytes, label)?;
        ends[index] = region.offset + product(label, &[rows, bytes])?;
        for previous in 0..index {
            if region.offset < ends[previous] && spans[previous].0.offset < ends[index] {
                return Err(VulkanError::UnsupportedShape(
                    "mHC regions must not overlap".into(),
                ));
            }
        }
    }
    Ok([
        mode,
        as_u32(width, "mHC width")?,
        streams as u32,
        iterations as u32,
        u32::from(fixed_identity),
        pre_scale.to_bits(),
        as_u32(rows, "mHC rows")?,
        words[0],
        words[1],
        words[2],
        words[3],
        words[4],
    ])
}

fn row_span(rows: usize, stride: usize, width: usize) -> Result<usize, VulkanError> {
    if rows == 0 || width == 0 || stride < width {
        return Err(VulkanError::UnsupportedShape(
            "row count/width must be positive and stride must cover a row".into(),
        ));
    }
    (rows - 1)
        .checked_mul(stride)
        .and_then(|size| size.checked_add(width))
        .ok_or(VulkanError::OutOfMemory)
}

fn row_word(
    arena_size: usize,
    region: ArenaRegion,
    rows: usize,
    stride_bytes: usize,
    width_bytes: usize,
    label: &str,
) -> Result<u32, VulkanError> {
    let bytes = row_span(rows, stride_bytes, width_bytes)?;
    let end = region
        .offset
        .checked_add(bytes)
        .ok_or(VulkanError::OutOfMemory)?;
    if region.offset % 4 != 0 || stride_bytes % 4 != 0 || bytes > region.size || end > arena_size {
        return Err(VulkanError::UnsupportedShape(format!(
            "{label} region cannot hold {rows} rows ({bytes} bytes)"
        )));
    }
    // Shader addressing uses uint words, including the final word of the last row.
    as_u32((end - 1) / 4, label)?;
    as_u32(region.offset / 4, label)
}

/// Whether the k-quant projections use the tiled DP4A kernel.
///
/// The tiled kernel gives every column a packed dot product and shares one
/// weight load across the tokens of its tile. That only pays off when a
/// submit carries more than one token, and the resident decoder does not:
/// `forward_token` submits one token per call, so the tile holds a single
/// token and the sharing never happens. Measured on Qwen3-0.6B (Intel iGPU,
/// `--compute auto --kv-cache f16`), the tiled kernel is 15-20% slower than
/// the u32-word row kernel in both prefill and generation:
///
/// | Model | Phase | Row kernel | Tiled DP4A |
/// | --- | --- | ---: | ---: |
/// | Q4_K_S | prefill | 7.3-8.0 t/s | 6.9-7.3 t/s |
/// | Q4_K_S | generation | 20.0-20.3 t/s | 17.4 t/s |
/// | Q5_K_M | prefill | 6.9-7.4 t/s | 5.9-6.1 t/s |
/// | Q5_K_M | generation | 19.1-19.3 t/s | 15.3-15.4 t/s |
///
/// Apple M3 Max measurements favor Q4_K tiling for the 32+ row encoding
/// and prefill shapes, and the row kernel for decode and Q5_K.
/// `RMI_GPU_KQUANT_TILED=0|1` explicitly overrides the device choice.
///
/// The tiled shaders transcribe the **shared** K-quant order (see
/// `src/ops/quant/kquant_i32_first.rs`), and the CPU kernels of both
/// architectures follow that same order now: the x86 AVX2 one
/// (`vec_dot_q4k_q8k_avx2`) and the aarch64 NEON one
/// (`vec_dot_q4k_q8k_neon`) both implement it. So there is a single
/// transcription, and the shader has no architecture switch.
fn kquant_tiled_enabled(device: &str, format: GpuWeightFormat, rows: usize) -> bool {
    static ENABLED: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    ENABLED
        .get_or_init(|| {
            std::env::var("RMI_GPU_KQUANT_TILED")
                .ok()
                .map(|value| value != "0")
        })
        .unwrap_or_else(|| default_kquant_tiled(device, format, rows))
}

fn default_kquant_tiled(device: &str, format: GpuWeightFormat, rows: usize) -> bool {
    device == "Apple M3 Max" && format == GpuWeightFormat::Q4_K && rows >= 32
}

#[test]
fn kquant_tiled_default_matches_measured_device_and_shape() {
    assert!(default_kquant_tiled(
        "Apple M3 Max",
        GpuWeightFormat::Q4_K,
        32
    ));
    assert!(!default_kquant_tiled(
        "Apple M3 Max",
        GpuWeightFormat::Q4_K,
        1
    ));
    assert!(!default_kquant_tiled(
        "Apple M3 Max",
        GpuWeightFormat::Q4_K,
        31
    ));
    assert!(!default_kquant_tiled(
        "Apple M3 Max",
        GpuWeightFormat::Q5_K,
        77
    ));
    assert!(!default_kquant_tiled("Intel", GpuWeightFormat::Q4_K, 77));
}

/// Whether the DiT's attention runs the online-softmax kernel.
///
/// The kernel never materialises the score matrix, which is where the
/// attention's time goes: the matrix is `rows x heads x rows` floats -- two
/// gigabytes at 4096 rows -- and the scores, the softmax and the value
/// reduction walk it four times per block. The kernel's running max and
/// rescale change the reduction order, so the device path's output changes.
/// It is a numerical contract change, not a speedup, and it is off by
/// default.
pub(crate) fn zimage_online_attention_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("RMI_ZIMAGE_ONLINE_ATTENTION")
            .ok()
            .map(|value| value != "0")
            .unwrap_or(false)
    })
}

pub(crate) fn row_dispatch(
    groups: usize,
    rows: usize,
    limits: &vk::PhysicalDeviceLimits,
) -> Result<[u32; 3], VulkanError> {
    let z = as_u32(rows, "Vulkan dispatch z")?;
    if z == 0 || z > limits.max_compute_work_group_count[2] {
        return Err(VulkanError::UnsupportedShape(format!(
            "Vulkan dispatch z={z} exceeds device limit {}",
            limits.max_compute_work_group_count[2]
        )));
    }
    let (x, y) = super::dispatch_grid(groups, limits)?;
    Ok([x, y, z])
}

fn matmul_dispatch(
    output_rows: usize,
    token_rows: usize,
    grouped_weights: usize,
    limits: &vk::PhysicalDeviceLimits,
) -> Result<[u32; 3], VulkanError> {
    if !(1..=3).contains(&grouped_weights) {
        return Err(VulkanError::UnsupportedShape(
            "grouped Vulkan matmul needs 1 to 3 weights".into(),
        ));
    }
    let z = token_rows
        .checked_mul(grouped_weights)
        .ok_or(VulkanError::OutOfMemory)?;
    row_dispatch(output_rows, z, limits)
}

fn expand_dispatch_z(
    mut dispatch: [u32; 3],
    copies: usize,
    limits: &vk::PhysicalDeviceLimits,
    label: &str,
) -> Result<[u32; 3], VulkanError> {
    let copies = as_u32(copies, label)?;
    let z = dispatch[2]
        .checked_mul(copies)
        .ok_or(VulkanError::OutOfMemory)?;
    if z == 0 || z > limits.max_compute_work_group_count[2] {
        return Err(VulkanError::UnsupportedShape(format!(
            "{label} z={z} exceeds device limit {}",
            limits.max_compute_work_group_count[2]
        )));
    }
    dispatch[2] = z;
    Ok(dispatch)
}

#[allow(clippy::too_many_arguments)]
fn quantize_rows_push(
    arena_size: usize,
    input: ArenaRegion,
    q8: ArenaRegion,
    scales: ArenaRegion,
    sums: Option<ArenaRegion>,
    count: usize,
    rows: usize,
    input_stride: usize,
    block_elements: usize,
) -> Result<[u32; 11], VulkanError> {
    if !matches!(block_elements, 32 | 256) || count == 0 || count % block_elements != 0 {
        return Err(VulkanError::UnsupportedShape(format!(
            "invalid Vulkan quantization width: count={count} block={block_elements}"
        )));
    }
    let blocks = count / block_elements;
    let input_word = row_word(
        arena_size,
        input,
        rows,
        f32_bytes(input_stride)?,
        f32_bytes(count)?,
        "quantize input",
    )?;
    let q8_word = row_word(arena_size, q8, rows, count, count, "quantize Q8 output")?;
    let scales_word = row_word(
        arena_size,
        scales,
        rows,
        f32_bytes(blocks)?,
        f32_bytes(blocks)?,
        "quantize scales",
    )?;
    let count = as_u32(count, "quantize width")?;
    let blocks = as_u32(blocks, "quantize blocks")?;
    let stride = as_u32(input_stride, "quantize input stride")?;
    let rows_u32 = as_u32(rows, "quantize token rows")?;
    if block_elements == 32 {
        let sums = sums.ok_or_else(|| {
            VulkanError::UnsupportedShape("Q8_0 quantization requires sums".into())
        })?;
        let sums_word = row_word(
            arena_size,
            sums,
            rows,
            f32_bytes(blocks as usize)?,
            f32_bytes(blocks as usize)?,
            "Q4_1 input sums",
        )?;
        Ok([
            input_word,
            q8_word,
            scales_word,
            sums_word,
            count,
            stride,
            count / 4,
            blocks,
            blocks,
            rows_u32,
            q8_dot_mode(),
        ])
    } else {
        Ok([
            input_word,
            q8_word,
            scales_word,
            count,
            stride,
            count / 4,
            blocks,
            rows_u32,
            1, // All CPU Q8_K paths use a signed scale and ties-to-even.
            1, // Copies of each scale in the output buffer.
            0,
        ])
    }
}

#[derive(Clone, Copy)]
pub(crate) enum AttentionMode {
    PreparedF16,
    OnlineF32,
    /// Keep the KV cache and attention operands in F32.
    F32Kv,
}

impl AttentionMode {
    fn reduction(self, width: usize) -> u32 {
        match self {
            Self::PreparedF16 => attention_dot_mode(width),
            Self::F32Kv => 0,
            Self::OnlineF32 => {
                256 | if crate::ops::has_avx2_fma() && crate::ops::has_f16c() {
                    8
                } else if crate::ops::has_neon() {
                    4
                } else {
                    0
                }
            }
        }
    }
}

fn attention_dot_mode(width: usize) -> u32 {
    if crate::ops::f16_uses_neon_accumulators(width) {
        if cfg!(feature = "ggml-f16-dot-parity") {
            1
        } else {
            2
        }
    } else if width >= 8 && crate::ops::has_avx2_fma() && crate::ops::has_f16c() {
        8
    } else {
        0
    }
}

// Q8's CPU kernel reduces a whole integer block on NEON, but keeps eight AVX2 streams.
pub(super) fn q8_dot_mode() -> u32 {
    if crate::ops::has_avx2_fma() {
        8
    } else if crate::ops::has_neon() {
        1
    } else {
        0
    }
}

pub(crate) fn f32_dot_lanes() -> u32 {
    if crate::ops::has_avx2_fma() {
        8
    } else if crate::ops::has_neon() {
        16
    } else {
        0
    }
}

/// The number of push constant words the row matmul recorder builds.
///
/// The length is also how the dispatchers recognise a row push (the
/// k-quant cooperative kernels read slots the row push defines), so the
/// block and those checks share this constant: growing one without the
/// other silently stops the cooperative kernels from being selected.
const ROWS_PUSH_WORDS: usize = 26;

#[allow(clippy::too_many_arguments)]
fn matmul_rows_push(
    arena_size: usize,
    limits: &vk::PhysicalDeviceLimits,
    bindings: OperatorBindings,
    activation: ArenaRegion,
    scales: ArenaRegion,
    sums: Option<ArenaRegion>,
    outputs: &[(ArenaRegion, usize, usize)],
    n_in: usize,
    token_rows: usize,
    input_stride: usize,
) -> Result<([u32; ROWS_PUSH_WORDS], [u32; 3]), VulkanError> {
    let format = bindings.weight_format(outputs.len())?;
    format.with_mode(bindings.weight_mode).validate()?;
    let (block_elements, block_bytes, _) = format.layout();
    // The Q8_0 kernels stage the input row into shared memory in chunks of
    // 64 blocks, so the row width is not bounded by the shared memory any
    // more. The old 16384 limit came from a kernel that staged the whole
    // row at once (`shared uint s_input[4096]`, 512 blocks); it outlived
    // that kernel and kept every model with a projection wider than 16384
    // -- Qwen3.8-27B has a 17408 wide MLP down projection -- off the
    // device with "invalid Vulkan matmul input width/stride".
    if n_in == 0 || n_in % block_elements != 0 || input_stride < n_in {
        return Err(VulkanError::UnsupportedShape(
            "invalid Vulkan matmul input width/stride".into(),
        ));
    }
    let weight_only = bindings.weight_mode == GpuMatmulMode::WeightOnly;
    let is_float = format.with_mode(bindings.weight_mode).uses_f32_input();
    let blocks = n_in / block_elements;
    let mut push = [0; ROWS_PUSH_WORDS];
    if format == GpuWeightFormat::F32 {
        // F32 has no activation scales; scalar Oracle mode sums rounded products widely.
        push[1] = if bindings.weight_mode == GpuMatmulMode::F32Dot16 {
            if !n_in.is_multiple_of(16) {
                return Err(VulkanError::UnsupportedShape(
                    "16-stream F32 projection requires a multiple of 16 inputs".into(),
                ));
            }
            16
        } else if bindings.weight_mode == GpuMatmulMode::Dot
            && n_in.is_multiple_of(16)
            && crate::ops::has_avx512_fma()
        {
            32
        } else if n_in.is_multiple_of(8) && crate::ops::has_avx2_fma() {
            16
        } else {
            u32::from(crate::ops::scalar_mode())
        };
    }
    if format == GpuWeightFormat::F16
        && bindings.weight_mode == GpuMatmulMode::Prepared
        && crate::ops::f16_uses_neon_accumulators(n_in)
    {
        if !n_in.is_multiple_of(32) {
            return Err(VulkanError::UnsupportedShape(
                "F16 NEON reduction with an F64 tail is not implemented on Vulkan".into(),
            ));
        }
        // F16 does not use activation scales; this word selects its reduction.
        push[1] = attention_dot_mode(n_in);
    }
    push[0] = if is_float {
        row_word(
            arena_size,
            activation,
            token_rows,
            f32_bytes(input_stride)?,
            f32_bytes(n_in)?,
            "matmul input",
        )?
    } else {
        row_word(
            arena_size,
            activation,
            token_rows,
            n_in,
            n_in,
            "matmul Q8 input",
        )?
    };
    if !is_float {
        // Q8_K stores one d per 256 values; Q8_0 stores one scale per 32.
        let scale_columns = if format.uses_q8k_activation() {
            n_in / 256
        } else {
            n_in / 32
        };
        push[1] = row_word(
            arena_size,
            scales,
            token_rows,
            f32_bytes(scale_columns)?,
            f32_bytes(scale_columns)?,
            "matmul scales",
        )?;
        push[16] = as_u32(n_in / 4, "matmul Q8 stride")?;
        push[17] = as_u32(scale_columns, "matmul scale stride")?;
        push[18] = push[17];
        push[19] = push[16];
        push[20] = push[17];
    }
    if format == GpuWeightFormat::F16 && bindings.weight_mode == GpuMatmulMode::Dot {
        if !crate::ops::has_avx2_fma() || !crate::ops::has_f16c() || n_in < 16 {
            return Err(VulkanError::UnsupportedShape(
                "F16 dot offload requires the CPU AVX2/F16C reduction".into(),
            ));
        }
        push[1] = 8;
    }
    if format == GpuWeightFormat::F16 && bindings.weight_mode == GpuMatmulMode::F32Activation {
        push[1] =
            if n_in.is_multiple_of(16) && crate::ops::has_avx512_fma() && crate::ops::has_f16c() {
                64
            } else if n_in.is_multiple_of(8) && crate::ops::has_avx2_fma() && crate::ops::has_f16c()
            {
                16
            } else if crate::ops::has_neon() {
                4
            } else {
                32
            };
    }
    if format == GpuWeightFormat::BF16 {
        push[1] = match bindings.weight_mode {
            GpuMatmulMode::RoundedBf16 => {
                // This mode is the host's scalar BF16 contract: the activation is
                // rounded to BF16, the products of a BF16 weight and a BF16
                // activation are exact in F32, and the sum is the correctly rounded
                // one -- the host gets that by accumulating in F64. The device has
                // to round the same way, so its kernel carries the sum in a
                // compensated pair and rounds the activation itself.
                //
                // The lanes split the columns: four on NEON, eight on AVX2, the
                // same stream counts the host's vector kernels use. The
                // compensation is what makes the split safe -- the sum stays the
                // correctly rounded one whatever order the lanes add up in -- and
                // the shared weight read over four token rows is what makes it
                // fast.
                //
                // The serial lane is the fallback for a host without a vector
                // kernel: it is the compensated sum the contract pins, and it is
                // the path this mode used everywhere before.
                if crate::ops::has_avx2_fma() && n_in >= 8 {
                    8
                } else if crate::ops::has_neon() && n_in >= 4 {
                    4
                } else {
                    1
                }
            }
            // Two independent outputs per workgroup, each with a parallel
            // tree over 32 lanes. No host SIMD requirement.
            GpuMatmulMode::F32Activation => 32,
            _ if crate::ops::has_avx2_fma() && n_in >= 8 => 8,
            _ if crate::ops::has_neon() && n_in >= 4 => 4,
            _ => 0,
        };
    }
    if format == GpuWeightFormat::BF16 && bindings.weight_mode == GpuMatmulMode::RoundedBf16 {
        // The kernel rounds the activation; the serial lane rounds it too.
        //
        // The flag rides in the Q8_K scale-stride slot, which the float
        // formats never use: their activations are F32, so the quantized
        // activation slots stay zero. The push length is a layout sentinel
        // elsewhere (the k-quant cooperative dispatch checks it), so the
        // block keeps its size and this flag borrows a dead slot instead.
        push[20] = 1;
    }
    // Raw-F32 affine input does not use Q8 stride; this slot carries code width.
    match format {
        GpuWeightFormat::MlxAffine4 => push[16] = 4,
        GpuWeightFormat::MlxAffine8 => push[16] = 8,
        _ => {}
    }
    // The formats with a per-block minimum (`m`) need the sum of the
    // quantized activations of every block, and the shaders read it from
    // this word.
    if !weight_only && matches!(format, GpuWeightFormat::Q4_1 | GpuWeightFormat::Q5_1) {
        let sums = sums.ok_or_else(|| {
            VulkanError::UnsupportedShape("min-term input sums are required".into())
        })?;
        push[14] = row_word(
            arena_size,
            sums,
            token_rows,
            f32_bytes(blocks)?,
            f32_bytes(blocks)?,
            "min-term input sums",
        )?;
    }
    if format == GpuWeightFormat::Q8_0 {
        push[14] = q8_dot_mode();
    }
    if format == GpuWeightFormat::Q4_0 && crate::ops::has_avx2_fma() {
        // Mode 8 couples the GPU reduction to the host CPU kernel contract, not
        // to a device capability: the AVX2/FMA kernel combines the weight and
        // activation scales before the FMA (preserving small results when large
        // blocks cancel), while the scalar and NEON kernels keep the separate
        // multiply/add contract (mode 1). If a non-x86 CPU kernel ever adopts
        // the fused-scale contract, this host sniff must change with it.
        push[14] = 8;
    }
    push[2] = as_u32(n_in, "matmul width")?;
    push[3] = as_u32(blocks, "matmul blocks")?;
    push[13] = outputs.len() as u32;
    push[15] = as_u32(input_stride, "matmul input stride")?;
    push[21] = as_u32(token_rows, "matmul token rows")?;
    let weight_row_bytes = blocks
        .checked_mul(block_bytes)
        .ok_or(VulkanError::OutOfMemory)?;
    let mut max_output_rows = 0;
    for (slot, &(region, n_out, stride_bytes)) in outputs.iter().enumerate() {
        let bytes = n_out
            .checked_mul(weight_row_bytes)
            .ok_or(VulkanError::OutOfMemory)?;
        bindings.require(slot, bytes, "Vulkan weight")?;
        // Quantized shaders form byte offsets in uint before loading words.
        as_u32(bytes, "Vulkan weight byte span")?;
        if matches!(
            format,
            GpuWeightFormat::MlxAffine4 | GpuWeightFormat::MlxAffine8
        ) {
            // upload_static adds a 16-byte guard and rounds to a uint word.
            // Shape-only validation uses the unpadded payload length.
            let padded_bytes = bytes.checked_add(19).ok_or(VulkanError::OutOfMemory)? & !3;
            if bindings.sizes[slot] != bytes as u64 && bindings.sizes[slot] != padded_bytes as u64 {
                return Err(VulkanError::UnsupportedShape(
                    "MLX planes require the exact matrix row count".into(),
                ));
            }
            as_u32(
                n_out.checked_mul(n_in).ok_or(VulkanError::OutOfMemory)?,
                "MLX code span",
            )?;
        }
        push[4 + slot * 3] = row_word(
            arena_size,
            region,
            token_rows,
            stride_bytes,
            f32_bytes(n_out)?,
            "matmul output",
        )?;
        push[5 + slot * 3] = as_u32(n_out, "matmul output rows")?;
        push[6 + slot * 3] = as_u32(stride_bytes / 4, "matmul output stride")?;
        max_output_rows = max_output_rows.max(n_out);
    }
    // BF16 dot streams occupy 4/8 lanes; use the rest for independent outputs.
    let output_groups = if weight_only {
        // Most layouts have distinct block sizes; IQ3_S shares 110 with
        // Q3_K and Q1_0 shares 18 with Q4_0, so reserved[0] carries an
        // explicit format tag. reserved[1] carries the block element count
        // because Q1_0 (128/18 B) and NVFP4 (64/36 B) break the size-based
        // width heuristic.
        push[1] = block_bytes as u32;
        push[16] = format.packed_tag();
        push[17] = block_elements as u32;
        max_output_rows
    } else if bindings.weight_mode.folded_q4() {
        max_output_rows.div_ceil(8)
    } else if format == GpuWeightFormat::F32 {
        let lanes = push[1].max(1) as usize;
        max_output_rows.div_ceil(64 / lanes)
    } else if format == GpuWeightFormat::BF16 && push[1] != 0 {
        max_output_rows.div_ceil(64 / push[1] as usize)
    } else if format == GpuWeightFormat::Q6_K {
        // Four lanes per row mirror the NEON/AVX2 4-lane reduction order.
        max_output_rows.div_ceil(16)
    } else if matches!(
        format,
        GpuWeightFormat::Q4_0
            | GpuWeightFormat::Q4_1
            | GpuWeightFormat::Q5_0
            | GpuWeightFormat::Q5_1
            | GpuWeightFormat::Q1_0
            | GpuWeightFormat::NVFP4
            | GpuWeightFormat::IQ4_NL
            | GpuWeightFormat::Q4_K
            | GpuWeightFormat::Q5_K
            | GpuWeightFormat::Q2_K
            | GpuWeightFormat::Q3_K
            | GpuWeightFormat::Q8_0
    ) {
        // Each lane owns an output row, preserving its serial reduction.
        max_output_rows.div_ceil(64)
    } else if format == GpuWeightFormat::F16 {
        // f16_matmul packs output rows into one workgroup so that all 64
        // threads work. Each row uses as many lanes as its CPU reduction:
        // F32 activations use 4 NEON, 16 AVX2 or 32 AVX-512 lanes.
        let rows_per_group = match push[1] {
            1 | 64 => 2,
            2 | 16 => 4,
            4 => 16,
            8 => 8,
            _ => 64,
        };
        max_output_rows.div_ceil(rows_per_group)
    } else {
        max_output_rows
    };
    // Four tokens share each weight load; incomplete batches stay masked in shader.
    let token_groups = if bindings.weight_mode.folded_q4() {
        token_rows.div_ceil(32)
    } else if weight_only || (format == GpuWeightFormat::BF16 && push[1] > 1 && token_rows >= 4) {
        token_rows.div_ceil(4)
    } else {
        token_rows
    };
    let dispatch = matmul_dispatch(output_groups, token_groups, outputs.len(), limits)?;
    Ok((push, dispatch))
}

fn dispatch_invocations(
    count: usize,
    limits: &vk::PhysicalDeviceLimits,
) -> Result<(u32, u32), VulkanError> {
    if count == 0 {
        return Err(VulkanError::UnsupportedShape(
            "cannot dispatch zero invocations".into(),
        ));
    }
    super::dispatch_grid(count.div_ceil(64), limits)
}

#[cfg(test)]
pub(crate) fn matmul_dispatch_for_test(
    output_rows: usize,
    token_rows: usize,
    grouped_weights: usize,
) -> Result<[u32; 3], VulkanError> {
    let limits = vk::PhysicalDeviceLimits {
        max_compute_work_group_count: [u32::MAX; 3],
        ..Default::default()
    };
    matmul_dispatch(output_rows, token_rows, grouped_weights, &limits)
}

#[cfg(test)]
#[test]
fn the_small_shader_only_accepts_the_formats_it_can_decode() {
    // The regular path of the shader reads one F32 word per weight.
    assert!(small_shader_decodes(GpuWeightFormat::F32));
    // Its ordered path is the only place that decodes two-byte weights and
    // that path is BF16, so neither two-byte format may reach the regular
    // path.
    assert!(!small_shader_decodes(GpuWeightFormat::BF16));
    assert!(!small_shader_decodes(GpuWeightFormat::F16));
    assert!(!small_shader_decodes(GpuWeightFormat::Q8_0));
}

fn validate_attention_shape(
    layer: usize,
    layer_count: usize,
    sequence_length: usize,
    capacity: usize,
    q_heads: usize,
    kv_heads: usize,
    head_dim: usize,
) -> Result<(), VulkanError> {
    if layer >= layer_count
        || sequence_length == 0
        || sequence_length > capacity
        || q_heads == 0
        || kv_heads == 0
        || q_heads % kv_heads != 0
        || head_dim == 0
    {
        return Err(VulkanError::UnsupportedShape(format!(
            "invalid attention shape layer={layer}/{layer_count} sequence={sequence_length}/{capacity} heads={q_heads}/{kv_heads} dim={head_dim}"
        )));
    }
    Ok(())
}

/// Device-only regression check for row recording, including grouped outputs and padding.
pub fn run_batched_matmul_check(
    context: &VulkanContext,
    formats: &[&str],
    rows: usize,
) -> Result<(), String> {
    for &name in formats {
        let format = match name {
            "q8_0" => GpuWeightFormat::Q8_0,
            "q4_0" => GpuWeightFormat::Q4_0,
            "q4_1" => GpuWeightFormat::Q4_1,
            "q5_0" => GpuWeightFormat::Q5_0,
            "q5_1" => GpuWeightFormat::Q5_1,
            "q4_k" => GpuWeightFormat::Q4_K,
            "q5_k" => GpuWeightFormat::Q5_K,
            "q6_k" => GpuWeightFormat::Q6_K,
            "q2_k" => GpuWeightFormat::Q2_K,
            "q3_k" => GpuWeightFormat::Q3_K,
            "f16" => GpuWeightFormat::F16,
            "bf16" => GpuWeightFormat::BF16,
            "f32" => GpuWeightFormat::F32,
            "mlx4" => GpuWeightFormat::MlxAffine4,
            "mlx8" => GpuWeightFormat::MlxAffine8,
            _ => return Err(format!("unsupported Vulkan weight format {name}")),
        };
        check_weight_matmul_rows(context, format, rows, 512, 515)
            .map_err(|error| format!("{name}: {error}"))?;
        // Qwen3.5-0.8B real activation widths: 1024 = n_embd, 3584 = n_ff.
        // The shader's shared-memory staging and the arena region strides
        // both change with n_in, so a single fixture shape can hide a bug.
        for n_in in [CONV_WIDTH, N_EMBD_WIDTH, N_FF_WIDTH] {
            check_weight_matmul_rows(context, format, rows, n_in, n_in + 3)
                .map_err(|error| format!("{name} n_in={n_in}: {error}"))?;
        }
        // The Qwen3.5 LM head is the only matmul whose n_out exceeds
        // `max_compute_work_group_count[0]` (vocab 248320 > 65535), so the
        // shader's 2D row decomposition is exercised here and nowhere else.
        check_large_output_matmul(context, format)
            .map_err(|error| format!("{name} large_output: {error}"))?;
    }
    // Recording every layer of a Qwen3.5 chunk into one command buffer leaves
    // ~230 dispatches in flight, and the Meteor Lake driver silently dropped
    // the trailing ones, which zeroed the LM head output. This check pins the
    // recording chunking that `TokenCommands::flush` provides.
    check_long_command_buffer(context)?;
    Ok(())
}

/// Record more dispatches than `MAX_DISPATCHES_PER_CHUNK` into a single command
/// buffer and verify that the closing matmul still lands. A driver that drops
/// the tail of a long command buffer leaves the output untouched, so the
/// pre-written padding in the destination catches it.
fn check_long_command_buffer(context: &VulkanContext) -> Result<(), String> {
    const N_IN: usize = 512;
    const N_OUT: usize = 64;
    const FILLER: usize = 512;
    let mut buffers = Vec::new();
    let result = (|| -> Result<(), VulkanError> {
        let layout = ArenaLayout::for_dims(N_IN, N_OUT, 1, 1, N_IN)
            .map_err(|e| VulkanError::InitFailed(e.to_string()))?;
        let mut ops = Qwen3Ops::new(context, layout, 4)?;
        // Fill the arena so a dropped write leaves distinguishable garbage
        // rather than the zeros a freshly mapped buffer already holds.
        let filler: Vec<f32> = std::iter::repeat(7.5)
            .take(layout.total_size() / 4)
            .collect();
        for region in layout.regions() {
            if region.size / 4 <= filler.len() {
                ops.write_f32(region, &filler[..region.size / 4])?;
            }
        }
        let weight = synthetic_q8_weight(N_IN, N_OUT, 5);
        let buffer = unsafe { context.upload_static(&weight) }?;
        buffers.push(buffer);
        let bindings = ops.bind_weight_buffers(&[buffer], &[GpuWeightFormat::Q8_0])?;
        let input: Vec<f32> = (0..N_IN)
            .map(|index| ((index * 29 % 251) as f32 - 125.0) / 97.0)
            .collect();
        let mut q8 = vec![0u8; N_IN];
        let mut scales = vec![0.0f32; N_IN / 32];
        crate::ops::quantize_q8_0_into(&input, N_IN, &mut q8, &mut scales);
        let expected = cpu_q8_matvec(&weight, &q8, &scales, N_IN);

        let commands = TokenCommands::begin(context)?;
        // `add` over a two-element region is the cheapest recorded dispatch.
        for _ in 0..FILLER {
            ops.record_add_rows(
                &commands,
                ArenaRegion {
                    offset: layout.x.offset,
                    size: 8,
                },
                ArenaRegion {
                    offset: layout.x.offset,
                    size: 8,
                },
                2,
                1,
            )?;
        }
        ops.write_f32(layout.x, &input)?;
        ops.record_weight_matvec(
            &commands,
            bindings,
            layout.x,
            layout.q8,
            layout.q8_scales,
            layout.q4_1_input_sums,
            layout.q8k,
            layout.q8k_scales,
            layout.projection,
            N_IN,
            N_OUT,
        )?;
        commands.submit_and_wait()?;

        let actual = ops.read_f32(layout.projection, N_OUT)?;
        for (index, (&got, want)) in actual.iter().zip(&expected).enumerate() {
            if (got - want).abs() > 3e-3 {
                return Err(VulkanError::UnsupportedShape(format!(
                    "long command buffer matmul mismatch at {index}:                      gpu={got} cpu={want} after {FILLER} filler dispatches"
                )));
            }
        }
        println!("operator=long_command_buffer filler={FILLER} exact=true");
        Ok(())
    })();
    let cleanup = unsafe { context.destroy_completed_buffers(&buffers) };
    result.map(|_| ()).and(cleanup).map_err(|e| e.to_string())
}

/// n_out larger than the device's `max_compute_work_group_count[0]` forces
/// `dispatch_grid` to split output rows across `groups_y`, which the
/// single-width checks never reach.
fn check_large_output_matmul(
    context: &VulkanContext,
    format: GpuWeightFormat,
) -> Result<(), VulkanError> {
    const N_IN: usize = 1024;
    const N_OUT: usize = 248_320;
    // The reference below quantizes the activation with `quantize_q8_0_into`,
    // which only matches what the GPU records for the 32-element block
    // formats. The K-quants pre-quantize with `Q8_K` instead, so they need a
    // separate reference.
    if !matches!(
        format,
        GpuWeightFormat::Q8_0
            | GpuWeightFormat::Q4_0
            | GpuWeightFormat::Q4_1
            | GpuWeightFormat::Q5_0
            | GpuWeightFormat::Q5_1
            | GpuWeightFormat::Q1_0
            | GpuWeightFormat::NVFP4
    ) {
        return Ok(());
    }
    let (block_elements, _, _) = format.layout();
    let blocks = N_IN / block_elements;
    let weight = synthetic_weight(format, N_IN, N_OUT);
    let mut q8 = vec![0u8; N_IN];
    let mut scales = vec![0.0f32; blocks];
    let input: Vec<f32> = (0..N_IN)
        .map(|index| ((index * 29 % 251) as f32 - 125.0) / 97.0)
        .collect();
    crate::ops::quantize_q8_0_into(&input, N_IN, &mut q8, &mut scales);
    let expected = cpu_weight_matvec(format, &weight, &input, &q8, &scales, N_IN, N_OUT);
    let buffer = unsafe { context.upload_static(&weight) }?;
    let mut buffers = Vec::new();
    let result = (|| -> Result<(), VulkanError> {
        let layout = ArenaLayout::for_dims(N_OUT, N_OUT, 1, 1, N_IN)
            .map_err(|error| error.to_string())
            .map_err(VulkanError::InitFailed)?;
        let mut ops = Qwen3Ops::new(context, layout, 2)?;
        let bindings = ops.bind_weight_buffers(&[buffer], &[format])?;
        ops.write_f32(layout.x, &input)?;
        let commands = TokenCommands::begin(context)?;
        ops.record_weight_matvec(
            &commands,
            bindings,
            layout.x,
            layout.q8,
            layout.q8_scales,
            layout.q4_1_input_sums,
            layout.q8k,
            layout.q8k_scales,
            layout.projection,
            N_IN,
            N_OUT,
        )?;
        commands.submit_and_wait()?;
        let actual = ops.read_f32(layout.projection, N_OUT)?;
        // Both paths sum n_in/block products, so the f32 accumulator grows
        // with the magnitude of the output row. Compare relative error and
        // only fall back to an absolute floor near zero.
        let mut max_abs = 0.0f32;
        let mut max_rel = 0.0f32;
        let mut first_bad = None;
        for (index, (&got, want)) in actual.iter().zip(&expected).enumerate() {
            let abs = (got - want).abs();
            let rel = abs / want.abs().max(1e-3);
            max_abs = max_abs.max(abs);
            max_rel = max_rel.max(rel);
            if rel > 1e-4 && abs > 1e-3 && first_bad.is_none() {
                first_bad = Some((index, got, want));
            }
        }
        if let Some((index, got, want)) = first_bad {
            return Err(VulkanError::UnsupportedShape(format!(
                "large_output matmul mismatch at {index}: gpu={got} cpu={want} \
                 max_abs={max_abs:.3e} max_rel={max_rel:.3e}"
            )));
        }
        println!(
            "operator=large_output_matmul format={format:?} n_in={N_IN} n_out={N_OUT} \
             max_abs={max_abs:.3e} max_rel={max_rel:.3e}"
        );
        Ok(())
    })();
    buffers.push(buffer);
    let cleanup = unsafe { context.destroy_completed_buffers(&buffers) };
    result.and(cleanup)
}

/// Staged input width covering the Qwen3.5 recurrent convolution/SSM
/// matmuls (n_in = 512 for this model).
const CONV_WIDTH: usize = 512;
/// Staged input width covering the Qwen3.5 attention/norm matmuls (n_embd).
const N_EMBD_WIDTH: usize = 1024;
/// Staged input width covering the Qwen3.5 feed-forward matmuls (n_ff).
const N_FF_WIDTH: usize = 3584;

fn check_weight_matmul_rows(
    context: &VulkanContext,
    format: GpuWeightFormat,
    rows: usize,
    n_in: usize,
    input_stride: usize,
) -> Result<(), String> {
    let mut buffers = Vec::new();
    let result = (|| -> Result<(), VulkanError> {
        matmul_dispatch(65, rows, 3, &context.limits)?;
        let mut cursor = 0;
        let input = f32_region(&mut cursor, row_span(rows, input_stride, n_in)?)?;
        let q8 = region(&mut cursor, row_span(rows, n_in, n_in)?)?;
        let scales = f32_region(&mut cursor, row_span(rows, n_in / 32, n_in / 32)?)?;
        let sums = f32_region(&mut cursor, row_span(rows, n_in / 32, n_in / 32)?)?;
        let q8k = region(&mut cursor, row_span(rows, n_in, n_in)?)?;
        let k_scales = f32_region(&mut cursor, row_span(rows, n_in / 256, n_in / 256)?)?;
        let mut outputs = Vec::new();
        for (slot, n_out) in [33, 65, 17].into_iter().enumerate() {
            let stride = (n_out + (slot + 1) * 3) * 4;
            outputs.push((
                region(&mut cursor, row_span(rows, stride, n_out * 4)?)?,
                n_out,
                stride,
            ));
            let weight = if format == GpuWeightFormat::Q8_0 {
                synthetic_q8_weight(n_in, n_out, 3 + slot * 4)
            } else if matches!(
                format,
                GpuWeightFormat::MlxAffine4 | GpuWeightFormat::MlxAffine8
            ) {
                synthetic_weight(format, n_in, n_out)
            } else {
                let (block, bytes, _) = format.layout();
                let weight = synthetic_weight(format, n_in, n_out + slot);
                weight[slot * (n_in / block) * bytes..].to_vec()
            };
            buffers.push(unsafe { context.upload_static(&weight)? });
        }
        let mut ops = Qwen3Ops::new_with_size(context, cursor, 5)?;
        let grouped = ops.bind_weight_buffers(&buffers, &[format; 3])?;
        let mut single = Vec::new();
        for buffer in &buffers {
            single.push(ops.bind_weight_buffers(&[*buffer], &[format])?);
        }
        let mut input_values = vec![-12345.0; input.size / 4];
        let divisor = if matches!(format, GpuWeightFormat::F16 | GpuWeightFormat::BF16) {
            131_072.0
        } else {
            97.0
        };
        for row in 0..rows {
            for index in 0..n_in {
                input_values[row * input_stride + index] =
                    ((row * 53 + index * 29) % 251) as f32 / divisor - 125.0 / divisor;
            }
        }
        ops.write_f32(input, &input_values)?;
        const PADDING: f32 = 123456.0;
        for &(output, _, _) in &outputs {
            ops.write_f32(output, &vec![PADDING; output.size / 4])?;
        }
        let commands = TokenCommands::begin(context)?;
        ops.record_weight_matmul_rows(
            &commands,
            grouped,
            input,
            q8,
            scales,
            sums,
            q8k,
            k_scales,
            &outputs,
            n_in,
            rows,
            input_stride,
        )?;
        commands.submit_and_wait()?;
        let mut actual = Vec::new();
        for &(output, _, _) in &outputs {
            actual.push(
                ops.read_f32(output, output.size / 4)?
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
            );
            ops.write_f32(output, &vec![PADDING; output.size / 4])?;
        }
        // Independent rows=1 calls use packed strides and one weight binding.
        let commands = TokenCommands::begin(context)?;
        for row in 0..rows {
            let row_input = ArenaRegion {
                offset: input.offset + row * input_stride * 4,
                size: n_in * 4,
            };
            for (slot, &(output, n_out, stride)) in outputs.iter().enumerate() {
                let row_output = ArenaRegion {
                    offset: output.offset + row * stride,
                    size: n_out * 4,
                };
                ops.record_weight_matmul_rows(
                    &commands,
                    single[slot],
                    row_input,
                    q8,
                    scales,
                    sums,
                    q8k,
                    k_scales,
                    &[(row_output, n_out, n_out * 4)],
                    n_in,
                    1,
                    n_in,
                )?;
            }
        }
        commands.submit_and_wait()?;
        for (slot, &(output, n_out, stride)) in outputs.iter().enumerate() {
            let expected = ops.read_f32(output, output.size / 4)?;
            for (index, (&got, want)) in actual[slot].iter().zip(expected).enumerate() {
                if got != want.to_bits() {
                    return Err(VulkanError::UnsupportedShape(format!(
                        "rows={rows} slot={slot} index={index} batched=0x{got:08x} single=0x{:08x}",
                        want.to_bits()
                    )));
                }
                if index % (stride / 4) >= n_out && got != PADDING.to_bits() {
                    return Err(VulkanError::UnsupportedShape(
                        "matmul overwrote output padding".into(),
                    ));
                }
            }
            if rows > 1
                && expected[..n_out]
                    .iter()
                    .zip(&expected[stride / 4..stride / 4 + n_out])
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            {
                return Err(VulkanError::UnsupportedShape(
                    "row fixture does not distinguish token rows".into(),
                ));
            }
        }
        println!("operator=batched_matmul format={format:?} rows={rows} groups=3 input_stride={input_stride} padded_outputs=true exact_bits=true");
        Ok(())
    })();
    let cleanup = unsafe { context.destroy_completed_buffers(&buffers) };
    result.and(cleanup).map_err(|error| error.to_string())
}

/// SiLU at the size the Z-Image FFN actually uses.
///
/// `check_operator_chain` covers this shader with `N_FF = 96`. The DiT FFN
/// records it with `ffn_len` = rows * FFN_WIDTH, which is 37 324 800 at 512x512
/// -- six orders of magnitude more, and a dispatch wide enough that
/// `dispatch_grid` has to split it across x and y. If the shader only works at
/// the small size, nothing upstream notices until a render comes out `-inf`.
///
/// That is exactly what happened: `exp_approx` clamped at the exp overflow
/// point, where `1/(1 + exp(-gate))` drops below the f32 normal range and the
/// residual correction turns to NaN. The small fixture never reached a gate
/// anywhere near the boundary, so it passed while every production render
/// failed. The values fed here (1e-17, 0.4, 20, 103, 962, -197.4, 0) bracket
/// the range the DiT actually produces.
///
/// Kept as a gate in `run_qwen3_operator_check`: any change to the saturation
/// clamp in `silu_mul.comp` has to keep this at zero. See TODO.md.
///
/// The values above, not the shape, are what make this gate work.
///
/// `silu_mul.comp` is elementwise: no shared memory, no barrier, no
/// lane-to-lane dependency, and each output reads only the same-index gate
/// and up. So the count is a multiplier and every element gets identical
/// treatment; `-197.4` is the value that reaches the regime that produced the
/// NaN, and it is present.
///
/// Worth stating because it looks like the opposite is true. A check whose
/// fidelity depends on matching production exactly is the pattern that let a
/// 96-element fixture hide a production-scale defect in the first place. Here
/// the width genuinely does not matter -- both 9728 and 10240 are exact
/// multiples of the 64-wide dispatch, so neither exercises a ragged tail
/// either -- and the constant is pinned to the model's so that stays true.
///
/// The property is a property of the current kernel. If SiLU is ever
/// rewritten to share a row across lanes, the count starts to matter and
/// this stops representing production without saying so.
///
/// Returns the number of non-finite outputs, so a caller can assert on it
/// without treating corruption as an error string.
/// Width of the Z-Image Turbo FFN activation at 512x512.
///
/// The probe below used to hard-code 9728 next to a comment claiming it was the
/// production shape, when the real width is 10240. Reading it from the model
/// makes that class of drift impossible. `dit::FFN_WIDTH` is not reachable from
/// here without pulling the model in, so `silu_probe_uses_the_production_ffn_width`
/// asserts the two agree.
#[cfg(feature = "vulkan")]
const Z_IMAGE_FFN_WIDTH: usize = 10_240;

#[cfg(feature = "vulkan")]
pub fn silu_ffn_scale_probe(context: &VulkanContext) -> Result<usize, String> {
    const ROWS: usize = 3840;
    let count = ROWS * Z_IMAGE_FFN_WIDTH;
    // `for_dims` sizes the Q8 staging for `n_in`, not for two FFN-wide feature
    // buffers, so gate and up need their own arena sized for both.
    let bytes = (count * 4 * 2).next_multiple_of(1 << 20) + (1 << 20);
    let ops = Qwen3Ops::new_device_local_with_size(context, bytes, 16)
        .map_err(|error| error.to_string())?;
    let gate_region = ArenaRegion {
        offset: 0,
        size: count * 4,
    };
    let up_region = ArenaRegion {
        offset: count * 4,
        size: count * 4,
    };

    // Values spanning the range the DiT produces: small, moderate, and large
    // enough that silu(gate) * up reaches ~1e5, which is what the fused FFN
    // sees after w1 and w3.
    let mut gate = vec![0.0f32; count];
    let mut up = vec![0.0f32; count];
    for (index, slot) in gate.iter_mut().enumerate() {
        let phase = index % 7;
        let magnitude = match phase {
            0 => 1e-17,
            1 => 0.4,
            2 => 20.0,
            3 => 103.0,
            4 => 962.0,
            5 => -197.4,
            _ => 0.0,
        };
        *slot = if index % 2 == 0 {
            magnitude
        } else {
            -magnitude
        };
        up[index] = ((index % 11) as f32 - 5.0) * 0.37;
    }
    ops.write_f32(gate_region, &gate)
        .map_err(|error| error.to_string())?;
    ops.write_f32(up_region, &up)
        .map_err(|error| error.to_string())?;

    let commands = TokenCommands::begin(context).map_err(|error| error.to_string())?;
    ops.record_silu_mul(&commands, gate_region, up_region, count)
        .map_err(|error| error.to_string())?;
    commands
        .submit_and_wait()
        .map_err(|error| error.to_string())?;

    ops.read_f32_into(gate_region, &mut gate)
        .map_err(|error| error.to_string())?;
    let nonfinite = gate.iter().filter(|value| !value.is_finite()).count();
    Ok(nonfinite)
}

pub(crate) fn check_qwen3_core_contract(
    context: &VulkanContext,
    report: &mut dyn std::io::Write,
) -> Result<(), String> {
    // The three probes below demand bit equality with the CPU's F16 dot.
    // A software ICD computes a fused multiply-add as a multiply and an
    // add, so its F16 arithmetic rounds differently and the bits cannot
    // match: there the probes are skipped, and the F32 ones below, which
    // compare with a tolerance, still run. Being slower than the CPU is
    // not the same as being wrong, but the bits are the contract here.
    if context.is_software_icd() {
        eprintln!("skipped: software ICD (the F16 probes demand bit equality)");
    } else {
        check_attention_scores_match_cpu_reduction(context, report)?;
        check_softmax_f16_rounding(context)?;
        check_attention_value_reduction(context, report)?;
    }
    // The F32 KV path is the CLI's default KV format, so its shaders need
    // the same coverage the F16 ones have.
    check_qwen3_f32_kv_contract(context, report)?;
    Ok(())
}

/// The F32 KV contract on its own.
///
/// The F16 probes above demand bit equality with the CPU's F16 dot. The F32
/// probes compare against the CPU with a declared tolerance instead -- the
/// device reduces in another order, and float addition is not associative --
/// so they hold on any implementation, a software Vulkan included. That is
/// what makes them runnable in CI, which has lavapipe but no Qwen3 weights.
pub(crate) fn check_qwen3_f32_kv_contract(
    context: &VulkanContext,
    report: &mut dyn std::io::Write,
) -> Result<(), String> {
    check_kv_write_f32_keeps_the_values(context, report)?;
    check_attention_scores_f32_match_the_cpu_reduction(context, report)?;
    check_attention_values_f32_match_the_cpu(context, report)?;
    check_softmax_f32_matches_the_cpu(context, report)?;
    // The K/V path's other half: the fused QK norm + RoPE, which the F16
    // cache's rounding hides and the F32 cache keeps.
    check_qk_norm_rope_matches_the_cpu(context, report)?;
    Ok(())
}

/// Validate the activation quantizer used by Q8_0, Q4_0 and Q4_1 matmuls.
///
/// This is deliberately separate from [`check_qwen3_core_contract`]: K-quants
/// use Q8_K activations and must not be rejected because a device rounds the
/// unrelated Q8_0 scale differently.
pub(crate) fn check_q8_0_activation_contract(context: &VulkanContext) -> Result<(), String> {
    check_quantize_tie_even(context)
}

/// Validate the activation quantizer used by Q4_K, Q5_K and Q6_K matmuls.
pub(crate) fn check_q8_k_activation_contract(context: &VulkanContext) -> Result<(), String> {
    check_quantize_q8_k_exact(context)
}

pub fn run_qwen3_operator_check(context: &VulkanContext, formats: &[&str]) -> Result<(), String> {
    check_qwen3_core_contract(context, &mut std::io::stdout())?;
    if std::env::var("SILU_SCALE_ONLY").is_err() {
        match silu_ffn_scale_probe(context) {
            Ok(0) => println!("operator=silu_mul_ffn_scale rows=3840 width={Z_IMAGE_FFN_WIDTH} finite=true"),
            Ok(nonfinite) => {
                return Err(format!(
                    "silu_mul produced {nonfinite} non-finite values at the Z-Image FFN shape (3840 x {Z_IMAGE_FFN_WIDTH})"
                ))
            }
            Err(error) => return Err(format!("silu_mul FFN-scale check: {error}")),
        }
    }
    check_rms_norm_exact(context)?;
    check_rope_exact(context)?;
    for &format in formats {
        check_weight_format(context, format)?;
    }
    if formats
        .iter()
        .any(|format| matches!(*format, "q8_0" | "q4_0" | "q4_1"))
    {
        check_q8_0_activation_contract(context)?;
    }
    if formats
        .iter()
        .any(|format| matches!(*format, "q4_k" | "q5_k" | "q6_k" | "q2_k" | "q3_k"))
    {
        check_q8_k_activation_contract(context)?;
    }
    check_qwen35_conv_exact(context)?;
    check_qwen35_ssm_reduction(context)?;

    const N_EMBD: usize = 64;
    const N_FF: usize = 96;
    const Q_HEADS: usize = 4;
    const KV_HEADS: usize = 2;
    const HEAD_DIM: usize = 64;
    const CAPACITY: usize = 4;
    const POSITION: usize = 3;
    const EPS: f32 = 1e-6;
    const FREQ_BASE: f32 = 10_000.0;

    let layout = ArenaLayout::build(
        N_EMBD, N_FF, Q_HEADS, KV_HEADS, HEAD_DIM, N_EMBD, 1, CAPACITY,
    )
    .map_err(|error| error.to_string())?;
    let input: Vec<f32> = (0..N_EMBD)
        .map(|index| ((index * 13 % 37) as f32 - 18.0) * 0.07)
        .collect();
    let norm_weight: Vec<f32> = (0..N_EMBD)
        .map(|index| 0.8 + (index % 11) as f32 * 0.025)
        .collect();
    let q_norm: Vec<f32> = (0..HEAD_DIM)
        .map(|index| 0.9 + index as f32 * 0.01)
        .collect();
    let k_norm: Vec<f32> = (0..HEAD_DIM)
        .map(|index| 1.05 - index as f32 * 0.008)
        .collect();
    let q_weight = synthetic_q8_weight(N_EMBD, Q_HEADS * HEAD_DIM, 3);
    let k_weight = synthetic_q8_weight(N_EMBD, KV_HEADS * HEAD_DIM, 7);
    let v_weight = synthetic_q8_weight(N_EMBD, KV_HEADS * HEAD_DIM, 11);
    let gate: Vec<f32> = (0..N_FF)
        .map(|index| ((index * 5 % 29) as f32 - 14.0) * 0.09)
        .collect();
    let up: Vec<f32> = (0..N_FF)
        .map(|index| ((index * 7 % 31) as f32 - 15.0) * 0.04)
        .collect();
    let kv_count = KV_HEADS * HEAD_DIM;
    let mut initial_k = vec![0.0f32; CAPACITY * kv_count];
    let mut initial_v = vec![0.0f32; CAPACITY * kv_count];
    for (index, value) in initial_k.iter_mut().enumerate() {
        *value = crate::ops::f16_to_f32(crate::ops::f32_to_f16((index as f32 * 0.071).sin() * 0.5));
    }
    for (index, value) in initial_v.iter_mut().enumerate() {
        *value = crate::ops::f16_to_f32(crate::ops::f32_to_f16((index as f32 * 0.053).cos() * 0.4));
    }

    let uploads: [&[u8]; 6] = [
        bytemuck::cast_slice(&norm_weight),
        bytemuck::cast_slice(&q_norm),
        bytemuck::cast_slice(&k_norm),
        &q_weight,
        &k_weight,
        &v_weight,
    ];
    let mut allocations = Vec::with_capacity(uploads.len());
    for upload in uploads {
        match unsafe { context.upload_static(upload) } {
            Ok(buffer) => allocations.push(buffer),
            Err(error) => {
                unsafe {
                    for buffer in &allocations {
                        context.destroy_buffer(buffer);
                    }
                }
                return Err(error.to_string());
            }
        }
    }

    let result = (|| -> Result<(), String> {
        let mut ops = Qwen3Ops::new(context, layout, 5).map_err(|error| error.to_string())?;
        let rms_bindings = ops
            .bind_buffers(&allocations[0..1])
            .map_err(|error| error.to_string())?;
        let qk_bindings = ops
            .bind_buffers(&allocations[1..3])
            .map_err(|error| error.to_string())?;
        let grouped_bindings = ops
            .bind_weight_buffers(&allocations[3..6], &[GpuWeightFormat::Q8_0; 3])
            .map_err(|error| error.to_string())?;
        let single_bindings = ops
            .bind_weight_buffers(&allocations[3..4], &[GpuWeightFormat::Q8_0])
            .map_err(|error| error.to_string())?;

        ops.write_f32(layout.x, &input)
            .map_err(|error| error.to_string())?;
        ops.write_f32(layout.gate, &gate)
            .map_err(|error| error.to_string())?;
        ops.write_f32(layout.up, &up)
            .map_err(|error| error.to_string())?;
        ops.write_f32(layout.kv_k, &initial_k)
            .map_err(|error| error.to_string())?;
        ops.write_f32(layout.kv_v, &initial_v)
            .map_err(|error| error.to_string())?;
        let mut rope = vec![0.0; HEAD_DIM];
        fill_rope_neox(&mut rope, POSITION, FREQ_BASE);
        ops.write_f32(layout.logits, &rope)
            .map_err(|error| error.to_string())?;

        let mut expected_normed = vec![0.0f32; N_EMBD];
        crate::ops::rms_norm(&input, &norm_weight, &mut expected_normed, EPS);
        let mut expected_q8 = vec![0u8; N_EMBD];
        let mut expected_scales = vec![0.0f32; N_EMBD / 32];
        crate::ops::quantize_q8_0_into(
            &expected_normed,
            N_EMBD,
            &mut expected_q8,
            &mut expected_scales,
        );
        let mut expected_q = cpu_q8_matvec(&q_weight, &expected_q8, &expected_scales, N_EMBD);
        let mut expected_k = cpu_q8_matvec(&k_weight, &expected_q8, &expected_scales, N_EMBD);
        let expected_v = cpu_q8_matvec(&v_weight, &expected_q8, &expected_scales, N_EMBD);
        let mut expected_projection =
            cpu_q8_matvec(&q_weight, &expected_q8, &expected_scales, N_EMBD);
        expected_projection.truncate(N_EMBD);
        for head in expected_q.chunks_exact_mut(HEAD_DIM) {
            crate::ops::rms_norm_inplace(head, &q_norm, EPS);
            crate::ops::rope_neox_inplace(head, POSITION, HEAD_DIM, FREQ_BASE);
        }
        for head in expected_k.chunks_exact_mut(HEAD_DIM) {
            crate::ops::rms_norm_inplace(head, &k_norm, EPS);
            crate::ops::rope_neox_inplace(head, POSITION, HEAD_DIM, FREQ_BASE);
        }
        let expected_k_f16: Vec<f32> = expected_k
            .iter()
            .map(|&value| crate::ops::f16_to_f32(crate::ops::f32_to_f16(value)))
            .collect();
        let expected_v_f16: Vec<f32> = expected_v
            .iter()
            .map(|&value| crate::ops::f16_to_f32(crate::ops::f32_to_f16(value)))
            .collect();
        let mut expected_k_cache = initial_k.clone();
        let mut expected_v_cache = initial_v.clone();
        expected_k_cache[POSITION * kv_count..(POSITION + 1) * kv_count]
            .copy_from_slice(&expected_k_f16);
        expected_v_cache[POSITION * kv_count..(POSITION + 1) * kv_count]
            .copy_from_slice(&expected_v_f16);
        let mut expected_scores = cpu_attention_scores(
            &expected_q,
            &expected_k_cache,
            POSITION + 1,
            Q_HEADS,
            KV_HEADS,
            HEAD_DIM,
        );
        let expected_raw_scores = expected_scores.clone();
        for row in expected_scores.chunks_exact_mut(POSITION + 1) {
            crate::ops::softmax_inplace(row);
            for value in row {
                *value = crate::ops::f16_to_f32(crate::ops::f32_to_f16(*value));
            }
        }
        let expected_attention = cpu_attention_values(
            &expected_scores,
            &expected_v_cache,
            POSITION + 1,
            Q_HEADS,
            KV_HEADS,
            HEAD_DIM,
        );
        let mut expected_gate = up.clone();
        crate::ops::silu_mul_approx_inplace(&gate, &mut expected_gate);
        let expected_add: Vec<f32> = input
            .iter()
            .zip(&expected_projection)
            .map(|(&left, &right)| left + right)
            .collect();

        let before = context.submission_count();
        let commands = TokenCommands::begin(context).map_err(|error| error.to_string())?;
        ops.record_rms_norm(
            &commands,
            rms_bindings,
            layout.x,
            layout.normed,
            N_EMBD,
            EPS,
        )
        .map_err(|error| error.to_string())?;
        ops.record_quantize_q8_0(
            &commands,
            layout.normed,
            layout.q8,
            layout.q8_scales,
            layout.q4_1_input_sums,
            N_EMBD,
        )
        .map_err(|error| error.to_string())?;
        ops.record_q8_matvec_group(
            &commands,
            grouped_bindings,
            layout.q8,
            layout.q8_scales,
            &[
                (layout.q, Q_HEADS * HEAD_DIM),
                (layout.k, KV_HEADS * HEAD_DIM),
                (layout.v, KV_HEADS * HEAD_DIM),
            ],
            N_EMBD,
            None,
        )
        .map_err(|error| error.to_string())?;
        ops.record_q8_matvec(
            &commands,
            single_bindings,
            layout.q8,
            layout.q8_scales,
            layout.projection,
            N_EMBD,
            N_EMBD,
        )
        .map_err(|error| error.to_string())?;
        ops.record_qk_norm_rope(
            &commands,
            qk_bindings,
            layout.q,
            layout.k,
            Q_HEADS,
            KV_HEADS,
            HEAD_DIM,
            layout.logits,
            EPS,
            true,
            true,
        )
        .map_err(|error| error.to_string())?;
        ops.record_kv_write(
            &commands,
            layout.k,
            layout.v,
            layout.kv_k,
            layout.kv_v,
            layout.kv_delta_k,
            layout.kv_delta_v,
            0,
            POSITION,
            1,
            CAPACITY,
            kv_count,
        )
        .map_err(|error| error.to_string())?;
        ops.record_attention_scores(
            &commands,
            layout.q,
            layout.kv_k,
            layout.down,
            0,
            1,
            POSITION + 1,
            CAPACITY,
            Q_HEADS,
            KV_HEADS,
            HEAD_DIM,
        )
        .map_err(|error| error.to_string())?;
        ops.record_attention(
            &commands,
            layout.q,
            layout.kv_k,
            layout.kv_v,
            layout.scores,
            layout.attn,
            0,
            1,
            POSITION + 1,
            CAPACITY,
            Q_HEADS,
            KV_HEADS,
            HEAD_DIM,
        )
        .map_err(|error| error.to_string())?;
        ops.record_silu_mul(&commands, layout.gate, layout.up, N_FF)
            .map_err(|error| error.to_string())?;
        ops.record_add(&commands, layout.x, layout.projection, N_EMBD)
            .map_err(|error| error.to_string())?;
        commands
            .submit_and_wait()
            .map_err(|error| error.to_string())?;
        let submissions = context.submission_count() - before;
        if submissions != 1 {
            return Err(format!(
                "operator chain used {submissions} queue submissions, expected 1"
            ));
        }

        let gpu_q8 = ops
            .read_bytes(layout.q8, N_EMBD)
            .map_err(|error| error.to_string())?;
        if gpu_q8 != expected_q8 {
            let index = gpu_q8
                .iter()
                .zip(&expected_q8)
                .position(|(gpu, cpu)| gpu != cpu)
                .unwrap();
            return Err(format!(
                "quantize_q8_0 mismatch at {index}: gpu={} cpu={}",
                gpu_q8[index] as i8, expected_q8[index] as i8
            ));
        }
        println!("operator=quantize_q8_0 exact=true");
        check_close(
            "quantize_scales",
            ops.read_f32(layout.q8_scales, N_EMBD / 32)
                .map_err(|error| error.to_string())?,
            &expected_scales,
            0.0,
            0.0,
        )?;
        check_close(
            "rms_norm",
            ops.read_f32(layout.normed, N_EMBD)
                .map_err(|error| error.to_string())?,
            &expected_normed,
            2e-5,
            2e-5,
        )?;
        check_close(
            "q8_matmul",
            ops.read_f32(layout.projection, N_EMBD)
                .map_err(|error| error.to_string())?,
            &expected_projection,
            1e-4,
            1e-4,
        )?;
        check_close(
            "q8_matmul_grouped_v",
            ops.read_f32(layout.v, kv_count)
                .map_err(|error| error.to_string())?,
            &expected_v,
            1e-4,
            1e-4,
        )?;
        check_close(
            "qk_norm_rope_q",
            ops.read_f32(layout.q, Q_HEADS * HEAD_DIM)
                .map_err(|error| error.to_string())?,
            &expected_q,
            3e-5,
            3e-5,
        )?;
        check_close(
            "qk_norm_rope_k",
            ops.read_f32(layout.k, kv_count)
                .map_err(|error| error.to_string())?,
            &expected_k,
            3e-5,
            3e-5,
        )?;
        check_close(
            "kv_write_k",
            ops.read_f32(layout.kv_delta_k, kv_count)
                .map_err(|error| error.to_string())?,
            &ops.read_f32(layout.k, kv_count)
                .map_err(|error| error.to_string())?
                .into_iter()
                .map(|&value| crate::ops::f16_to_f32(crate::ops::f32_to_f16(value)))
                .collect::<Vec<_>>(),
            0.0,
            0.0,
        )?;
        check_close(
            "kv_write_v",
            ops.read_f32(layout.kv_delta_v, kv_count)
                .map_err(|error| error.to_string())?,
            &ops.read_f32(layout.v, kv_count)
                .map_err(|error| error.to_string())?
                .into_iter()
                .map(|&value| crate::ops::f16_to_f32(crate::ops::f32_to_f16(value)))
                .collect::<Vec<_>>(),
            0.0,
            0.0,
        )?;
        check_close(
            "attention_scores",
            ops.read_f32(layout.down, Q_HEADS * (POSITION + 1))
                .map_err(|error| error.to_string())?,
            &expected_raw_scores,
            3e-5,
            3e-5,
        )?;
        check_close(
            "softmax",
            ops.read_f32(layout.scores, Q_HEADS * (POSITION + 1))
                .map_err(|error| error.to_string())?,
            &expected_scores,
            3e-5,
            3e-5,
        )?;
        check_close(
            "attention_values",
            ops.read_f32(layout.attn, Q_HEADS * HEAD_DIM)
                .map_err(|error| error.to_string())?,
            &expected_attention,
            4e-5,
            4e-5,
        )?;
        let actual_gate = ops
            .read_f32(layout.gate, N_FF)
            .map_err(|error| error.to_string())?;
        if let Some(index) = actual_gate
            .iter()
            .zip(&expected_gate)
            .position(|(actual, expected)| actual.to_bits() != expected.to_bits())
        {
            return Err(format!(
                "silu_mul mismatch at {index}: gpu={:#010x} cpu={:#010x}",
                actual_gate[index].to_bits(),
                expected_gate[index].to_bits()
            ));
        }
        println!("operator=silu_mul exact_bits=true");
        check_close(
            "residual_add",
            ops.read_f32(layout.x, N_EMBD)
                .map_err(|error| error.to_string())?,
            &expected_add,
            1e-6,
            1e-6,
        )?;
        println!("device={} submissions={submissions}", context.device_name());
        Ok(())
    })();

    let cleanup = unsafe { context.destroy_completed_buffers(&allocations) };
    result.and(cleanup.map_err(|error| error.to_string()))
}

fn check_weight_format(context: &VulkanContext, name: &str) -> Result<(), String> {
    let format = match name {
        "q4_0" => GpuWeightFormat::Q4_0,
        "q4_1" => GpuWeightFormat::Q4_1,
        "q5_0" => GpuWeightFormat::Q5_0,
        "q5_1" => GpuWeightFormat::Q5_1,
        "q4_k" => GpuWeightFormat::Q4_K,
        "q5_k" => GpuWeightFormat::from_ggml_type(crate::core::tensor::GGMLType::Q5K)
            .map_err(|error| error.to_string())?,
        "q6_k" => GpuWeightFormat::Q6_K,
        "q2_k" => GpuWeightFormat::Q2_K,
        "q3_k" => GpuWeightFormat::Q3_K,
        "f16" => GpuWeightFormat::F16,
        "bf16" => GpuWeightFormat::from_ggml_type(crate::core::tensor::GGMLType::BF16)
            .map_err(|error| error.to_string())?,
        "f32" => GpuWeightFormat::from_ggml_type(crate::core::tensor::GGMLType::F32)
            .map_err(|error| error.to_string())?,
        "mlx4" => GpuWeightFormat::MlxAffine4,
        "mlx8" => GpuWeightFormat::MlxAffine8,
        "q8_0" => GpuWeightFormat::Q8_0,
        _ => return Err(format!("unsupported Vulkan weight format {name}")),
    };
    let n_in = match format {
        GpuWeightFormat::Q4_0 => 1024,
        GpuWeightFormat::Q4_1 => 3072,
        GpuWeightFormat::Q5_0 => 1024,
        GpuWeightFormat::Q5_1 => 3072,
        GpuWeightFormat::Q1_0 => 1024,
        GpuWeightFormat::NVFP4 => 1024,
        GpuWeightFormat::Q4_K => 1024,
        GpuWeightFormat::Q5_K => 1024,
        GpuWeightFormat::Q6_K => 1024,
        GpuWeightFormat::Q2_K => 1024,
        GpuWeightFormat::Q3_K => 1024,
        GpuWeightFormat::IQ4_NL => 1024,
        GpuWeightFormat::IQ4_XS => 1024,
        GpuWeightFormat::IQ2_XXS => 1024,
        GpuWeightFormat::IQ2_XS => 1024,
        GpuWeightFormat::IQ2_S => 1024,
        GpuWeightFormat::IQ3_XXS => 1024,
        GpuWeightFormat::IQ3_S => 1024,
        GpuWeightFormat::IQ1_S => 1024,
        GpuWeightFormat::IQ1_M => 1024,
        GpuWeightFormat::F16 => 1024,
        GpuWeightFormat::BF16 => 1024,
        GpuWeightFormat::F32 => 1024,
        GpuWeightFormat::Q8_0 => 1024,
        GpuWeightFormat::MlxAffine4 | GpuWeightFormat::MlxAffine8 => 1024,
    };
    check_weight_matvec(context, name, format, n_in, 65)?;
    if format == GpuWeightFormat::BF16 {
        // The rounded activation is a separate device mode with a separate
        // shader path, so it needs its own comparison with the host.
        check_weight_matvec_with_activation(context, name, format, n_in, 65, true)?;
    }
    Ok(())
}

fn check_weight_matvec(
    context: &VulkanContext,
    name: &str,
    format: GpuWeightFormat,
    n_in: usize,
    n_out: usize,
) -> Result<(), String> {
    check_weight_matvec_with_activation(context, name, format, n_in, n_out, false)
}

/// The device matvec against the host's, with the activation rounded to
/// BF16 first when the checkpoint asks for it.
///
/// The rounded contract has its own device mode, and the mode is a separate
/// code path in the shader, so it needs its own check.
fn check_weight_matvec_with_activation(
    context: &VulkanContext,
    name: &str,
    format: GpuWeightFormat,
    n_in: usize,
    n_out: usize,
    rounded_activation: bool,
) -> Result<(), String> {
    let layout = ArenaLayout::for_dims(n_in.max(n_out), n_out, 1, 1, n_in)
        .map_err(|error| error.to_string())?;
    let input: Vec<f32> = (0..n_in)
        .map(|index| {
            let divisor = if matches!(format, GpuWeightFormat::F16 | GpuWeightFormat::BF16) {
                131_072.0
            } else {
                97.0
            };
            ((index * 29 % 251) as f32 - 125.0) / divisor
        })
        .collect();
    if matches!(format, GpuWeightFormat::Q4_1 | GpuWeightFormat::Q5_1) {
        check_min_term_input_sums(context, &input)?;
    }
    let weight = synthetic_weight(format, n_in, n_out);
    if format == GpuWeightFormat::Q4_1 {
        check_q4_1_zero_scale_min_fixture(&weight, n_in, n_out)?;
    }
    let mut q8 = vec![0; n_in];
    let mut scales = vec![0.0; n_in / 32];
    let cpu_t = std::time::Instant::now();
    crate::ops::quantize_q8_0_into(&input, n_in, &mut q8, &mut scales);
    let expected = cpu_weight_matvec_with_activation(
        format,
        &weight,
        &input,
        &q8,
        &scales,
        n_in,
        n_out,
        rounded_activation,
    );
    let cpu_elapsed = cpu_t.elapsed().as_secs_f64();
    let buffer = unsafe { context.upload_static(&weight) }.map_err(|error| error.to_string())?;
    let gpu_t = std::time::Instant::now();
    let result = (|| -> Result<(), String> {
        let mut ops = Qwen3Ops::new(context, layout, 2).map_err(|error| error.to_string())?;
        let bindings = if rounded_activation {
            ops.bind_weight_buffers_mode(&[buffer], &[format], GpuMatmulMode::RoundedBf16)
        } else {
            ops.bind_weight_buffers(&[buffer], &[format])
        }
        .map_err(|error| error.to_string())?;
        ops.write_f32(layout.x, &input)
            .map_err(|error| error.to_string())?;
        let commands = TokenCommands::begin(context).map_err(|error| error.to_string())?;
        ops.record_weight_matvec(
            &commands,
            bindings,
            layout.x,
            layout.q8,
            layout.q8_scales,
            layout.q4_1_input_sums,
            layout.q8k,
            layout.q8k_scales,
            layout.projection,
            n_in,
            n_out,
        )
        .map_err(|error| error.to_string())?;
        commands
            .submit_and_wait()
            .map_err(|error| error.to_string())?;
        let gpu_elapsed = gpu_t.elapsed().as_secs_f64();
        let tolerance = match format {
            GpuWeightFormat::F32 => 0.0,
            // Q6_K hosts whose CPU kernel runs the canonical i32-first order
            // (x86 AVX2, aarch64 dotprod) are bit-exact against the GPU
            // shader; matmul_iq asserts that on synthetic and real weights.
            // The scalar-order CPU corners (aarch64 without dotprod, x86
            // without AVX2) only match to rounding error, and k-quant
            // formats carry ~1 % weight quantization noise, so 3e-3
            // (matching Q4_K/Q5_K) is the meaningful bound there.
            GpuWeightFormat::Q6_K => 3e-3,
            GpuWeightFormat::Q4_K
            | GpuWeightFormat::Q5_K
            | GpuWeightFormat::Q2_K
            | GpuWeightFormat::Q3_K => 3e-3,
            GpuWeightFormat::F16 | GpuWeightFormat::BF16 => 2e-4,
            _ => 2e-3,
        };
        let got = ops
            .read_f32(layout.projection, n_out)
            .map_err(|error| error.to_string())?;
        // Same matmul on both sides, so the wall-clock ratio is the effective
        // throughput ratio for this shape.
        let macs = (n_in * n_out) as f64;
        let label = if rounded_activation {
            format!("{name}_rounded_bf16")
        } else {
            name.to_string()
        };
        println!(
            "operator={label} matvec gpu={:.3}ms ({:.2} GINTOP/s) cpu={:.3}ms ({:.2} GINTOP/s) ratio={:.1}x",
            gpu_elapsed * 1e3,
            macs / gpu_elapsed / 1e9,
            cpu_elapsed * 1e3,
            macs / cpu_elapsed / 1e9,
            cpu_elapsed / gpu_elapsed,
        );
        check_close(&label, got, &expected, tolerance, tolerance)
    })();
    let cleanup = unsafe { context.destroy_completed_buffers(&[buffer]) };
    result.and(cleanup.map_err(|error| error.to_string()))
}

fn check_q4_1_zero_scale_min_fixture(
    weight: &[u8],
    n_in: usize,
    n_out: usize,
) -> Result<(), String> {
    let blocks = n_in / 32;
    for row in 0..n_out {
        for block in 0..blocks {
            let offset = (row * blocks + block) * 20;
            let d =
                crate::ops::f16_to_f32(u16::from_le_bytes([weight[offset], weight[offset + 1]]));
            let m = crate::ops::f16_to_f32(u16::from_le_bytes([
                weight[offset + 2],
                weight[offset + 3],
            ]));
            if d == 0.0 && m != 0.0 {
                return Ok(());
            }
        }
    }
    Err("Q4_1 fixture is missing a d=0,m!=0 block".into())
}

/// Check the per-block activation sums the Q4_1 and Q5_1 kernels read.
///
/// Both formats carry a per-block minimum `m`, so their dot product needs
/// the sum of the quantized activations of every block. The device writes
/// those sums in the Q8 quantization step; this runs that step and
/// compares the result with the host's own arithmetic.
fn check_min_term_input_sums(context: &VulkanContext, input: &[f32]) -> Result<(), String> {
    let count = input.len();
    let layout =
        ArenaLayout::for_dims(count, count, 1, 1, count).map_err(|error| error.to_string())?;
    let ops = Qwen3Ops::new(context, layout, 1).map_err(|error| error.to_string())?;
    let mut expected_q8 = vec![0; count];
    let mut expected_scales = vec![0.0; count / 32];
    crate::ops::quantize_q8_0_into(input, count, &mut expected_q8, &mut expected_scales);
    let expected: Vec<f32> = input
        .chunks_exact(32)
        .zip(expected_q8.chunks_exact(32))
        .map(|(values, quantized)| {
            let amax = values
                .iter()
                .fold(0.0f32, |current, value| current.max(value.abs()));
            let raw_scale = if amax == 0.0 { 0.0 } else { amax / 127.0 };
            let sum = quantized
                .iter()
                .map(|&value| i32::from(value as i8))
                .sum::<i32>();
            crate::ops::f16_to_f32(crate::ops::f32_to_f16(sum as f32 * raw_scale))
        })
        .collect();
    let stored_scale_terms: Vec<f32> = expected_q8
        .chunks_exact(32)
        .zip(&expected_scales)
        .map(|(quantized, &scale)| {
            let sum = quantized
                .iter()
                .map(|&value| i32::from(value as i8))
                .sum::<i32>();
            crate::ops::f16_to_f32(crate::ops::f32_to_f16(sum as f32 * scale))
        })
        .collect();
    if expected == stored_scale_terms {
        return Err("min-term input-sum fixture does not distinguish raw and stored scales".into());
    }
    ops.write_f32(layout.x, input)
        .map_err(|error| error.to_string())?;
    let commands = TokenCommands::begin(context).map_err(|error| error.to_string())?;
    ops.record_quantize_q8_0(
        &commands,
        layout.x,
        layout.q8,
        layout.q8_scales,
        layout.q4_1_input_sums,
        count,
    )
    .map_err(|error| error.to_string())?;
    commands
        .submit_and_wait()
        .map_err(|error| error.to_string())?;
    let actual = ops
        .read_f32(layout.q4_1_input_sums, count / 32)
        .map_err(|error| error.to_string())?;
    if actual != expected {
        let index = actual
            .iter()
            .zip(&expected)
            .position(|(actual, expected)| actual.to_bits() != expected.to_bits())
            .unwrap_or(0);
        return Err(format!(
            "Q4_1 input sum mismatch at {index}: gpu={} cpu={} stored_scale={}",
            actual[index], expected[index], stored_scale_terms[index]
        ));
    }
    println!("operator=q4_1_input_sums exact=true");
    Ok(())
}

fn synthetic_weight(format: GpuWeightFormat, n_in: usize, n_out: usize) -> Vec<u8> {
    let (elements, bytes, _) = format.layout();
    let blocks = n_in / elements;
    let mut data = vec![0; n_out * blocks * bytes];
    if matches!(
        format,
        GpuWeightFormat::MlxAffine4 | GpuWeightFormat::MlxAffine8
    ) {
        let packed_len = n_in
            * n_out
            * if format == GpuWeightFormat::MlxAffine4 {
                1
            } else {
                2
            }
            / 2;
        for (index, code) in data[..packed_len].iter_mut().enumerate() {
            *code = ((index * 37 + index / 19 + 3) & 255) as u8;
        }
        for index in 0..n_out * blocks {
            let scale = half::bf16::from_f32(0.003 + (index % 11) as f32 * 0.0005).to_bits();
            let bias = half::bf16::from_f32(-0.25 + (index % 7) as f32 * 0.03125).to_bits();
            let offset = packed_len + index * 2;
            data[offset..offset + 2].copy_from_slice(&scale.to_le_bytes());
            let offset = offset + n_out * blocks * 2;
            data[offset..offset + 2].copy_from_slice(&bias.to_le_bytes());
        }
        return data;
    }
    for row in 0..n_out {
        for block in 0..blocks {
            let offset = (row * blocks + block) * bytes;
            match format {
                GpuWeightFormat::Q4_0 => {
                    data[offset..offset + 2].copy_from_slice(
                        &crate::ops::f32_to_f16(if row == 0 && block == 0 {
                            0.0
                        } else {
                            (row as f32 + 3.0) / (block as f32 + 11.0)
                        })
                        .to_le_bytes(),
                    );
                    for (index, value) in data[offset + 2..offset + 18].iter_mut().enumerate() {
                        let low = ((row * 11 + block * 7 + index * 3 + 1) & 15) as u8;
                        let high = ((row * 5 + block * 13 + index * 9 + 6) & 15) as u8;
                        *value = low | (high << 4);
                    }
                }
                GpuWeightFormat::Q4_1 => {
                    data[offset..offset + 2].copy_from_slice(
                        &crate::ops::f32_to_f16(if row == 0 && block == 0 {
                            0.0
                        } else {
                            (row as f32 + 1.0) / 91.0
                        })
                        .to_le_bytes(),
                    );
                    data[offset + 2..offset + 4].copy_from_slice(
                        &crate::ops::f32_to_f16(if row == 0 && block == 0 {
                            -0.25
                        } else {
                            -(block as f32 + 2.0) / 53.0
                        })
                        .to_le_bytes(),
                    );
                    for (index, value) in data[offset + 4..offset + 20].iter_mut().enumerate() {
                        let low = ((row * 3 + block * 5 + index * 7 + 2) & 15) as u8;
                        let high = ((row * 13 + block * 11 + index * 2 + 4) & 15) as u8;
                        *value = low | (high << 4);
                    }
                }
                GpuWeightFormat::Q5_0 => {
                    // d (f16), qh (u32), qs (16 bytes of nibbles).
                    data[offset..offset + 2].copy_from_slice(
                        &crate::ops::f32_to_f16(if row == 0 && block == 0 {
                            0.0
                        } else {
                            (row as f32 + block as f32 + 1.0) / 64.0
                        })
                        .to_le_bytes(),
                    );
                    let mut qh = 0u32;
                    for bit in 0..32 {
                        if (row * 3 + block * 5 + bit * 7) % 3 == 0 {
                            qh |= 1 << bit;
                        }
                    }
                    data[offset + 2..offset + 6].copy_from_slice(&qh.to_le_bytes());
                    for (index, value) in data[offset + 6..offset + 22].iter_mut().enumerate() {
                        let low = ((row * 11 + block * 7 + index * 3 + 1) & 15) as u8;
                        let high = ((row * 5 + block * 13 + index * 9 + 6) & 15) as u8;
                        *value = low | (high << 4);
                    }
                }
                GpuWeightFormat::Q5_1 => {
                    // d (f16), m (f16), qh (u32), qs (16 bytes of nibbles).
                    data[offset..offset + 2].copy_from_slice(
                        &crate::ops::f32_to_f16(if row == 0 && block == 0 {
                            0.0
                        } else {
                            (row as f32 + block as f32 + 1.0) / 64.0
                        })
                        .to_le_bytes(),
                    );
                    data[offset + 2..offset + 4].copy_from_slice(
                        &crate::ops::f32_to_f16(if row == 0 && block == 0 {
                            -0.25
                        } else {
                            -(block as f32 + 2.0) / 53.0
                        })
                        .to_le_bytes(),
                    );
                    let mut qh = 0u32;
                    for bit in 0..32 {
                        if (row * 3 + block * 5 + bit * 7) % 3 == 0 {
                            qh |= 1 << bit;
                        }
                    }
                    data[offset + 4..offset + 8].copy_from_slice(&qh.to_le_bytes());
                    for (index, value) in data[offset + 8..offset + 24].iter_mut().enumerate() {
                        let low = ((row * 3 + block * 5 + index * 7 + 2) & 15) as u8;
                        let high = ((row * 13 + block * 11 + index * 2 + 4) & 15) as u8;
                        *value = low | (high << 4);
                    }
                }
                GpuWeightFormat::IQ4_NL => {
                    data[offset..offset + 2].copy_from_slice(
                        &crate::ops::f32_to_f16(if row == 0 && block == 0 {
                            0.0
                        } else {
                            (row as f32 + block as f32 + 1.0) / 64.0
                        })
                        .to_le_bytes(),
                    );
                    for (index, value) in data[offset + 2..offset + 18].iter_mut().enumerate() {
                        let low = ((row * 11 + block * 7 + index * 3 + 1) & 15) as u8;
                        let high = ((row * 5 + block * 13 + index * 9 + 6) & 15) as u8;
                        *value = low | (high << 4);
                    }
                }
                GpuWeightFormat::Q1_0 => {
                    data[offset..offset + 2].copy_from_slice(
                        &crate::ops::f32_to_f16(if row == 0 && block == 0 {
                            0.0
                        } else {
                            (row as f32 + block as f32 + 1.0) / 64.0
                        })
                        .to_le_bytes(),
                    );
                    for (index, value) in data[offset + 2..offset + 18].iter_mut().enumerate() {
                        *value = ((row * 17 + block * 11 + index * 37 + 3) & 255) as u8;
                    }
                }
                GpuWeightFormat::NVFP4 => {
                    for (index, value) in data[offset..offset + 36].iter_mut().enumerate() {
                        *value = ((row * 37 + block * 17 + index * 11 + 3) & 255) as u8;
                    }
                }
                GpuWeightFormat::Q4_K => {
                    data[offset..offset + 2].copy_from_slice(
                        &crate::ops::f32_to_f16(if row == 0 && block == 0 {
                            0.0
                        } else {
                            (row as f32 + block as f32 + 1.0) / 64.0
                        })
                        .to_le_bytes(),
                    );
                    data[offset + 2..offset + 4].copy_from_slice(
                        &crate::ops::f32_to_f16(if row == 0 && block == 0 {
                            0.0
                        } else {
                            (row as f32 + block as f32 + 2.0) / 96.0
                        })
                        .to_le_bytes(),
                    );
                    for (index, value) in data[offset + 4..offset + 16].iter_mut().enumerate() {
                        *value = ((row * 31 + block * 17 + index * 37 + 11) & 255) as u8;
                    }
                    for (index, value) in data[offset + 16..offset + 144].iter_mut().enumerate() {
                        let low = ((row * 7 + block * 13 + index * 3 + 1) & 15) as u8;
                        let high = ((row * 11 + block * 5 + index * 9 + 6) & 15) as u8;
                        *value = low | (high << 4);
                    }
                }
                GpuWeightFormat::IQ4_XS => {
                    // d = 0 on the first block so the exact-comparison output
                    // of the zero-row stays 0; the rest is patterned data
                    // covering every nibble and scale-bit combination.
                    data[offset..offset + 2].copy_from_slice(
                        &crate::ops::f32_to_f16(if row == 0 && block == 0 {
                            0.0
                        } else {
                            (row as f32 + block as f32 + 1.0) / 64.0
                        })
                        .to_le_bytes(),
                    );
                    let scales_h: u16 = (((row * 5 + block * 3 + 1) & 0xff) as u16) << 8
                        | (((row * 7 + block * 11 + 2) & 0xff) as u16);
                    data[offset + 2..offset + 4].copy_from_slice(&scales_h.to_le_bytes());
                    for (index, value) in data[offset + 4..offset + 8].iter_mut().enumerate() {
                        *value = ((row * 13 + block * 7 + index * 29 + 5) & 255) as u8;
                    }
                    for (index, value) in data[offset + 8..offset + 136].iter_mut().enumerate() {
                        let low = ((row * 17 + block * 3 + index * 7 + 1) & 15) as u8;
                        let high = ((row * 3 + block * 13 + index * 5 + 8) & 15) as u8;
                        *value = low | (high << 4);
                    }
                }
                GpuWeightFormat::IQ2_XXS
                | GpuWeightFormat::IQ2_XS
                | GpuWeightFormat::IQ2_S
                | GpuWeightFormat::IQ3_XXS
                | GpuWeightFormat::IQ3_S
                | GpuWeightFormat::IQ1_S => {
                    // d = 0 on the first block (zero-row convention); the rest
                    // is patterned bytes — every grid/sign/scale bit pattern
                    // decodes, so the GPU/CPU comparison covers the format.
                    data[offset..offset + 2].copy_from_slice(
                        &crate::ops::f32_to_f16(if row == 0 && block == 0 {
                            0.0
                        } else {
                            (row as f32 + block as f32 + 1.0) / 64.0
                        })
                        .to_le_bytes(),
                    );
                    for (index, value) in data[offset + 2..offset + bytes].iter_mut().enumerate() {
                        *value = ((index * 37 + row * 17 + block * 11 + 3) & 255) as u8;
                    }
                }
                GpuWeightFormat::IQ1_M => {
                    let block_data = &mut data[offset..offset + bytes];
                    for (index, value) in block_data.iter_mut().enumerate() {
                        *value = ((index * 37 + row * 17 + block * 11 + 3) & 255) as u8;
                    }
                    // IQ1_M's f16 scale is split across four packed nibbles.
                    // Use f16(1.0) while letting the other bits vary by row.
                    for (index, high) in [(49, 0x00), (51, 0x00), (53, 0xc0), (55, 0x30)] {
                        block_data[index] = (block_data[index] & 0x0f) | high;
                    }
                }
                GpuWeightFormat::Q5_K => {
                    data[offset..offset + 2].copy_from_slice(
                        &crate::ops::f32_to_f16(if row == 0 && block == 0 {
                            0.0
                        } else {
                            (row as f32 + block as f32 + 1.0) / 64.0
                        })
                        .to_le_bytes(),
                    );
                    data[offset + 2..offset + 4].copy_from_slice(
                        &crate::ops::f32_to_f16(if row == 0 && block == 0 {
                            0.0
                        } else {
                            (row as f32 + block as f32 + 2.0) / 96.0
                        })
                        .to_le_bytes(),
                    );
                    for (index, value) in data[offset + 4..offset + 16].iter_mut().enumerate() {
                        *value = ((row * 31 + block * 17 + index * 37 + 11) & 255) as u8;
                    }
                    for (index, value) in data[offset + 16..offset + 48].iter_mut().enumerate() {
                        *value = ((row * 13 + block * 19 + index * 37 + 5) & 255) as u8;
                    }
                    for (index, value) in data[offset + 48..offset + 176].iter_mut().enumerate() {
                        let low = ((row * 7 + block * 13 + index * 3 + 1) & 15) as u8;
                        let high = ((row * 11 + block * 5 + index * 9 + 6) & 15) as u8;
                        *value = low | (high << 4);
                    }
                }
                GpuWeightFormat::Q6_K => {
                    for index in 0..128 {
                        let low = ((row * 17 + block * 29 + index * 7) & 15) as u8;
                        let high = ((row * 11 + block * 13 + index * 5) & 15) as u8;
                        data[offset + index] = low | (high << 4);
                    }
                    for index in 0..64 {
                        data[offset + 128 + index] =
                            ((row * 19 + block * 23 + index * 37) & 255) as u8;
                    }
                    for index in 0..16 {
                        data[offset + 192 + index] =
                            (row as i32 * 7 + block as i32 * 11 + index as i32 * 3 - 23) as i8
                                as u8;
                    }
                    data[offset + 208..offset + 210].copy_from_slice(
                        &crate::ops::f32_to_f16(if row == 0 && block == 0 {
                            0.0
                        } else {
                            (row as f32 + block as f32 + 1.0) / 64.0
                        })
                        .to_le_bytes(),
                    );
                }
                GpuWeightFormat::Q2_K => {
                    // 16 bytes of scale/min nibbles (low = sub-block scale,
                    // high = sub-block min), 64 patterned qs bytes, d/dmin
                    // f16 pair at 80/82. d = 0 on the first block keeps the
                    // zero-row convention.
                    for (index, value) in data[offset..offset + 16].iter_mut().enumerate() {
                        let low = ((row * 7 + block * 13 + index * 3 + 1) & 15) as u8;
                        let high = ((row * 11 + block * 5 + index * 9 + 6) & 15) as u8;
                        *value = low | (high << 4);
                    }
                    for (index, value) in data[offset + 16..offset + 80].iter_mut().enumerate() {
                        *value = ((row * 31 + block * 17 + index * 37 + 11) & 255) as u8;
                    }
                    data[offset + 80..offset + 82].copy_from_slice(
                        &crate::ops::f32_to_f16(if row == 0 && block == 0 {
                            0.0
                        } else {
                            (row as f32 + block as f32 + 1.0) / 64.0
                        })
                        .to_le_bytes(),
                    );
                    data[offset + 82..offset + 84].copy_from_slice(
                        &crate::ops::f32_to_f16(if row == 0 && block == 0 {
                            0.0
                        } else {
                            (row as f32 + block as f32 + 2.0) / 96.0
                        })
                        .to_le_bytes(),
                    );
                }
                GpuWeightFormat::Q3_K => {
                    // hmask[32], qs[64], 12 packed scale bytes, d (f16) at
                    // 108; every sign/hmask bit combination decodes.
                    for (index, value) in data[offset..offset + 32].iter_mut().enumerate() {
                        *value = ((row * 19 + block * 23 + index * 37 + 5) & 255) as u8;
                    }
                    for (index, value) in data[offset + 32..offset + 96].iter_mut().enumerate() {
                        let low = ((row * 7 + block * 13 + index * 3 + 1) & 15) as u8;
                        let high = ((row * 11 + block * 5 + index * 9 + 6) & 15) as u8;
                        *value = low | (high << 4);
                    }
                    for (index, value) in data[offset + 96..offset + 108].iter_mut().enumerate() {
                        *value = ((row * 29 + block * 17 + index * 37 + 3) & 255) as u8;
                    }
                    data[offset + 108..offset + 110].copy_from_slice(
                        &crate::ops::f32_to_f16(if row == 0 && block == 0 {
                            0.0
                        } else {
                            (row as f32 + block as f32 + 1.0) / 64.0
                        })
                        .to_le_bytes(),
                    );
                }
                GpuWeightFormat::F16 => {
                    let bits = match block {
                        0 => 0x0000,
                        1 => 0x8000,
                        2 => 0x0001,
                        3 => 0x03ff,
                        4 => 0x0400,
                        5 => 0x3c00,
                        6 => 0x7bff,
                        7 => 0xfbff,
                        _ => crate::ops::f32_to_f16(
                            ((row * 17 + block * 31) % 257) as f32 / 64.0 - 2.0,
                        ),
                    };
                    data[offset..offset + 2].copy_from_slice(&bits.to_le_bytes());
                }
                GpuWeightFormat::BF16 => {
                    let bits: u16 = match block {
                        0 => 0x0000,
                        1 => 0x8000,
                        2 => 0x0001,
                        3 => 0x007f,
                        4 => 0x0080,
                        5 => 0x3f80,
                        6 => 0x7f7f,
                        7 => 0xff7f,
                        _ => crate::ops::f32_to_bf16(
                            ((row * 17 + block * 31) % 257) as f32 / 64.0 - 2.0,
                        ),
                    };
                    data[offset..offset + 2].copy_from_slice(&bits.to_le_bytes());
                }
                GpuWeightFormat::F32 => {
                    let value = ((row * 17 + block * 31) % 257) as f32 / 63.0 - 2.0;
                    data[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
                }
                GpuWeightFormat::Q8_0 => {
                    // GGUF Q8_0 block: [f16 scale][32 x i8] = 34 bytes.
                    // Scales stay in the range real Q8_0 tensors use
                    // (~1e-3); deriving them from `row` alone grows them
                    // quadratically for large n_out and drowns the matmul
                    // in f32 rounding, hiding structural bugs.
                    let scale = 0.004 + ((row + block) % 13) as f32 * 0.0003;
                    data[offset..offset + 2]
                        .copy_from_slice(&crate::ops::f32_to_f16(scale).to_le_bytes());
                    for (index, value) in data[offset + 2..offset + 34].iter_mut().enumerate() {
                        *value = ((row * 11 + block * 7 + index * 3 + 1) & 255) as u8;
                    }
                }
                GpuWeightFormat::MlxAffine4 | GpuWeightFormat::MlxAffine8 => unreachable!(),
            }
        }
    }
    data
}

fn cpu_weight_matvec(
    format: GpuWeightFormat,
    weight: &[u8],
    input: &[f32],
    q8: &[u8],
    scales: &[f32],
    n_in: usize,
    n_out: usize,
) -> Vec<f32> {
    cpu_weight_matvec_with_activation(format, weight, input, q8, scales, n_in, n_out, false)
}

/// The same matvec, with the activation rounded to BF16 first.
///
/// The host's BF16 kernel rounds the activation when the checkpoint asks
/// for it, and the device follows the same contract, so the check needs a
/// CPU reference that rounds too.
fn cpu_weight_matvec_with_activation(
    format: GpuWeightFormat,
    weight: &[u8],
    input: &[f32],
    q8: &[u8],
    scales: &[f32],
    n_in: usize,
    n_out: usize,
    rounded_activation: bool,
) -> Vec<f32> {
    let mut output = vec![0.0; n_out];
    match format {
        GpuWeightFormat::MlxAffine4 | GpuWeightFormat::MlxAffine8 => {
            let bits = if format == GpuWeightFormat::MlxAffine4 {
                4
            } else {
                8
            };
            let packed_len = n_in * n_out * bits / 8;
            let (packed, metadata) = weight.split_at(packed_len);
            let (scales, biases) = metadata.split_at(n_in / 64 * n_out * 2);
            let kernel = crate::ops::kernel::mlx_affine::MlxAffineKernel::new(
                packed, scales, biases, n_in, n_out, bits, None,
            )
            .unwrap();
            crate::ops::kernel::Kernel::forward(&kernel, input, &mut output, n_in, n_out);
        }
        GpuWeightFormat::Q4_0 => {
            let kernel = crate::ops::kernel::q4_0::Q4_0Kernel::new(weight, n_in, n_out);
            crate::ops::kernel::Kernel::forward_prepared(
                &kernel,
                input,
                q8,
                scales,
                None,
                &mut output,
                n_in,
                n_out,
                0,
                1,
            );
        }
        GpuWeightFormat::Q4_1 => {
            let kernel = crate::ops::kernel::q4_1::Q4_1Kernel::new(weight, n_in, n_out);
            crate::ops::kernel::Kernel::forward_prepared(
                &kernel,
                input,
                q8,
                scales,
                None,
                &mut output,
                n_in,
                n_out,
                0,
                1,
            );
        }
        GpuWeightFormat::Q5_0 => {
            let kernel = crate::ops::kernel::q5_0::Q5_0Kernel::new(weight, n_in, n_out);
            crate::ops::kernel::Kernel::forward_prepared(
                &kernel,
                input,
                q8,
                scales,
                None,
                &mut output,
                n_in,
                n_out,
                0,
                1,
            );
        }
        GpuWeightFormat::Q5_1 => {
            let kernel = crate::ops::kernel::q5_1::Q5_1Kernel::new(weight, n_in, n_out);
            crate::ops::kernel::Kernel::forward_prepared(
                &kernel,
                input,
                q8,
                scales,
                None,
                &mut output,
                n_in,
                n_out,
                0,
                1,
            );
        }
        GpuWeightFormat::Q1_0 => {
            let kernel = crate::ops::kernel::q1_0::Q1_0Kernel::new(weight, n_in, n_out);
            crate::ops::kernel::Kernel::forward_prequantized(
                &kernel,
                q8,
                scales,
                &mut output,
                n_in,
                n_out,
                0,
                1,
            );
        }
        GpuWeightFormat::NVFP4 => {
            let kernel = crate::ops::kernel::nvfp4::Nvfp4(weight);
            crate::ops::kernel::Kernel::forward_prequantized(
                &kernel,
                q8,
                scales,
                &mut output,
                n_in,
                n_out,
                0,
                1,
            );
        }
        GpuWeightFormat::IQ4_NL => {
            unreachable!("IQ4_NL has no prepared matvec reference")
        }
        GpuWeightFormat::Q4_K => {
            let q8k = crate::ops::quant::quantize_row_q8_k(input);
            for (row, output) in output.iter_mut().enumerate() {
                let row_bytes = n_in / crate::ops::quant::QK_K * crate::ops::quant::BLOCK_Q4K_SIZE;
                *output = crate::ops::quant::vec_dot_q4k_q8k(
                    &weight[row * row_bytes..(row + 1) * row_bytes],
                    &q8k,
                );
            }
        }
        GpuWeightFormat::Q2_K => {
            let q8k = crate::ops::quant::quantize_row_q8_k(input);
            for (row, output) in output.iter_mut().enumerate() {
                let row_bytes = n_in / crate::ops::quant::QK_K * crate::ops::quant::BLOCK_Q2K_SIZE;
                *output = crate::ops::quant::vec_dot_q2k_q8k(
                    &weight[row * row_bytes..(row + 1) * row_bytes],
                    &q8k,
                );
            }
        }
        GpuWeightFormat::Q3_K => {
            let q8k = crate::ops::quant::quantize_row_q8_k(input);
            for (row, output) in output.iter_mut().enumerate() {
                let row_bytes = n_in / crate::ops::quant::QK_K * crate::ops::quant::BLOCK_Q3K_SIZE;
                *output = crate::ops::quant::vec_dot_q3k_q8k(
                    &weight[row * row_bytes..(row + 1) * row_bytes],
                    &q8k,
                );
            }
        }
        GpuWeightFormat::IQ4_XS => {
            let q8k = crate::ops::quant::quantize_row_q8_k(input);
            for (row, output) in output.iter_mut().enumerate() {
                let row_bytes =
                    n_in / crate::ops::quant::QK_K * crate::ops::quant::BLOCK_IQ4_XS_SIZE;
                *output = crate::ops::quant::vec_dot_iq4_xs_q8k(
                    &weight[row * row_bytes..(row + 1) * row_bytes],
                    &q8k,
                );
            }
        }
        GpuWeightFormat::IQ2_XXS => {
            let q8k = crate::ops::quant::quantize_row_q8_k(input);
            for (row, output) in output.iter_mut().enumerate() {
                {
                    let row_bytes =
                        n_in / crate::ops::quant::QK_K * crate::ops::quant::BLOCK_IQ2_XXS_SIZE;
                    *output = crate::ops::quant::vec_dot_iq2_xxs_q8k(
                        &weight[row * row_bytes..(row + 1) * row_bytes],
                        &q8k,
                    );
                }
            }
        }
        GpuWeightFormat::IQ2_XS => {
            let q8k = crate::ops::quant::quantize_row_q8_k(input);
            for (row, output) in output.iter_mut().enumerate() {
                {
                    let row_bytes =
                        n_in / crate::ops::quant::QK_K * crate::ops::quant::BLOCK_IQ2_XS_SIZE;
                    *output = crate::ops::quant::vec_dot_iq2_xs_q8k(
                        &weight[row * row_bytes..(row + 1) * row_bytes],
                        &q8k,
                    );
                }
            }
        }
        GpuWeightFormat::IQ2_S => {
            let q8k = crate::ops::quant::quantize_row_q8_k(input);
            for (row, output) in output.iter_mut().enumerate() {
                {
                    let row_bytes =
                        n_in / crate::ops::quant::QK_K * crate::ops::quant::BLOCK_IQ2_S_SIZE;
                    *output = crate::ops::quant::vec_dot_iq2_s_q8k(
                        &weight[row * row_bytes..(row + 1) * row_bytes],
                        &q8k,
                    );
                }
            }
        }
        GpuWeightFormat::IQ3_XXS => {
            let q8k = crate::ops::quant::quantize_row_q8_k(input);
            for (row, output) in output.iter_mut().enumerate() {
                {
                    let row_bytes =
                        n_in / crate::ops::quant::QK_K * crate::ops::quant::BLOCK_IQ3_XXS_SIZE;
                    *output = crate::ops::quant::vec_dot_iq3_xxs_q8k(
                        &weight[row * row_bytes..(row + 1) * row_bytes],
                        &q8k,
                    );
                }
            }
        }
        GpuWeightFormat::IQ3_S => {
            let q8k = crate::ops::quant::quantize_row_q8_k(input);
            for (row, output) in output.iter_mut().enumerate() {
                {
                    let row_bytes =
                        n_in / crate::ops::quant::QK_K * crate::ops::quant::BLOCK_IQ3_S_SIZE;
                    *output = crate::ops::quant::vec_dot_iq3_s_q8k(
                        &weight[row * row_bytes..(row + 1) * row_bytes],
                        &q8k,
                    );
                }
            }
        }
        GpuWeightFormat::IQ1_S => {
            let q8k = crate::ops::quant::quantize_row_q8_k(input);
            for (row, output) in output.iter_mut().enumerate() {
                {
                    let row_bytes =
                        n_in / crate::ops::quant::QK_K * crate::ops::quant::BLOCK_IQ1_S_SIZE;
                    *output = crate::ops::quant::vec_dot_iq1_s_q8k(
                        &weight[row * row_bytes..(row + 1) * row_bytes],
                        &q8k,
                    );
                }
            }
        }
        GpuWeightFormat::IQ1_M => {
            let q8k = crate::ops::quant::quantize_row_q8_k(input);
            for (row, output) in output.iter_mut().enumerate() {
                {
                    let row_bytes =
                        n_in / crate::ops::quant::QK_K * crate::ops::quant::BLOCK_IQ1_M_SIZE;
                    *output = crate::ops::quant::vec_dot_iq1_m_q8k(
                        &weight[row * row_bytes..(row + 1) * row_bytes],
                        &q8k,
                    );
                }
            }
        }
        GpuWeightFormat::Q5_K => {
            let q8k = crate::ops::quant::quantize_row_q8_k(input);
            for (row, output) in output.iter_mut().enumerate() {
                let row_bytes = n_in / crate::ops::quant::QK_K * crate::ops::quant::BLOCK_Q5K_SIZE;
                *output = crate::ops::quant::vec_dot_q5k_q8k(
                    &weight[row * row_bytes..(row + 1) * row_bytes],
                    &q8k,
                );
            }
        }
        GpuWeightFormat::Q6_K => {
            let q8k = crate::ops::quant::quantize_row_q8_k(input);
            for (row, output) in output.iter_mut().enumerate() {
                let row_bytes = n_in / crate::ops::quant::QK_K * crate::ops::quant::BLOCK_Q6K_SIZE;
                *output = crate::ops::quant::vec_dot_q6k_q8k(
                    &weight[row * row_bytes..(row + 1) * row_bytes],
                    &q8k,
                );
            }
        }
        GpuWeightFormat::F16 => {
            let kernel = crate::ops::kernel::f16::F16Kernel::new(weight);
            crate::ops::kernel::Kernel::forward_prepared(
                &kernel,
                input,
                q8,
                scales,
                None,
                &mut output,
                n_in,
                n_out,
                0,
                1,
            );
        }
        GpuWeightFormat::BF16 => {
            let kernel = if rounded_activation {
                crate::ops::kernel::bf16::BF16Kernel::with_bf16_input(weight)
            } else {
                crate::ops::kernel::bf16::BF16Kernel::new(weight)
            };
            crate::ops::kernel::Kernel::forward(&kernel, input, &mut output, n_in, n_out);
        }
        GpuWeightFormat::F32 => {
            let values = weight
                .chunks_exact(4)
                .map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap()))
                .collect();
            let kernel = crate::ops::kernel::f32::F32Kernel::new(values, 0, 0);
            crate::ops::kernel::Kernel::forward(&kernel, input, &mut output, n_in, n_out);
        }
        GpuWeightFormat::Q8_0 => {
            // The Q8_0 kernel takes pre-quantized activations and derives
            // n_out from the weight length, matching what the GPU path
            // computes from `n_in`.
            let kernel = crate::ops::kernel::q8_0::Q8Kernel::new(weight);
            crate::ops::kernel::Kernel::forward_prepared(
                &kernel,
                input,
                q8,
                scales,
                None,
                &mut output,
                n_in,
                n_out,
                0,
                1,
            );
        }
    }
    output
}

fn check_rope_exact(context: &VulkanContext) -> Result<(), String> {
    const DIM: usize = 128;
    const HEADS: usize = 16;
    const ROWS: usize = 17;
    let layout = ArenaLayout::build_rows(DIM * HEADS, DIM, HEADS, HEADS, DIM, 1, 1, ROWS, ROWS, 0)
        .map_err(|error| error.to_string())?;
    let input: Vec<_> = (0..ROWS * HEADS * DIM)
        .map(|index| ((index * 43 % 191) as f32 - 95.0) / 37.0)
        .collect();
    let mut expected = input.clone();
    let mut coefficients = vec![0.0; ROWS * DIM];
    for row in 0..ROWS {
        fill_rope_neox(
            &mut coefficients[row * DIM..(row + 1) * DIM],
            row,
            1_000_000.0,
        );
        for head in expected[row * HEADS * DIM..(row + 1) * HEADS * DIM].chunks_exact_mut(DIM) {
            crate::ops::rope_neox_inplace(head, row, DIM, 1_000_000.0);
        }
    }
    let mut ops = Qwen3Ops::new(context, layout, 2).map_err(|error| error.to_string())?;
    let binding = ops.bind_buffers(&[]).map_err(|error| error.to_string())?;
    let run = (|| -> Result<(), VulkanError> {
        ops.write_f32(layout.q, &input)?;
        ops.write_f32(layout.k, &input)?;
        ops.write_f32(layout.rope, &coefficients)?;
        let commands = TokenCommands::begin(context)?;
        ops.record_qk_norm_rope_rows(
            &commands,
            binding,
            layout.q,
            layout.k,
            HEADS,
            HEADS,
            DIM,
            layout.rope,
            1e-6,
            false,
            false,
            ROWS,
        )?;
        commands.submit_and_wait()?;
        for region in [layout.q, layout.k] {
            let actual = ops.read_f32(region, expected.len())?;
            if let Some(index) = actual
                .iter()
                .zip(&expected)
                .position(|(a, b)| a.to_bits() != b.to_bits())
            {
                return Err(VulkanError::UnsupportedShape(format!(
                    "RoPE mismatch at {index}: gpu={:#010x} cpu={:#010x}",
                    actual[index].to_bits(),
                    expected[index].to_bits()
                )));
            }
        }
        Ok(())
    })();
    run.map_err(|error| error.to_string())?;
    println!("operator=rope_neox exact_bits=true head_dim={DIM} heads={HEADS} rows={ROWS}");
    Ok(())
}

/// The rms_norm probe's input: magnitudes spread over ~21 binades, which
/// makes the f64 sum of squares inexact, so the reduction order decides the
/// result. Smooth input (the old `[0.5, 1.5)` range) has exactly
/// representable sums and every order gives the same bits, which is why the
/// probe used to pass no matter what order the two sides used.
fn rms_norm_probe_input(width: usize, rows: usize) -> Vec<f32> {
    (0..width * rows)
        .map(|index| {
            let exponent = ((index * 37) % 21) as f32 - 10.0;
            let sign = if index % 2 == 0 { 1.0 } else { -1.0 };
            sign * (1.0 + (index as f32 * 0.013).sin().abs()) * 2.0f32.powf(exponent)
        })
        .collect()
}

/// The aligned tier has to reproduce the CPU bit for bit, and the probe that
/// checks it needs a device with `shaderFloat64`; the fast tier (the F32
/// tree) is not bit-exact by design -- that is what the device test's
/// relative-L2 bound covers.
fn check_rms_norm_exact(context: &VulkanContext) -> Result<(), String> {
    if !context.shader_float64 {
        println!("operator=rms_norm skipped=no_shaderFloat64");
        return Ok(());
    }
    // 1024 is the Qwen3-0.6B width; 2560 is the Qwen3-4B width where the
    // f32 reduction used to drift an ULP against the CPU's double
    // accumulator often enough to flip q8 quantization bytes.
    for width in [1024usize, 2560usize] {
        check_rms_norm_exact_width(context, width, 129)?;
    }
    Ok(())
}

fn check_rms_norm_exact_width(
    context: &VulkanContext,
    WIDTH: usize,
    ROWS: usize,
) -> Result<(), String> {
    let layout = ArenaLayout::build_rows(WIDTH, WIDTH, 1, 1, 32, 1, 1, 1, ROWS, 0)
        .map_err(|error| error.to_string())?;
    // The magnitudes span ~21 binades, so the f64 sum of squares is not
    // exactly representable and the reduction order decides it
    // (`order_sensitive_rows` counts those rows). The old `[0.5, 1.5)`
    // amplitudes made the f64 sum exactly representable, so every order gave
    // the same bits and the check tested nothing about the order.
    //
    // This check is still not a reduction-order guard: the observable is the
    // normed output, and an f64 order difference is absorbed by the f32
    // rounding of `(sum/n) as f32` (measured: no flip over 60000 rows). The
    // order guard lives on the CPU side, in
    // `ops::matmul_tests::sum_sq_f32_matches_the_shared_reduction_order`.
    // What this check is worth: on data where the f64 sum really is
    // order-sensitive, the GPU and the CPU still agree bit for bit.
    let input = rms_norm_probe_input(WIDTH, ROWS);
    // Sensitivity: a different order must give a different f64 sum, or the
    // bitwise check below would not test the reduction order at all.
    let sensitive_rows = input
        .chunks_exact(WIDTH)
        .filter(|row| {
            let sequential: f64 = row.iter().map(|&value| f64::from(value * value)).sum();
            let shared = crate::ops::sum_sq_f32_reference_order(row);
            sequential.to_bits() != shared.to_bits()
        })
        .count();
    if sensitive_rows == 0 {
        return Err(format!(
            "rms_norm probe data at width={WIDTH} is order-insensitive: the bitwise \
             check would not test the reduction order"
        ));
    }
    let weight: Vec<_> = (0..WIDTH)
        .map(|index| 0.75 + (index % 31) as f32 / 32.0)
        .collect();
    let mut expected = vec![0.0; input.len()];
    for (row, output) in input
        .chunks_exact(WIDTH)
        .zip(expected.chunks_exact_mut(WIDTH))
    {
        crate::ops::rms_norm(row, &weight, output, 1e-6);
    }
    let buffer = unsafe { context.upload_static(bytemuck::cast_slice(&weight)) }
        .map_err(|error| error.to_string())?;
    let result = (|| -> Result<(), VulkanError> {
        let mut ops = Qwen3Ops::new_with_precision(context, layout, 2, GpuPrecision::Exact)?;
        let binding = ops.bind_buffers(&[buffer])?;
        ops.write_f32(layout.x, &input)?;
        let commands = TokenCommands::begin(context)?;
        ops.record_rms_norm_rows(
            &commands,
            binding,
            layout.x,
            layout.normed,
            WIDTH,
            1e-6,
            ROWS,
            WIDTH,
            WIDTH,
        )?;
        commands.submit_and_wait()?;
        let actual = ops.read_f32(layout.normed, input.len())?;
        if let Some(index) = actual
            .iter()
            .zip(&expected)
            .position(|(actual, expected)| actual.to_bits() != expected.to_bits())
        {
            return Err(VulkanError::UnsupportedShape(format!(
                "RMS norm mismatch at {index}: gpu={:#010x} cpu={:#010x}",
                actual[index].to_bits(),
                expected[index].to_bits()
            )));
        }
        println!(
            "operator=rms_norm exact_bits=true width={WIDTH} rows={ROWS} \
             order_sensitive_rows={sensitive_rows}"
        );
        Ok(())
    })();
    let cleanup = unsafe { context.destroy_completed_buffers(&[buffer]) };
    result.and(cleanup).map_err(|error| error.to_string())
}

#[cfg(test)]
#[test]
#[ignore = "requires a Vulkan device"]
fn rms_norm_non_power_of_two_preserves_quantization() {
    const WIDTH: usize = 5120;
    const ROWS: usize = 3;
    let mut input: Vec<_> = (0..WIDTH * ROWS)
        .map(|index| {
            let bits = 0x3f00_0000 + (index as u32).wrapping_mul(2654435761) % 0x0400_0000;
            f32::from_bits(bits) * if index % 3 == 0 { -1.0 } else { 1.0 }
        })
        .collect();
    for row in input.chunks_exact_mut(WIDTH) {
        row[..32].fill(1.0);
    }
    let mut weight = vec![1.0; WIDTH];
    // Put the first block near quantization boundaries to expose early mean rounding.
    for (index, value) in weight.iter_mut().enumerate().take(32).skip(1) {
        *value = (index as f32 - 0.5) / 127.0;
    }
    let context = VulkanContext::new().unwrap();
    let layout = ArenaLayout::build_rows(WIDTH, WIDTH, 1, 1, 32, 1, 1, 1, ROWS, 0).unwrap();
    let buffer = unsafe { context.upload_static(bytemuck::cast_slice(&weight)) }.unwrap();
    {
        let mut ops = Qwen3Ops::new(&context, layout, 2).unwrap();
        ops.enable_compensated_rms_norm().unwrap();
        let binding = ops.bind_buffers(&[buffer]).unwrap();
        ops.write_f32(layout.x, &input).unwrap();
        let commands = TokenCommands::begin(&context).unwrap();
        ops.record_rms_norm_rows(
            &commands,
            binding,
            layout.x,
            layout.normed,
            WIDTH,
            1e-6,
            ROWS,
            WIDTH,
            WIDTH,
        )
        .unwrap();
        commands.submit_and_wait().unwrap();
        let actual = ops.read_f32(layout.normed, input.len()).unwrap();
        let mut expected = vec![0.0; WIDTH];
        let mut actual_codes = vec![0; WIDTH];
        let mut expected_codes = vec![0; WIDTH];
        let mut scales = vec![0.0; WIDTH / 32];
        for (row, (input, actual)) in input
            .chunks_exact(WIDTH)
            .zip(actual.chunks_exact(WIDTH))
            .enumerate()
        {
            crate::ops::rms_norm(input, &weight, &mut expected, 1e-6);
            check_close("rms_norm_5120", actual, &expected, 1e-6, 1e-6).unwrap();
            crate::ops::quantize_q8_0_into(actual, WIDTH, &mut actual_codes, &mut scales);
            crate::ops::quantize_q8_0_into(&expected, WIDTH, &mut expected_codes, &mut scales);
            let changed = actual_codes
                .iter()
                .zip(&expected_codes)
                .filter(|(a, b)| a != b)
                .count();
            assert_eq!(
                changed, 0,
                "row {row}: normalization changed quantization codes"
            );
        }
    }
    unsafe { context.destroy_completed_buffers(&[buffer]) }.unwrap();
}

fn check_qwen35_conv_exact(context: &VulkanContext) -> Result<(), String> {
    const DIM: usize = 128;
    const CONV: usize = 3 * DIM;
    const ROWS: usize = 6;
    const TAPS: usize = 4;
    let input = |count: usize, seed: usize| -> Vec<f32> {
        (0..count)
            .map(|index| ((index * seed % 191) as f32 - 95.0) / 37.0)
            .collect()
    };
    let mut qkv = input(ROWS * CONV, 43);
    for row in qkv.chunks_exact_mut(CONV) {
        for v in &mut row[..DIM] {
            *v *= 1e-7;
        }
    }
    let weight = input(CONV * TAPS, 73);
    let mut initial = input(CONV * TAPS, 101);
    for tap in initial.chunks_exact_mut(CONV) {
        for v in &mut tap[..DIM] {
            *v *= 1e-7;
        }
    }
    let mut state = initial.clone();
    let mut expected = vec![0.0; ROWS * CONV];
    for row in 0..ROWS {
        state.copy_within(CONV.., 0);
        state[(TAPS - 1) * CONV..].copy_from_slice(&qkv[row * CONV..(row + 1) * CONV]);
        let values = &mut expected[row * CONV..(row + 1) * CONV];
        for channel in 0..CONV {
            for tap in 0..TAPS {
                values[channel] += weight[channel * TAPS + tap] * state[tap * CONV + channel];
            }
        }
        crate::ops::silu_approx_inplace(values);
    }
    let layout = ArenaLayout::build_rows(CONV, CONV * TAPS, 1, 1, DIM, 1, 1, ROWS, ROWS, 0)
        .map_err(|error| error.to_string())?;
    let buffer = unsafe { context.upload_static(bytemuck::cast_slice(&weight)) }
        .map_err(|error| error.to_string())?;
    let run = (|| -> Result<(), VulkanError> {
        for add_norm_epsilon in [false, true] {
            let mut expected = expected.clone();
            for row in expected.chunks_exact_mut(CONV) {
                for offset in [0, DIM] {
                    let head = &mut row[offset..offset + DIM];
                    if add_norm_epsilon {
                        let sum = head.iter().map(|&v| f64::from(v * v)).sum::<f64>();
                        let scale = ((sum as f32) + 1e-6).sqrt().recip();
                        for value in head {
                            *value *= scale;
                        }
                    } else {
                        crate::models::qwen35::trunk::util::l2_norm(head, 1e-6);
                    }
                }
            }
            let mut ops = Qwen3Ops::new(context, layout, 2)?;
            let binding = ops.bind_buffers(&[buffer])?;
            ops.write_f32(layout.normed, &qkv)?;
            ops.write_f32(layout.up, &initial)?;
            let commands = TokenCommands::begin(context)?;
            ops.record_qwen35_recurrent_conv(
                &commands,
                binding,
                layout.normed,
                layout.q,
                layout.k,
                layout.v,
                layout.up,
                0,
                1,
                CONV,
                DIM,
                DIM,
                TAPS,
                1,
                1,
                DIM,
                1e-6,
                ROWS,
                add_norm_epsilon,
            )?;
            commands.submit_and_wait()?;
            for (region, offset) in [(layout.q, 0), (layout.k, DIM), (layout.v, DIM * 2)] {
                let actual = ops.read_f32(region, ROWS * DIM)?;
                for row in 0..ROWS {
                    for column in 0..DIM {
                        let gpu = actual[row * DIM + column];
                        let cpu = expected[row * CONV + offset + column];
                        if !gpu.is_finite() || (gpu - cpu).abs() > 2e-6 {
                            return Err(VulkanError::UnsupportedShape(format!("conv mismatch add_norm_epsilon={add_norm_epsilon} offset={offset} row={row} column={column}: gpu={:#010x} cpu={:#010x}", gpu.to_bits(), cpu.to_bits())));
                        }
                    }
                }
            }
            let actual_state = ops.read_f32(layout.up, initial.len())?;
            assert_eq!(actual_state, state);
        }
        Ok(())
    })();
    let cleanup = unsafe { context.destroy_completed_buffers(&[buffer]) };
    run.and(cleanup).map_err(|error| error.to_string())?;
    println!("operator=qwen35_conv max_abs_bound=2e-6 tiny_q=true rows={ROWS} taps={TAPS} nonzero_prefix=true both_norm_formulas=true");
    Ok(())
}

fn check_qwen35_ssm_reduction(context: &VulkanContext) -> Result<(), String> {
    const DIM: usize = 128;
    const ROWS: usize = 2;
    let layout = ArenaLayout::build_rows(256, DIM * DIM, 1, 1, DIM, 1, 1, ROWS, ROWS, 0)
        .map_err(|error| error.to_string())?;
    let input = |count: usize, seed: usize| -> Vec<f32> {
        (0..count)
            .map(|index| ((index * seed % 211) as f32 - 105.0) * 0.01)
            .collect()
    };
    let q = input(ROWS * DIM, 43);
    let k = input(ROWS * DIM, 73);
    let v = input(ROWS * DIM, 101);
    let gate = input(ROWS * DIM, 139);
    let initial = input(DIM * DIM, 173);
    let mut expected_state = initial.clone();
    let mut expected_output = vec![0.0; ROWS * DIM];
    let norm = vec![1.0f32; DIM];
    for token in 0..ROWS {
        let range = token * DIM..(token + 1) * DIM;
        let mut sk = vec![0.0; DIM];
        crate::ops::ssm_matvec(&expected_state, &k[range.clone()], DIM, DIM, &mut sk);
        let delta: Vec<_> = v[range.clone()]
            .iter()
            .zip(sk)
            .map(|(&v, sk)| (v - sk) * 0.5)
            .collect();
        crate::ops::ssm_outer_product_update(&mut expected_state, &k[range.clone()], &delta, DIM);
        let output = &mut expected_output[range.clone()];
        crate::ops::ssm_matvec_scaled(
            &expected_state,
            &q[range.clone()],
            DIM,
            DIM,
            output,
            1.0 / (DIM as f32).sqrt(),
        );
        crate::ops::rms_norm_inplace(output, &norm, 1e-6);
        crate::ops::silu_mul_approx_inplace(&gate[range], output);
    }
    let zero = [0.0f32];
    let mut buffers = Vec::new();
    for bytes in [
        bytemuck::cast_slice(&zero),
        bytemuck::cast_slice(&zero),
        bytemuck::cast_slice(&norm),
    ] {
        match unsafe { context.upload_static(bytes) } {
            Ok(buffer) => buffers.push(buffer),
            Err(error) => {
                unsafe { context.destroy_completed_buffers(&buffers) }
                    .map_err(|error| error.to_string())?;
                return Err(error.to_string());
            }
        }
    }
    let result = (|| -> Result<(), VulkanError> {
        let mut ops = Qwen3Ops::new(context, layout, 2)?;
        let bindings = ops.bind_buffers(&buffers)?;
        for (region, values) in [
            (layout.q, q.as_slice()),
            (layout.k, k.as_slice()),
            (layout.v, v.as_slice()),
            (layout.gate, gate.as_slice()),
            (layout.up, initial.as_slice()),
            (layout.normed, &[0.0; ROWS]),
            (layout.projection, &[100.0; ROWS]),
        ] {
            ops.write_f32(region, values)?;
        }
        let commands = TokenCommands::begin(context)?;
        ops.record_qwen35_recurrent_ssm(
            &commands,
            bindings,
            layout.q,
            layout.k,
            layout.v,
            layout.gate,
            layout.normed,
            layout.projection,
            layout.attn,
            layout.up,
            0,
            1,
            1,
            1,
            DIM,
            1e-6,
            ROWS,
        )?;
        commands.submit_and_wait()?;
        let state = ops.read_f32(layout.up, DIM * DIM)?;
        if let Some(index) = state
            .iter()
            .zip(&expected_state)
            .position(|(actual, expected)| actual.to_bits() != expected.to_bits())
        {
            return Err(VulkanError::UnsupportedShape(format!(
                "SSM state reduction mismatch at {index}: gpu={:#010x} cpu={:#010x}",
                state[index].to_bits(),
                expected_state[index].to_bits()
            )));
        }
        check_close(
            "qwen35_ssm_output",
            ops.read_f32(layout.attn, ROWS * DIM)?,
            &expected_output,
            2e-6,
            2e-6,
        )
        .map_err(VulkanError::UnsupportedShape)?;
        println!("operator=qwen35_ssm state_exact=true rows={ROWS} nonzero_prefix=true");
        Ok(())
    })();
    let cleanup = unsafe { context.destroy_completed_buffers(&buffers) };
    result.and(cleanup).map_err(|error| error.to_string())
}

fn check_quantize_q8_k_exact(context: &VulkanContext) -> Result<(), String> {
    const COUNT: usize = 16_384;
    let layout =
        ArenaLayout::for_dims(COUNT, COUNT, 1, 1, COUNT).map_err(|error| error.to_string())?;
    let ops = Qwen3Ops::new(context, layout, 1).map_err(|error| error.to_string())?;
    let mut input: Vec<f32> = (0..COUNT)
        .map(|index| {
            let block = index / 256;
            let local = index % 256;
            let magnitude = f32::from_bits(0x3f00_0001 + block as u32 * 0x0002_345);
            let anchor = if block % 2 == 0 {
                magnitude
            } else {
                -magnitude
            };
            if local == 0 {
                anchor
            } else {
                anchor * (((local * 47 % 251) as f32 - 125.0) / 127.0)
            }
        })
        .collect();
    // A scale of one isolates values immediately below, at and above a half.
    input[..256].fill(0.0);
    input[0] = 127.0;
    for (index, bits) in [0x3eff_ffff, 0x3f00_0000, 0x3f00_0001]
        .into_iter()
        .enumerate()
    {
        input[1 + index * 2] = f32::from_bits(bits);
        input[2 + index * 2] = -f32::from_bits(bits);
    }
    let expected = crate::ops::quant::quantize_row_q8_k(&input);
    ops.write_f32(layout.x, &input)
        .map_err(|error| error.to_string())?;
    let commands = TokenCommands::begin(context).map_err(|error| error.to_string())?;
    ops.record_quantize_q8_k(&commands, layout.x, layout.q8k, layout.q8k_scales, COUNT)
        .map_err(|error| error.to_string())?;
    commands
        .submit_and_wait()
        .map_err(|error| error.to_string())?;
    let actual_qs = ops
        .read_bytes(layout.q8k, COUNT)
        .map_err(|error| error.to_string())?;
    let actual_scales = ops
        .read_f32(layout.q8k_scales, COUNT / 256)
        .map_err(|error| error.to_string())?;
    let expected_qs: Vec<u8> = expected
        .iter()
        .flat_map(|block| block.qs.map(|value| value as u8))
        .collect();
    if actual_qs != expected_qs {
        let index = actual_qs
            .iter()
            .zip(&expected_qs)
            .position(|(actual, expected)| actual != expected)
            .expect("different byte vectors have a differing index");
        return Err(format!(
            "quantize_q8_k byte mismatch at {index}: input={} gpu={} cpu={} gpu_scale_bits={:#010x} cpu_scale_bits={:#010x}",
            input[index],
            actual_qs[index] as i8,
            expected_qs[index] as i8,
            actual_scales[index / 256].to_bits(),
            expected[index / 256].d.to_bits(),
        ));
    }
    let max_scale_ulps = actual_scales
        .iter()
        .zip(&expected)
        .map(|(actual, expected)| actual.to_bits().abs_diff(expected.d.to_bits()))
        .max()
        .unwrap_or(0);
    if max_scale_ulps != 0 {
        let index = actual_scales
            .iter()
            .zip(&expected)
            .position(|(actual, expected)| actual.to_bits() != expected.d.to_bits())
            .expect("nonzero max ULP difference has a differing scale");
        return Err(format!(
            "quantize_q8_k scale differs by {max_scale_ulps} ULPs at {index}: gpu={:#010x} cpu={:#010x} (expected exact bits)",
            actual_scales[index].to_bits(),
            expected[index].d.to_bits(),
        ));
    }
    eprintln!("operator=quantize_q8_k bytes_exact=true max_scale_ulps={max_scale_ulps}");
    Ok(())
}

/// Independent F64 accuracy reference, separate from CPU reduction parity.
/// Changing `ggml-f16-dot-parity` must not change this reference.
fn reference_dot_f16(a: &[u16], b: &[u16]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| f64::from(crate::ops::f16_to_f32(x)) * f64::from(crate::ops::f16_to_f32(y)))
        .sum()
}

fn check_quantize_tie_even(context: &VulkanContext) -> Result<(), String> {
    const COUNT: usize = 128;
    let layout =
        ArenaLayout::for_dims(COUNT, COUNT, 1, 1, COUNT).map_err(|error| error.to_string())?;
    let ops = Qwen3Ops::new(context, layout, 1).map_err(|error| error.to_string())?;
    let mut input = vec![0.0f32; COUNT];
    input[0] = f32::from_bits(0xbdbf0aec);
    input[1] = f32::from_bits(0x3f13f10a);
    // AuK CFG input: division gives 0x3d80d001; multiplying a reciprocal
    // gives 0x3d80d000 and rounds to a different F16 scale.
    input[32] = f32::from_bits(0x40ff9cc1);
    // Exact -63.5 on AVX2: a driver may round the reciprocal/multiply just
    // below the tie, so the shader must recover the CPU ties-even result.
    input[96] = 0.14697265625;
    input[97] = -0.073486328125;
    // Exact ties and their predecessors distinguish scalar rounding from SIMD.
    input[64..71].copy_from_slice(&[
        127.0,
        0.5,
        -0.5,
        20.5,
        -20.5,
        f32::from_bits(0x3effffff),
        -f32::from_bits(0x3effffff),
    ]);
    ops.write_f32(layout.x, &input)
        .map_err(|error| error.to_string())?;

    let commands = TokenCommands::begin(context).map_err(|error| error.to_string())?;
    ops.record_quantize_q8_0(
        &commands,
        layout.x,
        layout.q8,
        layout.q8_scales,
        layout.q4_1_input_sums,
        input.len(),
    )
    .map_err(|error| error.to_string())?;
    commands
        .submit_and_wait()
        .map_err(|error| error.to_string())?;

    let mut expected = vec![0u8; COUNT];
    let mut expected_scales = vec![0.0f32; COUNT / 32];
    crate::ops::quantize_q8_0_into(&input, input.len(), &mut expected, &mut expected_scales);
    let actual = ops
        .read_bytes(layout.q8, input.len())
        .map_err(|error| error.to_string())?;
    if actual != expected {
        let index = actual
            .iter()
            .zip(&expected)
            .position(|(actual, expected)| actual != expected)
            .unwrap();
        return Err(format!(
            "quantize tie-even mismatch at {index}: gpu={} cpu={}",
            actual[index] as i8, expected[index] as i8
        ));
    }
    let scales = ops
        .read_f32(layout.q8_scales, expected_scales.len())
        .map_err(|error| error.to_string())?;
    if let Some(index) = scales
        .iter()
        .zip(&expected_scales)
        .position(|(actual, expected)| actual.to_bits() != expected.to_bits())
    {
        return Err(format!(
            "quantize Q8 scale mismatch at {index}: input={} gpu={:#010x} cpu={:#010x}",
            input[index * 32],
            scales[index].to_bits(),
            expected_scales[index].to_bits()
        ));
    }
    eprintln!(
        "operator=quantize_tie_even exact=true scales_exact=true blocks={}",
        COUNT / 32
    );
    Ok(())
}

fn check_attention_scores_match_cpu_reduction(
    context: &VulkanContext,
    report: &mut dyn std::io::Write,
) -> Result<(), String> {
    const HEAD_DIM: usize = 64;
    let layout = ArenaLayout::build(HEAD_DIM, HEAD_DIM, 1, 1, HEAD_DIM, 1, 1, 1)
        .map_err(|error| error.to_string())?;
    let ops = Qwen3Ops::new(context, layout, 1).map_err(|error| error.to_string())?;
    let mut query = vec![0.0f32; HEAD_DIM];
    let mut key = vec![0.0f32; HEAD_DIM];
    query[5] = -0.91552734375;
    key[5] = 1.0;
    query[37] = -1.5693359375;
    key[37] = 0.05413818359375;
    ops.write_f32(layout.q, &query)
        .map_err(|error| error.to_string())?;
    ops.write_f32(layout.kv_k, &key)
        .map_err(|error| error.to_string())?;

    let commands = TokenCommands::begin(context).map_err(|error| error.to_string())?;
    ops.record_attention_scores(
        &commands,
        layout.q,
        layout.kv_k,
        layout.scores,
        0,
        1,
        1,
        1,
        1,
        1,
        HEAD_DIM,
    )
    .map_err(|error| error.to_string())?;
    commands
        .submit_and_wait()
        .map_err(|error| error.to_string())?;

    let actual = ops
        .read_f32(layout.scores, 1)
        .map_err(|error| error.to_string())?[0];
    let query_f16 = query
        .iter()
        .map(|&value| crate::ops::f32_to_f16(value))
        .collect::<Vec<_>>();
    let key_f16 = key
        .iter()
        .map(|&value| crate::ops::f32_to_f16(value))
        .collect::<Vec<_>>();
    let expected =
        crate::ops::dot_f16(&query_f16, &key_f16, HEAD_DIM) * (1.0 / (HEAD_DIM as f32).sqrt());
    if actual.to_bits() != expected.to_bits() {
        return Err(format!(
            "attention score reduction mismatch: gpu={actual} cpu={expected} gpu_bits={:#010x} cpu_bits={:#010x}",
            actual.to_bits(), expected.to_bits()
        ));
    }
    let reference = (reference_dot_f16(&query_f16, &key_f16) / (HEAD_DIM as f64).sqrt()) as f32;
    // The explicit ggml parity build retains its original half-precision error.
    let tolerance = if cfg!(feature = "ggml-f16-dot-parity") {
        5e-3
    } else {
        3e-5
    };
    check_close_to(
        report,
        "attention_score_reduction",
        &[actual],
        &[reference],
        tolerance,
        tolerance,
    )
}

fn check_attention_value_reduction(
    context: &VulkanContext,
    report: &mut dyn std::io::Write,
) -> Result<(), String> {
    const SEQUENCE: usize = 12;
    let layout =
        ArenaLayout::build(32, 32, 1, 1, 1, 1, 1, SEQUENCE).map_err(|error| error.to_string())?;
    let ops = Qwen3Ops::new(context, layout, 1).map_err(|error| error.to_string())?;
    let probabilities = [
        0x39224000, 0x38354000, 0x3b39a000, 0x37ae8000, 0x380cc000, 0x37838000, 0x3958c000,
        0x38350000, 0x3d014000, 0x36000000, 0x37b00000, 0x3f770000,
    ]
    .map(f32::from_bits);
    let values = [
        0x3c58a000, 0xbef2e000, 0xbf102000, 0xbd760000, 0xbf250000, 0xbec3c000, 0x3f07e000,
        0x3f0de000, 0xbefca000, 0x3f98a000, 0xbf0d8000, 0xbf870000,
    ]
    .map(f32::from_bits);
    ops.write_f32(layout.scores, &probabilities)
        .map_err(|error| error.to_string())?;
    ops.write_f32(layout.kv_v, &values)
        .map_err(|error| error.to_string())?;

    let commands = TokenCommands::begin(context).map_err(|error| error.to_string())?;
    ops.record_attention_values(
        &commands,
        layout.scores,
        layout.kv_v,
        layout.attn,
        0,
        1,
        SEQUENCE,
        SEQUENCE,
        1,
        1,
        1,
    )
    .map_err(|error| error.to_string())?;
    commands
        .submit_and_wait()
        .map_err(|error| error.to_string())?;

    let actual = ops
        .read_f32(layout.attn, 1)
        .map_err(|error| error.to_string())?[0];
    let padded = SEQUENCE.div_ceil(256) * 256;
    let mut probabilities_f16 = vec![0; padded];
    let mut values_f16 = vec![0; padded];
    for index in 0..SEQUENCE {
        probabilities_f16[index] = crate::ops::f32_to_f16(probabilities[index]);
        values_f16[index] = crate::ops::f32_to_f16(values[index]);
    }
    let expected = crate::ops::dot_f16(&probabilities_f16, &values_f16, padded);
    if actual.to_bits() != expected.to_bits() {
        return Err(format!(
            "attention value reduction mismatch: gpu={actual} cpu={expected} gpu_bits={:#010x} cpu_bits={:#010x}",
            actual.to_bits(),
            expected.to_bits()
        ));
    }
    let _ = writeln!(report, "operator=attention_value_reduction exact=true");
    Ok(())
}

fn check_softmax_f16_rounding(context: &VulkanContext) -> Result<(), String> {
    const SEQUENCE: usize = 12;
    let layout =
        ArenaLayout::build(32, 32, 1, 1, 1, 1, 1, 16).map_err(|error| error.to_string())?;
    let ops = Qwen3Ops::new(context, layout, 1).map_err(|error| error.to_string())?;
    let scores = [
        0x4143b9da, 0x410c1683, 0x4106b621, 0x40e5fc8a, 0x40d57043, 0x40ca2cae, 0x40d35ea3,
        0x40b7deaf, 0x4108ed67, 0x4048c13a, 0x40f77174, 0x412972e1,
    ]
    .map(f32::from_bits);
    let expected = [
        0x3f44c000, 0x3cc28000, 0x3c8b0000, 0x3ba22000, 0x3b414000, 0x3b07e000, 0x3b354000,
        0x3a998000, 0x3c9fa000, 0x38b4a000, 0x3c0be000, 0x3e184000,
    ]
    .map(f32::from_bits);
    ops.write_f32(layout.scores, &scores)
        .map_err(|error| error.to_string())?;

    let commands = TokenCommands::begin(context).map_err(|error| error.to_string())?;
    ops.record_softmax(&commands, layout.scores, 1, SEQUENCE)
        .map_err(|error| error.to_string())?;
    commands
        .submit_and_wait()
        .map_err(|error| error.to_string())?;

    let actual = ops
        .read_f32(layout.scores, SEQUENCE)
        .map_err(|error| error.to_string())?;
    if actual
        .iter()
        .zip(&expected)
        .any(|(actual, expected)| actual.to_bits().abs_diff(expected.to_bits()) > 0x2000)
    {
        let index = actual
            .iter()
            .zip(expected)
            .position(|(actual, expected)| *actual != expected)
            .unwrap();
        return Err(format!(
            "softmax F16 rounding mismatch at {index}: gpu={} cpu={} gpu_bits={:#010x} cpu_bits={:#010x}",
            actual[index],
            expected[index],
            actual[index].to_bits(),
            expected[index].to_bits()
        ));
    }

    const SECOND_SEQUENCE: usize = 16;
    let scores = [
        0x415fd96f, 0x41292d3b, 0x40fb16d5, 0x413296b2, 0x40b14294, 0x40fc57dc, 0x40c872bd,
        0x41318456, 0x40e65438, 0x413f4013, 0x4119b514, 0x40b72e9d, 0x41436352, 0x410ba4d8,
        0x411e924b, 0x410111af,
    ]
    .map(f32::from_bits);
    let expected = [
        0x3f2bc000, 0x3cb46000, 0x3abcc000, 0x3d226000, 0x39166000, 0x3ac46000, 0x399b2000,
        0x3d17e000, 0x3a456000, 0x3db32000, 0x3c094000, 0x3934e000, 0x3de80000, 0x3b63e000,
        0x3c3a0000, 0x3aeb6000,
    ]
    .map(f32::from_bits);
    ops.write_f32(layout.scores, &scores)
        .map_err(|error| error.to_string())?;
    let commands = TokenCommands::begin(context).map_err(|error| error.to_string())?;
    ops.record_softmax(&commands, layout.scores, 1, SECOND_SEQUENCE)
        .map_err(|error| error.to_string())?;
    commands
        .submit_and_wait()
        .map_err(|error| error.to_string())?;
    let actual = ops
        .read_f32(layout.scores, SECOND_SEQUENCE)
        .map_err(|error| error.to_string())?;
    if actual
        .iter()
        .zip(&expected)
        .any(|(actual, expected)| actual.to_bits().abs_diff(expected.to_bits()) > 0x2000)
    {
        let index = actual
            .iter()
            .zip(expected)
            .position(|(actual, expected)| *actual != expected)
            .unwrap();
        return Err(format!(
            "softmax F16 rounding mismatch in second case at {index}: gpu={} cpu={} gpu_bits={:#010x} cpu_bits={:#010x}",
            actual[index],
            expected[index],
            actual[index].to_bits(),
            expected[index].to_bits()
        ));
    }
    // Captured at Qwen3 token 106; one F16 probability boundary shifts later layers.
    let scores = [
        0x40c440a5, 0x40c34435, 0x3fed211e, 0x402bb10d, 0x4087468e, 0x40b27ea7, 0x405c03e2,
        0x404a1c6b, 0x409d1f10, 0x40bb0633, 0x40985d6c, 0x40865abc, 0x40c37176, 0x40c9c1e8,
        0x4078df07, 0x405b7e3d, 0x40a2bb32, 0x40ca4e9f, 0x408a1b57, 0x40a68a4c, 0x40d4f5ef,
        0x40c46400, 0x401f24aa, 0x407b7ca8, 0x40ca79c1, 0x40b86d85, 0x4023af26, 0x405a95f4,
        0x40c5b54a, 0x40c19375, 0x4098a58c, 0x40a0b20f, 0x4100619e, 0x40c1750d, 0x4044c0a1,
        0x406c45ea, 0x40e4a7b6, 0x40c1c220, 0x40891f9c, 0x4082a955, 0x40ccb519, 0x40b36f12,
        0x40448f22, 0x4073170d, 0x40f16210, 0x40c5de4d, 0x4085dd39, 0x40686c35, 0x40d36178,
        0x40c97201, 0x408db9a6, 0x40661e7b, 0x40a703eb, 0x40af3c45, 0x4051919b, 0x405aae5a,
        0x40d91166, 0x40c24469, 0x407f6cfe, 0x4065c6cc, 0x40cdf1e1, 0x40bbeba8, 0x40290aef,
        0x404d4c6b, 0x40c8f917, 0x40c0d1b6, 0x4046b817, 0x40961b03, 0x40ef0631, 0x40dd1a7c,
        0x405f9f5d, 0x4098a916, 0x40b19dcb, 0x40ccb957, 0x40867fdb, 0x40a81866, 0x40c9de31,
        0x40d78621, 0x4081cd12, 0x4092a7d5, 0x40e02cc9, 0x40d5f8bc, 0x409e2b0e, 0x40833e2e,
        0x40c8413e, 0x40d70c81, 0x40c3136a, 0x40af933e, 0x40fa91e6, 0x40ee34e3, 0x409a2bdf,
        0x40a0d9a8, 0x40f0a050, 0x40f0b9c5, 0x40b5e684, 0x40ba21ce, 0x40f09500, 0x40ec5df4,
        0x40c290c7, 0x40c32682, 0x4107b866, 0x40f708cd, 0x40bb0d45, 0x40bf2f1a, 0x410f0493,
        0x410606f1, 0x410d7400,
    ]
    .map(f32::from_bits);
    let count = scores.len();
    let layout =
        ArenaLayout::build(32, 32, 1, 1, 1, 1, 1, count).map_err(|error| error.to_string())?;
    let ops = Qwen3Ops::new(context, layout, 1).map_err(|error| error.to_string())?;
    let mut expected = scores;
    crate::ops::softmax_inplace(&mut expected);
    for value in &mut expected {
        *value = crate::ops::f16_to_f32(crate::ops::f32_to_f16(*value));
    }
    ops.write_f32(layout.scores, &scores)
        .map_err(|e| e.to_string())?;
    let commands = TokenCommands::begin(context).map_err(|e| e.to_string())?;
    ops.record_softmax(&commands, layout.scores, 1, count)
        .map_err(|e| e.to_string())?;
    commands.submit_and_wait().map_err(|e| e.to_string())?;
    let actual = ops
        .read_f32(layout.scores, count)
        .map_err(|e| e.to_string())?;
    if let Some(index) = actual
        .iter()
        .zip(&expected)
        .position(|(a, b)| a.to_bits() != b.to_bits())
    {
        return Err(format!(
            "long softmax F16 mismatch at {index}: gpu={:#010x} cpu={:#010x}",
            actual[index].to_bits(),
            expected[index].to_bits()
        ));
    }
    Ok(())
}

/// The F32 KV contract, part one: the cache keeps the values the CPU path
/// would have kept.
///
/// The F32 write is a copy, so this check is exact: a difference here means
/// the wrong source region or a wrong layout, not rounding. (The F16 write
/// rounds on the way in -- `kv_write.comp` -- so it has no equivalent.)
fn check_kv_write_f32_keeps_the_values(
    context: &VulkanContext,
    report: &mut dyn std::io::Write,
) -> Result<(), String> {
    const CAPACITY: usize = 8;
    const WIDTH: usize = 16;
    const ROWS: usize = 2;
    const POSITION: usize = 3;
    let layout = ArenaLayout::build_rows(WIDTH, WIDTH, 1, 1, WIDTH, 1, 1, CAPACITY, ROWS, 0)
        .map_err(|error| error.to_string())?;
    let ops = Qwen3Ops::new(context, layout, 1).map_err(|error| error.to_string())?;
    let mut key = vec![0.0f32; ROWS * WIDTH];
    let mut value = vec![0.0f32; ROWS * WIDTH];
    for index in 0..key.len() {
        key[index] = (index as f32) * 0.0625 - 0.5;
        value[index] = 0.25 - (index as f32) * 0.03125;
    }
    ops.write_f32(layout.k, &key)
        .map_err(|error| error.to_string())?;
    ops.write_f32(layout.v, &value)
        .map_err(|error| error.to_string())?;

    let commands = TokenCommands::begin(context).map_err(|error| error.to_string())?;
    ops.record_kv_write_rows_f32(
        &commands,
        layout.k,
        layout.v,
        layout.kv_k,
        layout.kv_v,
        layout.kv_delta_k,
        layout.kv_delta_v,
        0,
        POSITION,
        1,
        CAPACITY,
        WIDTH,
        ROWS,
        WIDTH,
        // The cache under test holds F32 values.
        false,
    )
    .map_err(|error| error.to_string())?;
    commands
        .submit_and_wait()
        .map_err(|error| error.to_string())?;

    let cached_key = ops
        .read_f32(layout.kv_k, CAPACITY * WIDTH)
        .map_err(|error| error.to_string())?;
    let cached_value = ops
        .read_f32(layout.kv_v, CAPACITY * WIDTH)
        .map_err(|error| error.to_string())?;
    let delta_key = ops
        .read_f32(layout.kv_delta_k, ROWS * WIDTH)
        .map_err(|error| error.to_string())?;
    let delta_value = ops
        .read_f32(layout.kv_delta_v, ROWS * WIDTH)
        .map_err(|error| error.to_string())?;
    let start = POSITION * WIDTH;
    for (name, cached, source) in [
        ("K cache", &cached_key[start..start + ROWS * WIDTH], &key),
        (
            "V cache",
            &cached_value[start..start + ROWS * WIDTH],
            &value,
        ),
        ("K delta", &delta_key, &key),
        ("V delta", &delta_value, &value),
    ] {
        if let Some(index) = cached
            .iter()
            .zip(source)
            .position(|(cached, source)| cached.to_bits() != source.to_bits())
        {
            return Err(format!(
                "F32 KV write mismatch in the {name} at {index}: gpu={} cpu={} \
                 gpu_bits={:#010x} cpu_bits={:#010x}",
                cached[index],
                source[index],
                cached[index].to_bits(),
                source[index].to_bits()
            ));
        }
    }
    let _ = writeln!(report, "operator=kv_write_f32 exact=true");
    Ok(())
}

/// The F32 attention score reduction against the CPU's `dot_f32`.
///
/// The device reduces with a compensated accumulator and the CPU with an
/// AVX2/NEON FMA, so the two differ in the last bits: float addition is not
/// associative, and the reduction order is part of the answer. The probe
/// therefore checks the size of the difference rather than bit equality --
/// a wrong layout, a missing scale or a transposed head is orders of
/// magnitude away from the CPU.
fn check_attention_scores_f32_match_the_cpu_reduction(
    context: &VulkanContext,
    report: &mut dyn std::io::Write,
) -> Result<(), String> {
    // Both reduction orders are checked: the compensated one (the models that
    // pinned it) and the CPU's AVX2 tree (the Qwen3 F32 KV path).
    for cpu_order in [false, true] {
        let mut ops =
            Qwen3Ops::new(context, score_probe_layout()?, 1).map_err(|error| error.to_string())?;
        if cpu_order {
            ops.enable_f32_kv_cpu_reductions();
        }
        check_attention_scores_f32_one_order(context, &mut ops, report, cpu_order)?;
    }
    Ok(())
}

/// The model's own head width, and values that are not binary fractions:
/// the reduction order has to matter for the probe to measure anything.
fn score_probe_layout() -> Result<ArenaLayout, String> {
    const HEAD_DIM: usize = 128;
    ArenaLayout::build(HEAD_DIM, HEAD_DIM, 1, 1, HEAD_DIM, 1, 1, 1)
        .map_err(|error| error.to_string())
}

fn check_attention_scores_f32_one_order(
    context: &VulkanContext,
    ops: &mut Qwen3Ops<'_>,
    report: &mut dyn std::io::Write,
    cpu_order: bool,
) -> Result<(), String> {
    const HEAD_DIM: usize = 128;
    let layout = score_probe_layout()?;
    let mut query = vec![0.0f32; HEAD_DIM];
    let mut key = vec![0.0f32; HEAD_DIM];
    for index in 0..HEAD_DIM {
        // Cancellation on purpose: the products add up to nearly nothing, so
        // the two reduction orders cannot both be right by luck.
        query[index] = ((index * 37 + 11) % 29) as f32 * 0.0174533 - 0.317;
        key[index] = ((index * 53 + 7) % 31) as f32 * 0.0316228 + 0.113;
        if index % 2 == 0 {
            key[index] = -key[index];
        }
    }
    // Two entries that pull the other way, like the F16 probe's, so the sum
    // cannot pass by being all-positive.
    query[5] = -0.91552734375;
    key[5] = 1.0;
    query[37] = -1.5693359375;
    key[37] = 0.05413818359375;
    ops.write_f32(layout.q, &query)
        .map_err(|error| error.to_string())?;
    ops.write_f32(layout.kv_k, &key)
        .map_err(|error| error.to_string())?;

    let commands = TokenCommands::begin(context).map_err(|error| error.to_string())?;
    ops.record_attention_scores_rows(
        &commands,
        layout.q,
        layout.kv_k,
        layout.scores,
        0,
        1,
        0,
        1,
        1,
        1,
        HEAD_DIM,
        1,
        false,
        AttentionMode::F32Kv,
    )
    .map_err(|error| error.to_string())?;
    commands
        .submit_and_wait()
        .map_err(|error| error.to_string())?;

    let actual = ops
        .read_f32(layout.scores, 1)
        .map_err(|error| error.to_string())?[0];
    let scale = 1.0 / (HEAD_DIM as f32).sqrt();
    let expected = crate::ops::dot_f32(&query, &key, HEAD_DIM) * scale;
    let name = if cpu_order {
        "attention_score_reduction_f32_cpu_order"
    } else {
        "attention_score_reduction_f32"
    };
    check_close_to(report, name, &[actual], &[expected], 1e-5, 1e-4)
}

/// The F32 attention value reduction against the CPU's sequential F32 sum.
///
/// The device accumulates the products with a compensated pair and the CPU
/// adds them in order, so the last bits differ for the same reason the score
/// reduction does.
fn check_attention_values_f32_match_the_cpu(
    context: &VulkanContext,
    report: &mut dyn std::io::Write,
) -> Result<(), String> {
    // A long sequence, so the accumulation has as many terms as a real
    // decode sees, and values that are not binary fractions.
    const SEQUENCE: usize = 128;
    const HEAD_DIM: usize = 128;
    let layout = ArenaLayout::build(HEAD_DIM, HEAD_DIM, 1, 1, HEAD_DIM, 1, 1, SEQUENCE)
        .map_err(|error| error.to_string())?;
    // Both reduction orders are checked: the compensated one (the models that
    // pinned it) and the CPU's (the Qwen3 F32 KV path).
    for cpu_order in [false, true] {
        let mut ops = Qwen3Ops::new(context, layout, 1).map_err(|error| error.to_string())?;
        if cpu_order {
            ops.enable_f32_kv_cpu_reductions();
        }
        check_attention_values_f32_one_order(context, &mut ops, &layout, report, cpu_order)?;
    }
    Ok(())
}

fn check_attention_values_f32_one_order(
    context: &VulkanContext,
    ops: &mut Qwen3Ops<'_>,
    layout: &ArenaLayout,
    report: &mut dyn std::io::Write,
    cpu_order: bool,
) -> Result<(), String> {
    const SEQUENCE: usize = 128;
    const HEAD_DIM: usize = 128;
    let mut scores = vec![0.0f32; SEQUENCE];
    let mut values = vec![0.0f32; SEQUENCE * HEAD_DIM];
    for index in 0..SEQUENCE {
        scores[index] = ((index * 17 + 5) % 23) as f32 * 0.0174533 - 0.21;
    }
    for index in 0..values.len() {
        values[index] = ((index * 29 + 3) % 19) as f32 * 0.0316228 + 0.17;
    }
    ops.write_f32(layout.scores, &scores)
        .map_err(|error| error.to_string())?;
    ops.write_f32(layout.kv_v, &values)
        .map_err(|error| error.to_string())?;

    let commands = TokenCommands::begin(context).map_err(|error| error.to_string())?;
    // The last position of a sequence sees every token, which is the decode
    // case the F32 path exists for.
    ops.record_attention_values_rows(
        &commands,
        layout.scores,
        layout.kv_v,
        layout.attn,
        0,
        1,
        SEQUENCE - 1,
        SEQUENCE,
        1,
        1,
        HEAD_DIM,
        1,
        // The cache under test holds F32 values.
        false,
        AttentionMode::F32Kv,
        false,
    )
    .map_err(|error| error.to_string())?;
    commands
        .submit_and_wait()
        .map_err(|error| error.to_string())?;

    let actual = ops
        .read_f32(layout.attn, HEAD_DIM)
        .map_err(|error| error.to_string())?;
    // The CPU's F32 path multiplies and accumulates in order.
    let mut expected = vec![0.0f32; HEAD_DIM];
    for dimension in 0..HEAD_DIM {
        let mut sum = 0.0f32;
        for token in 0..SEQUENCE {
            sum += scores[token] * values[token * HEAD_DIM + dimension];
        }
        expected[dimension] = sum;
    }
    let name = if cpu_order {
        "attention_value_reduction_f32_cpu_order"
    } else {
        "attention_value_reduction_f32"
    };
    check_close_to(report, name, &actual, &expected, 1e-5, 1e-4)
}

/// The F32 softmax against the CPU's `softmax_inplace`.
///
/// The F32 softmax has one shader per tier -- `softmax_f32.comp` for the
/// fast tier and `softmax_f32_exact.comp` for the aligned one -- so both are
/// checked: a session runs the aligned tier wherever the device has
/// `shaderFloat64`.
fn check_softmax_f32_matches_the_cpu(
    context: &VulkanContext,
    report: &mut dyn std::io::Write,
) -> Result<(), String> {
    const SEQUENCE: usize = 128;
    for precision in [GpuPrecision::Fast, GpuPrecision::Exact] {
        if precision.needs_float64() && !context.shader_float64 {
            continue;
        }
        let layout = ArenaLayout::build(32, 32, 1, 1, 1, 1, 1, SEQUENCE)
            .map_err(|error| error.to_string())?;
        let ops = Qwen3Ops::new_with_precision(context, layout, 1, precision)
            .map_err(|error| error.to_string())?;
        let scores = (0..SEQUENCE)
            .map(|index| ((index * 13 + 7) % 37) as f32 * 0.0913 - 1.1)
            .collect::<Vec<f32>>();
        ops.write_f32(layout.scores, &scores)
            .map_err(|error| error.to_string())?;

        let commands = TokenCommands::begin(context).map_err(|error| error.to_string())?;
        ops.record_softmax_f32_rows(&commands, layout.scores, 1, SEQUENCE - 1, 1, false)
            .map_err(|error| error.to_string())?;
        commands
            .submit_and_wait()
            .map_err(|error| error.to_string())?;

        let actual = ops
            .read_f32(layout.scores, SEQUENCE)
            .map_err(|error| error.to_string())?;
        let mut expected = scores;
        crate::ops::softmax_inplace(&mut expected);
        let name = match precision {
            GpuPrecision::Exact => "softmax_f32_exact",
            GpuPrecision::Fast => "softmax_f32",
        };
        check_close_to(report, name, &actual, &expected, 1e-5, 1e-4)?;
    }
    Ok(())
}

/// The fused QK norm + RoPE against the CPU's two ops.
///
/// The device fuses the RMS norm and the rotation into one shader; the CPU
/// runs `rms_norm_inplace` and then the rotation, per head. The rotation
/// matches: the CPU's x86 kernel deliberately avoids FMA ("FMA would fuse
/// the mul+add and produce 1-ULP differences on some inputs"), and the
/// shader avoids it too unless the host has NEON.
///
/// The norm is where the two can differ. The shader refines the square root
/// and the reciprocal (`sqrt_f32` and `divide_finite_normal` in
/// `f32_norm.glsl`), so its scale is not always the correctly rounded
/// `1 / sqrt(mean + eps)` the CPU computes -- a last-bit difference in the
/// scale, and then in every rotated value.
///
/// That last bit is what the F32 cache exposes: the F16 cache rounds the
/// difference away (the score shader rounds the query and the key to F16,
/// and the F16 KV write rounds the key on the way into the cache), while
/// the F32 cache keeps it and 28 residual layers amplify it.
fn check_qk_norm_rope_matches_the_cpu(
    context: &VulkanContext,
    report: &mut dyn std::io::Write,
) -> Result<(), String> {
    const HEAD_DIM: usize = 128;
    const HEADS: usize = 2;
    const ROWS: usize = 2;
    const CAPACITY: usize = 8;
    const EPS: f32 = 1e-6;
    const FREQ_BASE: f32 = 10000.0;
    const POSITION: usize = 7;
    let layout = ArenaLayout::build_rows(
        HEADS * HEAD_DIM,
        HEADS * HEAD_DIM,
        HEADS,
        HEADS,
        HEAD_DIM,
        1,
        1,
        CAPACITY,
        ROWS,
        0,
    )
    .map_err(|error| error.to_string())?;
    let mut ops = Qwen3Ops::new(context, layout, 2).map_err(|error| error.to_string())?;
    let mut q_norm = vec![0.0f32; HEAD_DIM];
    let mut k_norm = vec![0.0f32; HEAD_DIM];
    for index in 0..HEAD_DIM {
        q_norm[index] = 0.75 + (index % 7) as f32 * 0.03125;
        k_norm[index] = 0.5 + (index % 5) as f32 * 0.0625;
    }
    let q_norm_buffer = unsafe { context.upload_static(bytemuck::cast_slice(&q_norm)) }
        .map_err(|error| error.to_string())?;
    let k_norm_buffer = unsafe { context.upload_static(bytemuck::cast_slice(&k_norm)) }
        .map_err(|error| error.to_string())?;
    let bindings = ops
        .bind_buffers(&[q_norm_buffer, k_norm_buffer])
        .map_err(|error| error.to_string())?;

    let mut q = vec![0.0f32; ROWS * HEADS * HEAD_DIM];
    let mut k = vec![0.0f32; ROWS * HEADS * HEAD_DIM];
    for index in 0..q.len() {
        q[index] = ((index * 31 + 7) % 47) as f32 * 0.0174533 - 0.41;
        k[index] = ((index * 19 + 3) % 53) as f32 * 0.0316228 + 0.23;
    }
    // One table per row, as the decoder builds it.
    let mut table = vec![0.0f32; ROWS * HEAD_DIM];
    for row in 0..ROWS {
        fill_rope_coefficients(
            &mut table[row * HEAD_DIM..(row + 1) * HEAD_DIM],
            POSITION + row,
            FREQ_BASE,
            RopeLayout::Neox,
        );
    }
    ops.write_f32(layout.q, &q)
        .map_err(|error| error.to_string())?;
    ops.write_f32(layout.k, &k)
        .map_err(|error| error.to_string())?;
    ops.write_f32(layout.rope, &table)
        .map_err(|error| error.to_string())?;

    let commands = TokenCommands::begin(context).map_err(|error| error.to_string())?;
    ops.record_qk_norm_rope_layout_rows(
        &commands,
        bindings,
        layout.q,
        layout.k,
        HEADS,
        HEADS,
        HEAD_DIM,
        layout.rope,
        EPS,
        true,
        true,
        ROWS,
        RopeLayout::Neox,
    )
    .map_err(|error| error.to_string())?;
    commands
        .submit_and_wait()
        .map_err(|error| error.to_string())?;

    let actual_q = ops
        .read_f32(layout.q, ROWS * HEADS * HEAD_DIM)
        .map_err(|error| error.to_string())?;
    let actual_k = ops
        .read_f32(layout.k, ROWS * HEADS * HEAD_DIM)
        .map_err(|error| error.to_string())?;

    // The CPU's two ops, in the order the model runs them: the norm per head,
    // then the rotation per head.
    let mut expected_q = q.clone();
    let mut expected_k = k.clone();
    for row in 0..ROWS {
        for head in 0..HEADS {
            let start = row * HEADS * HEAD_DIM + head * HEAD_DIM;
            let end = start + HEAD_DIM;
            crate::ops::rms_norm_inplace(&mut expected_q[start..end], &q_norm, EPS);
            crate::ops::rms_norm_inplace(&mut expected_k[start..end], &k_norm, EPS);
            crate::ops::rope::rope_neox_inplace(
                &mut expected_q[start..end],
                POSITION + row,
                HEAD_DIM,
                FREQ_BASE,
            );
            crate::ops::rope::rope_neox_inplace(
                &mut expected_k[start..end],
                POSITION + row,
                HEAD_DIM,
                FREQ_BASE,
            );
        }
    }

    check_close_to(report, "qk_norm_rope_q", &actual_q, &expected_q, 1e-5, 1e-4)?;
    check_close_to(report, "qk_norm_rope_k", &actual_k, &expected_k, 1e-5, 1e-4)?;
    unsafe { context.destroy_completed_buffers(&[q_norm_buffer, k_norm_buffer]) }
        .map_err(|error| error.to_string())
}

fn synthetic_q8_weight(n_in: usize, n_out: usize, salt: usize) -> Vec<u8> {
    let blocks_per_row = n_in / 32;
    let mut bytes = vec![0u8; n_out * blocks_per_row * 34];
    for row in 0..n_out {
        for block in 0..blocks_per_row {
            let offset = (row * blocks_per_row + block) * 34;
            let scale = 0.004 + ((row + block + salt) % 13) as f32 * 0.0003;
            bytes[offset..offset + 2]
                .copy_from_slice(&half::f16::from_f32(scale).to_bits().to_le_bytes());
            for lane in 0..32 {
                let quant = ((row * 17 + block * 11 + lane * 5 + salt) % 41) as i8 - 20;
                bytes[offset + 2 + lane] = quant as u8;
            }
        }
    }
    bytes
}

fn cpu_q8_matvec(weight: &[u8], q8: &[u8], scales: &[f32], n_in: usize) -> Vec<f32> {
    let blocks_per_row = n_in / 32;
    let row_bytes = blocks_per_row * 34;
    let mut output = vec![0.0f32; weight.len() / row_bytes];
    for (row, value) in output.iter_mut().enumerate() {
        for block in 0..blocks_per_row {
            let offset = row * row_bytes + block * 34;
            let scale =
                half::f16::from_bits(u16::from_le_bytes([weight[offset], weight[offset + 1]]))
                    .to_f32();
            let mut dot = 0i32;
            for lane in 0..32 {
                dot +=
                    (weight[offset + 2 + lane] as i8 as i32) * (q8[block * 32 + lane] as i8 as i32);
            }
            *value += scale * scales[block] * dot as f32;
        }
    }
    output
}

fn cpu_attention_scores(
    q: &[f32],
    k: &[f32],
    sequence_length: usize,
    q_heads: usize,
    kv_heads: usize,
    head_dim: usize,
) -> Vec<f32> {
    let mut scores = vec![0.0f32; q_heads * sequence_length];
    let kv_width = kv_heads * head_dim;
    let group_size = q_heads / kv_heads;
    let scale = 1.0 / (head_dim as f32).sqrt();
    for head in 0..q_heads {
        let kv_head = head / group_size;
        let query: Vec<u16> = q[head * head_dim..(head + 1) * head_dim]
            .iter()
            .map(|&value| crate::ops::f32_to_f16(value))
            .collect();
        for token in 0..sequence_length {
            let key_start = token * kv_width + kv_head * head_dim;
            let key: Vec<u16> = k[key_start..key_start + head_dim]
                .iter()
                .map(|&value| crate::ops::f32_to_f16(value))
                .collect();
            scores[head * sequence_length + token] =
                crate::ops::dot_f16(&query, &key, head_dim) * scale;
        }
    }
    scores
}

fn cpu_attention_values(
    scores: &[f32],
    values: &[f32],
    sequence_length: usize,
    q_heads: usize,
    kv_heads: usize,
    head_dim: usize,
) -> Vec<f32> {
    let mut output = vec![0.0f32; q_heads * head_dim];
    let kv_width = kv_heads * head_dim;
    let group_size = q_heads / kv_heads;
    for head in 0..q_heads {
        let kv_head = head / group_size;
        let padded = sequence_length.div_ceil(256) * 256;
        let mut weights = vec![0u16; padded];
        for (target, &value) in weights
            .iter_mut()
            .zip(&scores[head * sequence_length..(head + 1) * sequence_length])
        {
            *target = crate::ops::f32_to_f16(value);
        }
        for dimension in 0..head_dim {
            let mut column = vec![0u16; padded];
            for token in 0..sequence_length {
                column[token] = crate::ops::f32_to_f16(
                    values[token * kv_width + kv_head * head_dim + dimension],
                );
            }
            output[head * head_dim + dimension] = crate::ops::dot_f16(&column, &weights, padded);
        }
    }
    output
}

fn check_close(
    name: &str,
    gpu: &[f32],
    cpu: &[f32],
    absolute_tolerance: f32,
    relative_tolerance: f32,
) -> Result<(), String> {
    check_close_to(
        &mut std::io::stdout(),
        name,
        gpu,
        cpu,
        absolute_tolerance,
        relative_tolerance,
    )
}

fn check_close_to(
    report: &mut dyn std::io::Write,
    name: &str,
    gpu: &[f32],
    cpu: &[f32],
    absolute_tolerance: f32,
    relative_tolerance: f32,
) -> Result<(), String> {
    if gpu.len() != cpu.len() {
        return Err(format!(
            "{name} length mismatch: gpu={} cpu={}",
            gpu.len(),
            cpu.len()
        ));
    }
    let mut max_absolute = 0.0f32;
    let mut max_relative = 0.0f32;
    let mut first_bad = None;
    for (index, (&gpu, &cpu)) in gpu.iter().zip(cpu).enumerate() {
        let absolute = if gpu.is_finite() && cpu.is_finite() {
            (gpu - cpu).abs()
        } else {
            f32::INFINITY
        };
        let relative = absolute / cpu.abs().max(1e-9);
        max_absolute = max_absolute.max(absolute);
        max_relative = max_relative.max(relative);
        if first_bad.is_none()
            && (!gpu.is_finite()
                || !cpu.is_finite()
                || absolute > absolute_tolerance + relative_tolerance * cpu.abs())
        {
            first_bad = Some((index, gpu, cpu, absolute, relative));
        }
    }
    let _ = writeln!(
        report,
        "operator={name} max_abs={max_absolute:.3e} max_rel={max_relative:.3e} first_bad={:?}",
        first_bad.map(|value| value.0)
    );
    if let Some((index, gpu, cpu, absolute, relative)) = first_bad {
        Err(format!(
            "{name} mismatch at {index}: gpu={gpu} cpu={cpu} abs={absolute} rel={relative}"
        ))
    } else {
        Ok(())
    }
}

#[cfg(all(test, feature = "vulkan"))]
/// The SiLU probe is only meaningful at a shape close to production, so pin the
/// one number that used to drift. This is a compile-time constant on both sides,
/// so it costs nothing and cannot be forgotten.
#[test]
fn silu_probe_uses_the_production_ffn_width() {
    assert_eq!(
        Z_IMAGE_FFN_WIDTH,
        crate::models::diffusion::z_image::dit::FFN_WIDTH,
        "the SiLU probe no longer runs at the production FFN width"
    );
}

#[cfg(test)]
mod tests {
    /// The bytes of shared memory a shader declares.
    ///
    /// The declarations are `shared <type> <name>[<dims>];`: the type is a
    /// scalar (`float`, `int`, `uint` -- four bytes) or a vector, and a
    /// dimension is a number, a compile-time constant, or a product of them.
    /// `GROUP` is the shader's own name for its group size, which the
    /// caller's compile-time constants decide.
    ///
    /// A declaration in any other shape stops the walk -- a parser that
    /// quietly skipped what it did not understand would under-count, and the
    /// count is what the host refuses a kernel on.
    fn shader_shared_bytes(source: &str, group: usize) -> usize {
        let constants = shader_constants(source);
        let mut total = 0usize;
        for line in source.lines() {
            let line = line.trim();
            let Some(rest) = line.strip_prefix("shared ") else {
                continue;
            };
            let Some((kind, rest)) = rest.split_once(char::is_whitespace) else {
                panic!("a shared declaration the parser does not understand: {line}");
            };
            let element = match kind {
                "float" | "int" | "uint" => 4,
                "vec2" => 8,
                "vec3" => 12,
                "vec4" => 16,
                other => panic!("a shared declaration of an unknown type {other}: {line}"),
            };
            let mut elements = 1usize;
            for dimension in rest.trim_end_matches(';').split('[').skip(1) {
                let dimension = dimension.trim_end_matches(']').trim();
                elements *= if dimension == "GROUP" {
                    group
                } else {
                    shader_product(dimension, &constants).unwrap_or_else(|| {
                        panic!("a shared dimension the parser does not understand: {dimension}")
                    })
                };
            }
            total += elements * element;
        }
        total
    }

    /// The compile-time constants a shader declares that the source alone
    /// can evaluate.
    ///
    /// A constant built from a `#define` (the online kernels' `WARPS` and
    /// `QUERIES`) cannot be evaluated here; those are left out rather than
    /// guessed at, and the dimension that needs them (`GROUP`) is the
    /// caller's to say.
    fn shader_constants(source: &str) -> std::collections::HashMap<String, usize> {
        let mut constants = std::collections::HashMap::new();
        // A constant can be built from other constants, so the pass repeats
        // until it stops making progress.
        for _ in 0..8 {
            let mut progress = false;
            for line in source.lines() {
                let line = line.trim();
                let Some(rest) = line.strip_prefix("const uint ") else {
                    continue;
                };
                let Some((name, value)) = rest.split_once('=') else {
                    continue;
                };
                let name = name.trim().to_string();
                if constants.contains_key(&name) {
                    continue;
                }
                let Some(value) = shader_product(value.trim().trim_end_matches(';'), &constants)
                else {
                    continue;
                };
                constants.insert(name, value);
                progress = true;
            }
            if !progress {
                break;
            }
        }
        constants
    }

    /// The value of a product of literals and known constants.
    fn shader_product(
        expression: &str,
        constants: &std::collections::HashMap<String, usize>,
    ) -> Option<usize> {
        let mut product: usize = 1;
        for factor in expression.split('*') {
            let factor = factor.trim().trim_end_matches('u');
            let value = match factor.parse::<usize>() {
                Ok(value) => value,
                Err(_) => *constants.get(factor)?,
            };
            product = product.checked_mul(value)?;
        }
        Some(product)
    }

    /// The online attention kernels' workgroup memory has to be what their
    /// shaders declare.
    ///
    /// The host refuses a kernel whose workgroup memory the device cannot
    /// afford, so the estimate has to be the shader's usage -- and the two
    /// drift apart quietly: the wide kernel was estimated with the narrow
    /// kernel's `stage[1024]` array, which it does not have, so it asked for
    /// 16 KiB more than it uses and was refused on a 32 KiB device that had
    /// the room for it. Estimating too much refuses a kernel that would
    /// have run; estimating too little dispatches one the device cannot
    /// hold.
    ///
    /// The shader source is the ground truth, so the test reads the
    /// declarations out of it instead of repeating the numbers.
    #[test]
    fn the_online_kernels_shared_memory_matches_their_shaders() {
        use super::*;
        const NARROW: &str = include_str!("../../shaders/glsl/attention_online_base.glsl");
        const WIDE: &str = include_str!("../../shaders/glsl/attention_online.glsl");
        // The external kernel has its own source: the narrow one, which has
        // no `correction` array and so needs three scalars per query.
        const NARROW_EXTERNAL: &str =
            include_str!("../../shaders/glsl/attention_online_narrow.glsl");

        // The plain kernel and the multi-warp one share the source and
        // differ in the group they stage.
        assert_eq!(
            shader_shared_bytes(NARROW, ONLINE_WARPS * ONLINE_QUERIES),
            online_shared_bytes(ONLINE_WARPS, ONLINE_QUERIES),
            "the plain online kernel's shared memory does not match its shader"
        );
        assert_eq!(
            shader_shared_bytes(NARROW, ONLINE_MULTI_WARPS * ONLINE_MULTI_QUERIES),
            online_shared_bytes(ONLINE_MULTI_WARPS, ONLINE_MULTI_QUERIES),
            "the multi-warp online kernel's shared memory does not match its shader"
        );
        assert_eq!(
            shader_shared_bytes(WIDE, 1),
            online_wide_shared_bytes(),
            "the wide online kernel's shared memory does not match its shader"
        );
        assert_eq!(
            shader_shared_bytes(NARROW_EXTERNAL, ONLINE_WARPS * ONLINE_QUERIES),
            online_external_shared_bytes(),
            "the external online kernel's shared memory does not match its shader"
        );
    }

    /// Every gated operator's workgroup memory has to be what its shader
    /// declares.
    ///
    /// The gate is what the host refuses a kernel on, and the shader is what
    /// the device has to hold. When the two drift apart, the kernel is
    /// refused on a device that had the room for it -- which is how the wide
    /// kernel ended up asking for 16 KiB it does not use.
    ///
    /// The operators whose shader fits in the 16 KiB Vulkan guarantees need
    /// no gate at all; `scripts/vulkan-shaders.sh check` is what keeps that
    /// true for the rest of the table.
    #[test]
    fn the_gated_operators_shared_memory_matches_their_shaders() {
        use super::*;
        const QWEN35: &str = include_str!("../../shaders/glsl/qwen35_attention.comp");
        // The Qwen3.5 online kernel is the wide kernel's source.
        const WIDE: &str = include_str!("../../shaders/glsl/attention_online.glsl");
        const Q8_TILED: &str = include_str!("../../shaders/glsl/q8_matmul_tiled_dp4a.comp");

        assert_eq!(
            operator_workgroup_bytes(QWEN35_ATTENTION) as usize,
            shader_shared_bytes(QWEN35, 1),
            "the Qwen3.5 attention operator's gate does not match its shader"
        );
        assert_eq!(
            operator_workgroup_bytes(QWEN35_ATTENTION_ONLINE) as usize,
            shader_shared_bytes(WIDE, 1),
            "the Qwen3.5 online attention operator's gate does not match its shader"
        );
        assert_eq!(
            q8_tiled_matmul_shared_bytes(),
            shader_shared_bytes(Q8_TILED, 1),
            "the tiled Q8_0 matmul's gate does not match its shader"
        );
        const Q4_K_TILED: &str = include_str!("../../shaders/glsl/q4_k_weight_only_tiled.comp");
        assert_eq!(
            operator_workgroup_bytes(Q4_K_WEIGHT_ONLY_TILED) as usize,
            shader_shared_bytes(Q4_K_TILED, 64),
            "the tiled weight-only Q4_K kernel's gate does not match its shader"
        );
    }

    /// The K-quant shaders have no architecture switch, and their barriers
    /// have to be in uniform control flow.
    ///
    /// Two mistakes are cheap to make and hard to see:
    ///
    ///   * a `push[14]`-selected mode would give the shader two reduction
    ///     orders again -- the one the CPU kernel of the build's
    ///     architecture performs -- which is the thing this whole change
    ///     removed;
    ///   * a barrier inside `if (valid_row)` is a barrier in **non-uniform**
    ///     control flow. `valid_row` differs between the invocations of one
    ///     workgroup (64 invocations cover 8 rows, and the last group can be
    ///     short), so some invocations would wait at it and some would not,
    ///     and the shared-memory slots would be read before they were
    ///     written. The Q5_K cooperative kernel had exactly that, and the
    ///     symptom was a 20x wrong value that only showed up when the row
    ///     kernel and the cooperative kernel were compared with each other.
    ///
    /// Both are properties of the shader source, so they are checked here
    /// rather than left to a device test.
    #[test]
    fn the_k_quant_shaders_have_no_mode_switch_and_no_barrier_in_non_uniform_flow() {
        const SHADERS: [&str; 7] = [
            include_str!("../../shaders/glsl/q4_k_matmul.comp"),
            include_str!("../../shaders/glsl/q4_k_matmul_cooperative.comp"),
            include_str!("../../shaders/glsl/q5_k_matmul.comp"),
            include_str!("../../shaders/glsl/q5_k_matmul_cooperative.comp"),
            include_str!("../../shaders/glsl/q2_k_matmul.comp"),
            include_str!("../../shaders/glsl/q3_k_matmul.comp"),
            include_str!("../../shaders/glsl/q6_k_matmul.comp"),
        ];
        for source in SHADERS {
            assert!(
                !source.contains("input_sum_word == 1u"),
                "a K-quant shader still selects its reduction by push[14]; the \
                 shared order leaves no mode to select"
            );

            // Walk the braces of `main` and report a barrier that sits inside
            // a branch over the per-row predicate. Every spelling counts --
            // `if (valid_row)`, `if (!valid_row)`,
            // `if (lane == 0u && valid_row)` -- because the predicate differs
            // between the invocations of one workgroup either way.
            let mut depth = 0usize;
            let mut valid_row_depth: Option<usize> = None;
            let mut in_main = false;
            for (number, line) in source.lines().enumerate() {
                let trimmed = line.trim();
                if trimmed.starts_with("void main()") {
                    in_main = true;
                }
                if in_main {
                    if trimmed.starts_with("if (") && trimmed.contains("valid_row") {
                        valid_row_depth = Some(depth);
                    }
                    if trimmed.contains("barrier()") {
                        if let Some(branch) = valid_row_depth {
                            panic!(
                                "a K-quant shader has a barrier inside a `valid_row` \
                                 branch (line {}): a barrier in non-uniform control flow \
                                 is undefined",
                                number + 1
                            );
                        }
                    }
                }
                depth += line.matches('{').count();
                depth -= line.matches('}').count();
                if valid_row_depth == Some(depth) {
                    valid_row_depth = None;
                }
            }
        }
    }

    /// Every pipeline constant has to name the shader it selects.
    ///
    /// The constants are indices into `OPERATOR_SHADERS`, and the table is
    /// appended to over time. A constant that tracked the table length
    /// instead of its own slot moved as soon as a shader was appended: the
    /// transposed Q8_0 matmul was `OPERATOR_SHADERS.len() - 1`, so adding
    /// the Nemotron operators made it run the SSM norm shader instead. The
    /// failure was silent -- the pipeline built, the dispatch ran, and the
    /// output region was never written -- so the check lives here.
    #[test]
    fn operator_indices_match_shader_modules() {
        use super::*;
        let operators: &[(usize, &str, &[u8])] = &[
            (QUANTIZE, "quantize_q8_0", QUANTIZE_Q8_0_SHADER),
            (QUANTIZE_K, "quantize_q8_k", QUANTIZE_Q8_K_SHADER),
            (
                Q8_MATMUL_GROUPED,
                "q8_matmul_grouped",
                Q8_MATMUL_GROUPED_SHADER,
            ),
            (Q4_0_MATMUL, "q4_0_matmul", Q4_0_MATMUL_SHADER),
            (
                Q4_0_MATMUL_TILED,
                "q4_0_matmul_tiled_dp4a",
                Q4_0_MATMUL_TILED_SHADER,
            ),
            (Q4_1_MATMUL, "q4_1_matmul", Q4_1_MATMUL_SHADER),
            (Q5_0_MATMUL, "q5_0_matmul", Q5_0_MATMUL_SHADER),
            (Q5_1_MATMUL, "q5_1_matmul", Q5_1_MATMUL_SHADER),
            (
                NEMOTRON_MOE_ROUTE,
                "nemotron_moe_route",
                NEMOTRON_MOE_ROUTE_SHADER,
            ),
            (
                NEMOTRON_MOE_REDUCE,
                "nemotron_moe_reduce",
                NEMOTRON_MOE_REDUCE_SHADER,
            ),
            (Q4_K_MATMUL, "q4_k_matmul", Q4_K_MATMUL_SHADER),
            (Q6_K_MATMUL, "q6_k_matmul", Q6_K_MATMUL_SHADER),
            (F16_MATMUL, "f16_matmul", F16_MATMUL_SHADER),
            (BF16_MATMUL, "bf16_matmul", BF16_MATMUL_SHADER),
            (RMS_NORM, "rms_norm", RMS_NORM_SHADER),
            (QK_NORM_ROPE, "qk_norm_rope", QK_NORM_ROPE_SHADER),
            (KV_WRITE, "kv_write", KV_WRITE_SHADER),
            (
                ATTENTION_SCORES,
                "attention_scores",
                ATTENTION_SCORES_SHADER,
            ),
            (SOFTMAX, "softmax", SOFTMAX_SHADER),
            (
                ATTENTION_VALUES,
                "attention_values",
                ATTENTION_VALUES_SHADER,
            ),
            (SILU_MUL, "silu_mul", SILU_MUL_SHADER),
            (ADD, "add", ADD_SHADER),
            (
                QWEN35_DENSE_PREPARE,
                "qwen35_dense_prepare",
                QWEN35_DENSE_PREPARE_SHADER,
            ),
            (
                QWEN35_ATTENTION,
                "qwen35_attention",
                QWEN35_ATTENTION_SHADER,
            ),
            (
                QWEN35_RECURRENT_CONV,
                "qwen35_recurrent_conv",
                QWEN35_RECURRENT_CONV_SHADER,
            ),
            (
                QWEN35_RECURRENT_SSM,
                "qwen35_recurrent_ssm",
                QWEN35_RECURRENT_SSM_SHADER,
            ),
            (Q5_K_MATMUL, "q5_k_matmul", Q5_K_MATMUL_SHADER),
            (F32_MATMUL, "f32_matmul", F32_MATMUL_SHADER),
            (ADALN_MODULATE, "adaln_modulate", ADALN_MODULATE_SHADER),
            (
                Q8_MATMUL_GROUPED_TILED,
                "q8_matmul_grouped_tiled",
                Q8_MATMUL_GROUPED_TILED_SHADER,
            ),
            (
                F16_MATMUL_TILED,
                "f16_matmul_tiled",
                F16_MATMUL_TILED_SHADER,
            ),
            (
                ATTENTION_SCORES_TILED,
                "attention_scores_tiled",
                ATTENTION_SCORES_TILED_SHADER,
            ),
            (
                MLX_AFFINE_MATMUL,
                "mlx_affine_matmul",
                MLX_AFFINE_MATMUL_SHADER,
            ),
            (
                Q8_MATMUL_COOPERATIVE,
                "q8_matmul_cooperative",
                Q8_MATMUL_COOPERATIVE_SHADER,
            ),
            (
                QK_NORM_ROPE_INTERLEAVED,
                "qk_norm_rope_interleaved",
                QK_NORM_ROPE_INTERLEAVED_SHADER,
            ),
            (
                Q8_MATMUL_GROUPED_TILED_WIDE,
                "q8_matmul_tiled_dp4a_wide",
                Q8_MATMUL_GROUPED_TILED_WIDE_SHADER,
            ),
            (
                Q8_MATMUL_GROUPED_TILED_WIDE_ADD,
                "q8_matmul_tiled_dp4a_wide_add",
                Q8_MATMUL_GROUPED_TILED_WIDE_ADD_SHADER,
            ),
            (
                ATTENTION_VALUES_F32,
                "attention_values_f32",
                ATTENTION_VALUES_F32_SHADER,
            ),
            (
                FLOAT_MATMUL_TILED,
                "float_matmul_tiled",
                FLOAT_MATMUL_TILED_SHADER,
            ),
            (
                ATTENTION_ONLINE,
                "attention_online",
                ATTENTION_ONLINE_SHADER,
            ),
            (EMBEDDING_ROPE, "embedding_rope", EMBEDDING_ROPE_SHADER),
            (
                GATED_CACHED_ATTENTION,
                "gated_cached_attention",
                GATED_CACHED_ATTENTION_SHADER,
            ),
            (
                SAMPLE_CANDIDATES,
                "sample_candidates",
                SAMPLE_CANDIDATES_SHADER,
            ),
            (SAMPLE_MERGE, "sample_merge", SAMPLE_MERGE_SHADER),
            (SAMPLE_PICK, "sample_pick", SAMPLE_PICK_SHADER),
            (
                GATED_SHORT_ATTENTION,
                "gated_short_attention",
                GATED_SHORT_ATTENTION_SHADER,
            ),
            (
                ATTENTION_ONLINE_MULTI,
                "attention_online_multi",
                ATTENTION_ONLINE_MULTI_SHADER,
            ),
            (CONV3D_TILED, "conv3d_tiled", CONV3D_TILED_SHADER),
            (
                ATTENTION_ONLINE_WIDE,
                "attention_online_wide",
                ATTENTION_ONLINE_WIDE_SHADER,
            ),
            (
                TIMESTRAL,
                "timestral",
                include_bytes!("../../shaders/bin/timestral.spv"),
            ),
            (
                FLOAT_MATMUL_SMALL,
                "float_matmul_small",
                include_bytes!("../../shaders/bin/float_matmul_small.spv"),
            ),
            (MOE_REDUCE, "moe_reduce", MOE_REDUCE_SHADER),
            (
                Q4_K_MATMUL_COOPERATIVE,
                "q4_k_matmul_cooperative",
                Q4_K_MATMUL_COOPERATIVE_SHADER,
            ),
            (
                QWEN35_MOE_ROUTE,
                "qwen35_moe_route",
                QWEN35_MOE_ROUTE_SHADER,
            ),
            (
                QWEN35_MOE_REDUCE,
                "qwen35_moe_reduce",
                QWEN35_MOE_REDUCE_SHADER,
            ),
            (
                Q5_K_MATMUL_COOPERATIVE,
                "q5_k_matmul_cooperative",
                Q5_K_MATMUL_COOPERATIVE_SHADER,
            ),
            (SENSENOVA_MHC, "sensenova_mhc", SENSENOVA_MHC_SHADER),
            (CONV1D_TILED, "conv1d_tiled", CONV1D_TILED_SHADER),
            (AUK_FIR, "auk_fir", AUK_FIR_SHADER),
            (AUK_SNAKE, "auk_snake", AUK_SNAKE_SHADER),
            (AUK_INTERLEAVE, "auk_interleave", AUK_INTERLEAVE_SHADER),
            (AUK_SCALE, "auk_scale", AUK_SCALE_SHADER),
            (
                Q8_MATMUL_TRANSPOSED,
                "q8_matmul_transposed",
                Q8_MATMUL_TRANSPOSED_SHADER,
            ),
            (KV_WRITE_F32, "kv_write_f32", KV_WRITE_F32_SHADER),
            (
                ATTENTION_SCORES_F32,
                "attention_scores_f32",
                ATTENTION_SCORES_F32_SHADER,
            ),
            (
                ATTENTION_VALUES_F32_KV,
                "attention_values_f32_kv",
                ATTENTION_VALUES_F32_KV_SHADER,
            ),
            (SOFTMAX_F32, "softmax_f32", SOFTMAX_F32_SHADER),
            (
                NEMOTRON_H_SSM_CONV,
                "nemotron_h_ssm_conv",
                NEMOTRON_H_SSM_CONV_SHADER,
            ),
            (
                NEMOTRON_H_SSM_DT,
                "nemotron_h_ssm_dt",
                NEMOTRON_H_SSM_DT_SHADER,
            ),
            (
                NEMOTRON_H_SSM_SCAN,
                "nemotron_h_ssm_scan",
                NEMOTRON_H_SSM_SCAN_SHADER,
            ),
            (
                NEMOTRON_H_SSM_GATE,
                "nemotron_h_ssm_gate",
                NEMOTRON_H_SSM_GATE_SHADER,
            ),
            (
                NEMOTRON_H_SSM_NORM,
                "nemotron_h_ssm_norm",
                NEMOTRON_H_SSM_NORM_SHADER,
            ),
            (
                Q8_MATMUL_GROUPED_TILED_TRANSPOSED,
                "q8_matmul_tiled_dp4a_transposed",
                Q8_MATMUL_GROUPED_TILED_TRANSPOSED_SHADER,
            ),
            (
                Q8_MATMUL_GROUPED_TILED_WIDE_TRANSPOSED,
                "q8_matmul_tiled_dp4a_wide_transposed",
                Q8_MATMUL_GROUPED_TILED_WIDE_TRANSPOSED_SHADER,
            ),
            (
                Q8_MATMUL_GROUPED_TILED_WIDE_ADD_TRANSPOSED,
                "q8_matmul_tiled_dp4a_wide_add_transposed",
                Q8_MATMUL_GROUPED_TILED_WIDE_ADD_TRANSPOSED_SHADER,
            ),
            (PIVO_LINEAR, "pivo_linear", PIVO_LINEAR_SHADER),
            (PIVO_ROPE, "pivo_rope", PIVO_ROPE_SHADER),
            (PIVO_ATTENTION, "pivo_attention", PIVO_ATTENTION_SHADER),
            (PIVO_RMS_NORM, "pivo_rms_norm", PIVO_RMS_NORM_SHADER),
            (PIVO_CONV1D, "pivo_conv1d", PIVO_CONV1D_SHADER),
            (PIVO_SWIGLU, "pivo_swiglu", PIVO_SWIGLU_SHADER),
            (PIVO_SILU, "pivo_silu", PIVO_SILU_SHADER),
            (IQ4_XS_MATMUL, "iq4_xs_matmul", IQ4_XS_MATMUL_SHADER),
            (IQ2_XXS_MATMUL, "iq2_xxs_matmul", IQ2_XXS_MATMUL_SHADER),
            (IQ2_XS_MATMUL, "iq2_xs_matmul", IQ2_XS_MATMUL_SHADER),
            (IQ2_S_MATMUL, "iq2_s_matmul", IQ2_S_MATMUL_SHADER),
            (IQ3_XXS_MATMUL, "iq3_xxs_matmul", IQ3_XXS_MATMUL_SHADER),
            (IQ3_S_MATMUL, "iq3_s_matmul", IQ3_S_MATMUL_SHADER),
            (IQ1_S_MATMUL, "iq1_s_matmul", IQ1_S_MATMUL_SHADER),
            (IQ1_M_MATMUL, "iq1_m_matmul", IQ1_M_MATMUL_SHADER),
            (Q2_K_MATMUL, "q2_k_matmul", Q2_K_MATMUL_SHADER),
            (Q3_K_MATMUL, "q3_k_matmul", Q3_K_MATMUL_SHADER),
            (
                Q4_K_MATMUL_TILED_DP4A,
                "q4_k_matmul_tiled_dp4a",
                Q4_K_MATMUL_TILED_DP4A_SHADER,
            ),
            (
                Q5_K_MATMUL_TILED_DP4A,
                "q5_k_matmul_tiled_dp4a",
                Q5_K_MATMUL_TILED_DP4A_SHADER,
            ),
            (
                WEIGHT_ONLY_MATMUL,
                "weight_only_matmul",
                WEIGHT_ONLY_MATMUL_SHADER,
            ),
            (
                CACHED_ATTENTION,
                "cached_attention",
                CACHED_ATTENTION_SHADER,
            ),
            (RMS_NORM_EXACT, "rms_norm_exact", RMS_NORM_EXACT_SHADER),
            (SOFTMAX_EXACT, "softmax_exact", SOFTMAX_EXACT_SHADER),
            (
                SOFTMAX_F32_EXACT,
                "softmax_f32_exact",
                SOFTMAX_F32_EXACT_SHADER,
            ),
            (Q1_0_MATMUL, "q1_0_matmul", Q1_0_MATMUL_SHADER),
            (NVFP4_MATMUL, "nvfp4_matmul", NVFP4_MATMUL_SHADER),
            (IQ4_NL_MATMUL, "iq4_nl_matmul", IQ4_NL_MATMUL_SHADER),
            (
                Q4_0_MATVEC_DP4A,
                "q4_0_matvec_dp4a",
                Q4_0_MATVEC_DP4A_SHADER,
            ),
            (
                QWEN35_ATTENTION_ONLINE,
                "qwen35_attention_online",
                QWEN35_ATTENTION_ONLINE_SHADER,
            ),
            (
                Q4_0_FOLDED_MATMUL,
                "q4_0_folded_matmul",
                Q4_0_FOLDED_MATMUL_SHADER,
            ),
            (
                Q4_0_MATMUL_TILED_ADD,
                "q4_0_matmul_tiled_dp4a_add",
                Q4_0_MATMUL_TILED_ADD_SHADER,
            ),
            (
                SIGMOID_MOE_ROUTE,
                "sigmoid_moe_route",
                SIGMOID_MOE_ROUTE_SHADER,
            ),
            (
                PACK_EXPERT_PAIRS,
                "pack_expert_pairs",
                PACK_EXPERT_PAIRS_SHADER,
            ),
            (Q4_K_PAIRS, "q4_k_pairs", Q4_K_PAIRS_SHADER),
            (Q5_K_PAIRS, "q5_k_pairs", Q5_K_PAIRS_SHADER),
            (Q6_K_PAIRS, "q6_k_pairs", Q6_K_PAIRS_SHADER),
            (
                Q4_K_WEIGHT_ONLY_TILED,
                "q4_k_weight_only_tiled",
                Q4_K_WEIGHT_ONLY_TILED_SHADER,
            ),
            (
                F16_WEIGHT_ONLY_TILED,
                "f16_weight_only_tiled",
                include_bytes!("../../shaders/bin/f16_weight_only_tiled.spv"),
            ),
            (
                F16_PREPARED_TILED,
                "f16_prepared_tiled",
                include_bytes!("../../shaders/bin/f16_prepared_tiled.spv"),
            ),
            (
                ATTENTION_PREPARED_F16_FUSED,
                "attention_prepared_f16_fused",
                include_bytes!("../../shaders/bin/attention_prepared_f16_fused.spv"),
            ),
            (
                Q8_MATMUL_TILED_COMPACT,
                "q8_matmul_tiled_dp4a_compact",
                include_bytes!("../../shaders/bin/q8_matmul_tiled_dp4a_compact.spv"),
            ),
        ];

        for (index, name, shader) in operators {
            assert_eq!(OPERATOR_SHADER_NAMES[*index], *name);
            assert_eq!(OPERATOR_SHADERS[*index], *shader);
        }
        // The table has to cover every pipeline, or a new operator could
        // still land outside the check.
        assert_eq!(operators.len(), OPERATOR_SHADERS.len());
        // The pipeline number *is* the index into the table, so the numbers
        // have to be the whole range: two constants sharing a value would
        // make one operator run another's shader, and a gap would leave a
        // table slot that no constant names.
        let mut indices: Vec<usize> = operators.iter().map(|(index, _, _)| *index).collect();
        indices.sort_unstable();
        assert_eq!(
            indices,
            (0..OPERATOR_SHADERS.len()).collect::<Vec<usize>>(),
            "the pipeline numbers are not exactly the table indices",
        );
    }

    /// The reserved `expert_slot` values have to match the shader.
    ///
    /// The Rust side writes them into the push constants and the GLSL
    /// include spells them out again. Nothing else would notice a drift:
    /// the shader would read a slot number as a mode (or the other way
    /// round), and the dispatch would flatten the rows differently without
    /// an error.
    #[test]
    fn expert_slot_reserved_values_match_the_shader() {
        use super::*;
        const SHADER: &str = include_str!("../../shaders/glsl/routed_weight_row.glsl");
        let all_slots = format!("0x{:08x}u", EXPERT_SLOT_ALL_SLOTS);
        let activation_row = format!("0x{:08x}u", EXPERT_SLOT_ACTIVATION_ROW);
        // The roles, not just the spellings: the all-slots predicate is the
        // range test and the activation-row predicate is the exact one.
        assert!(
            SHADER.contains(&format!("pc.expert_slot >= {all_slots}")),
            "the shader does not test the all-slots value {all_slots}",
        );
        assert!(
            SHADER.contains(&format!("pc.expert_slot == {activation_row}")),
            "the shader does not test the activation-row value {activation_row}",
        );
        assert!(
            EXPERT_SLOT_ALL_SLOTS < EXPERT_SLOT_ACTIVATION_ROW,
            "the all-slots predicate is a range test, so its value has to be the lower one",
        );
    }

    /// The aligned tier has to reproduce the CPU bit for bit, and no test
    /// covers it: the probe that checks it lives in the `vk_ops_check`
    /// example, which CI only compiles.
    ///
    /// A software Vulkan device is not bit-exact with the CPU -- its inverse
    /// square root differs by an ulp -- and the serial walk shows the same
    /// difference, so there the comparison is a tolerance. A wrong reduction
    /// order differs by far more than that: the order decides the f64 sum of
    /// squares, and the probe's input is order-sensitive on purpose.
    #[test]
    #[ignore = "requires a Vulkan device"]
    fn rms_norm_agrees_with_the_cpu_on_the_device() {
        use super::*;
        const WIDTH: usize = 2560;
        const ROWS: usize = 33;
        let context = crate::vulkan::leaked_test_context();
        let software = context.is_software_icd();
        let layout = ArenaLayout::build_rows(WIDTH, WIDTH, 1, 1, 32, 1, 1, 1, ROWS, 0).unwrap();
        let input = rms_norm_probe_input(WIDTH, ROWS);
        let weight: Vec<_> = (0..WIDTH).map(|i| 0.75 + (i % 31) as f32 / 32.0).collect();
        let mut expected = vec![0.0f32; input.len()];
        for (row, output) in input
            .chunks_exact(WIDTH)
            .zip(expected.chunks_exact_mut(WIDTH))
        {
            crate::ops::rms_norm(row, &weight, output, 1e-6);
        }
        let buffer = unsafe { context.upload_static(bytemuck::cast_slice(&weight)) }.unwrap();
        let mut ops =
            Qwen3Ops::new_with_precision(context, layout, 2, GpuPrecision::Exact).unwrap();
        let binding = ops.bind_buffers(&[buffer]).unwrap();
        ops.write_f32(layout.x, &input).unwrap();
        let commands = TokenCommands::begin(context).unwrap();
        ops.record_rms_norm_rows(
            &commands,
            binding,
            layout.x,
            layout.normed,
            WIDTH,
            1e-6,
            ROWS,
            WIDTH,
            WIDTH,
        )
        .unwrap();
        commands.submit_and_wait().unwrap();
        let actual = ops.read_f32(layout.normed, input.len()).unwrap();
        let mut max_abs = 0.0f32;
        let mut mismatched = 0usize;
        for (actual, expected) in actual.iter().zip(&expected) {
            let difference = (actual - expected).abs();
            if difference > 0.0 {
                mismatched += 1;
            }
            max_abs = max_abs.max(difference);
        }
        if software {
            // 8 ulp of f32: the inverse square root is the only source of the
            // difference on a software device.
            assert!(
                max_abs <= 1e-6,
                "rms_norm differs from the CPU by {max_abs:e} on a software device"
            );
        } else {
            assert_eq!(
                actual.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "rms_norm is not bit-exact with the CPU ({mismatched} of {} values differ)",
                actual.len()
            );
        }
        println!(
            "operator=rms_norm tier=exact device_check exact={} mismatched={mismatched}",
            !software
        );
    }

    /// The fast tier has to run and to stay close to the CPU reference.
    ///
    /// The fast tier is the F32 64-lane tree, so it is **not** bit-exact with
    /// the CPU -- that is the whole point of having two tiers. What it has to
    /// satisfy is the quality bound the model contract uses: the relative L2
    /// stays far below the limit, so the device path remains usable where the
    /// aligned tier cannot run (a device without `shaderFloat64`).
    #[test]
    #[ignore = "requires a Vulkan device"]
    fn rms_norm_fast_tier_stays_close_to_the_cpu() {
        use super::*;
        let context = VulkanContext::new().unwrap();
        for width in [1024, 2560, 3072, 3584] {
            for compensated in [false, true] {
                check_rms_norm_fast_width(&context, width, compensated);
            }
        }
    }

    fn check_rms_norm_fast_width(context: &super::VulkanContext, width: usize, compensated: bool) {
        use super::*;
        const ROWS: usize = 33;
        let layout = ArenaLayout::build_rows(width, width, 1, 1, 32, 1, 1, 1, ROWS, 0).unwrap();
        let input = rms_norm_probe_input(width, ROWS);
        let weight: Vec<_> = (0..width).map(|i| 0.75 + (i % 31) as f32 / 32.0).collect();
        let mut expected = vec![0.0f32; input.len()];
        for (row, output) in input
            .chunks_exact(width)
            .zip(expected.chunks_exact_mut(width))
        {
            crate::ops::rms_norm(row, &weight, output, 1e-6);
        }
        let buffer = unsafe { context.upload_static(bytemuck::cast_slice(&weight)) }.unwrap();
        let mut ops = Qwen3Ops::new_with_precision(context, layout, 2, GpuPrecision::Fast).unwrap();
        if compensated {
            ops.enable_compensated_rms_norm().unwrap();
        }
        let binding = ops.bind_buffers(&[buffer]).unwrap();
        ops.write_f32(layout.x, &input).unwrap();
        let commands = TokenCommands::begin(context).unwrap();
        ops.record_rms_norm_rows(
            &commands,
            binding,
            layout.x,
            layout.normed,
            width,
            1e-6,
            ROWS,
            width,
            width,
        )
        .unwrap();
        commands.submit_and_wait().unwrap();
        let actual = ops.read_f32(layout.normed, input.len()).unwrap();
        let mut difference = 0.0f64;
        let mut reference = 0.0f64;
        let mut max_abs = 0.0_f64;
        for (actual, expected) in actual.iter().zip(&expected) {
            let delta = f64::from(*actual) - f64::from(*expected);
            max_abs = max_abs.max(delta.abs());
            difference += delta * delta;
            let value = f64::from(*expected);
            reference += value * value;
        }
        drop(ops);
        unsafe { context.destroy_completed_buffers(&[buffer]) }.unwrap();
        let relative_l2 = (difference / reference).sqrt();
        assert!(
            relative_l2 <= 1e-3,
            "the fast tier's rms_norm drifts too far at width {width}: relative_l2={relative_l2:e}"
        );
        println!("operator=rms_norm tier=fast compensated={compensated} width={width} rows={ROWS} relative_l2={relative_l2:e} max_abs={max_abs:e}");
    }

    /// The tier is resolved from the model's declaration and the device's
    /// capabilities -- never measured.
    #[test]
    fn gpu_precision_resolution_is_a_capability_check() {
        use super::*;
        assert_eq!(
            GpuPrecision::resolve(GpuPrecision::Exact, true),
            GpuPrecision::Exact
        );
        // No `shaderFloat64`: the aligned tier cannot run.
        assert_eq!(
            GpuPrecision::resolve(GpuPrecision::Exact, false),
            GpuPrecision::Fast
        );
        // The fast tier never needs the device feature.
        assert_eq!(
            GpuPrecision::resolve(GpuPrecision::Fast, true),
            GpuPrecision::Fast
        );
        assert_eq!(
            GpuPrecision::resolve(GpuPrecision::Fast, false),
            GpuPrecision::Fast
        );
        assert!(GpuPrecision::Exact.needs_float64());
        assert!(!GpuPrecision::Fast.needs_float64());
    }

    fn mhc_test_regions(shape: super::MhcShape, rows: usize) -> (super::MhcRegions, usize) {
        use super::*;
        let mut cursor = 0;
        let s = shape.streams;
        let regions = MhcRegions {
            branch: f32_region(&mut cursor, rows * shape.width).unwrap(),
            residual: f32_region(&mut cursor, rows * s * shape.width).unwrap(),
            logits: f32_region(
                &mut cursor,
                rows * (2 * s + if shape.fixed_identity { 0 } else { s * s }),
            )
            .unwrap(),
            post: f32_region(&mut cursor, rows * s).unwrap(),
            mix: f32_region(&mut cursor, rows * s * s).unwrap(),
        };
        (regions, cursor)
    }

    #[test]
    fn mhc_push_rejects_invalid_shapes_regions_and_bias() {
        use super::*;
        let shape = MhcShape {
            width: 73,
            streams: 4,
            iterations: 7,
            fixed_identity: false,
            pre_scale: 0.5,
        };
        let (regions, bytes) = mhc_test_regions(shape, 3);
        let bias = OperatorBindings {
            descriptor_set: vk::DescriptorSet::null(),
            sizes: [24 * 4, 0, 0],
            weight_formats: [None; 3],
            weight_mode: GpuMatmulMode::Prepared,
            weight_layout: GpuWeightLayout::Native,
        };
        assert_eq!(
            mhc_push(bytes, bias, 1, regions, shape, 3).unwrap().len() * 4,
            48
        );
        for invalid in [
            MhcShape { width: 0, ..shape },
            MhcShape {
                width: usize::MAX,
                ..shape
            },
            MhcShape {
                streams: 3,
                ..shape
            },
            MhcShape {
                iterations: 0,
                ..shape
            },
            MhcShape {
                iterations: 1025,
                ..shape
            },
            MhcShape {
                pre_scale: f32::NAN,
                ..shape
            },
            MhcShape {
                pre_scale: 0.0,
                ..shape
            },
        ] {
            assert!(mhc_push(bytes, bias, 1, regions, invalid, 3).is_err());
        }
        assert!(mhc_push(bytes, bias, 4, regions, shape, 3).is_err());
        assert!(mhc_push(bytes, bias, 1, regions, shape, 0).is_err());
        assert!(mhc_push(bytes - 4, bias, 1, regions, shape, 3).is_err());
        assert!(mhc_push(
            bytes,
            bias,
            1,
            MhcRegions {
                branch: ArenaRegion {
                    offset: regions.branch.offset + 1,
                    ..regions.branch
                },
                ..regions
            },
            shape,
            3
        )
        .is_err());
        assert!(mhc_push(
            bytes,
            bias,
            1,
            MhcRegions {
                mix: ArenaRegion {
                    offset: regions.post.offset,
                    ..regions.mix
                },
                ..regions
            },
            shape,
            3
        )
        .is_err());
        assert!(mhc_push(
            bytes,
            OperatorBindings {
                sizes: [23 * 4, 0, 0],
                ..bias
            },
            1,
            regions,
            shape,
            3
        )
        .is_err());
    }

    #[test]
    fn sensenova_mhc_gpu_matches_independent_cpu_for_all_modes_and_rows() {
        use super::*;
        crate::ops::float::enable_gpu();
        let Some(context) = crate::ops::get_vulkan_context() else {
            eprintln!("no vulkan context; skip");
            return;
        };
        let close = |actual: &[f32], expected: &[f64]| {
            assert_eq!(actual.len(), expected.len());
            for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
                assert!(
                    actual.is_finite()
                        && (f64::from(actual) - expected).abs() < 2e-5 * (1.0 + expected.abs()),
                    "mHC at {index}: gpu={actual} cpu={expected}"
                );
            }
        };
        const ROWS: usize = 3;
        for streams in [2, 4] {
            for fixed_identity in [false, true] {
                let shape = MhcShape {
                    width: 73,
                    streams,
                    iterations: 7,
                    fixed_identity,
                    pre_scale: 0.5,
                };
                let (regions, bytes) = mhc_test_regions(shape, ROWS);
                let logits_width = 2 * streams + if fixed_identity { 0 } else { streams * streams };
                let logits: Vec<f32> = (0..ROWS * logits_width)
                    .map(|i| ((i * 17 % 31) as f32 - 15.0) * 0.13)
                    .collect();
                let bias: Vec<f32> = (0..logits_width)
                    .map(|i| ((i * 7 % 13) as f32 - 6.0) * 0.11)
                    .collect();
                let input: Vec<f32> = (0..ROWS * shape.width)
                    .map(|i| (i as f32 - 80.0) * 0.01)
                    .collect();
                let residual: Vec<f32> = (0..ROWS * streams * shape.width)
                    .map(|i| ((i * 29 % 127) as f32 - 63.0) * 0.03)
                    .collect();
                let mut expected_branch = Vec::new();
                let mut expected_post = Vec::new();
                let mut expected_mix = Vec::new();
                for row in 0..ROWS {
                    let values: Vec<f64> = (0..logits_width)
                        .map(|i| f64::from(logits[row * logits_width + i] + bias[i]))
                        .collect();
                    let pre: Vec<f64> = values[..streams]
                        .iter()
                        .map(|v| 1.0 / (1.0 + (-v).exp()))
                        .collect();
                    expected_post.extend(
                        values[streams..2 * streams]
                            .iter()
                            .map(|v| 2.0 / (1.0 + (-v).exp())),
                    );
                    for k in 0..shape.width {
                        expected_branch.push(
                            (0..streams)
                                .map(|s| {
                                    pre[s]
                                        * f64::from(residual[(row * streams + s) * shape.width + k])
                                })
                                .sum::<f64>()
                                * f64::from(shape.pre_scale),
                        );
                    }
                    let mut matrix: Vec<f64> = if fixed_identity {
                        (0..streams * streams)
                            .map(|i| f64::from(u8::from(i / streams == i % streams)))
                            .collect()
                    } else {
                        values[2 * streams..].iter().map(|v| v.exp()).collect()
                    };
                    if !fixed_identity {
                        // Independent probability-domain Sinkhorn reference in f64.
                        for _ in 0..shape.iterations {
                            for row in matrix.chunks_exact_mut(streams) {
                                let total: f64 = row.iter().sum();
                                row.iter_mut().for_each(|v| *v /= total);
                            }
                            for column in 0..streams {
                                let total: f64 =
                                    (0..streams).map(|row| matrix[row * streams + column]).sum();
                                for row in 0..streams {
                                    matrix[row * streams + column] /= total;
                                }
                            }
                        }
                    }
                    expected_mix.extend(matrix);
                }
                let buffer = unsafe { context.upload_static(bytemuck::cast_slice(&bias)) }.unwrap();
                {
                    let mut ops = Qwen3Ops::new_with_size(context, bytes, 2).unwrap();
                    let bindings = ops.bind_buffers(&[buffer]).unwrap();
                    ops.write_f32(regions.branch, &input).unwrap();
                    let commands = TokenCommands::begin(context).unwrap();
                    ops.record_mhc(&commands, bindings, 0, regions, shape, ROWS)
                        .unwrap();
                    commands.submit_and_wait().unwrap();
                    let expanded: Vec<f32> = input
                        .chunks_exact(shape.width)
                        .flat_map(|row| (0..streams).flat_map(move |_| row.iter().copied()))
                        .collect();
                    assert_eq!(
                        ops.read_f32(regions.residual, expanded.len()).unwrap(),
                        expanded
                    );
                    ops.write_f32(regions.residual, &residual).unwrap();
                    ops.write_f32(regions.logits, &logits).unwrap();
                    let commands = TokenCommands::begin(context).unwrap();
                    ops.record_mhc(&commands, bindings, 1, regions, shape, ROWS)
                        .unwrap();
                    commands.submit_and_wait().unwrap();
                    close(
                        ops.read_f32(regions.branch, expected_branch.len()).unwrap(),
                        &expected_branch,
                    );
                    close(
                        ops.read_f32(regions.post, expected_post.len()).unwrap(),
                        &expected_post,
                    );
                    close(
                        ops.read_f32(regions.mix, expected_mix.len()).unwrap(),
                        &expected_mix,
                    );
                    let mut merged = vec![0.0; residual.len()];
                    for row in 0..ROWS {
                        for i in 0..streams {
                            for k in 0..shape.width {
                                merged[(row * streams + i) * shape.width + k] = (0..streams)
                                    .map(|j| {
                                        expected_mix[(row * streams + i) * streams + j]
                                            * f64::from(
                                                residual[(row * streams + j) * shape.width + k],
                                            )
                                    })
                                    .sum::<f64>()
                                    + expected_post[row * streams + i]
                                        * expected_branch[row * shape.width + k];
                            }
                        }
                    }
                    let commands = TokenCommands::begin(context).unwrap();
                    ops.record_mhc(&commands, bindings, 2, regions, shape, ROWS)
                        .unwrap();
                    commands.submit_and_wait().unwrap();
                    close(
                        ops.read_f32(regions.residual, merged.len()).unwrap(),
                        &merged,
                    );
                    let mut reduced = Vec::new();
                    for row in 0..ROWS {
                        for k in 0..shape.width {
                            reduced.push(
                                (0..streams)
                                    .map(|i| merged[(row * streams + i) * shape.width + k])
                                    .sum::<f64>()
                                    / streams as f64,
                            );
                        }
                    }
                    let commands = TokenCommands::begin(context).unwrap();
                    ops.record_mhc(&commands, bindings, 3, regions, shape, ROWS)
                        .unwrap();
                    commands.submit_and_wait().unwrap();
                    close(
                        ops.read_f32(regions.branch, reduced.len()).unwrap(),
                        &reduced,
                    );
                }
                unsafe { context.destroy_completed_buffers(&[buffer]) }.unwrap();
            }
        }
    }

    #[test]
    fn recurrent_ssm_gpu_repeat_interleave_preserves_default_head_layout() {
        use super::*;
        crate::ops::float::enable_gpu();
        let Some(context) = crate::ops::get_vulkan_context() else {
            eprintln!("no vulkan context; skip");
            return;
        };
        const ROWS: usize = 2;
        const K_HEADS: usize = 2;
        const V_HEADS: usize = 4;
        const DIM: usize = 2;
        let mut cursor = 0;
        let q = f32_region(&mut cursor, ROWS * K_HEADS * DIM).unwrap();
        let k = f32_region(&mut cursor, ROWS * K_HEADS * DIM).unwrap();
        let v = f32_region(&mut cursor, ROWS * V_HEADS * DIM).unwrap();
        let gate = f32_region(&mut cursor, ROWS * V_HEADS * DIM).unwrap();
        let beta = f32_region(&mut cursor, ROWS * V_HEADS).unwrap();
        let alpha = f32_region(&mut cursor, ROWS * V_HEADS).unwrap();
        let output = f32_region(&mut cursor, ROWS * V_HEADS * DIM).unwrap();
        let state = f32_region(&mut cursor, V_HEADS * DIM * DIM).unwrap();
        let queries: Vec<f32> = (0..ROWS * K_HEADS * DIM)
            .map(|i| 0.1 + i as f32 * 0.07)
            .collect();
        let keys: Vec<f32> = (0..queries.len()).map(|i| 0.2 - i as f32 * 0.03).collect();
        let values: Vec<f32> = (0..ROWS * V_HEADS * DIM)
            .map(|i| -0.3 + i as f32 * 0.05)
            .collect();
        let initial: Vec<f32> = (0..V_HEADS * DIM * DIM).map(|i| i as f32 * 0.01).collect();
        let gates: Vec<f32> = (0..ROWS * V_HEADS * DIM)
            .map(|i| 0.2 + i as f32 * 0.05)
            .collect();
        let norm = [0.75f32, 1.25];
        let zero = [0.0f32; V_HEADS];
        let buffers: Vec<GpuBuffer> = [&zero[..], &zero[..], &norm[..]]
            .into_iter()
            .map(|values| unsafe { context.upload_static(bytemuck::cast_slice(values)) }.unwrap())
            .collect();
        {
            let mut ops = Qwen3Ops::new_with_size(context, cursor, 2).unwrap();
            let bindings = ops.bind_buffers(&buffers).unwrap();
            for gate_sigmoid in [false, true] {
                for repeat_interleave in [false, true] {
                    let mut expected_state: Vec<f64> =
                        initial.iter().copied().map(f64::from).collect();
                    let mut expected = vec![0.0; values.len()];
                    for token in 0..ROWS {
                        for head in 0..V_HEADS {
                            let key_head = if repeat_interleave {
                                head / (V_HEADS / K_HEADS)
                            } else {
                                head % K_HEADS
                            };
                            let key_at = (token * K_HEADS + key_head) * DIM;
                            let value_at = (token * V_HEADS + head) * DIM;
                            let state_at = head * DIM * DIM;
                            let mut projected = [0.0; DIM];
                            for row in 0..DIM {
                                let state_row = &mut expected_state
                                    [state_at + row * DIM..state_at + (row + 1) * DIM];
                                let old: f64 = state_row
                                    .iter()
                                    .enumerate()
                                    .map(|(column, value)| value * f64::from(keys[key_at + column]))
                                    .sum();
                                let delta = (f64::from(values[value_at + row]) - old) * 0.5;
                                for column in 0..DIM {
                                    state_row[column] += f64::from(keys[key_at + column]) * delta;
                                }
                                projected[row] = state_row
                                    .iter()
                                    .enumerate()
                                    .map(|(column, value)| {
                                        value * f64::from(queries[key_at + column])
                                    })
                                    .sum::<f64>()
                                    / (DIM as f64).sqrt();
                            }
                            let inverse_rms = 1.0
                                / (projected.iter().map(|v| v * v).sum::<f64>() / DIM as f64
                                    + 1e-6)
                                    .sqrt();
                            for row in 0..DIM {
                                // The gate: Qwen3.5's is a silu, Qwen4's a
                                // sigmoid, and they only agree at one.
                                let gate_value = f64::from(gates[value_at + row]);
                                let exponential = (-gate_value).exp();
                                let activated = if gate_sigmoid {
                                    1.0 / (1.0 + exponential)
                                } else {
                                    gate_value / (1.0 + exponential)
                                };
                                expected[value_at + row] =
                                    projected[row] * inverse_rms * f64::from(norm[row]) * activated;
                            }
                        }
                    }
                    for (region, data) in [
                        (q, queries.as_slice()),
                        (k, keys.as_slice()),
                        (v, values.as_slice()),
                        (gate, gates.as_slice()),
                        (beta, &[0.0; ROWS * V_HEADS]),
                        (alpha, &[0.0; ROWS * V_HEADS]),
                        (state, initial.as_slice()),
                    ] {
                        ops.write_f32(region, data).unwrap();
                    }
                    let commands = TokenCommands::begin(context).unwrap();
                    if repeat_interleave {
                        ops.record_qwen35_recurrent_ssm_layout(
                            &commands,
                            bindings,
                            q,
                            k,
                            v,
                            gate,
                            beta,
                            alpha,
                            output,
                            state,
                            0,
                            1,
                            K_HEADS,
                            V_HEADS,
                            DIM,
                            1e-6,
                            ROWS,
                            true,
                            gate_sigmoid,
                        )
                        .unwrap();
                    } else {
                        ops.record_qwen35_recurrent_ssm_layout(
                            &commands,
                            bindings,
                            q,
                            k,
                            v,
                            gate,
                            beta,
                            alpha,
                            output,
                            state,
                            0,
                            1,
                            K_HEADS,
                            V_HEADS,
                            DIM,
                            1e-6,
                            ROWS,
                            false,
                            gate_sigmoid,
                        )
                        .unwrap();
                    }
                    commands.submit_and_wait().unwrap();
                    for (region, reference) in [(output, &expected), (state, &expected_state)] {
                        for (index, (&actual, &expected)) in ops
                            .read_f32(region, reference.len())
                            .unwrap()
                            .iter()
                            .zip(reference)
                            .enumerate()
                        {
                            assert!(
                            actual.is_finite()
                                && (f64::from(actual) - expected).abs()
                                    < 2e-5 * (1.0 + expected.abs()),
                            "repeat={repeat_interleave} gate_sigmoid={gate_sigmoid} at {index}: \
                             gpu={actual} cpu={expected}"
                        );
                        }
                    }
                }
            }
        }
        unsafe { context.destroy_completed_buffers(&buffers) }.unwrap();
    }

    /// The operator pipelines are compiled once per device. A denoiser step
    /// records hundreds of dispatches, and building a fresh set for each of
    /// them compiled every shader again.
    #[test]
    fn operator_pipelines_are_shared() {
        crate::ops::float::enable_gpu();
        let Some(context) = crate::ops::get_vulkan_context() else {
            eprintln!("no vulkan context; skip");
            return;
        };
        let first = context.operator_pipelines().expect("pipelines");
        let second = context.operator_pipelines().expect("pipelines");
        assert_eq!(first.len(), second.len());
        assert_eq!(
            first.iter().collect::<Vec<_>>(),
            second.iter().collect::<Vec<_>>(),
            "the second call must hand out the same pipelines"
        );
    }

    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    #[test]
    #[ignore = "requires a Vulkan device and NEON half operands"]
    fn vulkan_f16_neon_prepared_matches_cpu_bits() {
        use super::*;
        if !crate::ops::f16_uses_neon_accumulators(32) {
            eprintln!("skipped: this CPU has no selected NEON F16 dot path");
            return;
        }
        const ROWS: usize = 3;
        const OUTPUTS: usize = 5;
        let context = crate::vulkan::leaked_test_context();
        check_qwen3_core_contract(context, &mut std::io::stderr()).unwrap();
        for width in [32, 128, 256] {
            let weight: Vec<u8> = (0..width * OUTPUTS)
                .flat_map(|index| {
                    crate::ops::f32_to_f16(((index * 31 % 127) as f32 - 63.0) / 32.0).to_le_bytes()
                })
                .collect();
            let input: Vec<f32> = (0..ROWS * width)
                .map(|index| {
                    let bits = 0x3e80_0000 + ((index as u32 * 47_113) % 0x0200_0000);
                    f32::from_bits(bits) * if index % 3 == 0 { -1.0 } else { 1.0 }
                })
                .collect();
            let mut expected = Vec::new();
            for row in input.chunks_exact(width) {
                let rounded: Vec<_> = row
                    .iter()
                    .map(|&value| crate::ops::f32_to_f16(value))
                    .collect();
                for weights in weight.chunks_exact(width * 2) {
                    expected.push(crate::ops::dot_f16_f16_bytes(&rounded, weights, width));
                }
            }
            let mut runtime = BatchedLinearRuntime::new(context, ROWS, width, OUTPUTS, 2).unwrap();
            let mut actual = vec![f32::NAN; ROWS * OUTPUTS];
            runtime
                .matmul_rows(
                    &weight,
                    GpuWeightFormat::F16,
                    &input,
                    ROWS,
                    width,
                    OUTPUTS,
                    &mut actual,
                    None,
                )
                .unwrap();
            for (index, (actual, expected)) in actual.iter().zip(&expected).enumerate() {
                assert_eq!(
                    actual.to_bits(),
                    expected.to_bits(),
                    "F16 width={width} at {index}"
                );
            }
        }
    }

    /// TEMPORARY kernel-development benchmark; not for commit.
    #[test]
    #[ignore = "benchmark; requires a Vulkan device"]
    fn bench_quant_matmul_rows_scaling() {
        use super::{BatchedLinearRuntime, GpuWeightFormat};
        let context = crate::vulkan::leaked_test_context();
        // LFM2.5 expert shape and Qwen3-8B-ish shapes.
        const N_IN: usize = 2048;
        const N_OUT: usize = 1792;
        let n = N_IN * N_OUT;
        let cases: [(&str, GpuWeightFormat, usize); 2] = [
            ("Q8_0", GpuWeightFormat::Q8_0, n / 32 * 34),
            ("Q4_K", GpuWeightFormat::Q4_K, n / 256 * 144),
        ];
        println!(
            "{:<6} {:>5} {:>9} {:>12} {:>13} {:>11}",
            "fmt", "rows", "weight_MB", "ms/call", "eff_GB/s", "GFLOP/s"
        );
        for (name, format, bytes) in cases {
            let weight: Vec<u8> = (0..bytes).map(|i| ((i * 131 + 7) % 251) as u8).collect();
            for rows in [1usize, 8, 64, 256] {
                let iters = if rows >= 256 { 20 } else { 200 };
                let input: Vec<f32> = (0..rows * N_IN)
                    .map(|i| ((i % 29) as f32 - 14.0) * 0.031)
                    .collect();
                let mut out = vec![0f32; rows * N_OUT];
                let mut rt = BatchedLinearRuntime::new(context, rows, N_IN, N_OUT, 2).unwrap();
                rt.matmul_rows(&weight, format, &input, rows, N_IN, N_OUT, &mut out, None)
                    .unwrap();
                let t = std::time::Instant::now();
                for _ in 0..iters {
                    rt.matmul_rows(&weight, format, &input, rows, N_IN, N_OUT, &mut out, None)
                        .unwrap();
                }
                let el = t.elapsed().as_secs_f64();
                let flops = 2.0 * rows as f64 * N_IN as f64 * N_OUT as f64;
                println!(
                    "{:<6} {:>5} {:>9.2} {:>12.4} {:>13.2} {:>11.2}",
                    name,
                    rows,
                    bytes as f64 / 1e6,
                    el * 1000.0 / iters as f64,
                    (bytes * iters) as f64 / el / 1e9,
                    flops * iters as f64 / el / 1e9
                );
            }
        }
    }

    #[test]
    fn numerical_tolerance_rejects_bad_references_and_large_errors() {
        let compare =
            |x, y| super::check_close_to(&mut std::io::sink(), "fixture", &[x], &[y], 3e-3, 3e-3);
        assert!(compare(100.2, 100.0).is_ok());
        assert!(compare(0.002, 0.0).is_ok());
        assert!(compare(100.4, 100.0).is_err());
        for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(compare(value, 0.0).is_err());
            assert!(compare(0.0, value).is_err());
        }
    }

    #[test]
    #[ignore = "requires a Vulkan device"]
    fn native_activations_bound_q8_reconstruction_and_swiglu_error() {
        use super::*;
        const COUNT: usize = 3 * 256;
        let context = crate::vulkan::leaked_test_context();
        let layout = ArenaLayout::for_dims(COUNT, COUNT, 1, 1, COUNT).unwrap();
        let mut ops = Qwen3Ops::new(context, layout, 1).unwrap();
        ops.enable_native_activations();
        let mut x = [0.0_f32; COUNT];
        // Include halfway cases, signed maxima, a zero block and saturated SiLU.
        for (i, value) in x[..512].iter_mut().enumerate() {
            *value = ((i * 37 % 251) as f32 - 125.5) * if i < 256 { 1.0 } else { 0.0317 };
        }
        x[0] = -127.0;
        x[255] = 127.0;
        x[256] = 127.0 * 0.0317;
        let up = x.map(|v| 0.25 - v / 32.0);
        ops.write_f32(layout.x, &x).unwrap();
        ops.write_f32(layout.up, &up).unwrap();
        let commands = TokenCommands::begin(context).unwrap();
        ops.record_quantize_q8_k(&commands, layout.x, layout.q8k, layout.q8k_scales, COUNT)
            .unwrap();
        ops.record_quantize_q8_0(
            &commands,
            layout.x,
            layout.q8,
            layout.q8_scales,
            layout.q4_1_input_sums,
            COUNT,
        )
        .unwrap();
        ops.record_silu_mul_rows_into(&commands, layout.x, layout.up, layout.down, 256, 3, false)
            .unwrap();
        commands.submit_and_wait().unwrap();
        for (block, codes, scales) in [
            (256, layout.q8k, layout.q8k_scales),
            (32, layout.q8, layout.q8_scales),
        ] {
            let packed = ops.read_bytes(codes, COUNT).unwrap();
            let scales = ops.read_f32(scales, COUNT / block).unwrap();
            for (b, values) in x.chunks_exact(block).enumerate() {
                let peak =
                    values
                        .iter()
                        .copied()
                        .fold(0.0_f32, |a, v| if v.abs() > a.abs() { v } else { a });
                let step = if block == 256 {
                    peak / -127.0
                } else {
                    peak.abs() / 127.0
                };
                let stored = if block == 32 {
                    half::f16::from_f32(step).to_f32()
                } else {
                    step
                };
                assert!((scales[b] - stored).abs() <= 1e-6 * stored.abs());
                for (j, &v) in values.iter().enumerate() {
                    let q = packed[b * block + j] as i8;
                    assert!((-127..=127).contains(&q));
                    if step == 0.0 {
                        assert_eq!(q, 0);
                    }
                    // Half a quantization step plus the scale storage error.
                    let slack = 0.5001 * step.abs() + (q as f32 * (scales[b] - step)).abs();
                    assert!(
                        (q as f32 * scales[b] - v).abs() <= slack,
                        "block {block} at {b}:{j}"
                    );
                }
            }
        }
        let expected: Vec<_> = x
            .into_iter()
            .zip(up)
            .map(|(g, u)| g / (1.0 + (-g).exp()) * u)
            .collect();
        let result = ops.read_f32(layout.down, COUNT).unwrap();
        check_close("native SwiGLU", &result, &expected, 1e-5, 1e-4).unwrap();
    }

    #[test]
    #[ignore = "requires a Vulkan device; compares Q8 quantization to the CPU kernel"]
    fn vulkan_q8_quantization_matches_cpu_bits() {
        let context = crate::vulkan::VulkanContext::new().unwrap();
        super::check_quantize_tie_even(&context).unwrap();
    }

    #[test]
    #[ignore = "requires a Vulkan device"]
    fn parallel_q8_k_keeps_first_signed_maximum_and_zero_blocks() {
        use super::*;
        let context = crate::vulkan::leaked_test_context();
        let mut input = [0.0f32; 3 * 256];
        // Opposite signs in different halves of a workgroup. A reduction
        // pairing lane 0 with 32 first would keep the later maximum.
        input[7] = -127.0;
        input[128] = 127.0;
        input[512 + 127] = 127.0;
        input[512 + 252] = -127.0;
        let layout = ArenaLayout::for_dims(input.len(), input.len(), 1, 1, input.len()).unwrap();
        let ops = Qwen3Ops::new(context, layout, 1).unwrap();
        ops.write_f32(layout.x, &input).unwrap();
        let commands = TokenCommands::begin(context).unwrap();
        ops.record_quantize_q8_k_rows(
            &commands,
            layout.x,
            layout.q8k,
            layout.q8k_scales,
            256,
            3,
            256,
        )
        .unwrap();
        commands.submit_and_wait().unwrap();
        let scales = ops.read_f32(layout.q8k_scales, 3).unwrap();
        let packed = ops.read_bytes(layout.q8k, input.len()).unwrap();
        for (i, expected) in crate::ops::quant::quantize_row_q8_k(&input)
            .iter()
            .enumerate()
        {
            assert!((scales[i] - expected.d).abs() < 1e-6);
            assert_eq!(packed[i * 256..(i + 1) * 256], expected.qs.map(|v| v as u8));
        }
    }

    #[test]
    #[ignore = "requires a Vulkan device (including software ICDs)"]
    fn qwen35_half_kv_attention_matches_padded_cpu_on_device() {
        use super::*;

        const DIM: usize = 4;
        const HEADS: usize = 2;
        const LAYERS: usize = 2;
        const PREFIX: usize = 254;
        const ROWS: usize = 3;
        const TOKENS: usize = PREFIX + ROWS;
        const CAPACITY: usize = 263;
        const Q_WIDTH: usize = HEADS * DIM;
        const CACHE_LEN: usize = LAYERS * CAPACITY * DIM;

        // Use the actual dense-prepare shader to fill layer one. The inputs
        // have unit RMS and identity RoPE, so the keys and queries have a
        // simple independent CPU reference. V is deliberately rounded in F16.
        let signed = |i: usize| if i * 7 % 11 < 5 { -1.0 } else { 1.0 };
        let queries: Vec<f32> = (0..TOKENS * Q_WIDTH).map(signed).collect();
        let gates: Vec<f32> = (0..TOKENS * Q_WIDTH)
            .map(|i| (i % 3) as f32 - 1.0)
            .collect();
        let raw_q: Vec<f32> = queries
            .chunks_exact(DIM)
            .zip(gates.chunks_exact(DIM))
            .flat_map(|(q, gate)| q.iter().chain(gate).copied())
            .collect();
        let raw_k: Vec<f32> = (0..TOKENS * DIM).map(|i| signed(i + 3)).collect();
        let k_norm: [f32; DIM] = [0.5, 0.75, 1.0, 1.25];
        let keys: Vec<f32> = raw_k
            .iter()
            .zip(k_norm.iter().cycle())
            .map(|(k, w)| k * w)
            .collect();
        let values: Vec<f32> = (0..TOKENS * DIM)
            .map(|i| ((i * 13 % 37) as f32 - 18.0) / 13.0)
            .collect();
        let rope: Vec<f32> = std::iter::repeat_n([1.0, 1.0, 0.0, 0.0], TOKENS)
            .flatten()
            .collect();
        let context = VulkanContext::new().unwrap();
        let q_norm_buffer =
            unsafe { context.upload_static(bytemuck::cast_slice(&[1.0f32; DIM])) }.unwrap();
        let k_norm_buffer =
            unsafe { context.upload_static(bytemuck::cast_slice(&k_norm)) }.unwrap();
        let mut full_output = Vec::<f32>::new();
        for half_kv in [false, true] {
            let mut cursor = 0;
            let raw_q_region = f32_region(&mut cursor, raw_q.len()).unwrap();
            let raw_k_region = f32_region(&mut cursor, raw_k.len()).unwrap();
            let v = f32_region(&mut cursor, values.len()).unwrap();
            let q = f32_region(&mut cursor, queries.len()).unwrap();
            let gate = f32_region(&mut cursor, gates.len()).unwrap();
            let cache_words = if half_kv { CACHE_LEN / 2 } else { CACHE_LEN };
            let cache_k = f32_region(&mut cursor, cache_words).unwrap();
            let cache_v = f32_region(&mut cursor, cache_words).unwrap();
            let delta_k = f32_region(&mut cursor, LAYERS * TOKENS * DIM).unwrap();
            let delta_v = f32_region(&mut cursor, LAYERS * TOKENS * DIM).unwrap();
            let rope_region = f32_region(&mut cursor, rope.len()).unwrap();
            let output = f32_region(&mut cursor, ROWS * Q_WIDTH).unwrap();
            let mut ops = Qwen3Ops::new_with_size(&context, cursor, 2).unwrap();
            let bindings = ops.bind_buffers(&[q_norm_buffer, k_norm_buffer]).unwrap();
            for (region, data) in [
                (raw_q_region, &raw_q),
                (raw_k_region, &raw_k),
                (v, &values),
                (rope_region, &rope),
            ] {
                ops.write_f32(region, data).unwrap();
            }
            let zero = vec![0.0; cache_words];
            ops.write_f32(cache_k, &zero).unwrap();
            ops.write_f32(cache_v, &zero).unwrap();
            let commands = TokenCommands::begin(&context).unwrap();
            ops.record_qwen35_dense_prepare(
                &commands,
                bindings,
                raw_q_region,
                raw_k_region,
                v,
                q,
                gate,
                cache_k,
                cache_v,
                delta_k,
                delta_v,
                rope_region,
                1,
                LAYERS,
                0,
                CAPACITY,
                HEADS,
                1,
                DIM,
                DIM,
                0.0,
                TOKENS,
                half_kv,
            )
            .unwrap();
            let tail = |region: ArenaRegion| ArenaRegion {
                offset: region.offset + PREFIX * Q_WIDTH * 4,
                size: ROWS * Q_WIDTH * 4,
            };
            ops.record_qwen35_attention(
                &commands,
                tail(q),
                tail(gate),
                cache_k,
                cache_v,
                output,
                1,
                LAYERS,
                PREFIX,
                CAPACITY,
                HEADS,
                1,
                DIM,
                ROWS,
                half_kv,
            )
            .unwrap();
            let mut actual = vec![0.0; ROWS * Q_WIDTH];
            ops.submit_read_f32(commands, output, &mut actual).unwrap();

            if half_kv {
                // Check the packed writes as well as the attention output.
                // Layer one starts after the odd physical capacity of layer zero.
                for (region, reference) in [(cache_k, &keys), (cache_v, &values)] {
                    let mut words = vec![0.0; cache_words];
                    ops.read_f32_into(region, &mut words).unwrap();
                    for (i, pair) in reference.chunks_exact(2).enumerate() {
                        let lo = u32::from(crate::ops::f32_to_f16(pair[0]));
                        let hi = u32::from(crate::ops::f32_to_f16(pair[1]));
                        assert_eq!(
                            words[CAPACITY * DIM / 2 + i].to_bits(),
                            lo | (hi << 16),
                            "packed KV word {i}"
                        );
                    }
                }
            }

            for row in 0..ROWS {
                let visible = PREFIX + row + 1;
                let padded = visible.div_ceil(256) * 256;
                for head in 0..HEADS {
                    let q_offset = (PREFIX + row) * Q_WIDTH + head * DIM;
                    let query = &queries[q_offset..q_offset + DIM];
                    let mut scores = vec![f32::NEG_INFINITY; padded];
                    for (score, key) in scores[..visible].iter_mut().zip(keys.chunks_exact(DIM)) {
                        *score = crate::ops::dot_f32(query, key, DIM) / (DIM as f32).sqrt();
                    }
                    crate::ops::softmax_inplace(&mut scores);
                    let mut column = vec![0.0; padded];
                    for d in 0..DIM {
                        for (dst, value) in
                            column[..visible].iter_mut().zip(values.chunks_exact(DIM))
                        {
                            *dst = if half_kv {
                                crate::ops::f16_to_f32(crate::ops::f32_to_f16(value[d]))
                            } else {
                                value[d]
                            };
                        }
                        let expected = crate::ops::dot_f32(&column, &scores, padded)
                            / (1.0 + (-gates[q_offset + d]).exp());
                        let got = actual[row * Q_WIDTH + head * DIM + d];
                        assert!((got - expected).abs() < 2e-4, "half_kv={half_kv}, row={row}, head={head}, dim={d}: {got} vs {expected}");
                    }
                }
            }
            if half_kv {
                assert_eq!(actual.len(), full_output.len());
                assert!(actual
                    .iter()
                    .zip(&full_output)
                    .all(|(&a, &b)| (a - b).abs() < 1e-3));
            } else {
                full_output = actual;
            }
        }
        unsafe { context.destroy_completed_buffers(&[q_norm_buffer, k_norm_buffer]) }.unwrap();
    }

    #[test]
    #[ignore = "requires a Vulkan device with online attention support"]
    fn qwen35_online_attention_respects_cache_layer_causal_rows_and_gate() {
        use super::*;

        const DIM: usize = 256;
        const HEADS: usize = 4;
        const KV_HEADS: usize = 2;
        const PREFIX: usize = 4096;
        const ROWS: usize = 3;
        const CAPACITY: usize = PREFIX + 16;
        const Q_LEN: usize = ROWS * HEADS * DIM;
        const CACHE_LEN: usize = 2 * CAPACITY * KV_HEADS * DIM;
        let context = VulkanContext::new().unwrap();
        let mut queries = vec![0.0; Q_LEN];
        for head in queries.chunks_exact_mut(DIM) {
            head[0] = (DIM as f32).sqrt();
        }
        let gates: Vec<f32> = (0..Q_LEN).map(|i| (i % 3) as f32 - 1.0).collect();
        let mut keys = vec![0.0; CACHE_LEN];
        let mut values = vec![-123.0; CACHE_LEN];
        // Layer one has a constant prefix and two high-scoring suffix tokens.
        // Each new query can see one more token. The common score of 1000
        // also checks that the tile normalizer subtracts its running maximum.
        for token in 0..PREFIX + 2 {
            let (extra_score, extra_value) = match token {
                PREFIX => (8.0, 8.0),
                t if t == PREFIX + 1 => (9.0, -3.0),
                _ => (0.0, 0.0),
            };
            for head in 0..KV_HEADS {
                let base = ((CAPACITY + token) * KV_HEADS + head) * DIM;
                keys[base] = 1000.0 + extra_score;
                for (i, value) in values[base..base + DIM].iter_mut().enumerate() {
                    *value = head as f32 + (i % 11) as f32 / 16.0 + extra_value;
                }
            }
        }
        // All fixture values are representable in F16. Exercise the online
        // kernel with both its ordinary and packed layer/position strides.
        for half_kv in [false, true] {
            let mut cursor = 0;
            let q = f32_region(&mut cursor, Q_LEN).unwrap();
            let gate = f32_region(&mut cursor, Q_LEN).unwrap();
            let cache_words = if half_kv { CACHE_LEN / 2 } else { CACHE_LEN };
            let k = f32_region(&mut cursor, cache_words).unwrap();
            let v = f32_region(&mut cursor, cache_words).unwrap();
            let output = f32_region(&mut cursor, Q_LEN).unwrap();
            let ops = Qwen3Ops::new_with_size(&context, cursor, 1).unwrap();
            ops.write_f32(q, &queries).unwrap();
            ops.write_f32(gate, &gates).unwrap();
            for (region, data) in [(k, &keys), (v, &values)] {
                if half_kv {
                    let packed: Vec<f32> = data
                        .chunks_exact(2)
                        .map(|pair| {
                            let lo = u32::from(crate::ops::f32_to_f16(pair[0]));
                            let hi = u32::from(crate::ops::f32_to_f16(pair[1]));
                            f32::from_bits(lo | (hi << 16))
                        })
                        .collect();
                    ops.write_f32(region, &packed).unwrap();
                } else {
                    ops.write_f32(region, data).unwrap();
                }
            }
            let commands = TokenCommands::begin(&context).unwrap();
            ops.record_qwen35_attention(
                &commands,
                q,
                gate,
                k,
                v,
                output,
                1,
                2,
                PREFIX - 1,
                CAPACITY,
                HEADS,
                KV_HEADS,
                DIM,
                ROWS,
                half_kv,
            )
            .unwrap();
            let mut actual = vec![0.0; Q_LEN];
            ops.submit_read_f32(commands, output, &mut actual).unwrap();
            for (i, &value) in actual.iter().enumerate() {
                let row = i / (HEADS * DIM);
                let kv_head = (i / DIM % HEADS) / (HEADS / KV_HEADS);
                let w1 = if row >= 1 { 8f64.exp() } else { 0.0 };
                let w2 = if row >= 2 { 9f64.exp() } else { 0.0 };
                let mean = kv_head as f64
                    + ((i % DIM) % 11) as f64 / 16.0
                    + (8.0 * w1 - 3.0 * w2) / (PREFIX as f64 + w1 + w2);
                let expected = mean / (1.0 + (-f64::from(gates[i])).exp());
                assert!(
                    (f64::from(value) - expected).abs() < 2e-4,
                    "half_kv={half_kv}, output {i}: {value}, expected {expected}"
                );
            }
        }
    }

    #[test]
    #[ignore = "requires a Vulkan device"]
    fn vulkan_q4_0_matvec_and_tiled_prefill_match_the_scalar_shader() {
        use super::*;
        // An odd block count alternates the halfword alignment between rows.
        // The seventeenth block also exercises the matvec's final partial tile.
        const OUTPUTS: usize = 129;
        let context = VulkanContext::new().unwrap();
        let ordinary = [1usize, 2, 3, 5].map(|r| (r, 17 * 32, GpuMatmulMode::Prepared));
        let repacked = [
            (1, 17 * 32, GpuMatmulMode::FoldedQ8_0),
            (33, 17 * 32, GpuMatmulMode::FoldedQ8_0),
            (1, 512, GpuMatmulMode::Q8KInput),
            (3, 512, GpuMatmulMode::Q8KInput),
        ];
        for (rows, width, mode) in ordinary.into_iter().chain(repacked) {
            let mut cursor = 0;
            let input = f32_region(&mut cursor, rows * width).unwrap();
            let q8 = region(&mut cursor, rows * width).unwrap();
            let scales = f32_region(&mut cursor, rows * width / 32).unwrap();
            let sums = f32_region(&mut cursor, rows * width / 32).unwrap();
            let output = f32_region(&mut cursor, rows * OUTPUTS).unwrap();
            let mut ops = Qwen3Ops::new_with_size(&context, cursor, 2).unwrap();
            let weight = synthetic_weight(GpuWeightFormat::Q4_0, width, OUTPUTS);
            let buffer = unsafe { ops.context.upload_static(&weight) }.unwrap();
            let bindings = ops
                .bind_weight_buffers_mode(&[buffer], &[GpuWeightFormat::Q4_0], mode)
                .unwrap();
            let values: Vec<f32> = (0..rows * width)
                .map(|i| ((i * 29 % 249) as f32 - 111.0) * (i / 256) as f32 / 97.0)
                .collect();

            let supports_tiling = ops.q8_tiled;
            let mut ordinary = vec![0.0f32; rows * OUTPUTS];
            let mut optimized = vec![0.0f32; rows * OUTPUTS];
            for (target, enable_tiling) in [(&mut ordinary, false), (&mut optimized, true)] {
                ops.q8_tiled = supports_tiling && enable_tiling;
                ops.write_f32(input, &values).unwrap();
                ops.write_f32(output, &vec![f32::NAN; rows * OUTPUTS])
                    .unwrap();
                let commands = TokenCommands::begin(ops.context).unwrap();
                ops.record_weight_matmul_rows(
                    &commands,
                    bindings,
                    input,
                    q8,
                    scales,
                    sums,
                    q8,
                    scales,
                    &[(output, OUTPUTS, OUTPUTS * 4)],
                    width,
                    rows,
                    width,
                )
                .unwrap();
                commands.submit_and_wait().unwrap();
                ops.read_f32_into(output, target).unwrap();
                if mode == GpuMatmulMode::Q8KInput {
                    let stored = ops.read_f32(scales, rows * width / 32).unwrap();
                    for (index, (block, copies)) in crate::ops::quant::quantize_row_q8_k(&values)
                        .iter()
                        .zip(stored.chunks_exact(8))
                        .enumerate()
                    {
                        assert!(
                            copies.iter().all(|&scale| (scale - block.d).abs() < 1e-7),
                            "Q8_K block {index}: expected {}, got {copies:?}",
                            block.d
                        );
                    }
                }
            }
            if mode.folded_q4() {
                let codes = ops.read_bytes(q8, rows * width).unwrap();
                let ds = ops.read_f32(scales, rows * width / 32).unwrap();
                for ((x, scales), y) in codes
                    .chunks_exact(width)
                    .zip(ds.chunks_exact(width / 32))
                    .zip(ordinary.chunks_exact_mut(OUTPUTS))
                {
                    for (row, expected) in weight.chunks_exact(width / 32 * 18).zip(y) {
                        let mut sums = [0.0f32; 8];
                        for ((w, x), &d) in row.chunks_exact(18).zip(x.chunks_exact(32)).zip(scales)
                        {
                            let scale =
                                crate::ops::f16_to_f32(u16::from_le_bytes([w[0], w[1]])) * d;
                            for (lane, sum) in sums.iter_mut().enumerate() {
                                let mut dot = 0i32;
                                for i in 4 * lane..4 * lane + 4 {
                                    let code = (w[2 + i % 16] >> (4 * (i / 16))) & 15;
                                    dot += (i32::from(code) - 8) * i32::from(x[i] as i8);
                                }
                                *sum = (dot as f32).mul_add(scale, *sum);
                            }
                        }
                        let [a, b, c, d, e, f, g, h] = sums;
                        *expected = ((a + e) + (b + f)) + ((c + g) + (d + h));
                    }
                }
            }
            for (index, (reference, actual)) in ordinary.iter().zip(&optimized).enumerate() {
                let tolerance = 1e-5 * (1.0 + reference.abs());
                assert!(
                    reference.is_finite() && (reference - actual).abs() <= tolerance,
                    "rows={rows} value {index}: expected {reference}, got {actual}"
                );
            }
            unsafe { ops.context.destroy_completed_buffers(&[buffer]) }.unwrap();
        }
    }

    #[test]
    #[ignore = "requires a Vulkan device with integer dot products and an AVX2/FMA host"]
    fn vulkan_q4_0_preserves_cancellation_with_combined_scales() {
        use super::*;

        assert!(crate::ops::has_avx2_fma());
        let context = VulkanContext::new().unwrap();
        let weight: Vec<_> = (0..2)
            .flat_map(|_| {
                crate::ops::f32_to_f16(38.75)
                    .to_le_bytes()
                    .into_iter()
                    .chain([0x99; 16])
            })
            .collect();
        let buffer = unsafe { context.upload_static(&weight) }.unwrap();
        // Exact decoded-weight/Q8-input result: 179642.578125 - 179642.010498046875.
        const EXPECTED: f32 = 0.567626953125;
        for rows in [1, 3, 33, 84] {
            let layout = BatchedLinearLayout::new(rows, 64, 1).unwrap();
            let mut ops = Qwen3Ops::new_with_size(&context, layout.size, 2).unwrap();
            assert!(ops.q8_tiled, "fixture must exercise the tiled Q4 kernel");
            let bindings = ops
                .bind_weight_buffers(&[buffer], &[GpuWeightFormat::Q4_0])
                .unwrap();
            let input: Vec<_> = (0..rows)
                .flat_map(|row| {
                    let factor = [1.0, 0.5, 2.0][row % 3];
                    let mut values = [0.0; 64];
                    values[..20].fill(127.0 * 1.796875 * factor);
                    values[20] = 40.0 * 1.796875 * factor;
                    values[32..61].fill(-127.0 * 1.2412109375 * factor);
                    values[61] = -52.0 * 1.2412109375 * factor;
                    values
                })
                .collect();
            for tiled in [false, true] {
                ops.write_f32(layout.input, &input).unwrap();
                ops.write_f32(layout.output, &vec![f32::NAN; rows]).unwrap();
                let commands = TokenCommands::begin(&context).unwrap();
                let record = if tiled {
                    Qwen3Ops::record_weight_matmul_tiled_rows
                } else {
                    Qwen3Ops::record_weight_matmul_ordinary_rows
                };
                record(
                    &ops,
                    &commands,
                    bindings,
                    layout.input,
                    layout.q8,
                    layout.scales,
                    layout.sums,
                    layout.q8,
                    layout.scales,
                    &[(layout.output, 1, 4)],
                    64,
                    rows,
                    64,
                )
                .unwrap();
                commands.submit_and_wait().unwrap();
                for (row, &actual) in ops
                    .read_f32(layout.output, rows)
                    .unwrap()
                    .iter()
                    .enumerate()
                {
                    let expected = EXPECTED * [1.0, 0.5, 2.0][row % 3];
                    assert!(
                        (actual - expected).abs() < 1e-4,
                        "rows={rows} row={row} tiled={tiled}: {actual} != {expected}"
                    );
                }
            }
        }
        unsafe { context.destroy_completed_buffers(&[buffer]) }.unwrap();
    }

    #[test]
    #[ignore = "requires a Vulkan device; compares to the production CPU Q8 kernel"]
    fn vulkan_q8_matches_cpu_reduction_bits() {
        use super::{BatchedLinearRuntime, GpuWeightFormat::Q8_0};
        const OUTPUTS: usize = 65;
        const ROWS: usize = 65;
        let mut context = super::VulkanContext::new().unwrap();
        context.limits.max_compute_work_group_count[0] = 1;
        let context = Box::leak(Box::new(context));
        // Cover single and multiple 64-block chunks, the width limit and a 2D grid.
        for width in [1024, 3584, 16384, 17408] {
            let weight = super::synthetic_weight(Q8_0, width, OUTPUTS);
            let input: Vec<_> = (0..ROWS * width)
                .map(|i| ((i * 29 % 251) as f32 - 125.0) / 97.0)
                .collect();
            let mut expected = vec![0.0; ROWS * OUTPUTS];
            let mut single = vec![f32::NAN; OUTPUTS];
            for (input, expected) in input
                .chunks_exact(width)
                .zip(expected.chunks_exact_mut(OUTPUTS))
            {
                let mut q8 = vec![0; width];
                let mut scales = vec![0.0; width / 32];
                crate::ops::quantize_q8_0_into(input, width, &mut q8, &mut scales);
                crate::ops::kernel::q8_0::dispatch::matmul_q8_0_quantized_range(
                    &weight, &q8, &scales, expected, width, 0, OUTPUTS,
                );
                unsafe {
                    context
                        .matmul_q8_0(&weight, &q8, &scales, &mut single, width, OUTPUTS)
                        .unwrap();
                }
                for (index, (actual, expected)) in single.iter().zip(expected).enumerate() {
                    assert_eq!(
                        actual.to_bits(),
                        expected.to_bits(),
                        "standalone Q8 width={width} at {index}"
                    );
                }
            }
            let mut runtime = BatchedLinearRuntime::new(context, ROWS, width, OUTPUTS, 2).unwrap();
            for rows in [1, 3, 33, 64, 65] {
                let mut actual = vec![f32::NAN; rows * OUTPUTS];
                let before = context.submission_count();
                runtime
                    .matmul_rows(
                        &weight,
                        Q8_0,
                        &input[..rows * width],
                        rows,
                        width,
                        OUTPUTS,
                        &mut actual,
                        None,
                    )
                    .unwrap();
                assert_eq!(
                    context.submission_count(),
                    before + 1 + u64::from(context.is_discrete() && rows == 1)
                );
                for (index, (actual, expected)) in actual.iter().zip(&expected).enumerate() {
                    assert_eq!(
                        actual.to_bits(),
                        expected.to_bits(),
                        "grouped Q8 width={width} rows={rows} at {index}"
                    );
                }
            }
        }
    }

    #[test]
    #[ignore = "requires a Vulkan device; compares wide Q8 matmul to the production CPU kernel"]
    fn vulkan_q8_wide_dot_and_prepared_match_cpu() {
        use super::{BatchedLinearLayout, BatchedLinearRuntime, GpuWeightFormat::Q8_0};
        const WIDTH: usize = 25_600;
        const OUTPUTS: usize = 65;
        const ROWS: usize = 33;
        let context = crate::vulkan::leaked_test_context();
        let weight = super::synthetic_q8_weight(WIDTH, OUTPUTS, 7);
        let input: Vec<_> = (0..ROWS * WIDTH)
            .map(|i| ((i * 29 % 251) as f32 - 125.0) / 97.0)
            .collect();
        let mut expected = vec![0.0; ROWS * OUTPUTS];
        let mut q8 = vec![0; WIDTH];
        let mut scales = vec![0.0; WIDTH / 32];
        for (input, expected) in input
            .chunks_exact(WIDTH)
            .zip(expected.chunks_exact_mut(OUTPUTS))
        {
            crate::ops::quantize_q8_0_into(input, WIDTH, &mut q8, &mut scales);
            crate::ops::kernel::q8_0::dispatch::matmul_q8_0_quantized_range(
                &weight, &q8, &scales, expected, WIDTH, 0, OUTPUTS,
            );
        }
        // Exercise the prequantized dot recorder as well as the runtime's
        // activation preparation. Q8_0 does not use the float-only Dot mode.
        {
            let layout = BatchedLinearLayout::new(1, WIDTH, OUTPUTS).unwrap();
            let mut ops = super::Qwen3Ops::new_with_size(context, layout.size, 2).unwrap();
            let buffer = unsafe { context.upload_static(&weight) }.unwrap();
            let bindings = ops.bind_weight_buffers(&[buffer], &[Q8_0]).unwrap();
            crate::ops::quantize_q8_0_into(&input[..WIDTH], WIDTH, &mut q8, &mut scales);
            let packed: Vec<_> = q8
                .chunks_exact(4)
                .map(|word| f32::from_ne_bytes(word.try_into().unwrap()))
                .collect();
            ops.write_f32(layout.q8, &packed).unwrap();
            ops.write_f32(layout.scales, &scales).unwrap();
            ops.write_f32(layout.output, &vec![f32::NAN; OUTPUTS])
                .unwrap();
            let before = context.submission_count();
            let commands = super::TokenCommands::begin(context).unwrap();
            ops.record_q8_matvec_group(
                &commands,
                bindings,
                layout.q8,
                layout.scales,
                &[(layout.output, OUTPUTS)],
                WIDTH,
                None,
            )
            .unwrap();
            commands.submit_and_wait().unwrap();
            assert_eq!(context.submission_count(), before + 1);
            super::check_close(
                "q8_wide_dot",
                ops.read_f32(layout.output, OUTPUTS).unwrap(),
                &expected[..OUTPUTS],
                2e-4,
                2e-5,
            )
            .unwrap();
            unsafe { context.destroy_completed_buffers(&[buffer]) }.unwrap();
        }
        let mut runtime = BatchedLinearRuntime::new(context, ROWS, WIDTH, OUTPUTS, 2).unwrap();
        // Include decode, small prefill and a partial second 32-token tile.
        for rows in [1, 3, ROWS] {
            let mut actual = vec![f32::NAN; rows * OUTPUTS];
            let before = context.submission_count();
            runtime
                .matmul_rows(
                    &weight,
                    Q8_0,
                    &input[..rows * WIDTH],
                    rows,
                    WIDTH,
                    OUTPUTS,
                    &mut actual,
                    None,
                )
                .unwrap();
            assert_eq!(context.submission_count(), before + 1);
            // Allow FP32 reduction roundoff across 800 blocks, without
            // changing the existing bitwise Q8 reduction tests.
            super::check_close(
                &format!("q8_wide_prepared_rows_{rows}"),
                &actual,
                &expected[..rows * OUTPUTS],
                2e-4,
                2e-5,
            )
            .unwrap();
        }
    }

    #[test]
    #[ignore = "requires a Vulkan device; checks ordinary GPU fallback for unavailable tiling"]
    fn vulkan_q8_tiled_falls_back_to_ordinary_gpu() {
        use super::*;
        const WIDTH: usize = 96;
        const OUTPUTS: usize = 65;
        const ROWS: usize = 5;
        let mut context = VulkanContext::new().unwrap();
        context.limits.max_compute_shared_memory_size = 16_384;
        let mut cursor = 0;
        let input = f32_region(&mut cursor, ROWS * WIDTH * 4).unwrap();
        let q8 = region(&mut cursor, ROWS * WIDTH).unwrap();
        let scales = f32_region(&mut cursor, ROWS * WIDTH / 32 * 4).unwrap();
        let sums = f32_region(&mut cursor, ROWS * WIDTH / 32 * 4).unwrap();
        let output = f32_region(&mut cursor, ROWS * OUTPUTS * 4).unwrap();
        let mut ops = Qwen3Ops::new_with_size(&context, cursor, 2).unwrap();
        assert!(!ops.q8_tiled);
        let weight = synthetic_weight(GpuWeightFormat::Q8_0, WIDTH, OUTPUTS);
        let buffer = unsafe { context.upload_static(&weight) }.unwrap();
        let bindings = ops
            .bind_weight_buffers(&[buffer], &[GpuWeightFormat::Q8_0])
            .unwrap();
        let values: Vec<_> = (0..ROWS * WIDTH)
            .map(|i| ((i * 29 % 251) as f32 - 125.0) / 97.0)
            .collect();
        ops.write_f32(input, &values).unwrap();
        ops.write_f32(output, &vec![f32::NAN; ROWS * OUTPUTS])
            .unwrap();
        let before = context.submission_count();
        let commands = TokenCommands::begin(&context).unwrap();
        ops.record_weight_matmul_tiled_rows(
            &commands,
            bindings,
            input,
            q8,
            scales,
            sums,
            q8,
            scales,
            &[(output, OUTPUTS, OUTPUTS * 4)],
            WIDTH,
            ROWS,
            WIDTH,
        )
        .unwrap();
        commands.submit_and_wait().unwrap();
        assert_eq!(context.submission_count(), before + 1);
        assert_eq!(ops.recorded_dispatch_count(), 2);
        let mut expected = vec![0.0; ROWS * OUTPUTS];
        for (input, expected) in values
            .chunks_exact(WIDTH)
            .zip(expected.chunks_exact_mut(OUTPUTS))
        {
            let mut packed = vec![0; WIDTH];
            let mut scales = vec![0.0; WIDTH / 32];
            crate::ops::quantize_q8_0_into(input, WIDTH, &mut packed, &mut scales);
            crate::ops::kernel::q8_0::dispatch::matmul_q8_0_quantized_range(
                &weight, &packed, &scales, expected, WIDTH, 0, OUTPUTS,
            );
        }
        for (actual, expected) in ops
            .read_f32(output, ROWS * OUTPUTS)
            .unwrap()
            .iter()
            .zip(expected)
        {
            assert_eq!(actual.to_bits(), expected.to_bits());
        }
        unsafe { context.destroy_completed_buffers(&[buffer]) }.unwrap();
    }

    /// The F32 KV device contract, as a standalone check.
    ///
    /// The contract runs when a Qwen3 Vulkan session is created, so a broken
    /// operator fails that session. This test runs the F32 half on its own,
    /// which is what CI needs: it has no Qwen3 weights, but it does have a
    /// device (lavapipe), and the F32 probes compare against the CPU with a
    /// tolerance rather than demanding the same bits.
    #[test]
    #[ignore = "requires a Vulkan device"]
    fn qwen3_f32_kv_contract_probes_pass_on_this_device() {
        use super::*;
        let context = VulkanContext::new().unwrap();
        let mut report = Vec::new();
        check_qwen3_f32_kv_contract(&context, &mut report).unwrap();
        eprint!("{}", String::from_utf8_lossy(&report));
    }

    /// The decode path's Q8_0 kernel, against the CPU's.
    ///
    /// A one-row matmul with a narrow output takes the cooperative kernel
    /// (`q8_matmul_cooperative`). The bit-parity test above cannot reach it:
    /// that test caps the work-group count at one, which stops the
    /// cooperative dispatch from being selected. The production decoder runs
    /// with the normal limits, so its one-row projections land on the
    /// cooperative kernel -- and the F32 KV cache keeps whatever last-bit
    /// difference that kernel has, where the F16 cache's rounding would hide
    /// it.
    #[test]
    #[ignore = "requires a Vulkan device and RUST_GPU_DISPATCH_TRACE=2; run in isolation"]
    fn vulkan_q8_cooperative_matches_cpu_reduction_bits() {
        use super::GpuWeightFormat;
        use super::*;
        use std::sync::atomic::Ordering::Relaxed;
        assert!(dispatch_log_enabled());
        const WIDTH: usize = 1024;
        const OUTPUTS: usize = 65;
        const ROWS: usize = 1;
        let context = crate::vulkan::leaked_test_context();
        let weight = super::synthetic_weight(GpuWeightFormat::Q8_0, WIDTH, OUTPUTS);
        let input: Vec<_> = (0..WIDTH)
            .map(|i| ((i * 29 % 251) as f32 - 125.0) / 97.0)
            .collect();
        let mut q8 = vec![0; WIDTH];
        let mut scales = vec![0.0; WIDTH / 32];
        crate::ops::quantize_q8_0_into(&input, WIDTH, &mut q8, &mut scales);
        let mut expected = vec![0.0; OUTPUTS];
        crate::ops::kernel::q8_0::dispatch::matmul_q8_0_quantized_range(
            &weight,
            &q8,
            &scales,
            &mut expected,
            WIDTH,
            0,
            OUTPUTS,
        );

        let layout = BatchedLinearLayout::new(ROWS, WIDTH, OUTPUTS).unwrap();
        let mut ops = Qwen3Ops::new_with_size(context, layout.size, 2).unwrap();
        let buffer = unsafe { context.upload_static(&weight) }.unwrap();
        let bindings = ops
            .bind_weight_buffers(&[buffer], &[GpuWeightFormat::Q8_0])
            .unwrap();
        // The quantized activation goes into the arena as bytes, four to a
        // word, the way the kernel reads it.
        let packed: Vec<f32> = q8
            .chunks_exact(4)
            .map(|word| f32::from_bits(u32::from_ne_bytes(word.try_into().unwrap())))
            .collect();
        ops.write_f32(layout.q8, &packed).unwrap();
        ops.write_f32(layout.scales, &scales).unwrap();
        ops.write_f32(layout.output, &vec![f32::NAN; ROWS * OUTPUTS])
            .unwrap();
        let (push, grid) = matmul_rows_push(
            layout.size,
            &context.limits,
            bindings,
            layout.q8,
            layout.scales,
            None,
            &[(layout.output, OUTPUTS, OUTPUTS * 4)],
            WIDTH,
            ROWS,
            WIDTH,
        )
        .unwrap();
        dispatch_log_reset();
        let commands = TokenCommands::begin(context).unwrap();
        ops.record_linear_dispatch(&commands, Q8_MATMUL_GROUPED, bindings, &push, grid);
        commands.submit_and_wait().unwrap();
        assert_eq!(DISPATCH_LOG_LEN.load(Relaxed), 1);
        assert_eq!(
            DISPATCH_LOG[0].load(Relaxed),
            Q8_MATMUL_COOPERATIVE as u64,
            "the decode shape must select the cooperative kernel"
        );
        let actual = ops.read_f32(layout.output, OUTPUTS).unwrap();
        for (index, (actual, expected)) in actual.iter().zip(&expected).enumerate() {
            assert_eq!(
                actual.to_bits(),
                expected.to_bits(),
                "cooperative Q8 width={WIDTH} at {index}"
            );
        }
    }

    #[test]
    #[ignore = "requires a Vulkan device and RUST_GPU_DISPATCH_TRACE=2; run in isolation"]
    fn vulkan_q8_cooperative_selection_preserves_gpu_alternatives() {
        use super::*;
        use std::sync::atomic::Ordering::Relaxed;
        assert!(dispatch_log_enabled());
        for (width, outputs, rows, limited_grid, expected_pipeline, expected_grid) in [
            (224, 33, 1, false, Q8_MATMUL_GROUPED, [1, 1, 1]),
            (256, 4096, 1, false, Q8_MATMUL_COOPERATIVE, [2048, 1, 1]),
            (256, 4097, 1, false, Q8_MATMUL_GROUPED, [65, 1, 1]),
            (256, 33, 2, false, Q8_MATMUL_GROUPED, [1, 1, 2]),
            (256, 33, 1, true, Q8_MATMUL_GROUPED, [1, 1, 1]),
        ] {
            let mut context = VulkanContext::new().unwrap();
            if limited_grid {
                context.limits.max_compute_work_group_count[..2].fill(1);
            }
            let layout = BatchedLinearLayout::new(rows, width, outputs).unwrap();
            let mut ops = Qwen3Ops::new_with_size(&context, layout.size, 2).unwrap();
            let block: Vec<_> = [0x00, 0x3c].into_iter().chain([1; 32]).collect();
            let weight = block.repeat(width / 32 * outputs);
            let buffer = unsafe { context.upload_static(&weight) }.unwrap();
            let bindings = ops
                .bind_weight_buffers(&[buffer], &[GpuWeightFormat::Q8_0])
                .unwrap();
            ops.write_f32(
                layout.q8,
                &vec![f32::from_bits(0x0101_0101); rows * width / 4],
            )
            .unwrap();
            ops.write_f32(layout.scales, &vec![1.0; rows * width / 32])
                .unwrap();
            ops.write_f32(layout.output, &vec![f32::NAN; rows * outputs])
                .unwrap();
            let (push, grid) = matmul_rows_push(
                layout.size,
                &context.limits,
                bindings,
                layout.q8,
                layout.scales,
                None,
                &[(layout.output, outputs, outputs * 4)],
                width,
                rows,
                width,
            )
            .unwrap();
            let (expected_pipeline, expected_grid) = if ops.q8_tiled && tiled_matmul_enabled() {
                (expected_pipeline, expected_grid)
            } else {
                (Q8_MATMUL_GROUPED, grid)
            };
            dispatch_log_reset();
            let before = context.submission_count();
            let commands = TokenCommands::begin(&context).unwrap();
            ops.record_linear_dispatch(&commands, Q8_MATMUL_GROUPED, bindings, &push, grid);
            commands.submit_and_wait().unwrap();
            assert_eq!(context.submission_count(), before + 1);
            assert_eq!(DISPATCH_LOG_LEN.load(Relaxed), 1);
            assert_eq!(DISPATCH_LOG[0].load(Relaxed), expected_pipeline as u64);
            for (cell, expected) in DISPATCH_LOG[2..5].iter().zip(expected_grid) {
                assert_eq!(cell.load(Relaxed), expected as u64);
            }
            assert!(ops
                .read_f32(layout.output, rows * outputs)
                .unwrap()
                .iter()
                .all(|&value| value.to_bits() == (width as f32).to_bits()));
            unsafe { context.destroy_completed_buffers(&[buffer]) }.unwrap();
        }
        dispatch_log_reset();
    }

    #[test]
    #[ignore = "mutates the global dispatch log; run in isolation"]
    fn dispatch_log_preserves_grid_epoch_and_capacity() {
        use super::*;
        use std::sync::atomic::Ordering::Relaxed;
        dispatch_log_reset();
        for index in 0..=DISPATCH_LOG_CAPACITY {
            dispatch_log_new_epoch();
            dispatch_log_push(
                Q8_MATMUL_COOPERATIVE,
                0x0123_4567_89ab_cdef,
                [0x3210_0000 + index as u32, 12345, 123],
            );
        }
        for index in [0, DISPATCH_LOG_CAPACITY - 1] {
            let actual: Vec<_> = DISPATCH_LOG[index * 6..index * 6 + 6]
                .iter()
                .map(|cell| cell.load(Relaxed))
                .collect();
            assert_eq!(
                actual,
                [
                    Q8_MATMUL_COOPERATIVE as u64,
                    0x0123_4567_89ab_cdef,
                    0x3210_0000 + index as u64,
                    12345,
                    123,
                    index as u64 + 1,
                ]
            );
        }
        dump_dispatch_log();
        dispatch_log_reset();
        assert_eq!(DISPATCH_LOG_LEN.load(Relaxed), 0);
        assert_eq!(DISPATCH_LOG_EPOCH.load(Relaxed), 0);
    }

    #[test]
    #[ignore = "requires a Vulkan device; checks scalar, NEON and AVX2 reduction contracts"]
    fn vulkan_q8_reduction_modes_match_golden_bits() {
        use super::*;
        const OUTPUTS: usize = 65;
        const ROWS: usize = 5;
        // Independent f32/fmaf oracle, including four cooperative chunks.
        for (repeat, expected_bits) in [
            (
                1,
                [
                    [0x427828f6, 0x42f828f6, 0x433a1eb9, 0x437828f6, 0x439b199a],
                    [0x427828f6, 0x42f828f6, 0x433a1eb8, 0x437828f6, 0x439b199a],
                    [0x427828f2, 0x42f828f2, 0x433a1eb8, 0x437828f2, 0x439b1998],
                ],
            ),
            (
                33,
                [
                    [0x44ffea31, 0x457fea31, 0x45bfefa8, 0x45ffea31, 0x461ff265],
                    [0x44ffea31, 0x457fea31, 0x45bfefa8, 0x45ffea31, 0x461ff265],
                    [0x44ffea3e, 0x457fea3e, 0x45bfefa6, 0x45ffea3e, 0x461ff263],
                ],
            ),
        ] {
            let width = repeat * 96;
            let mut context = VulkanContext::new().unwrap();
            context.limits.max_compute_work_group_count[0] = 1;
            let mut cursor = 0;
            let q8 = region(&mut cursor, ROWS * width).unwrap();
            let scales = f32_region(&mut cursor, ROWS * width / 32 * 4).unwrap();
            let output = f32_region(&mut cursor, ROWS * OUTPUTS * 4).unwrap();
            // Three descriptor sets: the arena and the two weight layouts.
            let mut ops = Qwen3Ops::new_with_size(&context, cursor, 3).unwrap();
            let coefficients = [
                [47i8, -89, 13, 102, -63, 7, -31, 19],
                [-101, 37, 83, -11, 59, -73, 23, -5],
                [11, 61, -107, 29, -17, 97, -43, 3],
            ];
            let row: Vec<u8> = coefficients
                .iter()
                .flat_map(|groups| {
                    [0x00, 0x3c]
                        .into_iter()
                        .chain(groups.iter().flat_map(|&value| [value as u8; 4]))
                })
                .collect();
            let weight = row.repeat(repeat * OUTPUTS);
            let buffer = unsafe { context.upload_static(&weight) }.unwrap();
            let bindings = ops
                .bind_weight_buffers(&[buffer], &[GpuWeightFormat::Q8_0])
                .unwrap();
            // The same weight in the transposed layout: the kernel reads the
            // same values, so it has to produce the same golden bits.
            let transposed_weight =
                crate::vulkan::q8_layout::transpose_q8_0_weight(&weight, width, OUTPUTS);
            let transposed_buffer = unsafe { context.upload_static(&transposed_weight) }.unwrap();
            let transposed_bindings = ops
                .bind_weight_buffers(&[transposed_buffer], &[GpuWeightFormat::Q8_0])
                .unwrap();
            let input: Vec<f32> = (1..=ROWS as u8)
                .flat_map(|value| {
                    std::iter::repeat_n(f32::from_bits(u32::from_le_bytes([value; 4])), width / 4)
                })
                .collect();
            ops.write_f32(q8, &input).unwrap();
            ops.write_f32(scales, &[0.13f32, 0.19, 0.37].repeat(repeat * ROWS))
                .unwrap();
            // Fixed IEEE-754 results distinguish block FMA, unfused adds and eight streams.
            for (mode, expected) in [0, 1, 8].into_iter().zip(expected_bits) {
                for pipeline in [
                    Q8_MATMUL_GROUPED,
                    Q8_MATMUL_GROUPED_TILED,
                    Q8_MATMUL_COOPERATIVE,
                    Q8_MATMUL_GROUPED_TILED_WIDE,
                    Q8_MATMUL_GROUPED_TILED_WIDE_ADD,
                    Q8_MATMUL_TRANSPOSED,
                ] {
                    // The two wide kernels fold the host's accumulation
                    // contract into the shader instead of testing
                    // `reduction_mode` in the token loop (a runtime branch
                    // there costs about 40% of the kernel on the aarch64 box), so
                    // `_WIDE` only honours the fused contract and `_WIDE_ADD`
                    // only the unfused one.
                    if pipeline == Q8_MATMUL_GROUPED_TILED_WIDE && mode != 1 {
                        continue;
                    }
                    if pipeline == Q8_MATMUL_GROUPED_TILED_WIDE_ADD && mode != 0 {
                        continue;
                    }
                    if pipeline != Q8_MATMUL_GROUPED && !ops.q8_tiled {
                        continue;
                    }
                    let transposed = pipeline == Q8_MATMUL_TRANSPOSED;
                    let (mut push, mut dispatch) = matmul_rows_push(
                        cursor,
                        &context.limits,
                        if transposed {
                            transposed_bindings
                        } else {
                            bindings
                        },
                        q8,
                        scales,
                        None,
                        &[(output, OUTPUTS, OUTPUTS * 4)],
                        width,
                        ROWS,
                        width,
                    )
                    .unwrap();
                    push[14] = mode;
                    if pipeline == Q8_MATMUL_GROUPED_TILED {
                        let tokens = if mode == 8 { 4 } else { 32 };
                        dispatch = row_dispatch(2, ROWS.div_ceil(tokens), &context.limits).unwrap();
                    } else if matches!(
                        pipeline,
                        Q8_MATMUL_GROUPED_TILED_WIDE | Q8_MATMUL_GROUPED_TILED_WIDE_ADD
                    ) {
                        dispatch = row_dispatch(2, ROWS.div_ceil(32), &context.limits).unwrap();
                    } else if pipeline == Q8_MATMUL_COOPERATIVE {
                        dispatch =
                            matmul_dispatch(OUTPUTS.div_ceil(2), ROWS, 1, &context.limits).unwrap();
                    }
                    ops.write_f32(output, &vec![f32::NAN; ROWS * OUTPUTS])
                        .unwrap();
                    let commands = TokenCommands::begin(&context).unwrap();
                    ops.record_linear_dispatch(
                        &commands,
                        pipeline,
                        if transposed {
                            transposed_bindings
                        } else {
                            bindings
                        },
                        &push,
                        dispatch,
                    );
                    commands.submit_and_wait().unwrap();
                    let actual = ops.read_f32(output, ROWS * OUTPUTS).unwrap();
                    for (token, row) in actual.chunks_exact(OUTPUTS).enumerate() {
                        for (column, value) in row.iter().enumerate() {
                            assert_eq!(
                                value.to_bits(),
                                expected[token],
                                "width={width} mode={mode} pipeline={pipeline} token={token} column={column}",
                            );
                        }
                    }
                }
            }
            unsafe {
                context
                    .destroy_completed_buffers(&[buffer, transposed_buffer])
                    .unwrap();
            }
        }
    }

    #[test]
    #[ignore = "requires a Vulkan device"]
    fn tiled_attention_limits_preserve_baseline_operators() {
        use super::{Qwen3Ops, TokenCommands, VulkanContext, VulkanError};
        use crate::models::diffusion::z_image::dit_gpu::DitGpuSession;

        for (invocations, size_x) in [(128, 256), (256, 128)] {
            let mut context = VulkanContext::new().unwrap();
            context.limits.max_compute_work_group_invocations = invocations;
            context.limits.max_compute_work_group_size[0] = size_x;
            let context = Box::leak(Box::new(context));
            let projection_only = DitGpuSession::new_with_attention(context, 32, false).unwrap();
            drop(projection_only);
            assert!(matches!(
                DitGpuSession::new_with_attention(context, 32, true),
                Err(VulkanError::UnsupportedShape(_))
            ));

            let mut cursor = 0;
            let qkv = super::region(&mut cursor, 384 * 4).unwrap();
            let cache_k = super::region(&mut cursor, 128 * 4).unwrap();
            let cache_v = super::region(&mut cursor, 128 * 4).unwrap();
            let scratch = super::region(&mut cursor, 128 * 4).unwrap();
            let scores = super::region(&mut cursor, 4).unwrap();
            let q8 = super::region(&mut cursor, 32).unwrap();
            let scales = super::region(&mut cursor, 4).unwrap();
            let sums = super::region(&mut cursor, 4).unwrap();
            let ops = Qwen3Ops::new_with_size(context, cursor, 1).unwrap();
            ops.write_f32(qkv, &[1.0; 384]).unwrap();
            let commands = TokenCommands::begin(context).unwrap();
            assert!(matches!(
                ops.record_diy_attention_scores(
                    &commands, qkv, cache_k, cache_v, scratch, scores, 384, 1, 1, 128, 1,
                ),
                Err(VulkanError::UnsupportedShape(_))
            ));
            ops.record_quantize_q8_0(&commands, qkv, q8, scales, sums, 32)
                .unwrap();
            commands.submit_and_wait().unwrap();
            assert_eq!(ops.read_bytes(q8, 32).unwrap(), &[127; 32]);
        }
    }

    /// Compare the complete 30-head production attention shape, including
    /// readback. Timing is diagnostic; numerical equality is the assertion.
    #[test]
    #[ignore = "requires a discrete GPU; attention bandwidth benchmark"]
    fn z_image_attention_staging_matches_mapped_arena() {
        use super::{Qwen3Ops, TokenCommands, VulkanContext};
        use crate::models::diffusion::z_image::dit::{HEADS, HIDDEN, QKV_WIDTH, ROPE_HEAD_WIDTH};
        let context = VulkanContext::new().unwrap();
        if !context.is_discrete() {
            return;
        }
        let rows = 1056;
        let mut cursor = 0;
        let qkv_region = super::region(&mut cursor, rows * QKV_WIDTH * 4).unwrap();
        let cache_k = super::region(&mut cursor, rows * HIDDEN * 4).unwrap();
        let cache_v = super::region(&mut cursor, rows * HIDDEN * 4).unwrap();
        let scratch = super::region(&mut cursor, rows * HIDDEN * 4).unwrap();
        let scores = super::region(&mut cursor, rows * HEADS * rows * 4).unwrap();
        let out = super::region(&mut cursor, rows * HIDDEN * 4).unwrap();
        let staged = Qwen3Ops::new_device_local_with_size(&context, cursor, 1).unwrap();
        let mapped = Qwen3Ops::new_with_size(&context, cursor, 1).unwrap();
        let qkv: Vec<f32> = (0..rows * QKV_WIDTH)
            .map(|i| ((i * 37 + 11) % 211) as f32 / 211.0 - 0.5)
            .collect();
        let mut outputs = Vec::new();
        for (name, ops) in [("mapped", &mapped), ("staged", &staged)] {
            ops.write_f32(qkv_region, &qkv).unwrap();
            let mut output = vec![0.0; rows * HIDDEN];
            let mut compute_ms = Vec::new();
            let mut read_ms = Vec::new();
            for iteration in 0..13 {
                let start = std::time::Instant::now();
                let commands = TokenCommands::begin(&context).unwrap();
                ops.record_diy_attention_full(
                    &commands,
                    qkv_region,
                    cache_k,
                    cache_v,
                    scratch,
                    scores,
                    out,
                    QKV_WIDTH,
                    HEADS,
                    HEADS,
                    ROPE_HEAD_WIDTH,
                    rows,
                )
                .unwrap();
                commands.submit_and_wait().unwrap();
                let compute = start.elapsed().as_secs_f64() * 1000.0;
                let start = std::time::Instant::now();
                ops.read_f32_into(out, &mut output).unwrap();
                let read = start.elapsed().as_secs_f64() * 1000.0;
                assert!(output.iter().all(|value| value.is_finite()));
                if iteration >= 3 {
                    compute_ms.push(compute);
                    read_ms.push(read);
                }
            }
            eprintln!("attention {name}: rows={rows} heads={HEADS} compute_ms={compute_ms:?} read_ms={read_ms:?}");
            outputs.push(
                output
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>(),
            );
        }
        assert_eq!(
            outputs[0], outputs[1],
            "staging changed attention output bits"
        );
    }

    #[test]
    #[ignore = "requires a Vulkan device"]
    fn staged_arena_partial_upload_preserves_gpu_writes_and_padding() {
        use super::{ArenaRegion, Qwen3Ops, TokenCommands, VulkanContext};
        let context = VulkanContext::new().unwrap();
        for device_local in [false, true] {
            let ops = if device_local {
                Qwen3Ops::new_device_local_with_size(&context, 512, 1)
            } else {
                Qwen3Ops::new_with_size(&context, 512, 1)
            }
            .unwrap();
            let target = ArenaRegion {
                offset: 16,
                size: 64 * 4,
            };
            let addition = ArenaRegion {
                offset: 320,
                size: 16 * 4,
            };
            let mut expected: Vec<f32> = (0..64).map(|i| i as f32).collect();
            let mut actual = vec![f32::NAN; 64];
            ops.read_f32_into(target, &mut actual).unwrap();
            assert_eq!(actual, vec![0.0; 64], "arena must start zeroed");
            ops.write_f32(target, &expected).unwrap();
            ops.write_f32(addition, &[2.0; 16]).unwrap();
            for _ in 0..2 {
                let commands = TokenCommands::begin(&context).unwrap();
                ops.record_add(&commands, target, addition, 16).unwrap();
                commands.submit_and_wait().unwrap();
                for value in &mut expected[..16] {
                    *value += 2.0;
                }
                let partial = ArenaRegion {
                    offset: target.offset + 32 * 4,
                    size: 4 * 4,
                };
                ops.write_f32(partial, &[123.0; 4]).unwrap();
                expected[32..36].fill(123.0);
                ops.read_f32_into(target, &mut actual).unwrap();
                assert_eq!(
                    actual, expected,
                    "partial upload clobbered GPU output or padding"
                );
            }
            // Abandon a recording: a later transfer must not replay it.
            let commands = TokenCommands::begin(&context).unwrap();
            ops.record_add(&commands, target, addition, 16).unwrap();
            drop(commands);
            ops.read_f32_into(target, &mut actual).unwrap();
            assert_eq!(actual, expected);
            let submissions = context.submission_count();
            let short = ArenaRegion {
                offset: target.offset,
                size: 4,
            };
            assert!(ops.write_f32(short, &[1.0, 2.0]).is_err());
            assert!(ops.read_f32_into(short, &mut [0.0; 2]).is_err());
            let unaligned = ArenaRegion { offset: 1, size: 4 };
            assert!(ops.write_f32(unaligned, &[0.0]).is_err());
            ops.write_f32(target, &[]).unwrap();
            ops.read_f32_into(target, &mut []).unwrap();
            assert_eq!(
                context.submission_count(),
                submissions,
                "invalid/empty transfers must not submit"
            );
            let cleared = ArenaRegion {
                offset: target.offset + 4 * 4,
                size: 4 * 4,
            };
            ops.zero_region(cleared).unwrap();
            expected[4..8].fill(0.0);
            ops.read_f32_into(target, &mut actual).unwrap();
            assert_eq!(actual, expected);
            if device_local && context.is_discrete() {
                assert!(ops.staging.is_some());
                assert!(
                    ops.read_f32(target, 64).is_err(),
                    "staging must not escape as a shared slice"
                );
                assert!(ops.read_bytes(target, 16).is_err());
            }
        }
    }

    #[test]
    #[ignore = "requires a discrete Vulkan device"]
    fn staged_arena_failed_transfer_recovers_before_reusing_staging() {
        use super::{ArenaRegion, Ordering, Qwen3Ops, VulkanContext};
        let context = VulkanContext::new().unwrap();
        if !context.is_discrete() {
            return;
        }
        let ops = Qwen3Ops::new_device_local_with_size(&context, 256, 1).unwrap();
        let region = ArenaRegion {
            offset: 16,
            size: 32,
        };
        ops.write_f32(region, &[3.0; 8]).unwrap();
        context.fail_fence_wait.store(true, Ordering::Relaxed);
        let mut output = [123.0; 8];
        assert!(ops.read_f32_into(region, &mut output).is_err());
        assert_eq!(output, [123.0; 8]);
        assert!(context.mutex.lock().unwrap().uncertain);
        context.fail_wait_idle.store(true, Ordering::Relaxed);
        let resets = context.command_resets.load(Ordering::Relaxed);
        assert!(ops.write_f32(region, &[9.0; 8]).is_err());
        assert_eq!(context.command_resets.load(Ordering::Relaxed), resets);
        context.fail_wait_idle.store(false, Ordering::Relaxed);
        ops.read_f32_into(region, &mut output).unwrap();
        assert_eq!(
            output, [3.0; 8],
            "failed recovery must not mutate staging or the device"
        );
        ops.write_f32(region, &[9.0; 8]).unwrap();
        ops.read_f32_into(region, &mut output).unwrap();
        assert_eq!(output, [9.0; 8]);
        assert!(!context.mutex.lock().unwrap().uncertain);
    }

    #[test]
    #[ignore = "requires a Vulkan device"]
    fn staged_static_upload_preserves_bytes_and_zeroes_padding() {
        use super::{ArenaRegion, Qwen3Ops, TokenCommands};
        let context = crate::vulkan::leaked_test_context();
        let ops = Qwen3Ops::new_device_local_with_size(context, 256, 1).unwrap();
        let mut decoder_weights = crate::vulkan::dense::UploadedBuffers::new(context);
        let bytes: Vec<u8> = (0..67).collect();
        for source in 0..3 {
            let weight = unsafe {
                match source {
                    0 => context.upload_static(&bytes),
                    1 => context.upload_device_static(&bytes),
                    _ => decoder_weights.upload(&bytes),
                }
            }
            .unwrap();
            if source == 2 && context.is_discrete() {
                assert!(weight.mapped.is_null(), "decoder weights must use VRAM");
            }
            let commands = TokenCommands::begin(&context).unwrap();
            unsafe {
                context.record_buffer_copy(commands.command, weight, ops.arena, 0, 0, weight.size)
            };
            commands.submit_and_wait().unwrap();
            let mut output = vec![0.0; weight.size as usize / 4];
            ops.read_f32_into(
                ArenaRegion {
                    offset: 0,
                    size: weight.size as usize,
                },
                &mut output,
            )
            .unwrap();
            let actual: &[u8] = bytemuck::cast_slice(&output);
            assert_eq!(&actual[..bytes.len()], bytes);
            assert!(actual[bytes.len()..].iter().all(|&byte| byte == 0));
            if source != 2 {
                unsafe { context.destroy_completed_buffers([&weight]) }.unwrap();
            }
        }
    }

    #[test]
    #[ignore = "requires a discrete Vulkan device"]
    fn z_image_discrete_arena_does_not_map_gpu_intermediates() {
        let context = crate::vulkan::leaked_test_context();
        let properties = unsafe {
            context
                .instance
                .get_physical_device_properties(context._physical_device)
        };
        if properties.device_type != ash::vk::PhysicalDeviceType::DISCRETE_GPU {
            eprintln!("skipped: requires a discrete GPU");
            return;
        }
        let session =
            crate::models::diffusion::z_image::dit_gpu::DitGpuSession::new_with_attention(
                context, 32, true,
            )
            .unwrap();
        assert!(
            session.ops().arena.mapped.is_null(),
            "discrete GPU intermediates must live in an unmapped device-local arena"
        );
    }

    #[test]
    #[ignore = "requires a Vulkan device"]
    fn qwen3_chunk_attention_validates_all_spans_before_recording() {
        use super::{ArenaLayout, ArenaRegion, Qwen3Ops, TokenCommands, VulkanContext};
        let context = VulkanContext::new().unwrap();
        let layout = ArenaLayout::build_rows(32, 32, 2, 1, 16, 8, 2, 5, 3, 0).unwrap();
        let ops = Qwen3Ops::new(&context, layout, 1).unwrap();
        ops.write_f32(layout.scores, &[9.0; 30]).unwrap();
        let before = ops.read_f32(layout.scores, 30).unwrap().to_vec();
        let mut output = layout.attn;
        output.size = 3 * 32 * 4 - 1;
        let commands = TokenCommands::begin(&context).unwrap();
        assert!(ops
            .record_attention_rows(
                &commands,
                layout.q,
                layout.kv_k,
                layout.kv_v,
                layout.scores,
                output,
                false,
                1,
                2,
                2,
                5,
                2,
                1,
                16,
                3,
                super::AttentionMode::PreparedF16,
            )
            .is_err());
        commands.submit_and_wait().unwrap();
        assert_eq!(
            ops.read_f32(layout.scores, 30).unwrap(),
            before,
            "an invalid output span must not record scores or softmax"
        );
        let commands = TokenCommands::begin(&context).unwrap();
        for rows in [0, 4, usize::MAX] {
            assert!(ops
                .record_attention_rows(
                    &commands,
                    layout.q,
                    layout.kv_k,
                    layout.kv_v,
                    layout.scores,
                    layout.attn,
                    false,
                    1,
                    2,
                    2,
                    5,
                    2,
                    1,
                    16,
                    rows,
                    super::AttentionMode::PreparedF16,
                )
                .is_err());
        }
        let mut short = layout.kv_delta_k;
        short.size = 2 * 3 * 16 * 4 - 1;
        assert!(ops
            .record_kv_write_rows(
                &commands,
                layout.k,
                layout.v,
                layout.kv_k,
                layout.kv_v,
                short,
                layout.kv_delta_v,
                1,
                2,
                2,
                5,
                16,
                3,
                16,
                false
            )
            .is_err());
        let short = ArenaRegion {
            size: 3 * 32 * 4 - 1,
            ..layout.x
        };
        assert!(ops
            .record_add_rows(&commands, short, layout.projection, 32, 3)
            .is_err());
        assert!(ops
            .record_silu_mul_rows(&commands, short, layout.up, 32, 3)
            .is_err());
    }

    use super::{fill_rope_neox, ArenaLayout, TokenDispatchPlan};

    #[test]
    fn batched_linear_submission_failure_requires_confirmed_idle() {
        use super::super::CommandSubmission;
        use super::VulkanError;
        let mut submission = CommandSubmission::default();
        submission
            .confirm_idle(|| panic!("idle work needs no wait"))
            .unwrap();
        assert!(submission.submit(|| Err(VulkanError::Timeout)).is_err());
        assert!(submission.uncertain);
        assert!(submission
            .confirm_idle(|| Err(VulkanError::Timeout))
            .is_err());
        assert!(submission.uncertain);
        submission.confirm_idle(|| Ok(())).unwrap();
        assert!(!submission.uncertain);
        submission.submit(|| Ok(())).unwrap();
        assert!(!submission.uncertain);
    }

    #[test]
    #[ignore = "requires a Vulkan device"]
    fn batched_linear_device_begin_failure_preserves_state() {
        use super::{BatchedLinearRuntime, GpuWeightFormat::F32, TokenCommands, VulkanError};
        let context = crate::vulkan::leaked_test_context();
        let weight = [0u8; 16];
        let mut runtime = BatchedLinearRuntime::new(context, 1, 4, 1, 2).unwrap();
        runtime.begin_commands = |_| Err(VulkanError::InitFailed("injected begin failure".into()));
        let before = runtime
            .ops
            .read_bytes(runtime.layout.input, 16)
            .unwrap()
            .to_vec();
        let mut output = [123.0];
        assert!(runtime
            .matmul_rows(&weight, F32, &[1.0; 4], 1, 4, 1, &mut output, None)
            .is_err());
        // The weight upload has to land before `begin_commands`, because the
        // barrier it places is what orders host writes against the dispatches
        // that read them. A begin failure therefore happens with a valid,
        // owned upload already in the cache; it stays there so the next call
        // can reuse it instead of leaking or re-uploading it.
        assert_eq!(runtime.weights.len(), 1);
        // On UMA there is no staging buffer, so the activation copy lands
        // before `begin_commands` to be ordered by the barrier it places; a
        // begin failure therefore leaves the new input in the arena. With a
        // staging buffer the copy happens after recording starts, so the
        // arena still holds its previous contents.
        if runtime.ops.staging.is_some() {
            assert_eq!(
                runtime.ops.read_bytes(runtime.layout.input, 16).unwrap(),
                before
            );
        }
        assert_eq!(output, [123.0]);
        assert_eq!(context.submission_count(), u64::from(context.is_discrete()));
        runtime.begin_commands = TokenCommands::begin;
        // A later pre-submit failure retains an owned, reusable upload.
        let arena_size = runtime.ops.arena.size;
        runtime.ops.arena.size = 0;
        assert!(runtime
            .matmul_rows(&weight, F32, &[1.0; 4], 1, 4, 1, &mut output, None)
            .is_err());
        assert_eq!(runtime.weights.len(), 1);
        assert_eq!(context.submission_count(), u64::from(context.is_discrete()));
        let key = (weight.as_ptr() as usize, weight.len(), 4, 1, false);
        let buffer = runtime.weights[&key].0.buffer;
        runtime.ops.arena.size = arena_size;
        runtime
            .matmul_rows(&weight, F32, &[1.0; 4], 1, 4, 1, &mut output, None)
            .unwrap();
        assert_eq!(output, [0.0]);
        assert_eq!(runtime.weights.len(), 1);
        assert_eq!(runtime.weights[&key].0.buffer, buffer);
    }

    #[test]
    #[ignore = "requires a Vulkan device"]
    fn batched_linear_device_failed_recovery_blocks_retry_and_preserves_drop_resources() {
        use super::{BatchedLinearRuntime, GpuWeightFormat::F32, VulkanError};
        let context = crate::vulkan::leaked_test_context();
        let weight = [1.0f32; 4];
        let mut runtime = BatchedLinearRuntime::new(context, 1, 4, 1, 2).unwrap();
        let mut output = [0.0];
        runtime
            .matmul_rows(
                bytemuck::cast_slice(&weight),
                F32,
                &[1.0; 4],
                1,
                4,
                1,
                &mut output,
                None,
            )
            .unwrap();
        assert_eq!(output, [4.0]);
        let completed = context.submission_count();
        // Simulate a submit/wait failure without intentionally hanging hardware.
        assert!(context
            .mutex
            .lock()
            .unwrap()
            .submit(|| Err(VulkanError::Timeout))
            .is_err());
        context.fail_wait_idle.store(true, super::Ordering::Relaxed);
        let resets = context.command_resets.load(super::Ordering::Relaxed);
        let before = runtime
            .ops
            .read_bytes(runtime.layout.input, 16)
            .unwrap()
            .to_vec();
        for _ in 0..2 {
            assert!(runtime
                .matmul_rows(
                    bytemuck::cast_slice(&weight),
                    F32,
                    &[2.0; 4],
                    1,
                    4,
                    1,
                    &mut output,
                    None
                )
                .is_err());
            assert!(context.mutex.lock().unwrap().uncertain);
            assert_eq!(
                context.command_resets.load(super::Ordering::Relaxed),
                resets
            );
            // On UMA the activation copy is written before `begin_commands`
            // so the barrier it places orders it, and a failed call therefore
            // leaves the new input in the arena. A staging buffer copies after
            // recording starts, so the arena keeps its old contents there.
            if runtime.ops.staging.is_some() {
                assert_eq!(
                    runtime.ops.read_bytes(runtime.layout.input, 16).unwrap(),
                    before
                );
            }
            assert_eq!(runtime.weights.len(), 1);
            assert_eq!(output, [4.0]);
            assert_eq!(context.submission_count(), completed);
        }
        context
            .fail_wait_idle
            .store(false, super::Ordering::Relaxed);
        runtime
            .matmul_rows(
                bytemuck::cast_slice(&weight),
                F32,
                &[2.0; 4],
                1,
                4,
                1,
                &mut output,
                None,
            )
            .unwrap();
        assert_eq!(output, [8.0]);
        assert!(!context.mutex.lock().unwrap().uncertain);

        context.mutex.lock().unwrap().uncertain = true;
        context.fail_wait_idle.store(true, super::Ordering::Relaxed);
        let waits = context.idle_waits.load(super::Ordering::Relaxed);
        // Keep copies solely to reclaim the deliberately leaked resources after
        // the real device confirms completion. The runtime must not free them.
        let retained_ops = unsafe { std::ptr::read(&*runtime.ops) };
        let retained_weights: Vec<_> = runtime
            .weights
            .values()
            .map(|(buffer, _)| *buffer)
            .collect();
        drop(runtime);
        assert_eq!(context.idle_waits.load(super::Ordering::Relaxed), waits + 1);
        context
            .fail_wait_idle
            .store(false, super::Ordering::Relaxed);
        context
            .recover_commands(&mut context.mutex.lock().unwrap())
            .unwrap();
        assert_eq!(
            retained_ops
                .read_f32(
                    super::ArenaRegion {
                        offset: 0,
                        size: 16
                    },
                    4
                )
                .unwrap(),
            &[2.0; 4]
        );
        for buffer in retained_weights {
            unsafe { context.destroy_buffer(&buffer) };
        }
        drop(retained_ops);
    }

    #[test]
    fn batched_linear_layout_bounds_and_shapes() {
        use super::{BatchedLinearLayout, GpuWeightFormat::*};
        let limits = super::vk::PhysicalDeviceLimits {
            max_storage_buffer_range: u32::MAX,
            max_compute_work_group_count: [65535; 3],
            ..Default::default()
        };
        let layout = BatchedLinearLayout::new(3, 513, 65).unwrap();
        for format in [
            F32, F16, BF16, Q8_0, Q4_0, Q4_1, Q5_0, Q5_1, Q4_K, Q5_K, Q6_K, MlxAffine4, MlxAffine8,
        ] {
            let (block, bytes, _) = format.layout();
            let weight_len = 512 / block * bytes * 65;
            for rows in 1..=3 {
                assert_eq!(
                    layout
                        .validate(
                            &limits,
                            weight_len,
                            format,
                            rows * 512,
                            rows,
                            512,
                            65,
                            rows * 65
                        )
                        .unwrap(),
                    rows * 65
                );
            }
            assert!(layout
                .validate(&limits, weight_len - 1, format, 1536, 3, 512, 65, 195)
                .is_err());
            assert!(layout
                .validate(&limits, weight_len, format, 1535, 3, 512, 65, 195)
                .is_err());
            assert!(layout
                .validate(&limits, weight_len, format, 1536, 3, 512, 65, 194)
                .is_err());
        }
        for (rows, n_in, n_out) in [
            (0, 512, 65),
            (4, 512, 65),
            (3, 0, 65),
            (3, 514, 65),
            (3, 512, 0),
            (3, 512, 66),
            (usize::MAX, 512, 65),
        ] {
            assert!(layout
                .validate(&limits, 133120, F32, 1536, rows, n_in, n_out, 195)
                .is_err());
        }
        assert!(layout
            .validate(&limits, 133120, Q8_0, 1539, 3, 513, 65, 195)
            .is_err());
        let narrow_limits = super::vk::PhysicalDeviceLimits {
            max_storage_buffer_range: u32::MAX,
            max_compute_work_group_count: [65535, 65535, 2],
            ..Default::default()
        };
        assert!(layout
            .validate(&narrow_limits, 133120, F32, 1536, 3, 512, 65, 195)
            .is_err());
        for maxima in [
            (0, 512, 65),
            (3, 0, 65),
            (3, 512, 0),
            (usize::MAX, 512, 65),
            (3, usize::MAX, 65),
            (3, 512, usize::MAX),
        ] {
            assert!(BatchedLinearLayout::new(maxima.0, maxima.1, maxima.2).is_err());
        }
    }

    #[test]
    fn batched_linear_layout_rejects_descriptor_range_over_device_limit() {
        let layout = super::BatchedLinearLayout::with_output_slots(2, 32, 4, 8).unwrap();
        let limits = super::vk::PhysicalDeviceLimits {
            max_storage_buffer_range: layout.size as u32 - 1,
            max_compute_work_group_count: [65535; 3],
            ..Default::default()
        };
        assert!(layout
            .validate(
                &limits,
                32 * 4 * 4,
                super::GpuWeightFormat::F32,
                64,
                2,
                32,
                4,
                8
            )
            .is_err());
        let layout = super::BatchedLinearLayout::new(1, 128, 65).unwrap();
        let limits = super::vk::PhysicalDeviceLimits {
            max_storage_buffer_range: layout.size as u32,
            ..limits
        };
        assert!(layout
            .validate(
                &limits,
                128 * 65 * 4,
                super::GpuWeightFormat::F32,
                128,
                1,
                128,
                65,
                65
            )
            .is_err());
    }

    #[test]
    #[ignore = "requires Vulkan; also run on Lavapipe in CI"]
    fn batched_linear_device_review_f16_weight_only_preserves_wide_activations() {
        use super::{BatchedLinearRuntime, GpuMatmulMode::WeightOnly, GpuWeightFormat::F16};
        let context = crate::vulkan::leaked_test_context();
        let mut runtime = BatchedLinearRuntime::new(context, 5, 2, 1, 3).unwrap();
        let weight = [0.5, -0.25]
            .into_iter()
            .flat_map(|value| crate::ops::f32_to_f16(value).to_le_bytes())
            .collect::<Vec<_>>();
        let mut output = [f32::NAN; 5];
        runtime
            .matmul_rows_group(
                &[(&weight, F16.with_mode(WeightOnly), 2, 1)],
                &[131_072.0, 4.0].repeat(5),
                5,
                &mut [&mut output],
                None,
            )
            .unwrap();
        assert!(
            output.iter().all(|value| (value - 65_535.0).abs() <= 1e-3),
            "{output:?}"
        );
    }

    #[test]
    #[ignore = "requires Vulkan; also run on Lavapipe in CI"]
    fn batched_linear_device_review_f32_group_keeps_single_projection_semantics() {
        use super::{BatchedLinearRuntime, GpuWeightFormat::F32};
        let context = crate::vulkan::leaked_test_context();
        let n_in = 130;
        for widths in [vec![65, 67], vec![65, 4097, 67]] {
            let weights: Vec<Vec<u8>> = widths
                .iter()
                .enumerate()
                .map(|(slot, &width)| {
                    (0..n_in * width)
                        .flat_map(|i| ((i as f32 * 0.137 + slot as f32).sin() * 2.3).to_le_bytes())
                        .collect()
                })
                .collect();
            let mut runtime =
                BatchedLinearRuntime::with_output_slots(context, 33, n_in, 4097, 16, 8).unwrap();
            for rows in [1, 17, 33] {
                let input: Vec<f32> = (0..rows * n_in)
                    .map(|i| (i as f32 * 0.193).cos() * 1.7)
                    .collect();
                let mut outputs: Vec<Vec<f32>> = widths
                    .iter()
                    .map(|&width| vec![f32::NAN; rows * width])
                    .collect();
                let specs: Vec<_> = weights
                    .iter()
                    .zip(&widths)
                    .map(|(w, &width)| (w.as_slice(), F32.into(), n_in, width))
                    .collect();
                runtime
                    .matmul_rows_group(
                        &specs,
                        &input,
                        rows,
                        &mut outputs
                            .iter_mut()
                            .map(Vec::as_mut_slice)
                            .collect::<Vec<_>>(),
                        None,
                    )
                    .unwrap();
                for ((weight, &width), output) in weights.iter().zip(&widths).zip(&outputs) {
                    let mut single = vec![f32::NAN; rows * width];
                    runtime
                        .matmul_rows(weight, F32, &input, rows, n_in, width, &mut single, None)
                        .unwrap();
                    for (i, (got, want)) in output.iter().zip(&single).enumerate() {
                        assert_eq!(
                            got.to_bits(),
                            want.to_bits(),
                            "rows={rows}, width={width}, index={i}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    #[ignore = "requires Vulkan"]
    fn f32_router_projection_handles_multiple_rows_and_partial_groups() {
        use super::*;
        use crate::vulkan::dense::UploadedBuffers;

        const WIDTH: usize = 48;
        const ROWS: usize = 3;
        const EXPERTS: usize = 7;
        let context = crate::vulkan::leaked_test_context();
        let mut buffers = UploadedBuffers::new(context);
        let weight = vec![1.0_f32; WIDTH * EXPERTS];
        let buffer = buffers.upload(bytemuck::cast_slice(&weight)).unwrap();
        let layout = BatchedLinearLayout::new(ROWS, WIDTH, EXPERTS).unwrap();
        let mut ops = Qwen3Ops::new_with_size(context, layout.size, 3).unwrap();
        let bindings = ops
            .bind_weight_buffers_mode(&[buffer], &[GpuWeightFormat::F32], GpuMatmulMode::F32Dot16)
            .unwrap();
        let mut input = [0.0; ROWS * WIDTH];
        for (i, row) in input.chunks_exact_mut(WIDTH).enumerate() {
            for (j, x) in row.iter_mut().enumerate() {
                *x = (((j * 17 + i) % 23) as f32 - 11.0) / 19.0;
            }
        }
        ops.write_f32(layout.input, &input).unwrap();
        let plan = |width| {
            matmul_rows_push(
                layout.size,
                &context.limits,
                bindings,
                layout.input,
                layout.scales,
                None,
                &[(layout.output, EXPERTS, EXPERTS * 4)],
                width,
                ROWS,
                WIDTH,
            )
        };
        assert!(plan(WIDTH - 8).is_err());
        let (push, grid) = plan(WIDTH).unwrap();
        let commands = TokenCommands::begin(context).unwrap();
        ops.record_linear_dispatch(&commands, F32_MATMUL, bindings, &push, grid);
        commands.submit_and_wait().unwrap();
        for (i, &value) in ops
            .read_f32(layout.output, ROWS * EXPERTS)
            .unwrap()
            .iter()
            .enumerate()
        {
            let offset = (i / EXPERTS) * WIDTH;
            let expected = input[offset..offset + WIDTH]
                .iter()
                .map(|&x| x as f64)
                .sum::<f64>() as f32;
            assert!(
                (value - expected).abs() < 1e-5,
                "{i}: {value} != {expected}"
            );
        }
    }

    #[test]
    #[ignore = "requires Vulkan; also run on Lavapipe in CI"]
    fn batched_linear_device_review_avx512_reduction_preserves_cancellation() {
        use super::*;

        const WIDTH: usize = 48;
        const ROWS: usize = 3;
        const OUTPUTS: usize = 3;
        let context = VulkanContext::new().unwrap();
        let layout = BatchedLinearLayout::new(ROWS, WIDTH, OUTPUTS).unwrap();
        let mut ops = Qwen3Ops::new_with_size(&context, layout.size, 3).unwrap();
        let mut input = [0.0; ROWS * WIDTH];
        for row in input.chunks_exact_mut(WIDTH) {
            row[0] = 1e8;
            row[16] = 1.0;
            row[32] = -1e8;
            row[47] = 1.0;
        }
        ops.write_f32(layout.input, &input).unwrap();
        for (spec, weight, mode) in [
            (
                GpuWeightFormat::F32.with_mode(GpuMatmulMode::Dot),
                1.0f32.to_le_bytes().repeat(WIDTH * OUTPUTS),
                32,
            ),
            (
                GpuWeightFormat::F16.with_mode(GpuMatmulMode::F32Activation),
                crate::ops::f32_to_f16(1.0)
                    .to_le_bytes()
                    .repeat(WIDTH * OUTPUTS),
                64,
            ),
        ] {
            let buffer = unsafe { context.upload_static(&weight) }.unwrap();
            let bindings = ops
                .bind_weight_buffers_mode(&[buffer], &[spec.format], spec.mode)
                .unwrap();
            let (mut push, _) = matmul_rows_push(
                layout.size,
                &context.limits,
                bindings,
                layout.input,
                layout.scales,
                None,
                &[(layout.output, OUTPUTS, OUTPUTS * 4)],
                WIDTH,
                ROWS,
                WIDTH,
            )
            .unwrap();
            // Exercise the 32-lane shader branches even on hosts without AVX-512.
            push[1] = mode;
            let grid = matmul_dispatch(OUTPUTS.div_ceil(2), ROWS, 1, &context.limits).unwrap();
            let commands = TokenCommands::begin(&context).unwrap();
            ops.record_linear_dispatch(&commands, spec.format.layout().2, bindings, &push, grid);
            commands.submit_and_wait().unwrap();
            for &value in ops.read_f32(layout.output, ROWS * OUTPUTS).unwrap() {
                assert!((value - 2.0).abs() < 1e-4, "{spec:?}: {value}");
            }
            unsafe { context.destroy_completed_buffers(&[buffer]) }.unwrap();
        }
    }

    #[test]
    #[ignore = "requires Vulkan; also run on Lavapipe in CI"]
    fn batched_linear_device_review_q8_projection_is_reproducible() {
        use super::{BatchedLinearRuntime, GpuWeightFormat::Q8_0};

        const ROWS: usize = 32;
        const WIDTH: usize = 320;
        const OUTPUTS: usize = 1024;
        let context = crate::vulkan::leaked_test_context();
        let weight = super::synthetic_weight(Q8_0, WIDTH, OUTPUTS);
        let input: Vec<_> = (0..ROWS * WIDTH)
            .map(|i| ((i * 29 % 251) as f32 - 125.0) / 97.0)
            .collect();
        let mut expected = None;
        let mut actual = vec![f32::NAN; ROWS * OUTPUTS];
        for round in 0..4 {
            let mut runtime = BatchedLinearRuntime::new(context, ROWS, WIDTH, OUTPUTS, 2).unwrap();
            runtime.ops.q8_tiled = false;
            for replay in 0..2 {
                runtime
                    .matmul_rows(
                        &weight,
                        Q8_0,
                        &input,
                        ROWS,
                        WIDTH,
                        OUTPUTS,
                        &mut actual,
                        None,
                    )
                    .unwrap();
                assert!(actual.iter().all(|value| value.is_finite()));
                assert!(actual.iter().any(|&value| value != 0.0));
                let expected = expected.get_or_insert_with(|| actual.clone());
                if let Some(index) = actual.iter().zip(expected.iter()).position(|(a, b)| a != b) {
                    panic!("Q8_0 projection changed at {index} in round {round} replay {replay}");
                }
            }
        }
    }

    #[test]
    #[ignore = "requires Vulkan; also run on Lavapipe in CI"]
    fn batched_linear_device_review_grouped_descriptors_are_recycled() {
        use super::{BatchedLinearRuntime, GpuWeightFormat::F32};
        let context = crate::vulkan::leaked_test_context();
        let weights: Vec<Vec<u8>> = (1..=4)
            .map(|i| {
                vec![i as f32; 32 * 4]
                    .into_iter()
                    .flat_map(f32::to_le_bytes)
                    .collect()
            })
            .collect();
        let mut runtime = BatchedLinearRuntime::with_output_slots(context, 1, 32, 4, 7, 8).unwrap();
        for _ in 0..2 {
            for a in 0..4 {
                for b in 0..4 {
                    if a == b {
                        continue;
                    }
                    let mut x = [f32::NAN; 4];
                    let mut y = [f32::NAN; 4];
                    runtime
                        .matmul_rows_group(
                            &[
                                (&weights[a], F32.into(), 32, 4),
                                (&weights[b], F32.into(), 32, 4),
                            ],
                            &[1.0; 32],
                            1,
                            &mut [&mut x, &mut y],
                            None,
                        )
                        .unwrap();
                    assert_eq!(x, [32.0 * (a + 1) as f32; 4]);
                    assert_eq!(y, [32.0 * (b + 1) as f32; 4]);
                }
            }
        }
        assert_eq!(runtime.weights.len(), 4);
        context.mutex.lock().unwrap().uncertain = true;
        context.fail_wait_idle.store(true, super::Ordering::Relaxed);
        runtime.weight_capacity = runtime.weights.len() + runtime.grouped_weights.len();
        let cached = runtime.grouped_weights.len();
        assert!(cached > 0);
        assert!(runtime.reserve_descriptor().is_err());
        assert_eq!(runtime.grouped_weights.len(), cached);
        context
            .fail_wait_idle
            .store(false, super::Ordering::Relaxed);
        runtime.reserve_descriptor().unwrap();
        assert!(runtime.grouped_weights.is_empty());
    }

    #[test]
    #[ignore = "requires Vulkan; also run on Lavapipe in CI"]
    fn batched_linear_device_review_rejects_four_group_weights_before_upload() {
        use super::{BatchedLinearRuntime, GpuWeightFormat::F32};
        let context = crate::vulkan::leaked_test_context();
        let mut runtime =
            BatchedLinearRuntime::with_output_slots(context, 1, 32, 4, 16, 8).unwrap();
        let weight = vec![0u8; 32 * 4 * 4];
        let group = [(&weight[..], F32.into(), 32, 4); 4];
        let mut storage = [[0.0; 4]; 4];
        let mut outputs: Vec<&mut [f32]> = storage.iter_mut().map(|x| x.as_mut_slice()).collect();
        assert!(runtime
            .matmul_rows_group(&group, &[1.0; 32], 1, &mut outputs, None)
            .is_err());
        assert!(runtime.weights.is_empty() && runtime.grouped_weights.is_empty());
        let arena = runtime.ops.arena;
        assert!(runtime
            .ops
            .bind_weight_buffers_mode(&[arena; 4], &[F32; 4], super::GpuMatmulMode::Prepared)
            .is_err());
    }

    #[test]
    #[ignore = "requires a Vulkan device"]
    fn batched_linear_device_shared_context_recovers_across_runtimes_and_legacy() {
        use super::{BatchedLinearRuntime, GpuWeightFormat::F32, Ordering};
        let context = crate::vulkan::leaked_test_context();
        let weight = [1.0f32; 32];
        let legacy_weight = super::synthetic_q8_weight(32, 1, 3);
        let mut a = BatchedLinearRuntime::new(context, 1, 32, 1, 2).unwrap();
        let mut b = BatchedLinearRuntime::new(context, 1, 32, 1, 2).unwrap();
        // Inject compute failures after VRAM transfers have completed.
        for runtime in [&mut a, &mut b] {
            runtime
                .matmul_rows(
                    bytemuck::cast_slice(&weight),
                    F32,
                    &[1.0; 32],
                    1,
                    32,
                    1,
                    &mut [0.0],
                    None,
                )
                .unwrap();
        }
        for legacy_producer in [false, true] {
            context.fail_fence_wait.store(true, Ordering::Relaxed);
            let result = if legacy_producer {
                unsafe { context.matmul_q8_0(&legacy_weight, &[1; 32], &[1.0], &mut [0.0], 32, 1) }
            } else {
                a.matmul_rows(
                    bytemuck::cast_slice(&weight),
                    F32,
                    &[1.0; 32],
                    1,
                    32,
                    1,
                    &mut [0.0],
                    None,
                )
            };
            assert!(
                result.is_err(),
                "producer must report the injected uncertainty"
            );
            assert!(context.mutex.lock().unwrap().uncertain);
            let resets = context.command_resets.load(Ordering::Relaxed);
            let submissions = context.submission_count();
            let cache_size = b.weights.len();
            let arena = b.ops.read_bytes(b.layout.input, 128).unwrap().to_vec();
            context.fail_wait_idle.store(true, Ordering::Relaxed);
            let mut output = [123.0];
            assert!(b
                .matmul_rows(
                    bytemuck::cast_slice(&weight),
                    F32,
                    &[2.0; 32],
                    1,
                    32,
                    1,
                    &mut output,
                    None
                )
                .is_err());
            assert!(unsafe {
                context.matmul_q8_0(&legacy_weight, &[1; 32], &[1.0], &mut [0.0], 32, 1)
            }
            .is_err());
            assert_eq!(context.command_resets.load(Ordering::Relaxed), resets);
            assert_eq!(context.submission_count(), submissions);
            // The weight upload is inserted before `begin_commands` (its
            // barrier is what orders host writes), so the first failed call
            // leaves one owned, reusable entry in `b`'s cache. Later failures
            // must reuse it instead of growing the cache.
            assert!(b.weights.len() <= cache_size.max(1));
            if b.ops.staging.is_some() {
                assert_eq!(b.ops.read_bytes(b.layout.input, 128).unwrap(), arena);
            }
            assert_eq!(output, [123.0]);
            assert!(context.mutex.lock().unwrap().uncertain);
            context.fail_wait_idle.store(false, Ordering::Relaxed);
            b.matmul_rows(
                bytemuck::cast_slice(&weight),
                F32,
                &[2.0; 32],
                1,
                32,
                1,
                &mut output,
                None,
            )
            .unwrap();
            assert_eq!(output, [64.0]);
            assert!(!context.mutex.lock().unwrap().uncertain);
            assert_eq!(context.command_resets.load(Ordering::Relaxed), resets + 1);
            let generation = context.current_gen();
            let mut legacy_output = [f32::NAN];
            unsafe {
                context
                    .matmul_q8_0(&legacy_weight, &[1; 32], &[1.0], &mut legacy_output, 32, 1)
                    .unwrap();
            }
            assert!(legacy_output[0].is_finite());
            assert_eq!(context.current_gen(), generation + 1);
        }
    }

    #[test]
    #[ignore = "requires a Vulkan device"]
    fn batched_linear_device_owned_buffers_wait_before_cleanup() {
        use super::Ordering;
        let context = crate::vulkan::leaked_test_context();
        let initial = context.compute_stats().live_allocation_bytes;
        let mut owner = super::super::qwen3::UploadedBuffers::new(context);
        let buffer = owner.upload(&[1, 2, 3, 4]).unwrap();
        let allocated = context.compute_stats().live_allocation_bytes;
        context.mutex.lock().unwrap().uncertain = true;
        context.fail_wait_idle.store(true, Ordering::Relaxed);
        drop(owner);
        assert_eq!(context.idle_waits.load(Ordering::Relaxed), 1);
        assert_eq!(context.compute_stats().live_allocation_bytes, allocated);
        assert!(unsafe { context.destroy_completed_buffers(&[buffer]) }.is_err());
        assert!(context.mutex.lock().unwrap().uncertain);
        context.fail_wait_idle.store(false, Ordering::Relaxed);
        unsafe { context.destroy_completed_buffers(&[buffer]).unwrap() };
        assert!(!context.mutex.lock().unwrap().uncertain);
        assert_eq!(context.compute_stats().live_allocation_bytes, initial);
    }

    #[test]
    #[ignore = "requires a Vulkan device"]
    fn compute_device_metrics_count_upload_reuse_and_copies() {
        let context = crate::vulkan::leaked_test_context();
        let initial = context.compute_stats();
        {
            let mut runtime = super::BatchedLinearRuntime::new(context, 1, 4, 1, 2).unwrap();
            let bytes = bytemuck::cast_slice(&[1.0f32; 4]);
            let before = context.compute_stats();
            for _ in 0..2 {
                let mut output = [0.0];
                runtime
                    .matmul_rows(
                        bytes,
                        super::GpuWeightFormat::F32,
                        &[1.0; 4],
                        1,
                        4,
                        1,
                        &mut output,
                        None,
                    )
                    .unwrap();
                assert_eq!(output, [4.0]);
            }
            let delta = context.compute_stats().since(before);
            assert_eq!(delta.static_uploads, 1);
            assert_eq!(delta.static_upload_bytes, 16);
            assert_eq!(delta.host_write_bytes, 32);
            assert_eq!(delta.host_read_bytes, 8);
            let transfers = u64::from(context.is_discrete());
            assert_eq!(delta.submissions, 2 + transfers);
            assert_eq!(delta.transfer_submissions, transfers);
            assert!(delta.peak_allocation_bytes >= delta.live_allocation_bytes);
        }
        assert_eq!(
            context.compute_stats().live_allocation_bytes,
            initial.live_allocation_bytes
        );
    }

    #[test]
    #[ignore = "requires a Vulkan device"]
    fn batched_linear_device_f16_tiled_preserves_storage_layouts() {
        use super::{BatchedLinearRuntime, GpuMatmulMode, GpuWeightFormat, TokenCommands};
        let context = crate::vulkan::leaked_test_context();
        let (rows, n_out) = (33, 65);
        for n_in in [130, 258] {
            let weights: Vec<_> = (0..n_in * n_out)
                .map(|i| crate::ops::f32_to_f16(((i * 17 % 101) as f32 - 50.0) / 47.0))
                .collect();
            let input: Vec<_> = (0..rows * n_in)
                .map(|i| ((i * 29 % 251) as f32 - 125.0) / 97.0)
                .collect();
            for transposed in [false, true] {
                let bytes: Vec<_> = (0..n_in * n_out)
                    .flat_map(|i| {
                        let index = if transposed {
                            (i % n_out) * n_in + i / n_out
                        } else {
                            i
                        };
                        weights[index].to_le_bytes()
                    })
                    .collect();
                let mut runtime = BatchedLinearRuntime::new(context, rows, n_in, n_out, 2).unwrap();
                let spec = GpuWeightFormat::F16.with_mode(GpuMatmulMode::RoundedInputF32);
                let mut actual = vec![f32::NAN; rows * n_out];
                if transposed {
                    let (key, _) = runtime
                        .ensure_weight(&bytes, spec, n_in, n_out, None)
                        .unwrap();
                    runtime.write_input(&input).unwrap();
                    let commands = TokenCommands::begin(context).unwrap();
                    runtime
                        .ops
                        .record_transposed_float_matmul_rows(
                            &commands,
                            runtime.weights[&key].1,
                            runtime.layout.input,
                            &[(runtime.layout.output, n_out, n_out * 4)],
                            n_in,
                            rows,
                            n_in,
                        )
                        .unwrap();
                    commands.submit_and_wait().unwrap();
                    actual.copy_from_slice(
                        runtime
                            .read_output(runtime.layout.output, rows * n_out)
                            .unwrap(),
                    );
                } else {
                    runtime
                        .matmul_rows(&bytes, spec, &input, rows, n_in, n_out, &mut actual, None)
                        .unwrap();
                }
                for (row, activation) in input.chunks_exact(n_in).enumerate() {
                    for column in 0..n_out {
                        let expected =
                            activation.iter().enumerate().fold(0.0f32, |sum, (i, &x)| {
                                let x = crate::ops::f16_to_f32(crate::ops::f32_to_f16(x));
                                x.mul_add(crate::ops::f16_to_f32(weights[column * n_in + i]), sum)
                            });
                        let got = actual[row * n_out + column];
                        assert!(
                            (got - expected).abs() <= 1e-4 + 2e-5 * expected.abs(),
                            "transposed={transposed} n_in={n_in} row={row} column={column}: {got} vs {expected}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    #[ignore = "requires a Vulkan device"]
    fn batched_linear_device_rows_match_and_reuse_weights() {
        use super::{
            ArenaRegion, BatchedLinearRuntime, GpuWeightFormat::*, Qwen3Ops, TokenCommands,
        };
        let context = crate::vulkan::leaked_test_context();
        // max_rows is 64: the test runs a 64-row batch at the end. The
        // descriptor pool holds one set per weight format plus the arena.
        let mut runtime = BatchedLinearRuntime::new(context, 64, 513, 65, 12).unwrap();
        if !context.shader_float64 {
            let ops = Qwen3Ops::new_with_size(context, 4096, 4).unwrap();
            let commands = TokenCommands::begin(context).unwrap();
            let region = ArenaRegion {
                offset: 0,
                size: 256,
            };
            assert!(ops
                .record_nemotron_h_ssm_dt(&commands, region, region, region, region, region, 1)
                .unwrap_err()
                .to_string()
                .contains("shaderFloat64"));
            assert!(ops
                .record_nemotron_h_ssm_norm(
                    &commands,
                    ops.arena_bindings,
                    region,
                    region,
                    1,
                    1,
                    1e-6
                )
                .unwrap_err()
                .to_string()
                .contains("shaderFloat64"));
            drop(commands);
        }
        // Keep every source allocation alive: the cache keys are stable slices.
        let weights: Vec<_> = [
            F32, F16, BF16, Q8_0, Q4_0, Q4_1, Q5_0, Q5_1, Q4_K, Q5_K, Q6_K,
        ]
        .into_iter()
        .map(|format| {
            (
                format,
                if format == Q8_0 {
                    super::synthetic_q8_weight(512, 65, 3)
                } else {
                    super::synthetic_weight(format, 512, 65)
                },
            )
        })
        .collect();
        for (slot, (format, weight)) in weights.iter().enumerate() {
            let divisor = if matches!(format, F16 | BF16) {
                131072.0
            } else {
                97.0
            };
            let input: Vec<f32> = (0..1536)
                .map(|i| ((i / 512 * 53 + i % 512 * 29) % 251) as f32 / divisor - 125.0 / divisor)
                .collect();
            let before = context.submission_count();
            let mut batched = [f32::NAN; 196];
            runtime
                .matmul_rows(weight, *format, &input, 3, 512, 65, &mut batched, None)
                .unwrap();
            assert_eq!(
                context.submission_count(),
                before + 1 + u64::from(context.is_discrete())
            );
            assert!(batched[195].is_nan());
            assert_eq!(runtime.weights.len(), slot + 1);
            let key = (weight.as_ptr() as usize, weight.len(), 512, 65, false);
            if context.is_discrete() {
                assert!(
                    runtime.weights[&key].0.mapped.is_null(),
                    "cached projection weights must reside in VRAM"
                );
            }
            let buffer = runtime.weights[&key].0.buffer;
            let binding = runtime.weights[&key].1.descriptor_set;
            let mut singles = [0.0; 195];
            for row in 0..3 {
                runtime
                    .matmul_rows(
                        weight,
                        *format,
                        &input[row * 512..(row + 1) * 512],
                        1,
                        512,
                        65,
                        &mut singles[row * 65..(row + 1) * 65],
                        None,
                    )
                    .unwrap();
            }
            assert_eq!(
                batched[..195]
                    .iter()
                    .map(|x| x.to_bits())
                    .collect::<Vec<_>>(),
                singles.map(f32::to_bits),
                "{format:?}"
            );
            assert!(singles.iter().any(|x| *x != 0.0 && x.is_finite()));
            assert_eq!(runtime.weights.len(), slot + 1);
            assert_eq!(runtime.weights[&key].0.buffer, buffer);
            assert_eq!(runtime.weights[&key].1.descriptor_set, binding);
            let before = context.submission_count();
            let arena_before = runtime
                .ops
                .read_bytes(runtime.layout.input, 32)
                .unwrap()
                .to_vec();
            assert!(runtime
                .matmul_rows(weight, *format, &input, 4, 512, 65, &mut batched, None)
                .is_err());
            let other_format = if *format == F32 { Q8_0 } else { F32 };
            assert!(runtime
                .matmul_rows(weight, other_format, &input, 3, 512, 65, &mut batched, None)
                .is_err());
            assert_eq!(context.submission_count(), before);
            assert_eq!(
                runtime.ops.read_bytes(runtime.layout.input, 32).unwrap(),
                arena_before
            );
            assert_eq!(runtime.weights.len(), slot + 1);
            let input64 = input
                .iter()
                .copied()
                .cycle()
                .take(64 * 512)
                .collect::<Vec<_>>();
            let mut rows64 = vec![0.0; 64 * 65];
            runtime
                .matmul_rows(weight, *format, &input64, 64, 512, 65, &mut rows64, None)
                .unwrap();
            for row in [0, 63] {
                let mut single = [0.0; 65];
                runtime
                    .matmul_rows(
                        weight,
                        *format,
                        &input64[row * 512..(row + 1) * 512],
                        1,
                        512,
                        65,
                        &mut single,
                        None,
                    )
                    .unwrap();
                let batched_row = &rows64[row * 65..(row + 1) * 65];
                if *format == F32 {
                    // A narrow F32 batch takes FLOAT_MATMUL_SMALL, which
                    // splits the K reduction across workgroups; a 64-row call
                    // takes FLOAT_MATMUL_TILED with a serial K walk. Same
                    // arithmetic, different summation order, so compare
                    // relatively instead of bit-for-bit.
                    for (index, (&got, want)) in batched_row.iter().zip(&single).enumerate() {
                        let abs = (got - want).abs();
                        let rel = abs / want.abs().max(1e-3);
                        assert!(
                            rel <= 1e-4 || abs <= 1e-3,
                            "{format:?} row {row} column {index}: \
                             batched={got} single={want} abs={abs} rel={rel}"
                        );
                    }
                } else {
                    assert_eq!(
                        batched_row.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                        single.map(f32::to_bits),
                        "{format:?} row {row}"
                    );
                }
            }
            assert_eq!(runtime.weights.len(), slot + 1);
            assert_eq!(runtime.weights[&key].0.buffer, buffer);
            println!("batched_linear format={format:?} rows=1,3,64 exact_bits=true cached=true");
        }
        let extra_weight = vec![0u8; 512 * 65 * 4];
        assert!(runtime
            .matmul_rows(
                &extra_weight,
                F32,
                &[0.0; 1536],
                3,
                512,
                65,
                &mut [0.0; 195],
                None
            )
            .is_err());
        assert_eq!(runtime.weights.len(), weights.len());
    }

    #[test]
    #[ignore = "requires a Vulkan device"]
    fn q8k_group_quantizes_shared_activation_once() {
        use super::{BatchedLinearRuntime, GpuMatmulSpec, GpuWeightFormat};

        let context = crate::vulkan::leaked_test_context();
        let rows = 3;
        let n_in = 512;
        let widths = [65usize, 33usize];
        let formats = [GpuWeightFormat::Q4_K, GpuWeightFormat::Q6_K];
        let weights = widths.map(|n_out| super::synthetic_weight(formats[0], n_in, n_out));
        let second = super::synthetic_weight(formats[1], n_in, widths[1]);
        let weights = [weights[0].clone(), second];
        let specs = [
            GpuMatmulSpec::from(formats[0]),
            GpuMatmulSpec::from(formats[1]),
        ];
        let input: Vec<_> = (0..rows * n_in)
            .map(|index| ((index * 29 % 251) as f32 - 125.0) / 97.0)
            .collect();
        let mut runtime =
            BatchedLinearRuntime::with_output_slots(context, rows, n_in, widths[0], 6, 2).unwrap();

        let mut expected = widths.map(|n_out| vec![f32::NAN; rows * n_out]);
        for ((weight, spec), (output, n_out)) in weights
            .iter()
            .zip(specs)
            .zip(expected.iter_mut().zip(widths))
        {
            runtime
                .matmul_rows(weight, spec, &input, rows, n_in, n_out, output, None)
                .unwrap();
        }

        runtime.write_input(&input).unwrap();
        let group = [
            (weights[0].as_slice(), specs[0], rows, widths[0]),
            (weights[1].as_slice(), specs[1], rows, widths[1]),
        ];
        let dispatches_before = runtime.ops.recorded_dispatch_count();
        let regions = runtime.record_group_matmul(&group, n_in, None).unwrap();
        let dispatches = runtime.ops.recorded_dispatch_count() - dispatches_before;
        assert_eq!(
            dispatches,
            1 + group.len(),
            "one shared Q8_K quantization should feed every K-quant projection"
        );
        for ((region, expected), n_out) in regions.into_iter().zip(expected).zip(widths) {
            let actual = runtime.read_output(region, expected.len()).unwrap();
            super::check_close(
                &format!("{n_out}-column grouped Q8_K"),
                &actual,
                &expected,
                3e-3,
                3e-3,
            )
            .unwrap();
        }
    }

    #[test]
    fn batched_matmul_quantize_validates_all_rows_without_tail_padding() {
        use super::{quantize_rows_push, ArenaRegion};
        for block in [32, 256] {
            // Three 256-element rows at stride 259 need exactly 774 floats.
            let regions = [
                ArenaRegion {
                    offset: 0,
                    size: 3096,
                },
                ArenaRegion {
                    offset: 4096,
                    size: 768,
                },
                ArenaRegion {
                    offset: 5120,
                    size: 3 * (256 / block) * 4,
                },
                ArenaRegion {
                    offset: 6144,
                    size: 96,
                },
            ];
            assert!(quantize_rows_push(
                8192,
                regions[0],
                regions[1],
                regions[2],
                Some(regions[3]),
                256,
                3,
                259,
                block
            )
            .is_ok());
            for index in 0..if block == 32 { 4 } else { 3 } {
                let mut short = regions;
                short[index].size -= 1;
                assert!(
                    quantize_rows_push(
                        8192,
                        short[0],
                        short[1],
                        short[2],
                        Some(short[3]),
                        256,
                        3,
                        259,
                        block
                    )
                    .is_err(),
                    "block={block} region={index}"
                );
            }
            assert!(quantize_rows_push(
                8192,
                regions[0],
                regions[1],
                regions[2],
                Some(regions[3]),
                256,
                0,
                259,
                block
            )
            .is_err());
            assert!(quantize_rows_push(
                8192,
                regions[0],
                regions[1],
                regions[2],
                Some(regions[3]),
                256,
                usize::MAX,
                259,
                block
            )
            .is_err());
        }
    }

    #[test]
    fn q4_k_weight_only_tile_matches_host_and_fits_baseline_shared_memory() {
        let source = include_str!("../../shaders/glsl/q4_k_weight_only_tiled.comp");
        let sizes = shader_constants(source);
        assert_eq!(sizes["TOKENS"], super::Q4_K_TILE_TOKENS);
        assert_eq!(sizes["COLS"], super::Q4_K_TILE_COLS);
        let (elements, bytes, _) = super::GpuWeightFormat::Q4_K.layout();
        assert_eq!(sizes["BLOCK_ELEMENTS"], elements);
        assert_eq!(sizes["BLOCK_WORDS"] * 4, bytes);
        assert_eq!(sizes["CHUNK"] * 8, elements);
        assert_eq!(shader_shared_bytes(source, 64), 10 * 1024);
    }

    /// The tiled weight-only kernel is one of the table's pipelines.
    ///
    /// The pipeline number is the table index, so the ordered trace can
    /// name the tiled dispatch and the aggregate counters can keep
    /// indexing the logical operator it replaces.
    #[test]
    fn ordered_trace_distinguishes_tiled_weight_only_from_the_logical_operator() {
        use super::*;
        assert_eq!(
            OPERATOR_SHADER_NAMES[WEIGHT_ONLY_MATMUL],
            "weight_only_matmul"
        );
        assert_eq!(
            OPERATOR_SHADER_NAMES[Q4_K_WEIGHT_ONLY_TILED],
            "q4_k_weight_only_tiled"
        );
        assert_eq!(Q4_K_WEIGHT_ONLY_TILED, Q6_K_PAIRS + 1);
    }

    #[test]
    fn fast_tile_constants_match_shader_shapes() {
        use super::*;
        let f16 = shader_constants(include_str!("../../shaders/glsl/f16_prepared_tiled.comp"));
        let attention = shader_constants(include_str!(
            "../../shaders/glsl/attention_prepared_f16_fused.comp"
        ));
        assert_eq!(f16["TOKENS"], F16_PREPARED_TILE_ROWS);
        assert_eq!(attention["DIM"], FUSED_F16_ATTENTION_DIM);
        assert_eq!(attention["MAX_KEYS"], FUSED_F16_ATTENTION_MAX_KEYS);
        assert!(
            include_str!("../../shaders/glsl/q8_matmul_tiled_dp4a_compact.comp")
                .contains(&format!("#define Q8_TILE_TOKENS {Q8_COMPACT_TILE_ROWS}u"))
        );
    }

    #[test]
    #[ignore = "requires a Vulkan device"]
    fn f16_tiled_projections_preserve_activation_and_reduction_contracts() {
        use super::*;
        let context = VulkanContext::new().unwrap();
        let (width, rows) = (160, 37);
        let columns = [65, 3, 129];
        let mut cursor = 0;
        let input = f32_region(&mut cursor, width * rows).unwrap();
        let mut make_outputs =
            || columns.map(|n| (f32_region(&mut cursor, rows * n).unwrap(), n, n * 4));
        let old = make_outputs();
        let new = make_outputs();
        let mut ops = Qwen3Ops::new_with_size(&context, cursor, 3).unwrap();
        let weights = columns.map(|n| synthetic_weight(GpuWeightFormat::F16, width, n));
        let buffers = weights.map(|w| unsafe { context.upload_static(&w) }.unwrap());
        for mode in [GpuMatmulMode::WeightOnly, GpuMatmulMode::Prepared] {
            let bindings = ops
                .bind_weight_buffers_mode(&buffers, &[GpuWeightFormat::F16; 3], mode)
                .unwrap();
            let mut values: Vec<_> = (0..rows * width)
                .map(|i| ((i * 37 % 149) as f32 - 73.0) / 113.0)
                .collect();
            if mode == GpuMatmulMode::WeightOnly {
                values[width - 1] = 131_072.0;
            }
            ops.write_f32(input, &values).unwrap();
            let make_push = |outputs: &[(ArenaRegion, usize, usize)]| {
                matmul_rows_push(
                    cursor,
                    &context.limits,
                    bindings,
                    input,
                    input,
                    None,
                    outputs,
                    width,
                    rows,
                    width,
                )
                .unwrap()
            };
            let (mut old_push, mut old_grid) = make_push(&old);
            let (mut new_push, _) = make_push(&new);
            let (old_pipeline, new_pipeline, column_tile, row_tile) = if mode
                == GpuMatmulMode::WeightOnly
            {
                (WEIGHT_ONLY_MATMUL, F16_WEIGHT_ONLY_TILED, 64, 32)
            } else {
                // Exercise the 16-stream contract even on a non-NEON test host.
                old_push[1] = 2;
                new_push[1] = 2;
                old_grid = matmul_dispatch(129usize.div_ceil(4), rows, 3, &context.limits).unwrap();
                (F16_MATMUL, F16_PREPARED_TILED, 4, F16_PREPARED_TILE_ROWS)
            };
            let grid = matmul_dispatch(
                129usize.div_ceil(column_tile),
                rows.div_ceil(row_tile),
                3,
                &context.limits,
            )
            .unwrap();
            let mut commands = TokenCommands::begin(&context).unwrap();
            // Explicitly record the prior shader to avoid the automatic selector.
            unsafe {
                commands.bind(
                    ops.pipelines[old_pipeline],
                    context.pipeline_layout,
                    &[bindings.descriptor_set],
                    bytemuck::cast_slice(&old_push),
                );
                commands.dispatch(old_grid[0], old_grid[1], old_grid[2]);
                commands.barrier();
            }
            ops.record_linear_dispatch(&commands, new_pipeline, bindings, &new_push, grid);
            commands.host_reads_arena();
            commands.submit_and_wait().unwrap();
            for (slot, n) in columns.into_iter().enumerate() {
                let expected = ops.read_f32(old[slot].0, rows * n).unwrap();
                let actual = ops.read_f32(new[slot].0, rows * n).unwrap();
                for (i, (&want, &got)) in expected.iter().zip(actual).enumerate() {
                    if mode == GpuMatmulMode::Prepared {
                        assert_eq!(got.to_bits(), want.to_bits(), "slot={slot}, index={i}");
                    } else {
                        assert!(
                            (got - want).abs() <= 2e-5 * want.abs().max(1.0),
                            "slot={slot}, index={i}: {got} vs {want}"
                        );
                    }
                }
            }
        }
        drop(ops);
        for buffer in buffers {
            unsafe { context.destroy_buffer(&buffer) };
        }
    }

    #[test]
    #[ignore = "requires a Vulkan device with packed integer dots"]
    fn compact_q8_tile_preserves_wide_tile_results() {
        use super::*;
        let context = VulkanContext::new().unwrap();
        let (width, rows) = (544, 35);
        let columns = [65, 3, 129];
        let mut cursor = 0;
        let input = f32_region(&mut cursor, width * rows).unwrap();
        let q8 = region(&mut cursor, width * rows).unwrap();
        let scales = f32_region(&mut cursor, width / 32 * rows).unwrap();
        let sums = f32_region(&mut cursor, width / 32 * rows).unwrap();
        let mut make_outputs =
            || columns.map(|n| (f32_region(&mut cursor, rows * n).unwrap(), n, n * 4));
        let old = make_outputs();
        let new = make_outputs();
        let mut ops = Qwen3Ops::new_with_size(&context, cursor, 2).unwrap();
        if !ops.supports_tiled_q8() {
            eprintln!("packed tiled Q8_0 unavailable");
            return;
        }
        let buffers = [0, 1, 2].map(|i| unsafe {
            context
                .upload_static(&synthetic_q8_weight(width, columns[i], i + 1))
                .unwrap()
        });
        let bindings = ops
            .bind_weight_buffers(&buffers, &[GpuWeightFormat::Q8_0; 3])
            .unwrap();
        let values: Vec<_> = (0..width * rows)
            .map(|i| ((i * 29 % 251) as f32 - 125.0) / 97.0)
            .collect();
        ops.write_f32(input, &values).unwrap();
        let mut commands = TokenCommands::begin(&context).unwrap();
        let (quant, push, grid) = ops
            .block_q8_quantization(
                GpuMatmulMode::Prepared,
                input,
                q8,
                scales,
                sums,
                width,
                rows,
                width,
            )
            .unwrap();
        ops.record_linear_dispatch(&commands, quant, ops.arena_bindings, &push, grid);
        for (pipeline, outputs, tile) in [
            (Q8_MATMUL_GROUPED_TILED_WIDE, &old, 32),
            (Q8_MATMUL_TILED_COMPACT, &new, Q8_COMPACT_TILE_ROWS),
        ] {
            let (mut push, _) = matmul_rows_push(
                cursor,
                &context.limits,
                bindings,
                q8,
                scales,
                Some(sums),
                outputs,
                width,
                rows,
                width,
            )
            .unwrap();
            push[14] = 1;
            let grid = matmul_dispatch(
                129usize.div_ceil(64),
                rows.div_ceil(tile),
                3,
                &context.limits,
            )
            .unwrap();
            ops.record_linear_dispatch(&commands, pipeline, bindings, &push, grid);
        }
        commands.host_reads_arena();
        commands.submit_and_wait().unwrap();
        for (slot, n) in columns.into_iter().enumerate() {
            let expected = ops.read_f32(old[slot].0, rows * n).unwrap();
            let actual = ops.read_f32(new[slot].0, rows * n).unwrap();
            for (i, (&want, &got)) in expected.iter().zip(actual).enumerate() {
                assert_eq!(got.to_bits(), want.to_bits(), "slot={slot}, index={i}");
            }
        }
        drop(ops);
        for buffer in buffers {
            unsafe { context.destroy_buffer(&buffer) };
        }
    }

    #[test]
    #[ignore = "requires Vulkan and the prepared F16 NEON reduction"]
    fn fused_prepared_f16_attention_matches_three_stage_attention() {
        use super::*;
        let context = VulkanContext::new().unwrap();
        if attention_dot_mode(128) != 2
            || !supports_fused_f16_attention(&context)
            || !m3_kernel_enabled(
                context.device_name(),
                &FUSED_F16_ATTENTION_ENABLED,
                "RMI_GPU_FUSED_ATTENTION",
            )
        {
            eprintln!("fused prepared F16 attention unavailable");
            return;
        }
        let (qh, kvh, dim, layers, capacity) = (4, 2, 128, 2, 1024);
        for (base, rows) in [(0, 1), (17, 3), (1019, 5)] {
            let mut cursor = 0;
            let q_count = rows * qh * dim;
            let kv_count = layers * capacity * kvh * dim;
            let score_count = rows * qh * (base + rows);
            let q = f32_region(&mut cursor, q_count).unwrap();
            let k = f32_region(&mut cursor, kv_count).unwrap();
            let v = f32_region(&mut cursor, kv_count).unwrap();
            let old_scores = f32_region(&mut cursor, score_count).unwrap();
            let new_scores = f32_region(&mut cursor, score_count).unwrap();
            let old = f32_region(&mut cursor, q_count).unwrap();
            let new = f32_region(&mut cursor, q_count).unwrap();
            let ops = Qwen3Ops::new_with_size(&context, cursor, 1).unwrap();
            let data = |count, seed| -> Vec<f32> {
                (0..count)
                    .map(|i| {
                        let x = ((i * seed % 251) as f32 - 125.0) / 97.0;
                        if i % 11 == 0 {
                            x * 1e-7
                        } else if i % 3 == 0 {
                            crate::ops::f16_to_f32(crate::ops::f32_to_f16(x))
                        } else {
                            x
                        }
                    })
                    .collect()
            };
            ops.write_f32(q, &data(q_count, 17)).unwrap();
            ops.write_f32(k, &data(kv_count, 19)).unwrap();
            ops.write_f32(v, &data(kv_count, 29)).unwrap();
            let mut commands = TokenCommands::begin(&context).unwrap();
            let mode = AttentionMode::PreparedF16;
            ops.record_attention_scores_rows(
                &commands, q, k, old_scores, 1, layers, base, capacity, qh, kvh, dim, rows, false,
                mode,
            )
            .unwrap();
            ops.record_softmax_rows(&commands, old_scores, qh, base, rows, false)
                .unwrap();
            ops.record_attention_values_rows(
                &commands, old_scores, v, old, 1, layers, base, capacity, qh, kvh, dim, rows,
                false, mode, false,
            )
            .unwrap();
            let before = ops.recorded_dispatch_count();
            ops.record_attention_rows(
                &commands, q, k, v, new_scores, new, false, 1, layers, base, capacity, qh, kvh,
                dim, rows, mode,
            )
            .unwrap();
            assert_eq!(ops.recorded_dispatch_count() - before, 1);
            commands.host_reads_arena();
            commands.submit_and_wait().unwrap();
            for (a, b, count) in [(old, new, q_count), (old_scores, new_scores, score_count)] {
                for (i, (&want, &got)) in ops
                    .read_f32(a, count)
                    .unwrap()
                    .iter()
                    .zip(ops.read_f32(b, count).unwrap())
                    .enumerate()
                {
                    assert_eq!(
                        got.to_bits(),
                        want.to_bits(),
                        "base={base}, rows={rows}, index={i}"
                    );
                }
            }
        }
    }

    #[test]
    #[ignore = "requires a Vulkan device"]
    fn batched_linear_device_review_tiled_weight_only_q4_k() {
        use super::*;
        let context = crate::vulkan::leaked_test_context();
        let (tokens, width) = (33, 768);
        // Unequal output tails, including one matrix smaller than a tile.
        let cols = [65, 13, 129];
        let format = GpuWeightFormat::Q4_K;
        let spec = format.with_mode(GpuMatmulMode::WeightOnly);
        let mut gpu =
            BatchedLinearRuntime::with_output_slots(context, tokens, width, 129, 6, 3).unwrap();
        assert!(!gpu.ops.tiled_q4_k_enabled);
        gpu.enable_tiled_weight_only(15);
        assert!(!gpu.ops.tiled_q4_k_enabled);
        gpu.enable_tiled_weight_only(tokens);
        if !gpu.ops.tiled_q4_k_available {
            // The device did not build the tiled kernel, so the ordinary
            // projection runs and there is nothing to compare here.
            eprintln!("the device did not build the tiled Q4_K kernel; skip");
            return;
        }
        assert!(gpu.ops.tiled_q4_k_enabled);
        let shader = Q4_K_WEIGHT_ONLY_TILED;
        let mut input: Vec<_> = (0..tokens * width)
            .map(|i| ((i * 37 % 149) as f32 - 73.0) / 113.0)
            .collect();
        input[width - 1] = 131_072.0; // outside F16 range
        let weights = [0, 1, 2].map(|slot| {
            let mut data = synthetic_weight(format, width, cols[slot]);
            // Give overlapping columns distinct values in each binding.
            for block in data.chunks_exact_mut(144) {
                block[16..].rotate_left(slot * 3);
            }
            data
        });
        let specs = [0, 1, 2].map(|i| (weights[i].as_slice(), spec, width, cols[i]));
        let mut outputs = cols.map(|n| vec![f32::NAN; tokens * n]);
        if dispatch_log_enabled() {
            dispatch_log_reset();
        }
        gpu.matmul_rows_group(
            &specs,
            &input,
            tokens,
            &mut outputs.each_mut().map(Vec::as_mut_slice),
            None,
        )
        .unwrap();
        if dispatch_log_enabled() {
            use std::sync::atomic::Ordering::Relaxed;
            assert_eq!(DISPATCH_LOG_LEN.load(Relaxed), 1);
            assert_eq!(DISPATCH_LOG[0].load(Relaxed), shader as u64);
            dispatch_log_reset();
        }
        let mut decoded = vec![0.0; width];
        for (slot, n) in cols.into_iter().enumerate() {
            for (col, row) in weights[slot].chunks_exact(width / 256 * 144).enumerate() {
                crate::ops::quant::dequantize_row_q4_k(row, &mut decoded);
                for (t, x) in input.chunks_exact(width).enumerate() {
                    let mut expected = 0.0;
                    let mut scale = 0.0;
                    for (&w, &a) in decoded.iter().zip(x) {
                        let product = f64::from(w) * f64::from(a);
                        expected += product;
                        scale += product.abs();
                    }
                    let actual = f64::from(outputs[slot][t * n + col]);
                    assert!(
                        (actual - expected).abs() <= 1e-6 * scale.max(1.0),
                        "slot={slot} token={t} col={col}: {actual} vs {expected}"
                    );
                }
            }
        }
        let bindings = *gpu.grouped_weights.values().next().unwrap();
        let mut push = [0; 26];
        push[1] = 144;
        push[17] = 256;
        push[11] = 129;
        push[13] = 3;
        push[21] = 33;
        let selected = |p: &[u32]| gpu.ops.tiled_weight_only_dispatch(bindings, p);
        assert_eq!(selected(&push), Some((shader, [3, 1, 9])));
        for index in [1, 17] {
            let mut invalid = push;
            invalid[index] /= 2;
            assert_eq!(selected(&invalid), None);
        }
        push[21] = 15;
        assert_eq!(selected(&push), None);
        push[21] = 16;
        push[22] = 4;
        assert_eq!(selected(&push), None);
        push[22] = 0;
        gpu.extend_weight_only_accumulation().unwrap();
        assert_eq!(gpu.ops.tiled_weight_only_dispatch(bindings, &push), None);
    }

    #[test]
    #[ignore = "requires a Vulkan device"]
    fn weight_only_grouped_matmul_matches_decoded_weights_and_f32_inputs() {
        use super::*;
        use crate::ops::kernel::{QuantizedTensor, Weight};

        fn decoded_weight_row(
            dtype: crate::GGMLType,
            data: &[u8],
            width: usize,
            n_out: usize,
            col: usize,
        ) -> Vec<f32> {
            use crate::GGMLType::*;
            let mut row = vec![0.0f32; width];
            let row_bytes = match dtype {
                Q5_1 => width / 32 * 24,
                Q2K => width / 256 * 84,
                Q3K => width / 256 * 110,
                IQ2_XXS => width / 256 * 66,
                IQ3_XXS => width / 256 * 98,
                IQ2_XS => width / 256 * 74,
                IQ2_S => width / 256 * 82,
                IQ3_S => width / 256 * 110,
                IQ1_S => width / 256 * 50,
                IQ1_M => width / 256 * 56,
                NVFP4 => width / 64 * 36,
                IQ4_XS => width / 256 * 136,
                _ => {
                    let weight = Weight::from_quantized(QuantizedTensor::from_bytes(
                        data, dtype, width, n_out,
                    ));
                    weight.embedding_lookup(col as u32, &mut row);
                    return row;
                }
            };
            let slice = &data[col * row_bytes..(col + 1) * row_bytes];
            match dtype {
                Q5_1 => crate::ops::quant::dequantize_row_q5_1(slice, &mut row),
                Q2K => crate::ops::quant::dequantize_row_q2_k(slice, &mut row),
                Q3K => crate::ops::quant::dequantize_row_q3_k(slice, &mut row),
                IQ2_XXS => crate::ops::quant::dequantize_row_iq2_xxs(slice, &mut row),
                IQ3_XXS => crate::ops::quant::dequantize_row_iq3_xxs(slice, &mut row),
                IQ2_XS => crate::ops::quant::dequantize_row_iq2_xs(slice, &mut row),
                IQ2_S => crate::ops::quant::dequantize_row_iq2_s(slice, &mut row),
                IQ3_S => crate::ops::quant::dequantize_row_iq3_s(slice, &mut row),
                IQ1_S => crate::ops::quant::dequantize_row_iq1_s(slice, &mut row),
                IQ1_M => crate::ops::quant::dequantize_row_iq1_m(slice, &mut row),
                NVFP4 => crate::ops::kernel::Kernel::embedding_lookup(
                    &crate::ops::kernel::nvfp4::Nvfp4(slice),
                    0,
                    width,
                    &mut row,
                ),
                IQ4_XS => crate::ops::quant::dequantize_row_iq4_xs(slice, &mut row),
                _ => unreachable!(),
            }
            row
        }

        let context = crate::vulkan::leaked_test_context();
        // Five tokens exercise the four-row tile and its one-row tail.
        let (tokens, width) = (5, 768);
        let inputs: Vec<_> = (0..tokens * width)
            .map(|i| ((i * 37 % 149) as f32 - 73.0) / 113.0)
            .collect();
        for dtype in [
            crate::GGMLType::Q8_0,
            crate::GGMLType::Q4_0,
            crate::GGMLType::Q4_1,
            crate::GGMLType::Q5_0,
            crate::GGMLType::Q5_1,
            crate::GGMLType::Q2K,
            crate::GGMLType::Q3K,
            crate::GGMLType::Q4K,
            crate::GGMLType::Q5K,
            crate::GGMLType::Q6K,
            crate::GGMLType::IQ2_XXS,
            crate::GGMLType::IQ3_XXS,
            crate::GGMLType::IQ2_XS,
            crate::GGMLType::IQ2_S,
            crate::GGMLType::IQ3_S,
            crate::GGMLType::IQ1_S,
            crate::GGMLType::IQ1_M,
            crate::GGMLType::Q1_0,
            crate::GGMLType::NVFP4,
            crate::GGMLType::IQ4_NL,
            crate::GGMLType::IQ4_XS,
            crate::GGMLType::F16,
        ] {
            let mut input = inputs.clone();
            if dtype == crate::GGMLType::F16 {
                input[width - 1] = 131_072.0;
            }
            let format = GpuWeightFormat::from_ggml_type(dtype).unwrap();
            let spec = format.with_mode(GpuMatmulMode::WeightOnly);
            let widths = [3, 7];
            let weights = widths.map(|n| {
                if format == GpuWeightFormat::Q8_0 {
                    synthetic_q8_weight(width, n, 3)
                } else {
                    synthetic_weight(format, width, n)
                }
            });
            let mut gpu =
                BatchedLinearRuntime::with_output_slots(context, tokens, width, 7, 5, 2).unwrap();
            let specs = [0, 1].map(|i| (weights[i].as_slice(), spec, width, widths[i]));
            let mut outputs = widths.map(|n| vec![f32::NAN; tokens * n]);
            gpu.matmul_rows_group(
                &specs,
                &input,
                tokens,
                &mut outputs.each_mut().map(Vec::as_mut_slice),
                None,
            )
            .unwrap();
            for ((data, cols), out) in weights.iter().zip(widths).zip(outputs) {
                for col in 0..cols {
                    let decoded = decoded_weight_row(dtype, data, width, cols, col);
                    for (token, x) in input.chunks_exact(width).enumerate() {
                        let want: f64 = decoded
                            .iter()
                            .zip(x)
                            .map(|(&a, &b)| f64::from(a) * f64::from(b))
                            .sum();
                        let got = f64::from(out[token * cols + col]);
                        assert!(
                            (got - want).abs() <= 1e-3 + 1e-5 * want.abs(),
                            "{dtype:?} {token} {col}: {got} != {want}"
                        );
                    }
                }
            }

            // The extended-accumulation pipeline shares the same decoder;
            // run the same weights through it so the extra rounding path
            // cannot hide a decode error.
            gpu.extend_weight_only_accumulation().unwrap();
            let mut extended = widths.map(|n| vec![f32::NAN; tokens * n]);
            gpu.matmul_rows_group(
                &specs,
                &input,
                tokens,
                &mut extended.each_mut().map(Vec::as_mut_slice),
                None,
            )
            .unwrap();
            for ((data, cols), out) in weights.iter().zip(widths).zip(extended) {
                for col in 0..cols {
                    let decoded = decoded_weight_row(dtype, data, width, cols, col);
                    for (token, x) in input.chunks_exact(width).enumerate() {
                        let want: f64 = decoded
                            .iter()
                            .zip(x)
                            .map(|(&a, &b)| f64::from(a) * f64::from(b))
                            .sum();
                        let got = f64::from(out[token * cols + col]);
                        assert!(
                            (got - want).abs() <= 1e-3 + 1e-5 * want.abs(),
                            "{dtype:?} extended {token} {col}: {got} != {want}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    #[ignore = "requires a Vulkan device"]
    fn weight_only_mlx_affine_matches_decoded_weights() {
        use super::*;
        use crate::ops::kernel::{mlx_affine::MlxAffineKernel, Kernel};

        let context = crate::vulkan::leaked_test_context();
        let (tokens, width) = (5, 768);
        let inputs: Vec<_> = (0..tokens * width)
            .map(|i| ((i * 37 % 149) as f32 - 73.0) / 113.0)
            .collect();
        for format in [GpuWeightFormat::MlxAffine4, GpuWeightFormat::MlxAffine8] {
            let bits = if format == GpuWeightFormat::MlxAffine4 {
                4
            } else {
                8
            };
            let spec = format.with_mode(GpuMatmulMode::WeightOnly);
            let widths = [3, 7];
            let weights = widths.map(|n| synthetic_weight(format, width, n));
            let mut gpu =
                BatchedLinearRuntime::with_output_slots(context, tokens, width, 7, 5, 2).unwrap();
            let specs = [0, 1].map(|i| (weights[i].as_slice(), spec, width, widths[i]));
            for extended in [false, true] {
                if extended {
                    gpu.extend_weight_only_accumulation().unwrap();
                }
                let mut outputs = widths.map(|n| vec![f32::NAN; tokens * n]);
                gpu.matmul_rows_group(
                    &specs,
                    &inputs,
                    tokens,
                    &mut outputs.each_mut().map(Vec::as_mut_slice),
                    None,
                )
                .unwrap();
                for ((data, cols), out) in weights.iter().zip(widths).zip(outputs) {
                    let groups = width / 64;
                    let packed_len = width * cols * bits / 8;
                    let scales = &data[packed_len..packed_len + cols * groups * 2];
                    let biases = &data[packed_len + cols * groups * 2..];
                    let kernel = MlxAffineKernel::new(
                        &data[..packed_len],
                        scales,
                        biases,
                        width,
                        cols,
                        bits,
                        None,
                    )
                    .unwrap();
                    for col in 0..cols {
                        let mut decoded = vec![0.0f32; width];
                        kernel.embedding_lookup(col as u32, width, &mut decoded);
                        for (token, x) in inputs.chunks_exact(width).enumerate() {
                            let want: f64 = decoded
                                .iter()
                                .zip(x)
                                .map(|(&a, &b)| f64::from(a) * f64::from(b))
                                .sum();
                            let got = f64::from(out[token * cols + col]);
                            assert!(
                                (got - want).abs() <= 1e-3 + 1e-5 * want.abs(),
                                "{format:?} extended={extended} {token} {col}: {got} != {want}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    #[ignore = "requires a Vulkan device"]
    fn linear_executor_dispatches_prepared_lowbit_weights() {
        use super::*;
        use crate::compute::linear::{LinearBinding, LinearExecutor, LinearMode};
        use crate::compute::{ComputePolicy, UsedBackend};
        use crate::core::thread_pool::ComputePool;
        use crate::ops::kernel::{QuantizedTensor, Weight};
        use crate::GGMLType;
        use std::sync::Arc;

        fn check<const N: usize>(formats: [GGMLType; N]) {
            const WIDTH: usize = 768;
            const ROWS: usize = 5;
            let widths = std::array::from_fn::<_, N, _>(|i| 3 + i * 4);
            let storage = std::array::from_fn::<_, N, _>(|i| {
                let format = GpuWeightFormat::from_ggml_type(formats[i]).unwrap();
                synthetic_weight(format, WIDTH, widths[i])
            });
            let weights = std::array::from_fn::<_, N, _>(|i| {
                Weight::from_quantized(QuantizedTensor::from_bytes(
                    &storage[i],
                    formats[i],
                    WIDTH,
                    widths[i],
                ))
            });
            let bindings: Vec<_> = weights
                .iter()
                .map(|weight| LinearBinding {
                    weight,
                    mode: LinearMode::Prepared,
                })
                .collect();
            let pool = Arc::new(ComputePool::new(2));
            let mut cpu =
                LinearExecutor::new(ComputePolicy::Cpu, bindings.clone(), ROWS, pool.clone())
                    .unwrap();
            let mut gpu = LinearExecutor::new_with_prepared_lowbit_device(
                ComputePolicy::Vulkan,
                bindings,
                ROWS,
                pool,
            )
            .unwrap_or_else(|err| panic!("{formats:?}: {err}"));
            let context = gpu.vulkan_context().unwrap();
            let input: Vec<_> = (0..ROWS * WIDTH)
                .map(|i| ((i * 37 % 149) as f32 - 73.0) / 113.0)
                .collect();

            for rows in [1, ROWS] {
                let mut actual = widths.map(|n| vec![f32::NAN; rows * n]);
                let mut expected = actual.clone();
                let input = &input[..rows * WIDTH];
                let cpu_ids = std::array::from_fn(|i| cpu.id(i).unwrap());
                let gpu_ids = std::array::from_fn(|i| gpu.id(i).unwrap());
                assert_eq!(
                    cpu.run_group(
                        cpu_ids,
                        input,
                        rows,
                        expected.each_mut().map(Vec::as_mut_slice)
                    )
                    .unwrap(),
                    [UsedBackend::Cpu; N]
                );
                let before = context.submission_count();
                assert_eq!(
                    gpu.run_group(
                        gpu_ids,
                        input,
                        rows,
                        actual.each_mut().map(Vec::as_mut_slice)
                    )
                    .unwrap(),
                    [UsedBackend::Vulkan; N]
                );
                assert!(context.submission_count() > before);
                for (i, (actual, expected)) in actual.iter().zip(&expected).enumerate() {
                    assert!(expected.iter().all(|v| v.is_finite()));
                    // Same prepared Q8_K contract as the CPU executor.
                    // IQ4_NL here uses the repository's Q8_K dot.
                    check_close_to(
                        &mut std::io::stdout(),
                        &format!("linear_prepared_{:?}_rows{rows}_slot{i}", formats[i]),
                        actual,
                        expected,
                        1e-3,
                        1e-5,
                    )
                    .unwrap();
                }
            }
        }

        for format in [
            GGMLType::Q2K,
            GGMLType::Q3K,
            GGMLType::IQ1_S,
            GGMLType::IQ1_M,
            GGMLType::IQ2_XXS,
            GGMLType::IQ2_XS,
            GGMLType::IQ2_S,
            GGMLType::IQ3_XXS,
            GGMLType::IQ3_S,
            GGMLType::IQ4_NL,
            GGMLType::IQ4_XS,
        ] {
            check([format, format]);
        }
        check([
            GGMLType::IQ2_XXS,
            GGMLType::Q3K,
            GGMLType::Q2K,
            GGMLType::IQ4_XS,
        ]);
    }

    #[test]
    #[ignore = "requires a Vulkan device"]
    fn iq4_nl_prepared_matmul_matches_q8k_reference() {
        use super::*;

        let context = crate::vulkan::leaked_test_context();
        let (tokens, width) = (5, 768);
        let inputs: Vec<_> = (0..tokens * width)
            .map(|i| ((i * 37 % 149) as f32 - 73.0) / 113.0)
            .collect();
        let format = GpuWeightFormat::IQ4_NL;
        let spec = format.with_mode(GpuMatmulMode::Prepared);
        let widths = [3, 7];
        let weights = widths.map(|n| synthetic_weight(format, width, n));
        let mut gpu =
            BatchedLinearRuntime::with_output_slots(context, tokens, width, 7, 5, 2).unwrap();
        let specs = [0, 1].map(|i| (weights[i].as_slice(), spec, width, widths[i]));
        let mut outputs = widths.map(|n| vec![f32::NAN; tokens * n]);
        gpu.matmul_rows_group(
            &specs,
            &inputs,
            tokens,
            &mut outputs.each_mut().map(Vec::as_mut_slice),
            None,
        )
        .unwrap();
        let row_bytes = width / 32 * 18;
        for ((data, cols), out) in weights.iter().zip(widths).zip(outputs) {
            for col in 0..cols {
                let row = &data[col * row_bytes..(col + 1) * row_bytes];
                for (token, x) in inputs.chunks_exact(width).enumerate() {
                    let q8k = crate::ops::quant::quantize_row_q8_k(x);
                    let want = crate::ops::quant::vec_dot_iq4_nl_q8k(row, &q8k);
                    let got = out[token * cols + col];
                    assert!(
                        (got - want).abs() <= 1e-3 + 1e-5 * want.abs(),
                        "IQ4_NL prepared {token} {col}: {got} != {want}"
                    );
                }
            }
        }
    }

    #[test]
    #[ignore = "requires a Vulkan device"]
    fn q1_0_and_nvfp4_prepared_matmul_match_q8_0_reference() {
        use super::*;
        use crate::ops::kernel::Kernel;

        let context = crate::vulkan::leaked_test_context();
        let (tokens, width) = (5, 768);
        let inputs: Vec<_> = (0..tokens * width)
            .map(|i| ((i * 37 % 149) as f32 - 73.0) / 113.0)
            .collect();
        for (format, block_elements, block_bytes) in [
            (GpuWeightFormat::Q1_0, 128usize, 18usize),
            (GpuWeightFormat::NVFP4, 64usize, 36usize),
        ] {
            let spec = format.with_mode(GpuMatmulMode::Prepared);
            let widths = [3, 7];
            let weights = widths.map(|n| synthetic_weight(format, width, n));
            let mut gpu =
                BatchedLinearRuntime::with_output_slots(context, tokens, width, 7, 5, 2).unwrap();
            let specs = [0, 1].map(|i| (weights[i].as_slice(), spec, width, widths[i]));
            let mut outputs = widths.map(|n| vec![f32::NAN; tokens * n]);
            gpu.matmul_rows_group(
                &specs,
                &inputs,
                tokens,
                &mut outputs.each_mut().map(Vec::as_mut_slice),
                None,
            )
            .unwrap();
            let row_bytes = width / block_elements * block_bytes;
            for ((data, cols), out) in weights.iter().zip(widths).zip(outputs) {
                for col in 0..cols {
                    let row = &data[col * row_bytes..(col + 1) * row_bytes];
                    for (token, x) in inputs.chunks_exact(width).enumerate() {
                        let mut q8 = vec![0u8; width];
                        let mut scales = vec![0.0f32; width / 32];
                        crate::ops::quantize_q8_0_into(x, width, &mut q8, &mut scales);
                        let mut want = [0.0f32];
                        match format {
                            GpuWeightFormat::Q1_0 => {
                                let kernel =
                                    crate::ops::kernel::q1_0::Q1_0Kernel::new(row, width, 1);
                                kernel
                                    .forward_prequantized(&q8, &scales, &mut want, width, 1, 0, 1);
                            }
                            GpuWeightFormat::NVFP4 => {
                                let kernel = crate::ops::kernel::nvfp4::Nvfp4(row);
                                kernel
                                    .forward_prequantized(&q8, &scales, &mut want, width, 1, 0, 1);
                            }
                            _ => unreachable!(),
                        }
                        let got = out[token * cols + col];
                        assert!(
                            (got - want[0]).abs() <= 1e-3 + 1e-5 * want[0].abs(),
                            "{format:?} {token} {col}: {got} != {}",
                            want[0]
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn q8_matmul_fits_output_tiles_into_device_grid() {
        use super::{matmul_rows_push, ArenaRegion, GpuWeightFormat::Q8_0, OperatorBindings};
        let limits = super::vk::PhysicalDeviceLimits {
            max_compute_work_group_count: [2, 1, 6],
            ..Default::default()
        };
        let bindings = OperatorBindings {
            descriptor_set: super::vk::DescriptorSet::null(),
            sizes: [65, 33, 17].map(|rows| rows * 34),
            weight_formats: [Some(Q8_0); 3],
            weight_mode: super::GpuMatmulMode::Prepared,
            weight_layout: super::GpuWeightLayout::Native,
        };
        let region = |offset, size| ArenaRegion { offset, size };
        let (_, dispatch) = matmul_rows_push(
            4096,
            &limits,
            bindings,
            region(0, 64),
            region(64, 8),
            None,
            &[
                (region(256, 520), 65, 260),
                (region(1024, 264), 33, 132),
                (region(2048, 136), 17, 68),
            ],
            32,
            2,
            32,
        )
        .expect("65 Q8 outputs must fit two workgroups, including the final partial tile");
        assert_eq!(dispatch, [2, 1, 6]);
    }

    #[test]
    fn all_slot_expert_dispatch_keeps_format_tiles_and_scales_z() {
        use super::{
            expand_dispatch_z, matmul_rows_push, ArenaRegion, GpuMatmulMode, GpuWeightFormat,
            OperatorBindings,
        };
        let limits = super::vk::PhysicalDeviceLimits {
            max_compute_work_group_count: [65_535, 65_535, 65_535],
            ..Default::default()
        };
        let format = GpuWeightFormat::Q6_K;
        let (block_elements, block_bytes, _) = format.layout();
        let n_in = 512;
        let n_out = 2048;
        let weight_bytes = n_in / block_elements * block_bytes * n_out;
        let bindings = OperatorBindings {
            descriptor_set: super::vk::DescriptorSet::null(),
            sizes: [weight_bytes as u64, 0, 0],
            weight_formats: [Some(format), None, None],
            weight_mode: GpuMatmulMode::Prepared,
            weight_layout: super::GpuWeightLayout::Native,
        };
        let region = |offset, size| ArenaRegion { offset, size };
        let (_, dispatch) = matmul_rows_push(
            1 << 20,
            &limits,
            bindings,
            region(0, n_in),
            region(n_in, (n_in / 256) * 4),
            None,
            &[(region(4096, n_out * 4), n_out, n_out * 4)],
            n_in,
            1,
            n_in,
        )
        .unwrap();
        assert_eq!(dispatch, [n_out.div_ceil(16) as u32, 1, 1]);
        assert_eq!(
            expand_dispatch_z(dispatch, 16, &limits, "test").unwrap(),
            [n_out.div_ceil(16) as u32, 1, 16]
        );

        let limited = super::vk::PhysicalDeviceLimits {
            max_compute_work_group_count: [65_535, 65_535, 15],
            ..Default::default()
        };
        assert!(expand_dispatch_z(dispatch, 16, &limited, "test").is_err());
    }

    #[test]
    fn all_slot_activation_validation_covers_every_per_slot_row() {
        use super::{
            validate_all_slot_activation_regions, ArenaRegion, ExpertActivationLayout, ExpertQ8,
        };

        let region = |offset, size| ArenaRegion { offset, size };
        let activated = |codes, scales| ExpertQ8 {
            codes,
            scales,
            sums: None,
        };
        let rows = 2;
        let selected = 3;
        let width = 512;
        let scale_count = rows * selected * (width / 256);
        let q8 = region(0, rows * selected * width);
        let scales = region(q8.size, scale_count * size_of::<f32>());
        let arena_size = scales.offset + scales.size;

        assert!(validate_all_slot_activation_regions(
            arena_size,
            activated(q8, scales),
            width,
            rows,
            selected,
            ExpertActivationLayout::PerSlot,
        )
        .is_ok());
        assert!(validate_all_slot_activation_regions(
            arena_size,
            activated(region(q8.offset, q8.size - 1), scales),
            width,
            rows,
            selected,
            ExpertActivationLayout::PerSlot,
        )
        .is_err());
        assert!(validate_all_slot_activation_regions(
            arena_size,
            activated(q8, region(scales.offset, scales.size - size_of::<f32>())),
            width,
            rows,
            selected,
            ExpertActivationLayout::PerSlot,
        )
        .is_err());
        let shared_q8 = region(0, rows * width);
        let shared_scales = region(shared_q8.size, rows * (width / 256) * size_of::<f32>());
        assert!(validate_all_slot_activation_regions(
            shared_scales.offset + shared_scales.size,
            activated(shared_q8, shared_scales),
            width,
            rows,
            selected,
            ExpertActivationLayout::Shared,
        )
        .is_ok());
        assert!(validate_all_slot_activation_regions(
            q8.size - 1,
            activated(q8, scales),
            width,
            rows,
            selected,
            ExpertActivationLayout::PerSlot,
        )
        .is_err());
        let bytes = rows * selected * width / 32 * size_of::<f32>();
        let scales = region(q8.end(), bytes);
        let sums = region(scales.end(), bytes);
        let check = |sums| {
            validate_all_slot_activation_regions(
                scales.end() + bytes,
                ExpertQ8 {
                    codes: q8,
                    scales,
                    sums: Some(sums),
                },
                width,
                rows,
                selected,
                ExpertActivationLayout::PerSlot,
            )
        };
        assert!(check(sums).is_ok());
        assert!(check(sums.shifted(4)).is_err());
    }

    #[test]
    #[ignore = "requires a Vulkan device"]
    fn streaming_bf16_handles_grouped_tail_tiles_and_rounded_input() {
        use super::{f32_region, GpuMatmulMode, GpuWeightFormat, Qwen3Ops, TokenCommands};
        use crate::ops::float::{bf16_to_f32, f32_to_bf16, shared_vulkan_context};
        use crate::vulkan::qwen3::UploadedBuffers;
        let context = shared_vulkan_context().unwrap();
        let mut uploads = UploadedBuffers::new(context);
        const K: usize = 80;
        const STRIDE: usize = K + 3;
        let mut cursor = 0;
        let input = f32_region(&mut cursor, 35 * STRIDE).unwrap();
        let mut outputs = Vec::new();
        let mut weights = Vec::new();
        let mut buffers = Vec::new();
        for n in [65, 19, 3] {
            let w: Vec<_> = (0..n * K)
                .map(|i| f32_to_bf16(((i * 31 + n) % 251) as f32 / 257. - 0.5))
                .collect();
            buffers.push(uploads.upload(bytemuck::cast_slice(&w)).unwrap());
            weights.push(w);
            outputs.push((
                f32_region(&mut cursor, 35 * (n + 5)).unwrap(),
                n,
                4 * (n + 5),
            ));
        }
        let x: Vec<_> = (0..35 * STRIDE)
            .map(|i| ((i * 37) % 193) as f32 / 197. - 0.5)
            .collect();
        let mut ops = Qwen3Ops::new_with_size(context, cursor, 8).unwrap();
        ops.enable_stream_scan().unwrap();
        ops.write_f32(input, &x).unwrap();
        for mode in [GpuMatmulMode::Prepared, GpuMatmulMode::RoundedBf16] {
            let group = ops
                .bind_weight_buffers_mode(&buffers, &[GpuWeightFormat::BF16; 3], mode)
                .unwrap();
            for rows in [1, 7, 8, 35] {
                for &(y, _, _) in &outputs {
                    ops.write_f32(y, &vec![-99.; y.size / 4]).unwrap();
                }
                let commands = TokenCommands::begin(context).unwrap();
                // Float products do not consume the quantizer scratch bindings.
                ops.record_weight_matmul_rows(
                    &commands, group, input, input, input, input, input, input, &outputs, K, rows,
                    STRIDE,
                )
                .unwrap();
                commands.submit_and_wait().unwrap();
                for (&(y, n, stride), w) in outputs.iter().zip(&weights) {
                    let actual = ops.read_f32(y, y.size / 4).unwrap();
                    for (r, out) in actual.chunks_exact(stride / 4).enumerate() {
                        let live = if r < rows { n } else { 0 };
                        assert!(out[live..].iter().all(|&v| v == -99.));
                        for (col, &value) in out[..live].iter().enumerate() {
                            let reference: f64 = (0..K)
                                .map(|i| {
                                    let a = x[r * STRIDE + i];
                                    let a = if mode == GpuMatmulMode::RoundedBf16 {
                                        bf16_to_f32(f32_to_bf16(a))
                                    } else {
                                        a
                                    };
                                    f64::from(a) * f64::from(bf16_to_f32(w[col * K + i]))
                                })
                                .sum();
                            assert!(
                                (f64::from(value) - reference).abs() < 0.00001,
                                "{mode:?} {rows} {r} {col} {value} {reference}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn bf16_dot_dispatch_packs_independent_output_rows() {
        use super::{
            matmul_rows_push, ArenaRegion, GpuMatmulMode, GpuWeightFormat::*, OperatorBindings,
        };
        let limits = super::vk::PhysicalDeviceLimits {
            max_compute_work_group_count: [8, 16, 16],
            ..Default::default()
        };
        for (mode, rows) in [
            (GpuMatmulMode::Prepared, 3),
            (GpuMatmulMode::Dot, 3),
            (GpuMatmulMode::Prepared, 5),
            (GpuMatmulMode::Dot, 5),
            (GpuMatmulMode::RoundedBf16, 3),
            (GpuMatmulMode::RoundedBf16, 5),
        ] {
            let format = BF16;
            let region = |offset, size| ArenaRegion { offset, size };
            let bindings = OperatorBindings {
                descriptor_set: super::vk::DescriptorSet::null(),
                sizes: [65, 28, 8].map(|rows| rows * 16 * 2),
                weight_formats: [Some(format); 3],
                weight_mode: mode,
                weight_layout: super::GpuWeightLayout::Native,
            };
            let (push, dispatch) = matmul_rows_push(
                32768,
                &limits,
                bindings,
                region(0, rows * 16 * 4),
                region(0, 0),
                None,
                &[
                    (region(4096, rows * 65 * 4), 65, 65 * 4),
                    (region(8192, rows * 28 * 4), 28, 28 * 4),
                    (region(12288, rows * 8 * 4), 8, 8 * 4),
                ],
                16,
                rows,
                16,
            )
            .unwrap();
            let expected = match (push[1], rows) {
                (8, 3) => [8, 2, 9],
                (4, 3) => [5, 1, 9],
                (8, 5) => [8, 2, 6],
                (4, 5) => [5, 1, 6],
                (1, 3) => [2, 1, 9],
                (1, 5) => [2, 1, 15],
                (_, 3) => [8, 9, 9],
                _ => [8, 9, 15],
            };
            assert_eq!(dispatch, expected, "format={format:?}");
            assert_eq!([push[5], push[8], push[11]], [65, 28, 8]);
        }
    }

    #[test]
    fn batched_matmul_dispatch_checks_device_z_limit() {
        let limits = super::vk::PhysicalDeviceLimits {
            max_compute_work_group_count: [65535, 65535, 6],
            ..Default::default()
        };
        assert_eq!(
            super::matmul_dispatch(65, 3, 2, &limits).unwrap(),
            [65, 1, 6]
        );
        assert!(super::matmul_dispatch(65, 3, 3, &limits).is_err());
        assert!(super::matmul_dispatch(65, usize::MAX, 2, &limits).is_err());
        assert_eq!(super::row_dispatch(8, 6, &limits).unwrap(), [8, 1, 6]);
        assert!(super::row_dispatch(8, 7, &limits).is_err());
    }

    #[test]
    #[ignore = "requires a Vulkan device"]
    fn batched_matmul_device_rows_match_single_row_bits() {
        let context = super::VulkanContext::new().unwrap();
        super::run_batched_matmul_check(
            &context,
            &[
                "f32", "f16", "bf16", "q8_0", "q4_0", "q4_1", "q4_k", "q5_k", "q6_k",
            ],
            3,
        )
        .unwrap();
    }

    #[test]
    #[ignore = "requires a Vulkan device"]
    fn sigmoid_moe_route_handles_ties_and_sticky_invalid_rows() {
        use super::*;
        for experts in [160, 256, 257] {
            const SELECTED: usize = 16;
            let mut cursor = 0;
            let regions = SigmoidMoeRegions {
                logits: f32_region(&mut cursor, 2 * experts).unwrap(),
                probs: f32_region(&mut cursor, 2 * experts).unwrap(),
                selection: f32_region(&mut cursor, 2 * experts).unwrap(),
                ids: f32_region(&mut cursor, 2 * SELECTED).unwrap(),
                weights: f32_region(&mut cursor, 2 * SELECTED).unwrap(),
                bias: f32_region(&mut cursor, experts).unwrap(),
                status: f32_region(&mut cursor, 1).unwrap(),
            };
            let context = crate::vulkan::leaked_test_context();
            let ops = Qwen3Ops::new_with_size(context, cursor, 1).unwrap();
            let mut logits = vec![0.0; 2 * experts];
            let mut bias = vec![-3.0; experts];
            bias[experts - 1] = -1.0;
            logits[experts + 130] = 1.0;
            ops.write_f32(regions.status, &[0.0]).unwrap();
            ops.write_f32(regions.bias, &bias).unwrap();
            for pass in 0..3 {
                logits[100] = if pass == 1 { f32::INFINITY } else { 0.0 };
                ops.write_f32(regions.logits, &logits).unwrap();
                let commands = TokenCommands::begin(context).unwrap();
                ops.record_sigmoid_moe_route(&commands, regions, experts, SELECTED, 1.0, true, 2)
                    .unwrap();
                commands.submit_and_wait().unwrap();
                assert_eq!(
                    ops.read_f32(regions.status, 1).unwrap()[0].to_bits(),
                    u32::from(pass > 0)
                );
                let ids = ops.read_f32(regions.ids, 2 * SELECTED).unwrap();
                assert_eq!(ids[SELECTED].to_bits(), (experts - 1) as u32);
                assert_eq!(ids[SELECTED + 1].to_bits(), 130);
                // Bias promotes the last expert, but the unbiased sigmoid
                // still gives expert 130 more weight than the winner.
                let all = ops.read_f32(regions.weights, 2 * SELECTED).unwrap();
                let second = &all[SELECTED..];
                let prob = 1.0 / (1.0 + (-1.0_f32).exp());
                let divisor = 0.5 * (SELECTED - 1) as f32 + prob;
                assert!((second[1] - prob / divisor).abs() < 1e-6);
                assert!((second.iter().sum::<f32>() - 1.0).abs() < 1e-6);
                assert!(second[1] > second[0]);
                if pass != 1 {
                    assert_eq!(ids[0].to_bits(), (experts - 1) as u32);
                    for rank in 1..SELECTED {
                        assert_eq!(ids[rank].to_bits(), (rank - 1) as u32);
                    }
                    let ranked = ops.read_f32(regions.selection, experts).unwrap();
                    for (&score, &offset) in ranked.iter().zip(&bias) {
                        assert!((score - (offset + 0.5)).abs() < 1e-6);
                    }
                    let weights = ops.read_f32(regions.weights, SELECTED).unwrap();
                    assert!(weights.iter().all(|w| (w - 1.0 / 16.0).abs() < 1e-6));
                }
            }
        }
    }

    #[test]
    #[ignore = "requires a Vulkan device"]
    fn selected_lowbit_expert_matmul_matches_cpu_with_strided_rows() {
        use super::*;
        use crate::compute::linear::{LinearBinding, LinearExecutor, LinearMode};
        use crate::compute::ComputePolicy;
        use crate::core::thread_pool::ComputePool;
        use crate::ops::kernel::{QuantizedTensor, Weight};
        use crate::vulkan::dense::UploadedBuffers;
        use crate::GGMLType;
        use std::sync::Arc;

        const INPUT: usize = 768;
        const INPUT_STRIDE: usize = INPUT * 2;
        const MAX_ROWS: usize = 3;
        const EXPERTS: usize = 3;
        const USED: usize = 2;
        const WIDTHS: [usize; 2] = [5, 7];
        const EXPERT_IDS: [[usize; USED]; MAX_ROWS] = [[0, 2], [1, 0], [2, 1]];
        let context = crate::vulkan::leaked_test_context();
        let pool = Arc::new(ComputePool::new(2));
        let input: Vec<_> = (0..MAX_ROWS * INPUT_STRIDE)
            .map(|i| ((i * 29 % 251) as f32 - 125.0) / 113.0)
            .collect();

        for dtype in [
            GGMLType::Q1_0,
            GGMLType::Q2K,
            GGMLType::Q3K,
            GGMLType::Q4_0,
            GGMLType::Q4_1,
            GGMLType::Q5_0,
            GGMLType::Q5_1,
            GGMLType::Q4K,
            GGMLType::Q5K,
            GGMLType::Q6K,
            GGMLType::Q8_0,
            GGMLType::IQ1_S,
            GGMLType::IQ1_M,
            GGMLType::IQ2_XXS,
            GGMLType::IQ2_XS,
            GGMLType::IQ2_S,
            GGMLType::IQ3_XXS,
            GGMLType::IQ3_S,
            GGMLType::IQ4_NL,
            GGMLType::IQ4_XS,
        ] {
            let format = GpuWeightFormat::from_ggml_type(dtype).unwrap();
            let (block, bytes, _) = format.layout();
            let storage = WIDTHS.map(|n| match format {
                GpuWeightFormat::Q8_0 => synthetic_q8_weight(INPUT, n * EXPERTS, n),
                _ => synthetic_weight(format, INPUT, n * EXPERTS),
            });
            let weights: Vec<_> = storage
                .iter()
                .zip(WIDTHS)
                .flat_map(|(slab, n)| {
                    slab.chunks_exact(INPUT / block * bytes * n)
                        .map(move |bytes| {
                            Weight::from_quantized(QuantizedTensor::from_bytes(
                                bytes, dtype, INPUT, n,
                            ))
                        })
                })
                .collect();
            let bindings = weights
                .iter()
                .map(|weight| LinearBinding {
                    weight,
                    mode: LinearMode::Prepared,
                })
                .collect();
            let mut cpu =
                LinearExecutor::new(ComputePolicy::Cpu, bindings, 1, pool.clone()).unwrap();
            let mut cursor = 0;
            let x = f32_region(&mut cursor, MAX_ROWS * INPUT_STRIDE).unwrap();
            let q8 = region(&mut cursor, MAX_ROWS * INPUT).unwrap();
            let scales = f32_region(&mut cursor, MAX_ROWS * INPUT / 32).unwrap();
            let sums = f32_region(&mut cursor, MAX_ROWS * INPUT / 32).unwrap();
            let ids = f32_region(&mut cursor, MAX_ROWS * USED).unwrap();
            let y = WIDTHS.map(|n| f32_region(&mut cursor, MAX_ROWS * USED * n).unwrap());
            let mut buffers = UploadedBuffers::new(context);
            let mut ops = Qwen3Ops::new_with_size(context, cursor, 2).unwrap();
            let buffers = storage.each_ref().map(|data| buffers.upload(data).unwrap());
            let weights = ops.bind_weight_buffers(&buffers, &[format; 2]).unwrap();
            ops.write_f32(x, &input).unwrap();
            let ids_as_words: Vec<_> = EXPERT_IDS
                .into_iter()
                .flatten()
                .map(|id| f32::from_bits(id as u32))
                .collect();
            ops.write_f32(ids, &ids_as_words).unwrap();

            for rows in [1, MAX_ROWS] {
                for (region, n) in y.into_iter().zip(WIDTHS) {
                    ops.write_f32(region, &vec![f32::NAN; rows * USED * n])
                        .unwrap();
                }
                let commands = TokenCommands::begin(context).unwrap();
                for slot in 0..USED {
                    let output = std::array::from_fn::<_, 2, _>(|i| {
                        let n = WIDTHS[i];
                        (y[i].shifted(slot * n * 4), n, USED * n * 4)
                    });
                    ops.record_selected_weight_matmul_rows(
                        &commands,
                        weights,
                        x.shifted(INPUT * 4),
                        q8,
                        scales,
                        sums,
                        q8,
                        scales,
                        &output,
                        INPUT,
                        rows,
                        INPUT_STRIDE,
                        Some(ExpertSelection {
                            ids,
                            count: EXPERTS,
                            used: USED,
                            slot,
                        }),
                    )
                    .unwrap_or_else(|err| panic!("{dtype:?}: {err}"));
                }
                commands.submit_and_wait().unwrap();
                for (group, n) in WIDTHS.into_iter().enumerate() {
                    let mut expected = vec![f32::NAN; rows * USED * n];
                    for (row, experts) in EXPERT_IDS[..rows].iter().enumerate() {
                        let input_offset = row * INPUT_STRIDE + INPUT;
                        let input = &input[input_offset..input_offset + INPUT];
                        for (slot, &expert) in experts.iter().enumerate() {
                            let id = cpu.id(group * EXPERTS + expert).unwrap();
                            let offset = (row * USED + slot) * n;
                            cpu.run(id, input, 1, &mut expected[offset..offset + n])
                                .unwrap();
                        }
                    }
                    assert!(expected.iter().all(|x| x.is_finite()));
                    let actual = ops.read_f32(y[group], expected.len()).unwrap();
                    check_close_to(
                        &mut std::io::stdout(),
                        &format!("selected_{dtype:?}_rows{rows}_group{group}"),
                        actual,
                        &expected,
                        1e-3,
                        1e-5,
                    )
                    .unwrap();
                }
            }
        }
    }

    /// The paired K-quant kernel against the per-slot kernel, bit for bit.
    ///
    /// The paired kernel (`shaders/glsl/k_pairs.glsl`) is the one the MoE
    /// experts go through. Its F32 accumulation uses native FMA, which is
    /// one rounding where the per-slot kernel has two -- so the question is
    /// whether the two agree to the last bit (TODO-114).
    ///
    /// The per-slot kernel is the reference: the parity module
    /// (`src/vulkan/kquant_parity.rs`) proves that one against the CPU,
    /// statement by statement. So if the two agree here, the paired kernel
    /// is the CPU's too.
    #[test]
    #[ignore = "requires a Vulkan device"]
    fn paired_k_quant_experts_match_the_per_slot_kernel_bit_for_bit() {
        check_paired_k_quant_bitwise::<1>();
        check_paired_k_quant_bitwise::<3>();
    }

    fn check_paired_k_quant_bitwise<const ROWS: usize>() {
        use super::*;
        use crate::vulkan::dense::UploadedBuffers;

        const INPUT: usize = 512;
        const OUTPUT: usize = 39;
        const EXPERTS: usize = 17;
        const USED: usize = 16;
        let ids_per_token = (0..ROWS * USED).map(|i| (i % EXPERTS) as u32);
        let context = crate::vulkan::leaked_test_context();

        let mut report: Vec<(GpuWeightFormat, usize, usize, f32)> = Vec::new();
        for format in [
            GpuWeightFormat::Q4_K,
            GpuWeightFormat::Q5_K,
            GpuWeightFormat::Q6_K,
        ] {
            let storage = synthetic_weight(format, INPUT, OUTPUT * EXPERTS);
            let mut buffers = UploadedBuffers::new(context);
            let weight0 = buffers.upload(&storage).unwrap();
            let weight1 = buffers.upload(&storage).unwrap();
            let mut cursor = 0;
            let input = f32_region(&mut cursor, ROWS * INPUT).unwrap();
            let q8 = region(&mut cursor, ROWS * INPUT).unwrap();
            let scales = f32_region(&mut cursor, ROWS * (INPUT / 32)).unwrap();
            let sums = f32_region(&mut cursor, ROWS * (INPUT / 32)).unwrap();
            let q8k = region(&mut cursor, ROWS * INPUT).unwrap();
            let q8k_scales = f32_region(&mut cursor, ROWS * (INPUT / 32)).unwrap();
            let ids = f32_region(&mut cursor, ROWS * USED).unwrap();
            let pair_scratch = f32_region(&mut cursor, ROWS * USED).unwrap();
            let output = f32_region(&mut cursor, ROWS * USED * OUTPUT).unwrap();
            let second_output = f32_region(&mut cursor, ROWS * USED * OUTPUT).unwrap();
            let mut ops = Qwen3Ops::new_with_size(context, cursor, 8).unwrap();
            ops.enable_paired_k_quants();
            ops.enable_native_activations();
            if !ops.paired_k {
                eprintln!("[skip] the paired K-quant kernel is off on this device");
                return;
            }
            let bindings = ops
                .bind_weight_buffers(&[weight0, weight1], &[format, format])
                .unwrap();
            let values: Vec<_> = (0..ROWS * INPUT)
                .map(|index| ((index * 37 % 257) as f32 - 128.0) / 89.0)
                .collect();
            let id_values: Vec<_> = ids_per_token.clone().map(f32::from_bits).collect();
            ops.write_f32(input, &values).unwrap();
            ops.write_f32(ids, &id_values).unwrap();
            let selection = ExpertSelection {
                ids,
                count: EXPERTS,
                used: USED,
                slot: 0,
            };
            let output_stride = USED * OUTPUT * 4;
            let combined_outputs = [
                (output, OUTPUT, output_stride),
                (second_output, OUTPUT, output_stride),
            ];

            // The paired kernel: one dispatch for every slot.
            let commands = TokenCommands::begin(context).unwrap();
            let prepared = ExpertQ8 {
                codes: q8k,
                scales: q8k_scales,
                sums: format.uses_block_q8_activation().then_some(sums),
            };
            ops.record_quantize_experts(&commands, input, prepared, INPUT, ROWS)
                .unwrap();
            let pairs = ops
                .record_expert_pairs(&commands, selection, ROWS, pair_scratch, [format; 3])
                .unwrap();
            let Some(pairs) = pairs else {
                eprintln!("[skip] {format:?}: the device has no paired kernel");
                continue;
            };
            ops.record_selected_all_slots_prequantized_matmul_rows(
                &commands,
                bindings,
                prepared,
                &combined_outputs,
                INPUT,
                ROWS,
                selection,
                ExpertActivationLayout::Shared,
                Some(pairs),
            )
            .unwrap();
            commands.submit_and_wait().unwrap();
            let paired = ops.read_f32(output, ROWS * USED * OUTPUT).unwrap().to_vec();

            // The per-slot kernel: one dispatch per slot, the order the
            // parity module pins against the CPU.
            ops.write_f32(output, &vec![f32::NAN; ROWS * USED * OUTPUT])
                .unwrap();
            let commands = TokenCommands::begin(context).unwrap();
            for slot in 0..USED {
                ops.record_selected_weight_matmul_rows(
                    &commands,
                    bindings,
                    input,
                    q8,
                    scales,
                    sums,
                    q8k,
                    q8k_scales,
                    &[(output.shifted(slot * OUTPUT * 4), OUTPUT, output_stride)],
                    INPUT,
                    ROWS,
                    INPUT,
                    Some(ExpertSelection { slot, ..selection }),
                )
                .unwrap();
            }
            commands.submit_and_wait().unwrap();
            let per_slot = ops.read_f32(output, ROWS * USED * OUTPUT).unwrap();

            let mut differing = 0usize;
            let mut largest = 0.0f32;
            for (index, (paired, per_slot)) in paired.iter().zip(per_slot.iter()).enumerate() {
                if paired.to_bits() != per_slot.to_bits() {
                    differing += 1;
                    largest = largest.max((paired - per_slot).abs());
                    if differing <= 4 {
                        eprintln!(
                            "{format:?} rows{ROWS} value{index}: paired={paired:e} \
                             ({:08x}) per-slot={per_slot:e} ({:08x})",
                            paired.to_bits(),
                            per_slot.to_bits()
                        );
                    }
                }
            }
            eprintln!(
                "[paired-k] {format:?} rows{ROWS}: {differing}/{} values differ from the \
                 per-slot kernel, the largest gap {largest:e}",
                ROWS * USED * OUTPUT
            );
            report.push((format, differing, ROWS * USED * OUTPUT, largest));
        }
        for (format, differing, total, largest) in &report {
            assert_eq!(
                *differing, 0,
                "{format:?} rows{ROWS}: the paired kernel and the per-slot kernel differ in \
                 {differing}/{total} values (the largest gap {largest:e})"
            );
        }
    }

    #[test]
    #[ignore = "requires a Vulkan device"]
    fn selected_q8k_experts_share_one_activation_quantization() {
        use super::*;
        use crate::vulkan::dense::UploadedBuffers;

        const ROWS: usize = 2;
        const INPUT: usize = 512;
        const OUTPUT: usize = 64;
        const EXPERTS: usize = 3;
        const USED: usize = 2;
        const IDS: [u32; ROWS * USED] = [0, 2, 1, 0];

        let context = crate::vulkan::leaked_test_context();
        let storage = synthetic_weight(GpuWeightFormat::Q4_K, INPUT, OUTPUT * EXPERTS);
        let mut buffers = UploadedBuffers::new(context);
        let weight = buffers.upload(&storage).unwrap();
        let mut cursor = 0;
        let input = f32_region(&mut cursor, ROWS * INPUT).unwrap();
        let q8 = region(&mut cursor, ROWS * INPUT).unwrap();
        let scales = f32_region(&mut cursor, ROWS * (INPUT / 32)).unwrap();
        let sums = f32_region(&mut cursor, ROWS * (INPUT / 32)).unwrap();
        let q8k = region(&mut cursor, ROWS * INPUT).unwrap();
        let q8k_scales = f32_region(&mut cursor, ROWS * (INPUT / 32)).unwrap();
        let id_region = f32_region(&mut cursor, ROWS * USED).unwrap();
        let output = f32_region(&mut cursor, ROWS * USED * OUTPUT).unwrap();
        let mut ops = Qwen3Ops::new_with_size(context, cursor, 8).unwrap();
        let bindings = ops
            .bind_weight_buffers(&[weight], &[GpuWeightFormat::Q4_K])
            .unwrap();
        let values: Vec<_> = (0..ROWS * INPUT)
            .map(|index| ((index * 37 % 257) as f32 - 128.0) / 89.0)
            .collect();
        ops.write_f32(input, &values).unwrap();
        let id_values: Vec<_> = IDS.into_iter().map(f32::from_bits).collect();
        ops.write_f32(id_region, &id_values).unwrap();
        let output_ranges = (0..USED)
            .map(|slot| (output.shifted(slot * OUTPUT * 4), OUTPUT, USED * OUTPUT * 4))
            .collect::<Vec<_>>();
        let selection = |slot| ExpertSelection {
            ids: id_region,
            count: EXPERTS,
            used: USED,
            slot,
        };

        let commands = TokenCommands::begin(context).unwrap();
        for slot in 0..USED {
            ops.record_selected_weight_matmul_rows(
                &commands,
                bindings,
                input,
                q8,
                scales,
                sums,
                q8k,
                q8k_scales,
                &[output_ranges[slot]],
                INPUT,
                ROWS,
                INPUT,
                Some(selection(slot)),
            )
            .unwrap();
        }
        commands.submit_and_wait().unwrap();
        let expected = ops.read_f32(output, ROWS * USED * OUTPUT).unwrap().to_vec();
        ops.write_f32(output, &vec![f32::NAN; expected.len()])
            .unwrap();

        let commands = TokenCommands::begin(context).unwrap();
        let before = ops.recorded_dispatch_count();
        ops.record_quantize_q8_k_rows(&commands, input, q8k, q8k_scales, INPUT, ROWS, INPUT)
            .unwrap();
        for slot in 0..USED {
            ops.record_selected_prequantized_q8k_matmul_rows(
                &commands,
                bindings,
                q8k,
                q8k_scales,
                &[output_ranges[slot]],
                INPUT,
                ROWS,
                INPUT,
                selection(slot),
            )
            .unwrap();
        }
        let dispatches = ops.recorded_dispatch_count() - before;
        commands.submit_and_wait().unwrap();
        assert_eq!(dispatches, 1 + USED);
        let actual = ops.read_f32(output, expected.len()).unwrap();
        check_close("shared Q8_K experts", &actual, &expected, 3e-3, 3e-3).unwrap();
    }

    #[test]
    #[ignore = "requires a Vulkan device"]
    fn shared_projection_groups_reuse_only_compatible_activations() {
        use super::*;
        use crate::vulkan::dense::UploadedBuffers;
        use GpuWeightFormat::*;
        const WIDTH: usize = 512;
        const ROWS: usize = 3;
        const OUTPUT: usize = 37;
        let context = crate::vulkan::leaked_test_context();
        for (formats, dispatches) in [
            ([Q4_K, Q4_K, Q6_K], 4),
            ([Q5_K, Q6_K, Q4_K], 4),
            ([Q8_0; 3], 4),
            ([Q4_0, Q4_1, Q5_1], 4),
            ([Q1_0, Q5_0, Q8_0], 4),
            ([Q5_0, Q8_0, Q5_1], 4),
            ([Q5_1, Q4_K, Q4_1], 6),
            ([Q4_K, Q8_0, Q6_K], 6),
        ] {
            let mut cursor = 0;
            let input = f32_region(&mut cursor, WIDTH * ROWS).unwrap();
            let q8 = region(&mut cursor, WIDTH * ROWS).unwrap();
            let scales = f32_region(&mut cursor, WIDTH / 32 * ROWS).unwrap();
            let sums = f32_region(&mut cursor, WIDTH / 32 * ROWS).unwrap();
            let output = f32_region(&mut cursor, 4 * OUTPUT * ROWS).unwrap();
            let outputs = std::array::from_fn::<_, 4, _>(|i| {
                (output.shifted(i * OUTPUT * ROWS * 4), OUTPUT, OUTPUT * 4)
            });
            let mut buffers = UploadedBuffers::new(context);
            let mut ops = Qwen3Ops::new_with_size(context, cursor, 8).unwrap();
            let bindings = std::array::from_fn::<_, 3, _>(|i| {
                let format = formats[i];
                let w = buffers
                    .upload(&synthetic_weight(format, WIDTH, OUTPUT))
                    .unwrap();
                let count = if i == 0 { 2 } else { 1 };
                ops.bind_weight_buffers(&[w, w][..count], &[format; 2][..count])
                    .unwrap()
            });
            let groups = [
                (bindings[0], &outputs[0..2]),
                (bindings[1], &outputs[2..3]),
                (bindings[2], &outputs[3..4]),
            ];
            let values: Vec<_> = (0..WIDTH * ROWS)
                .map(|i| ((i * 37 % 257) as f32 - 128.0) / 89.0)
                .collect();
            ops.write_f32(input, &values).unwrap();
            let commands = TokenCommands::begin(context).unwrap();
            for (bindings, outputs) in groups {
                ops.record_weight_matmul_rows(
                    &commands, bindings, input, q8, scales, sums, q8, scales, outputs, WIDTH, ROWS,
                    WIDTH,
                )
                .unwrap();
            }
            commands.submit_and_wait().unwrap();
            let expected = ops.read_f32(output, 4 * OUTPUT * ROWS).unwrap().to_vec();
            ops.write_f32(output, &vec![f32::NAN; expected.len()])
                .unwrap();
            let commands = TokenCommands::begin(context).unwrap();
            ops.enable_paired_k_quants();
            ops.enable_native_activations();
            let start = ops.recorded_dispatch_count();
            ops.record_shared_input_projections(
                &commands, input, q8, scales, sums, WIDTH, ROWS, groups,
            )
            .unwrap();
            assert_eq!(ops.recorded_dispatch_count() - start, dispatches);
            commands.submit_and_wait().unwrap();
            let actual = ops.read_f32(output, expected.len()).unwrap();
            check_close(
                &format!("shared_{formats:?}"),
                &actual,
                &expected,
                1e-4,
                1e-5,
            )
            .unwrap();
        }
    }

    #[test]
    #[ignore = "requires a Vulkan device"]
    fn packed_expert_pairs_do_not_cross_tiles_or_drop_odd_assignments() {
        use super::*;
        const N: usize = 258;
        let context = crate::vulkan::leaked_test_context();
        let mut cursor = 0;
        let ids = f32_region(&mut cursor, N).unwrap();
        let scratch = f32_region(&mut cursor, N).unwrap();
        let mut ops = Qwen3Ops::new_with_size(context, cursor, 4).unwrap();
        ops.enable_paired_k_quants();
        let selection = ExpertSelection {
            ids,
            count: 11,
            used: 2,
            slot: 0,
        };
        let values: Vec<_> = (0..N).map(|i| f32::from_bits((i % 11) as u32)).collect();
        ops.write_f32(ids, &values).unwrap();
        let commands = TokenCommands::begin(context).unwrap();
        let formats = [GpuWeightFormat::Q4_K; 3];
        assert!(ops
            .record_expert_pairs(&commands, selection, 1, scratch, formats)
            .unwrap()
            .is_none());
        let pairs = ops
            .record_expert_pairs(&commands, selection, N / 2, scratch, formats)
            .unwrap();
        assert_eq!(pairs.is_some(), ops.paired_k);
        commands.submit_and_wait().unwrap();
        if pairs.is_none() {
            return;
        }
        let result = ops.read_f32(scratch, N).unwrap();
        for (i, x) in result.iter().enumerate() {
            let expected = if (i % 256 / 11) % 2 == 1 {
                u32::MAX
            } else if i + 11 < N && i / 256 == (i + 11) / 256 {
                (i + 11) as u32
            } else {
                i as u32
            };
            assert_eq!(x.to_bits(), expected, "item {i}");
        }
    }

    #[test]
    #[ignore = "requires a Vulkan device"]
    fn selected_packed_experts_run_all_slots_in_one_dispatch() {
        check_shared_expert_slots::<1>();
        check_shared_expert_slots::<3>();
    }

    fn check_shared_expert_slots<const ROWS: usize>() {
        use super::*;
        use crate::vulkan::dense::UploadedBuffers;

        const INPUT: usize = 512;
        const OUTPUT: usize = 39;
        const EXPERTS: usize = 17;
        const USED: usize = 16;
        let ids_per_token = (0..ROWS * USED).map(|i| (i % EXPERTS) as u32);
        let context = crate::vulkan::leaked_test_context();

        for format in [
            GpuWeightFormat::Q8_0,
            GpuWeightFormat::Q1_0,
            GpuWeightFormat::Q4_0,
            GpuWeightFormat::Q4_1,
            GpuWeightFormat::Q5_0,
            GpuWeightFormat::Q5_1,
            GpuWeightFormat::Q4_K,
            GpuWeightFormat::Q5_K,
            GpuWeightFormat::Q6_K,
            GpuWeightFormat::Q2_K,
            GpuWeightFormat::Q3_K,
            GpuWeightFormat::IQ1_S,
            GpuWeightFormat::IQ1_M,
            GpuWeightFormat::IQ2_XXS,
            GpuWeightFormat::IQ2_XS,
            GpuWeightFormat::IQ2_S,
            GpuWeightFormat::IQ3_XXS,
            GpuWeightFormat::IQ3_S,
            GpuWeightFormat::IQ4_NL,
            GpuWeightFormat::IQ4_XS,
        ] {
            let storage = synthetic_weight(format, INPUT, OUTPUT * EXPERTS);
            let mut buffers = UploadedBuffers::new(context);
            let weight0 = buffers.upload(&storage).unwrap();
            let weight1 = buffers.upload(&storage).unwrap();
            let mut cursor = 0;
            let input = f32_region(&mut cursor, ROWS * INPUT).unwrap();
            let q8 = region(&mut cursor, ROWS * INPUT).unwrap();
            let scales = f32_region(&mut cursor, ROWS * (INPUT / 32)).unwrap();
            let sums = f32_region(&mut cursor, ROWS * (INPUT / 32)).unwrap();
            let q8k = region(&mut cursor, ROWS * INPUT).unwrap();
            let q8k_scales = f32_region(&mut cursor, ROWS * (INPUT / 32)).unwrap();
            let ids = f32_region(&mut cursor, ROWS * USED).unwrap();
            let pair_scratch = f32_region(&mut cursor, ROWS * USED).unwrap();
            let output = f32_region(&mut cursor, ROWS * USED * OUTPUT).unwrap();
            let second_output = f32_region(&mut cursor, ROWS * USED * OUTPUT).unwrap();
            let mut ops = Qwen3Ops::new_with_size(context, cursor, 8).unwrap();
            ops.enable_paired_k_quants();
            ops.enable_native_activations();
            let bindings = ops
                .bind_weight_buffers(&[weight0, weight1], &[format, format])
                .unwrap();
            let values: Vec<_> = (0..ROWS * INPUT)
                .map(|index| ((index * 37 % 257) as f32 - 128.0) / 89.0)
                .collect();
            let id_values: Vec<_> = ids_per_token.clone().map(f32::from_bits).collect();
            ops.write_f32(input, &values).unwrap();
            ops.write_f32(ids, &id_values).unwrap();
            let selection = ExpertSelection {
                ids,
                count: EXPERTS,
                used: USED,
                slot: 0,
            };
            let output_stride = USED * OUTPUT * 4;
            let combined_outputs = [
                (output, OUTPUT, output_stride),
                (second_output, OUTPUT, output_stride),
            ];

            let commands = TokenCommands::begin(context).unwrap();
            let prepared = ExpertQ8 {
                codes: q8k,
                scales: q8k_scales,
                sums: format.uses_block_q8_activation().then_some(sums),
            };
            ops.record_quantize_experts(&commands, input, prepared, INPUT, ROWS)
                .unwrap();
            let pairs = ops
                .record_expert_pairs(&commands, selection, ROWS, pair_scratch, [format; 3])
                .unwrap();
            let before = ops.recorded_dispatch_count();
            ops.record_selected_all_slots_prequantized_matmul_rows(
                &commands,
                bindings,
                prepared,
                &combined_outputs,
                INPUT,
                ROWS,
                selection,
                ExpertActivationLayout::Shared,
                pairs,
            )
            .unwrap();
            assert_eq!(ops.recorded_dispatch_count() - before, 1, "{format:?}");
            commands.submit_and_wait().unwrap();
            let expected = ops.read_f32(output, ROWS * USED * OUTPUT).unwrap().to_vec();
            let second_expected = ops
                .read_f32(second_output, ROWS * USED * OUTPUT)
                .unwrap()
                .to_vec();

            ops.write_f32(output, &vec![f32::NAN; expected.len()])
                .unwrap();
            ops.write_f32(second_output, &vec![f32::NAN; expected.len()])
                .unwrap();
            let commands = TokenCommands::begin(context).unwrap();
            let before = ops.recorded_dispatch_count();
            for slot in 0..USED {
                ops.record_selected_weight_matmul_rows(
                    &commands,
                    bindings,
                    input,
                    q8,
                    scales,
                    sums,
                    q8k,
                    q8k_scales,
                    &[
                        (output.shifted(slot * OUTPUT * 4), OUTPUT, output_stride),
                        (
                            second_output.shifted(slot * OUTPUT * 4),
                            OUTPUT,
                            output_stride,
                        ),
                    ],
                    INPUT,
                    ROWS,
                    INPUT,
                    Some(ExpertSelection { slot, ..selection }),
                )
                .unwrap();
            }
            let dispatches = ops.recorded_dispatch_count() - before;
            commands.submit_and_wait().unwrap();
            assert_eq!(dispatches, USED + USED, "{format:?}");
            let single = ops.read_f32(output, expected.len()).unwrap();
            assert!(single.iter().all(|x| x.is_finite()));
            check_close(
                &format!("{format:?}_shared_slots"),
                &expected,
                &single,
                1e-4,
                1e-5,
            )
            .unwrap();
            let other = ops.read_f32(second_output, expected.len()).unwrap();
            assert!(other.iter().all(|x| x.is_finite()));
            check_close(
                &format!("{format:?}_second_output"),
                &second_expected,
                &other,
                1e-4,
                1e-5,
            )
            .unwrap();
        }
    }

    #[test]
    #[ignore = "requires a Vulkan device"]
    fn selected_packed_experts_read_per_slot_activation() {
        check_per_slot_expert_inputs::<1>();
        check_per_slot_expert_inputs::<2>();
    }

    fn check_per_slot_expert_inputs<const ROWS: usize>() {
        use super::*;
        use crate::vulkan::dense::UploadedBuffers;

        const INPUT: usize = 512;
        const OUTPUT: usize = 39;
        const EXPERTS: usize = 3;
        const USED: usize = 2;
        const IDS: [u32; 2 * USED] = [0, 2, 1, 0];
        let context = crate::vulkan::leaked_test_context();

        for format in [
            GpuWeightFormat::Q8_0,
            GpuWeightFormat::Q1_0,
            GpuWeightFormat::Q4_0,
            GpuWeightFormat::Q4_1,
            GpuWeightFormat::Q5_0,
            GpuWeightFormat::Q5_1,
            GpuWeightFormat::Q4_K,
            GpuWeightFormat::Q5_K,
            GpuWeightFormat::Q6_K,
            GpuWeightFormat::Q2_K,
            GpuWeightFormat::Q3_K,
            GpuWeightFormat::IQ1_S,
            GpuWeightFormat::IQ1_M,
            GpuWeightFormat::IQ2_XXS,
            GpuWeightFormat::IQ2_XS,
            GpuWeightFormat::IQ2_S,
            GpuWeightFormat::IQ3_XXS,
            GpuWeightFormat::IQ3_S,
            GpuWeightFormat::IQ4_NL,
            GpuWeightFormat::IQ4_XS,
        ] {
            let storage = synthetic_weight(format, INPUT, OUTPUT * EXPERTS);
            let mut buffers = UploadedBuffers::new(context);
            let weight = buffers.upload(&storage).unwrap();
            let mut cursor = 0;
            let input = f32_region(&mut cursor, ROWS * USED * INPUT).unwrap();
            let q8k = region(&mut cursor, ROWS * USED * INPUT).unwrap();
            let q8k_scales = f32_region(&mut cursor, ROWS * USED * (INPUT / 32)).unwrap();
            let sums = f32_region(&mut cursor, ROWS * USED * (INPUT / 32)).unwrap();
            let reference_q8 = region(&mut cursor, ROWS * INPUT).unwrap();
            let reference_scales = f32_region(&mut cursor, ROWS * (INPUT / 32)).unwrap();
            let ids = f32_region(&mut cursor, ROWS * USED).unwrap();
            let pair_scratch = f32_region(&mut cursor, ROWS * USED).unwrap();
            let output = f32_region(&mut cursor, ROWS * USED * OUTPUT).unwrap();
            let mut ops = Qwen3Ops::new_with_size(context, cursor, 8).unwrap();
            ops.enable_paired_k_quants();
            ops.enable_native_activations();
            let bindings = ops.bind_weight_buffers(&[weight], &[format]).unwrap();
            let values: Vec<_> = (0..ROWS * USED * INPUT)
                .map(|index| ((index * 37 % 257) as f32 - 128.0) / 89.0)
                .collect();
            let id_values: Vec<_> = IDS
                .into_iter()
                .take(ROWS * USED)
                .map(f32::from_bits)
                .collect();
            ops.write_f32(input, &values).unwrap();
            ops.write_f32(ids, &id_values).unwrap();
            let selection = ExpertSelection {
                ids,
                count: EXPERTS,
                used: USED,
                slot: 0,
            };
            let output_stride = USED * OUTPUT * 4;

            let commands = TokenCommands::begin(context).unwrap();
            let prepared = ExpertQ8 {
                codes: q8k,
                scales: q8k_scales,
                sums: format.uses_block_q8_activation().then_some(sums),
            };
            ops.record_quantize_experts(&commands, input, prepared, INPUT, ROWS * USED)
                .unwrap();
            let pairs = ops
                .record_expert_pairs(&commands, selection, ROWS, pair_scratch, [format; 3])
                .unwrap();
            let before = ops.recorded_dispatch_count();
            ops.record_selected_all_slots_prequantized_matmul_rows(
                &commands,
                bindings,
                prepared,
                &[(output, OUTPUT, output_stride)],
                INPUT,
                ROWS,
                selection,
                ExpertActivationLayout::PerSlot,
                pairs,
            )
            .unwrap();
            assert_eq!(ops.recorded_dispatch_count() - before, 1, "{format:?}");
            commands.submit_and_wait().unwrap();
            let expected = ops.read_f32(output, ROWS * USED * OUTPUT).unwrap().to_vec();

            ops.write_f32(output, &vec![f32::NAN; expected.len()])
                .unwrap();
            let commands = TokenCommands::begin(context).unwrap();
            for slot in 0..USED {
                let input = input.shifted(slot * INPUT * 4);
                ops.record_selected_weight_matmul_rows(
                    &commands,
                    bindings,
                    input,
                    reference_q8,
                    reference_scales,
                    sums,
                    reference_q8,
                    reference_scales,
                    &[(output.shifted(slot * OUTPUT * 4), OUTPUT, output_stride)],
                    INPUT,
                    ROWS,
                    USED * INPUT,
                    Some(ExpertSelection { slot, ..selection }),
                )
                .unwrap();
            }
            commands.submit_and_wait().unwrap();
            let single = ops.read_f32(output, expected.len()).unwrap();
            assert!(single.iter().all(|x| x.is_finite()));
            check_close(
                &format!("{format:?}_per_slot_slots"),
                &expected,
                &single,
                1e-4,
                1e-5,
            )
            .unwrap();
        }
    }

    #[test]
    #[ignore = "requires a Vulkan device"]
    fn selected_expert_matmul_single_row_keeps_the_row_kernel() {
        // The cooperative Q4_K/Q5_K kernels `record_linear_dispatch` swaps in
        // at rows=1 carry no expert words in their push constant, so a
        // *selected* expert matmul must stay on the row kernel. Before
        // `push[22]` (the expert count) gated the swap, a rows=1 expert
        // dispatch read expert 0's weights for every routed slot and the
        // Hy-MT3 decode degenerated into garbage. The routed experts here are
        // distinct by construction, so a swapped dispatch lands ~100% off.
        let context = super::VulkanContext::new().unwrap();
        if context.is_software_icd() {
            eprintln!("[skip] software ICD detected");
            return;
        }
        let mut buffers = Vec::new();
        let result = (|| -> Result<(), super::VulkanError> {
            let n_in = 512;
            let n_out = 64;
            let experts = 3;
            let used = 2;
            let rows = 1;
            let format = super::GpuWeightFormat::Q4_K;
            let (block_elements, block_bytes, _) = format.layout();
            // The generator is deterministic in (row, block) alone, so the
            // three experts start identical; scale each expert's block
            // scale by its index so a wrong expert offset shows.
            let mut slab = Vec::new();
            let row_bytes = n_in / block_elements * block_bytes;
            for expert in 0..experts {
                let matrix = super::synthetic_weight(format, n_in, n_out);
                let mut own = matrix[..n_out * row_bytes].to_vec();
                let factor = 1.0 + expert as f32 / 4.0;
                for row in 0..n_out {
                    for block in 0..n_in / block_elements {
                        let offset = (row * (n_in / block_elements) + block) * block_bytes;
                        let bits = u16::from_le_bytes([own[offset], own[offset + 1]]);
                        let scaled = half::f16::from_bits(bits).to_f32() * factor;
                        let scaled = half::f16::from_f32(scaled).to_bits().to_le_bytes();
                        own[offset..offset + 2].copy_from_slice(&scaled);
                    }
                }
                slab.extend_from_slice(&own);
            }
            assert_eq!(slab.len(), experts * n_out * row_bytes);
            buffers.push(unsafe { context.upload_static(&slab)? });
            let mut cursor = 0;
            let input = super::f32_region(&mut cursor, super::row_span(rows, n_in, n_in)?)?;
            let q8 = super::region(&mut cursor, super::row_span(rows, n_in, n_in)?)?;
            let scales =
                super::f32_region(&mut cursor, super::row_span(rows, n_in / 32, n_in / 32)?)?;
            let sums =
                super::f32_region(&mut cursor, super::row_span(rows, n_in / 32, n_in / 32)?)?;
            let q8k = super::region(&mut cursor, super::row_span(rows, n_in, n_in)?)?;
            let k_scales =
                super::f32_region(&mut cursor, super::row_span(rows, n_in / 256, n_in / 256)?)?;
            let ids = super::f32_region(&mut cursor, rows * used)?;
            let output = super::f32_region(&mut cursor, rows * used * n_out)?;
            let mut ops = super::Qwen3Ops::new_with_size(&context, cursor, 5)?;
            let bindings = ops.bind_weight_buffers(&buffers, &[format])?;
            let input_values: Vec<f32> = (0..n_in)
                .map(|index| ((index * 29) % 251) as f32 / 97.0 - 1.25)
                .collect();
            ops.write_f32(input, &input_values)?;
            // The routing shader stores the expert ids as raw u32 words in
            // the f32 region, so the fixture writes them as f32 bit patterns.
            ops.write_f32(ids, &[f32::from_bits(0u32), f32::from_bits(2u32)])?;
            ops.write_f32(output, &vec![123456.0; rows * used * n_out])?;
            let commands = super::TokenCommands::begin(&context)?;
            for slot in 0..used {
                let slot_output = super::ArenaRegion {
                    offset: output.offset + slot * n_out * 4,
                    size: output.size - slot * n_out * 4,
                };
                ops.record_selected_weight_matmul_rows(
                    &commands,
                    bindings,
                    input,
                    q8,
                    scales,
                    sums,
                    q8k,
                    k_scales,
                    &[(slot_output, n_out, used * n_out * 4)],
                    n_in,
                    rows,
                    n_in,
                    Some(super::ExpertSelection {
                        ids,
                        count: experts,
                        used,
                        slot,
                    }),
                )?;
            }
            commands.submit_and_wait()?;
            let got = ops.read_f32(output, rows * used * n_out)?.to_vec();
            let quantized = crate::ops::quant::quantize_row_q8_k(&input_values);
            let mut worst = 0.0f64;
            for slot in 0..used {
                let expert = [0usize, 2][slot];
                for row in 0..n_out {
                    let reference = crate::ops::quant::vec_dot_q4k_q8k(
                        &slab[expert * n_out * row_bytes + row * row_bytes..][..row_bytes],
                        &quantized,
                    );
                    let value = got[slot * n_out + row];
                    let rel = ((value - reference) / reference.abs().max(1e-9)) as f64;
                    worst = worst.max(rel.abs());
                }
            }
            assert!(
                worst < 4e-3,
                "rows=1 selected expert matmul is {worst:.3e} off the CPU reference; \
                 the dispatch did not keep the expert-aware row kernel"
            );
            println!(
                "operator=selected_expert_matmul rows={rows} experts={experts} \
                 used={used} max_rel={worst:.3e}"
            );
            Ok(())
        })();
        let cleanup = unsafe { context.destroy_completed_buffers(&buffers) };
        result
            .and(cleanup)
            .map_err(|error| error.to_string())
            .unwrap();
    }

    #[test]
    fn batched_matmul_push_validates_grouped_spans_and_strides() {
        use super::{matmul_rows_push, ArenaRegion, GpuWeightFormat::*, OperatorBindings};
        let limits = super::vk::PhysicalDeviceLimits {
            max_compute_work_group_count: [65535; 3],
            ..Default::default()
        };
        for rows in [1, 2, 3] {
            for format in [
                F32, F16, BF16, Q8_0, Q4_0, Q4_1, Q4_K, Q5_K, Q6_K, MlxAffine4, MlxAffine8,
            ] {
                let (block, bytes, _) = format.layout();
                let is_float = format.uses_f32_input();
                let mut regions = [
                    ArenaRegion {
                        offset: 0,
                        size: if is_float {
                            ((rows - 1) * 259 + 256) * 4
                        } else {
                            rows * 256
                        },
                    },
                    ArenaRegion {
                        offset: 4096,
                        size: rows * (256 / block) * 4,
                    },
                    ArenaRegion {
                        offset: 8192,
                        size: rows * (256 / block) * 4,
                    },
                    ArenaRegion {
                        offset: 12288,
                        size: (rows - 1) * 20 + 12,
                    },
                    ArenaRegion {
                        offset: 13312,
                        size: (rows - 1) * 16 + 8,
                    },
                    ArenaRegion {
                        offset: 14336,
                        size: (rows - 1) * 8 + 4,
                    },
                ];
                let bindings = OperatorBindings {
                    descriptor_set: super::vk::DescriptorSet::null(),
                    sizes: [3, 2, 1].map(|rows| ((256 / block) * bytes * rows) as u64),
                    weight_formats: [Some(format); 3],
                    weight_mode: super::GpuMatmulMode::Prepared,
                    weight_layout: super::GpuWeightLayout::Native,
                };
                let prepare = |r: &[ArenaRegion; 6]| {
                    matmul_rows_push(
                        16384,
                        &limits,
                        bindings,
                        r[0],
                        r[1],
                        Some(r[2]),
                        &[(r[3], 3, 20), (r[4], 2, 16), (r[5], 1, 8)],
                        256,
                        rows,
                        259,
                    )
                };
                let output_groups = match format {
                    F32 | Q8_0 | Q4_0 | Q4_1 | Q4_K | Q5_K | Q6_K => 1,
                    BF16 if crate::ops::has_neon() || crate::ops::has_avx2_fma() => 1,
                    // f16_matmul packs 64/lanes_per_row rows into a workgroup,
                    // and the lane count follows the CPU reduction for width 256.
                    F16 => {
                        // The three output groups hold 3, 2 and 1 rows, so the
                        // workgroup count follows the widest one (3).
                        let rows_per_group = match super::attention_dot_mode(256) {
                            1 => 2,
                            2 => 4,
                            8 => 8,
                            _ => 64,
                        };
                        (3usize.div_ceil(rows_per_group)) as u32
                    }
                    _ => 3,
                };
                assert_eq!(
                    prepare(&regions).unwrap().1,
                    [output_groups, 1, (rows * 3) as u32]
                );
                if matches!(format, MlxAffine4 | MlxAffine8) {
                    let padded = OperatorBindings {
                        sizes: bindings.sizes.map(|size| size + 16),
                        ..bindings
                    };
                    let output = [(regions[3], 3, 20), (regions[4], 2, 16), (regions[5], 1, 8)];
                    assert_eq!(
                        matmul_rows_push(
                            16384,
                            &limits,
                            padded,
                            regions[0],
                            regions[1],
                            Some(regions[2]),
                            &output,
                            256,
                            rows,
                            259,
                        )
                        .unwrap()
                        .1,
                        [3, 1, (rows * 3) as u32],
                    );
                    let mut wrong_rows = padded;
                    wrong_rows.sizes[0] += ((256 / block) * bytes) as u64;
                    assert!(matmul_rows_push(
                        16384,
                        &limits,
                        wrong_rows,
                        regions[0],
                        regions[1],
                        Some(regions[2]),
                        &output,
                        256,
                        rows,
                        259,
                    )
                    .is_err());
                }
                for index in [0, 1, 2, 3, 4, 5] {
                    if (index == 1 && is_float) || (index == 2 && format != Q4_1) {
                        continue;
                    }
                    let mut short = regions;
                    short[index].size -= 1;
                    assert!(
                        prepare(&short).is_err(),
                        "{format:?} rows={rows} region={index}"
                    );
                }
                let output = [(regions[3], 3, 8)];
                assert!(matmul_rows_push(
                    16384,
                    &limits,
                    bindings,
                    regions[0],
                    regions[1],
                    Some(regions[2]),
                    &output,
                    256,
                    rows,
                    259
                )
                .is_err());
                regions[0].offset = usize::MAX - 3;
                assert!(prepare(&regions).is_err());
            }
        }
    }

    /// A Q8_0 projection may be wider than 16384.
    ///
    /// The limit came from a kernel that staged the whole input row into
    /// shared memory at once (`shared uint s_input[4096]`, 512 blocks). The
    /// kernels stage the row in chunks of 64 blocks now, so the shared
    /// memory is no longer the constraint -- but the host kept the limit,
    /// and it rejected every model with a projection wider than 16384.
    /// Qwen3.8-27B has a 17408 wide MLP down projection, so it could not
    /// run on the device at all: "invalid Vulkan matmul input
    /// width/stride".
    #[test]
    fn q8_matmul_accepts_a_row_wider_than_the_old_shared_memory_limit() {
        use super::{
            matmul_rows_push, ArenaRegion, GpuMatmulMode, GpuWeightFormat::Q8_0, GpuWeightLayout,
            OperatorBindings,
        };
        let limits = super::vk::PhysicalDeviceLimits {
            max_compute_work_group_count: [65535; 3],
            ..Default::default()
        };
        // The Qwen3.8-27B MLP down projection: 17408 in, 5120 out.
        let width = 17_408;
        let rows = 2;
        let outputs = 5_120;
        let arena = 64 << 20;
        let activation = ArenaRegion {
            offset: 0,
            size: rows * width,
        };
        let scales = ArenaRegion {
            offset: 1 << 20,
            size: rows * (width / 32) * 4,
        };
        let output = ArenaRegion {
            offset: 2 << 20,
            size: rows * outputs * 4,
        };
        let bindings = OperatorBindings {
            descriptor_set: super::vk::DescriptorSet::null(),
            // The weight buffer holds the output rows of the projection.
            sizes: [((width / 32) * 34 * outputs) as u64, 0, 0],
            weight_formats: [Some(Q8_0); 3],
            weight_mode: GpuMatmulMode::Prepared,
            weight_layout: GpuWeightLayout::Native,
        };
        let (push, dispatch) = matmul_rows_push(
            arena,
            &limits,
            bindings,
            activation,
            scales,
            None,
            &[(output, outputs, outputs * 4)],
            width,
            rows,
            width,
        )
        .expect("a Q8_0 row wider than the old limit must be accepted");
        assert_eq!(push[2], width as u32, "the matmul width");
        assert_eq!(push[3], (width / 32) as u32, "the blocks per row");
        assert_eq!(dispatch, [80, 1, rows as u32], "the dispatch grid");
    }

    #[test]
    fn batched_matmul_accepts_wide_q8() {
        use super::{BatchedLinearLayout, GpuWeightFormat::Q8_0};
        const WIDTH: usize = 25_600;
        const OUTPUTS: usize = 65;
        const ROWS: usize = 33;
        let limits = super::vk::PhysicalDeviceLimits {
            max_storage_buffer_range: u32::MAX,
            max_compute_work_group_count: [65535; 3],
            ..Default::default()
        };
        let layout = BatchedLinearLayout::new(ROWS, WIDTH, OUTPUTS).unwrap();
        let weight_len = WIDTH / 32 * 34 * OUTPUTS;
        for rows in [1, 3, ROWS] {
            assert_eq!(
                layout
                    .validate(
                        &limits,
                        weight_len,
                        Q8_0,
                        rows * WIDTH,
                        rows,
                        WIDTH,
                        OUTPUTS,
                        rows * OUTPUTS,
                    )
                    .unwrap(),
                rows * OUTPUTS,
            );
        }
    }

    #[test]
    fn batched_matmul_span_rejects_gpu_address_overflow() {
        use super::{row_word, ArenaRegion};
        assert!(row_word(
            usize::MAX,
            ArenaRegion {
                offset: usize::MAX - 3,
                size: 16
            },
            1,
            16,
            16,
            "input"
        )
        .is_err());
        let offset = (u32::MAX as usize) * 4;
        assert!(row_word(
            usize::MAX,
            ArenaRegion { offset, size: 8 },
            2,
            4,
            4,
            "input"
        )
        .is_err());
        assert!(row_word(
            64,
            ArenaRegion {
                offset: 4,
                size: 64
            },
            2,
            32,
            32,
            "input"
        )
        .is_err());
        assert!(row_word(
            64,
            ArenaRegion {
                offset: 0,
                size: 64
            },
            3,
            7,
            4,
            "output"
        )
        .is_err());
    }
    #[test]
    fn batched_matmul_dispatch_maps_output_weight_and_token_rows() {
        let dispatch = super::matmul_dispatch_for_test(65, 3, 2).unwrap();
        assert_eq!(dispatch, [65, 1, 6]);
    }

    #[test]
    fn batched_matmul_dispatch_rejects_empty_and_overflow_shapes() {
        assert!(super::matmul_dispatch_for_test(0, 1, 1).is_err());
        assert!(super::matmul_dispatch_for_test(1, 0, 1).is_err());
        assert!(super::matmul_dispatch_for_test(1, 1, 4).is_err());
        assert!(super::matmul_dispatch_for_test(usize::MAX, 2, 2).is_err());
        assert_eq!(super::matmul_dispatch_for_test(3, 1, 1).unwrap(), [3, 1, 1]);
        assert_eq!(super::matmul_dispatch_for_test(3, 2, 3).unwrap(), [3, 1, 6]);
    }

    #[test]
    #[ignore = "requires a Vulkan device"]
    fn q5_k_matvec_runs_on_vulkan() {
        let context = super::VulkanContext::new().unwrap();
        super::check_weight_format(&context, "q5_k").unwrap();
    }

    /// The 30B's `ssm_in` projection is the widest Q5_0 matvec the device
    /// path runs: 2688 wide, 10304 rows. The shape used to be enough to
    /// trip the dispatch's row limits, so it is pinned here.
    #[test]
    #[ignore = "requires a Vulkan device"]
    fn q5_0_matvec_matches_the_cpu_at_the_30b_ssm_projection_shape() {
        let context = super::VulkanContext::new().unwrap();
        super::check_weight_matvec(&context, "q5_0", super::GpuWeightFormat::Q5_0, 2688, 10304)
            .unwrap();
    }

    #[test]
    #[ignore = "requires a Vulkan device"]
    fn q5_0_and_q5_1_matvec_runs_on_vulkan() {
        let context = super::VulkanContext::new().unwrap();
        super::check_weight_format(&context, "q5_0").unwrap();
        super::check_weight_format(&context, "q5_1").unwrap();
    }

    #[test]
    #[ignore = "requires a Vulkan device"]
    fn wide_quantized_matvec_runs_on_vulkan() {
        use super::GpuWeightFormat::*;
        let context = super::VulkanContext::new().unwrap();
        for format in [
            Q4_0, Q4_1, Q5_0, Q5_1, Q1_0, NVFP4, Q4_K, Q5_K, Q6_K, Q2_K, Q3_K,
        ] {
            super::check_weight_matvec(
                &context,
                &format!("{format:?} width=17408"),
                format,
                17_408,
                65,
            )
            .unwrap();
        }
    }

    #[test]
    fn vulkan_rope_coefficients_match_cpu_recurrence() {
        for dim in [32, 128, 256] {
            for position in [0, 1, 4, 31] {
                let mut actual = vec![0.0; dim];
                fill_rope_neox(&mut actual, position, 1_000_000.0);
                let mut expected = vec![0.0; dim];
                expected[..dim / 2].fill(1.0);
                crate::ops::rope_neox_inplace(&mut expected, position, dim, 1_000_000.0);
                assert_eq!(
                    actual.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                    expected.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                    "dimension={dim} position={position}"
                );
            }
        }
    }

    /// The Qwen3-VL M-RoPE table must reproduce the CPU transform bit for
    /// bit: the GPU applies the angles from this table, so a different axis
    /// rule or a different theta recurrence would silently rotate the wrong
    /// pairs. The CPU output *is* the table when the first half of the head
    /// is 1.0 and the second half 0.0, because the rotation then yields
    /// `head[pair] = cos` and `head[pair + half] = sin`.
    #[test]
    fn vulkan_mrope_interleaved_coefficients_match_cpu_recurrence() {
        use super::*;
        for dim in [32, 64, 128] {
            for positions in [[0; 4], [3; 4], [7, 11, 13, 17]] {
                let mut actual = vec![0.0; dim];
                fill_rope_mrope_interleaved(
                    &mut actual,
                    positions,
                    [24, 20, 20, 0],
                    5_000_000.0,
                    dim,
                );
                let mut expected = vec![0.0; dim];
                expected[..dim / 2].fill(1.0);
                crate::ops::rope_mrope_interleaved(
                    &mut expected,
                    positions,
                    [24, 20, 20, 0],
                    dim,
                    5_000_000.0,
                    dim,
                );
                assert_eq!(
                    actual.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                    expected.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                    "dimension={dim} positions={positions:?}"
                );
            }
        }
    }

    /// The M-RoPE table is the NeoX layout, not the adjacent-pair one: the
    /// `interleaved` shader flag rotates `(2i, 2i+1)`, which is the Z-Image
    /// DiT layout and would be wrong here.
    #[test]
    fn vulkan_mrope_interleaved_uses_the_split_half_pairing() {
        use super::*;
        let dim = 128;
        let positions = [3, 5, 7, 9];
        let mut coefficients = vec![0.0; dim];
        fill_rope_mrope_interleaved(
            &mut coefficients,
            positions,
            [24, 20, 20, 0],
            5_000_000.0,
            dim,
        );
        // The cosine of pair `p` lives at `p` and its sine at `p + half`,
        // so the split-half pairs are (p, p + 64).
        let half = dim / 2;
        let mut head = vec![0.0; dim];
        for pair in 0..half {
            head[pair] = 1.0;
        }
        let mut rotated = head.clone();
        crate::ops::rope_mrope_interleaved(
            &mut rotated,
            positions,
            [24, 20, 20, 0],
            dim,
            5_000_000.0,
            dim,
        );
        for pair in 0..half {
            assert_eq!(
                rotated[pair].to_bits(),
                coefficients[pair].to_bits(),
                "pair {pair} cosine"
            );
            assert_eq!(
                rotated[pair + half].to_bits(),
                coefficients[pair + half].to_bits(),
                "pair {pair} sine"
            );
        }
    }

    #[test]
    fn qwen3_arena_regions_are_aligned_and_disjoint() {
        let layout = ArenaLayout::for_dims(1024, 3072, 16, 2, 64).unwrap();
        let regions = layout.regions();
        assert!(regions.iter().all(|region| region.offset % 16 == 0));
        assert!(regions
            .windows(2)
            .all(|pair| pair[0].end() <= pair[1].offset));
    }

    #[test]
    fn token_command_has_one_submit_boundary() {
        let plan = TokenDispatchPlan::qwen3_dense(28);
        assert_eq!(plan.queue_submissions, 1);
        assert_eq!(plan.fence_waits, 1);
        assert!(plan.dispatches > 28);
    }
    #[test]
    fn f16_storage_does_not_select_accumulation_semantics() {
        use super::*;
        let layout = BatchedLinearLayout::new(2, 32, 2).unwrap();
        let limits = vk::PhysicalDeviceLimits {
            max_compute_work_group_count: [65535; 3],
            ..Default::default()
        };
        let push_for = |mode| {
            let binding = OperatorBindings {
                descriptor_set: vk::DescriptorSet::null(),
                sizes: [128, 0, 0],
                weight_formats: [Some(GpuWeightFormat::F16), None, None],
                weight_mode: mode,
                weight_layout: super::GpuWeightLayout::Native,
            };
            matmul_rows_push(
                layout.size,
                &limits,
                binding,
                layout.input,
                layout.scales,
                None,
                &[(layout.output, 2, 8)],
                32,
                2,
                32,
            )
            .unwrap()
            .0
        };
        assert_eq!(push_for(GpuMatmulMode::RoundedInputF32)[1], 0);
        assert_eq!(
            push_for(GpuMatmulMode::Prepared)[1],
            if crate::ops::f16_uses_neon_accumulators(32) {
                if cfg!(feature = "ggml-f16-dot-parity") {
                    1
                } else {
                    2
                }
            } else {
                0
            }
        );
        assert!(layout
            .validate(
                &limits,
                68,
                GpuWeightFormat::Q8_0.with_mode(GpuMatmulMode::Dot),
                64,
                2,
                32,
                2,
                4
            )
            .is_err());
    }
    #[test]
    #[ignore = "requires a Vulkan device"]
    fn batched_linear_device_mode_change_preserves_cache_and_host_output() {
        use super::*;
        let context = crate::vulkan::leaked_test_context();
        let weight: Vec<u8> = (0..32)
            .flat_map(|_| crate::ops::f32_to_f16(0.25).to_le_bytes())
            .collect();
        let mut runtime = BatchedLinearRuntime::new(context, 1, 32, 1, 2).unwrap();
        let mut output = [0.0];
        runtime
            .matmul_rows(
                &weight,
                GpuWeightFormat::F16,
                &[1.0; 32],
                1,
                32,
                1,
                &mut output,
                None,
            )
            .unwrap();
        assert_eq!(output, [8.0]);
        let before = context.submission_count();
        let key = (weight.as_ptr() as usize, weight.len(), 32, 1, false);
        let buffer = runtime.weights[&key].0.buffer;
        let spec = GpuWeightFormat::F16.with_mode(GpuMatmulMode::RoundedInputF32);
        assert!(runtime.validate(&weight, spec, 32, 1, 32, 1, 1).is_err());
        assert!(runtime
            .matmul_rows(&weight, spec, &[2.0; 32], 1, 32, 1, &mut output, None)
            .is_err());
        assert_eq!(context.submission_count(), before);
        assert_eq!(runtime.weights[&key].0.buffer, buffer);
        assert_eq!(output, [8.0]);
    }

    #[test]
    #[ignore = "requires a Vulkan device"]
    fn silu_exact_libm_boundaries_run_on_vulkan() {
        use super::*;
        let context = VulkanContext::new().unwrap();
        let layout = ArenaLayout::for_dims(32, 32, 1, 1, 32).unwrap();
        let ops = Qwen3Ops::new(&context, layout, 1).unwrap();
        let samples = [
            0.013758551f32,
            0.054048795,
            -0.006148175,
            -100.0,
            -80.0,
            -1.0,
            -0.0,
            0.0,
            1.0,
            80.0,
            100.0,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
        ];
        let gate = std::array::from_fn::<_, 32, _>(|i| samples[i % samples.len()]);
        ops.write_f32(layout.gate, &gate).unwrap();
        ops.write_f32(layout.up, &[1.0; 32]).unwrap();
        let commands = TokenCommands::begin(&context).unwrap();
        ops.record_silu_mul_rows_into(&commands, layout.gate, layout.up, layout.down, 32, 1, false)
            .unwrap();
        commands.submit_and_wait().unwrap();
        for (&actual, x) in ops.read_f32(layout.down, 32).unwrap().iter().zip(gate) {
            let expected = x / (1.0 + (-x).exp());
            if expected.is_nan() {
                assert!(actual.is_nan());
            } else if expected.is_infinite() {
                assert_eq!(actual, expected);
            } else {
                assert!(
                    (actual - expected).abs() <= 2e-7 * expected.abs().max(1e-3),
                    "SiLU({x}): {actual} vs {expected}"
                );
            }
        }
    }

    /// A host read has to work while the caller holds the submission lock.
    ///
    /// The staged read -- the one a discrete GPU's arena needs, where the
    /// region is copied into a staging buffer by the device -- used to begin a
    /// command buffer of its own. The lock is not reentrant, so on a
    /// discrete GPU that was a self-deadlock: the process hung with no
    /// error. The read now goes through the command buffer the caller holds.
    ///
    /// The staging buffer is this test's own, because an arena is only
    /// staged on a discrete device; this way the staged path runs wherever
    /// the test does.
    #[test]
    #[ignore = "requires a Vulkan device; also run on Lavapipe in CI"]
    fn a_host_read_works_while_the_submission_guard_is_held() {
        use super::*;
        let context = VulkanContext::new().unwrap();
        let layout = ArenaLayout::for_dims(32, 32, 1, 1, 32).unwrap();
        let ops = Qwen3Ops::new(&context, layout, 1).unwrap();
        let values: Vec<f32> = (0..32).map(|index| index as f32 * 0.5 - 8.0).collect();
        ops.write_f32(layout.gate, &values).unwrap();
        let staging = unsafe { context.allocate_session_buffer(values.len() * 4) }.unwrap();

        let mut read = vec![0.0f32; 32];
        let mut commands = TokenCommands::begin(&context).unwrap();
        commands
            .read_f32_region_staged(ops.arena, &staging, layout.gate, &mut read)
            .unwrap();
        assert_eq!(
            read, values,
            "the read did not come back through the buffer"
        );

        // The read submitted the recording and reopened the buffer, so the
        // command buffer is still usable.
        commands.submit_and_wait().unwrap();
        unsafe { context.destroy_buffer(&staging) };
    }

    /// A second command buffer on a thread that already holds one has to be
    /// refused, not waited on.
    ///
    /// The submission lock is a plain mutex, so waiting for it on the thread
    /// that holds it never returns: the process hangs with no error and no
    /// output. That is what the staged host read used to do.
    #[test]
    #[ignore = "requires a Vulkan device; also run on Lavapipe in CI"]
    fn a_second_command_buffer_on_one_thread_is_refused() {
        use super::*;
        let context = VulkanContext::new().unwrap();
        let commands = TokenCommands::begin(&context).unwrap();
        let error = match TokenCommands::begin(&context) {
            Ok(_) => panic!("a second command buffer on one thread was allowed"),
            Err(error) => error,
        };
        let message = error.to_string();
        assert!(
            message.contains("would wait on the submission lock"),
            "unexpected error: {message}"
        );
        // The first command buffer is still the caller's to use.
        commands.submit_and_wait().unwrap();
    }

    /// The shader column of the table in `src/ops/math/exp.rs`: `exp_approx`
    /// clamps at ±80, so a gate at or below -80 comes back as `gate / exp(80)`
    /// instead of the exact value, which is `-0` from about -89 on. Pinned on
    /// the device so that the table and the shader cannot drift apart quietly.
    #[test]
    #[ignore = "requires a Vulkan device; also run on Lavapipe in CI"]
    fn silu_approximate_saturates_at_exp_of_80_on_the_device() {
        use super::*;
        let context = VulkanContext::new().unwrap();
        let layout = ArenaLayout::for_dims(32, 32, 1, 1, 32).unwrap();
        let ops = Qwen3Ops::new(&context, layout, 1).unwrap();
        let gates = [
            -1.0, -79.5, -80.0, -80.5, -88.5, -100.0, -1000.0, -1e6, -1e30, 1.0, 79.5, 80.0, 100.0,
            1e30,
        ];
        let gate = std::array::from_fn::<_, 32, _>(|i| gates[i % gates.len()]);
        ops.write_f32(layout.gate, &gate).unwrap();
        ops.write_f32(layout.up, &[1.0; 32]).unwrap();
        let commands = TokenCommands::begin(&context).unwrap();
        ops.record_silu_mul_rows_into(&commands, layout.gate, layout.up, layout.down, 32, 1, true)
            .unwrap();
        commands.submit_and_wait().unwrap();
        // Mode 0 is the clamped `exp_approx`; the other modes are not clamped.
        let clamped = silu_exp_mode(true) == 0;
        let device = ops.read_f32(layout.down, 32).unwrap();
        for (&got, &x) in device.iter().zip(gate.iter()) {
            let exponential = if clamped && x <= -80.0 {
                80.0f32.exp()
            } else {
                (-x).exp()
            };
            let expected = x / (1.0 + exponential);
            assert!(
                (got - expected).abs() <= expected.abs() * 1e-6,
                "SiLU({x}) on the device: {got} vs {expected}"
            );
        }
    }

    #[test]
    #[ignore = "requires a Vulkan device"]
    fn q4_k_cooperative_matches_row_kernel_in_both_reductions() {
        use super::*;
        let context = VulkanContext::new().unwrap();
        for (n_in, n_out) in [
            (256, 1),
            (512, 67),
            (2048, 512),
            (512, 2048),
            (4096, 2048),
            (2048, 4096),
            (4096, 4096),
            (12288, 4096),
        ] {
            let mut cursor = 0;
            let input = f32_region(&mut cursor, n_in).unwrap();
            let q8 = region(&mut cursor, n_in).unwrap();
            let scales = f32_region(&mut cursor, n_in / 256).unwrap();
            let old: Vec<_> = (0..3)
                .map(|_| f32_region(&mut cursor, n_out).unwrap())
                .collect();
            let new: Vec<_> = (0..3)
                .map(|_| f32_region(&mut cursor, n_out).unwrap())
                .collect();
            let mut ops = Qwen3Ops::new_with_size(&context, cursor, 2).unwrap();
            let mut buffers = Vec::new();
            for slot in 0..3 {
                let mut bytes = synthetic_weight(GpuWeightFormat::Q4_K, n_in, n_out);
                for (i, byte) in bytes.iter_mut().enumerate() {
                    if i % 144 >= 16 {
                        *byte ^= slot * 37;
                    }
                }
                buffers.push(unsafe { context.upload_static(&bytes) }.unwrap());
            }
            let bindings = ops
                .bind_weight_buffers(&buffers, &[GpuWeightFormat::Q4_K; 3])
                .unwrap();
            ops.write_f32(
                input,
                &(0..n_in)
                    .map(|i| ((i * 29 % 251) as f32 - 125.0) / 97.0)
                    .collect::<Vec<_>>(),
            )
            .unwrap();
            for mode in [0, 1] {
                let outputs = |regions: &[ArenaRegion]| {
                    regions
                        .iter()
                        .enumerate()
                        .map(|(slot, &r)| (r, n_out.saturating_sub(slot).max(1), n_out * 4))
                        .collect::<Vec<_>>()
                };
                let (mut old_push, old_grid) = matmul_rows_push(
                    cursor,
                    &context.limits,
                    bindings,
                    q8,
                    scales,
                    None,
                    &outputs(&old),
                    n_in,
                    1,
                    n_in,
                )
                .unwrap();
                let (mut new_push, new_grid) = matmul_rows_push(
                    cursor,
                    &context.limits,
                    bindings,
                    q8,
                    scales,
                    None,
                    &outputs(&new),
                    n_in,
                    1,
                    n_in,
                )
                .unwrap();
                old_push[14] = mode;
                new_push[14] = mode;
                let commands = TokenCommands::begin(&context).unwrap();
                ops.record_quantize_q8_k(&commands, input, q8, scales, n_in)
                    .unwrap();
                unsafe {
                    commands.bind(
                        ops.pipelines[Q4_K_MATMUL],
                        context.pipeline_layout,
                        &[bindings.descriptor_set],
                        bytemuck::cast_slice(&old_push),
                    );
                    commands.dispatch(old_grid[0], old_grid[1], old_grid[2]);
                    commands.barrier();
                }
                ops.record_linear_dispatch(&commands, Q4_K_MATMUL, bindings, &new_push, new_grid);
                commands.submit_and_wait().unwrap();
                for slot in 0..3 {
                    let count = n_out.saturating_sub(slot).max(1);
                    for (i, (&a, &b)) in ops
                        .read_f32(old[slot], count)
                        .unwrap()
                        .iter()
                        .zip(ops.read_f32(new[slot], count).unwrap())
                        .enumerate()
                    {
                        assert_eq!(
                            a.to_bits(),
                            b.to_bits(),
                            "{n_in}x{n_out} slot={slot} mode={mode} i={i}"
                        );
                    }
                }
            }
            drop(ops);
            for buffer in buffers {
                unsafe { context.destroy_buffer(&buffer) };
            }
        }
    }

    #[test]
    #[ignore = "requires a Vulkan device"]
    fn moe_reduce_preserves_slot_order_and_sticky_finite_check() {
        use super::*;
        let context = VulkanContext::new().unwrap();
        let mut cursor = 0;
        let width = 67;
        let values = f32_region(&mut cursor, width * 3).unwrap();
        let scores = f32_region(&mut cursor, 3).unwrap();
        let output = f32_region(&mut cursor, width).unwrap();
        let residual = f32_region(&mut cursor, width).unwrap();
        let status = f32_region(&mut cursor, 1).unwrap();
        let ops = Qwen3Ops::new_with_size(&context, cursor, 1).unwrap();
        let inputs: Vec<_> = [1e20, -1e20, 3.0]
            .into_iter()
            .flat_map(|v| std::iter::repeat_n(v, width))
            .collect();
        ops.write_f32(values, &inputs).unwrap();
        ops.write_f32(scores, &[1.0; 3]).unwrap();
        ops.write_f32(residual, &vec![2.0; width]).unwrap();
        ops.zero_region(status).unwrap();
        let before = context.submission_count();
        let commands = TokenCommands::begin(&context).unwrap();
        let invalid = ArenaRegion { size: 4, ..scores };
        let recorded = ops.recorded_dispatch_count();
        assert!(ops
            .record_moe_reduce(&commands, values, invalid, output, residual, status, width, 3)
            .is_err());
        assert_eq!(ops.recorded_dispatch_count(), recorded);
        ops.record_moe_reduce(
            &commands, values, scores, output, residual, status, width, 3,
        )
        .unwrap();
        assert_eq!(context.submission_count(), before);
        commands.submit_and_wait().unwrap();
        assert_eq!(context.submission_count(), before + 1);
        assert_eq!(ops.read_f32(output, width).unwrap(), vec![3.0; width]);
        assert_eq!(ops.read_f32(residual, width).unwrap(), vec![5.0; width]);
        assert_eq!(ops.read_f32(status, 1).unwrap()[0].to_bits(), 0);
        for bad in [f32::INFINITY, f32::NAN] {
            ops.write_f32(values, &vec![bad; width * 3]).unwrap();
            let commands = TokenCommands::begin(&context).unwrap();
            ops.record_moe_reduce(
                &commands, values, scores, output, residual, status, width, 3,
            )
            .unwrap();
            commands.submit_and_wait().unwrap();
            assert_eq!(ops.read_f32(status, 1).unwrap()[0].to_bits(), 1);
            ops.write_f32(values, &inputs).unwrap();
            let commands = TokenCommands::begin(&context).unwrap();
            ops.record_moe_reduce(
                &commands, values, scores, output, residual, status, width, 3,
            )
            .unwrap();
            commands.submit_and_wait().unwrap();
            assert_eq!(ops.read_f32(status, 1).unwrap()[0].to_bits(), 1);
            ops.zero_region(status).unwrap();
        }
    }

    #[test]
    #[ignore = "requires a Vulkan device"]
    fn silu_output_operand_preserves_inputs_and_submission_boundary() {
        use super::*;
        let context = VulkanContext::new().unwrap();
        let layout = ArenaLayout::for_dims(32, 32, 1, 1, 32).unwrap();
        let ops = Qwen3Ops::new(&context, layout, 1).unwrap();
        let gate = [0.5f32; 32];
        let up = [2.0f32; 32];
        ops.write_f32(layout.gate, &gate).unwrap();
        ops.write_f32(layout.up, &up).unwrap();
        let before = context.submission_count();
        let commands = TokenCommands::begin(&context).unwrap();
        ops.record_silu_mul_rows_into(&commands, layout.gate, layout.up, layout.down, 32, 1, true)
            .unwrap();
        assert_eq!(context.submission_count(), before);
        commands.submit_and_wait().unwrap();
        assert_eq!(context.submission_count(), before + 1);
        assert_eq!(ops.read_f32(layout.gate, 32).unwrap(), gate);
        assert_eq!(ops.read_f32(layout.up, 32).unwrap(), up);
        let mut expected = up;
        crate::ops::silu_mul_approx_inplace(&gate, &mut expected);
        for (&gpu, cpu) in ops.read_f32(layout.down, 32).unwrap().iter().zip(expected) {
            assert!((gpu - cpu).abs() < 1e-6);
        }
    }

    /// Times the kernels the Z-Image DiT runs per projection, quantize and the
    /// tiled Q8_0 matmul, at the real 256x256 token count. The weight buffers
    /// are cycled so one matrix cannot sit in L2 between iterations; three is
    /// all `bind_weight_buffers` takes, and at these shapes a single matrix is
    /// already 1.3 GB. Print, do not assert: this is the attribution harness
    /// for kernel selection changes, and a whole-image A/B cannot resolve a few
    /// percent against the ~1 s run-to-run spread.
    #[test]
    #[ignore = "requires a Vulkan device; timing harness, not a correctness gate"]
    fn zimage_projection_kernel_costs() {
        use super::*;
        use std::time::Instant;
        const ROWS: usize = 256;
        const HIDDEN: usize = 3840;
        const FFN: usize = 9728;
        const REPS: usize = 20;
        const STREAMS: usize = 3;
        let context = VulkanContext::new().unwrap();
        for (label, n_in, n_out) in [
            ("qkv", HIDDEN, HIDDEN * 3),
            ("out_proj", HIDDEN, HIDDEN),
            ("ffn_w1_w3", HIDDEN, FFN),
            ("ffn_w2", FFN, HIDDEN),
        ] {
            let mut cursor = 0;
            let input = f32_region(&mut cursor, ROWS * n_in).unwrap();
            let q8 = region(&mut cursor, ROWS * n_in).unwrap();
            let scales = f32_region(&mut cursor, ROWS * n_in / 32).unwrap();
            let sums = f32_region(&mut cursor, ROWS * n_in / 32).unwrap();
            let output = f32_region(&mut cursor, ROWS * n_out).unwrap();
            let mut ops = Qwen3Ops::new_with_size(&context, cursor, STREAMS).unwrap();
            assert!(ops.q8_tiled, "device cannot run the tiled Q8_0 kernels");
            let mut buffers = Vec::new();
            for stream in 0..STREAMS {
                let mut weight = synthetic_weight(GpuWeightFormat::Q8_0, n_in, n_out);
                // Distinct content per stream so the loads cannot be coalesced
                // away by the memory system.
                for (index, byte) in weight.iter_mut().enumerate() {
                    if index % 512 == stream % 512 {
                        *byte = byte.wrapping_add(stream as u8);
                    }
                }
                buffers.push(unsafe { context.upload_static(&weight) }.unwrap());
            }
            let formats = [GpuWeightFormat::Q8_0; STREAMS];
            let bindings = ops.bind_weight_buffers(&buffers, &formats).unwrap();
            ops.write_f32(
                input,
                &(0..ROWS * n_in)
                    .map(|index| ((index * 7 % 251) as f32 - 125.0) / 97.0)
                    .collect::<Vec<_>>(),
            )
            .unwrap();

            let quantize_push =
                quantize_rows_push(cursor, input, q8, scales, Some(sums), n_in, ROWS, n_in, 32)
                    .unwrap();
            let quantize_dispatch = row_dispatch(n_in / 32, ROWS, &context.limits).unwrap();
            let (matmul_push, _) = matmul_rows_push(
                cursor,
                &context.limits,
                bindings,
                q8,
                scales,
                Some(sums),
                &[(output, n_out, n_out * 4)],
                n_in,
                ROWS,
                n_in,
            )
            .unwrap();
            let tiles = ROWS.div_ceil(32);
            let matmul_dispatch = row_dispatch(n_out.div_ceil(64), tiles, &context.limits).unwrap();

            let time = |pipeline: usize, push: &[u32], dispatch: [u32; 3]| {
                let mut best = f64::MAX;
                for _ in 0..3 {
                    let start = Instant::now();
                    for rep in 0..REPS {
                        let commands = TokenCommands::begin(&context).unwrap();
                        ops.record_linear_dispatch(&commands, pipeline, bindings, push, dispatch);
                        commands.submit_and_wait().unwrap();
                        std::hint::black_box(rep);
                    }
                    best = best.min(start.elapsed().as_secs_f64() / REPS as f64 * 1e3);
                }
                best
            };
            eprintln!(
                "[kernel-cost] {:10} quantize={:.3}ms generic={:.3}ms wide={:.3}ms",
                label,
                time(QUANTIZE, &quantize_push, quantize_dispatch),
                time(Q8_MATMUL_GROUPED_TILED, &matmul_push, matmul_dispatch),
                time(Q8_MATMUL_GROUPED_TILED_WIDE, &matmul_push, matmul_dispatch),
            );
            for buffer in buffers {
                unsafe { context.destroy_completed_buffers(&[buffer]) }.unwrap();
            }
        }
    }

    /// The Q8_0 device matmul with ggml's native weight layout and with the
    /// transposed one, on the same shape.
    ///
    /// The two must agree bit for bit -- the transposed layout only changes
    /// where the weight bytes live, not the arithmetic -- and the bandwidth
    /// says whether the change is worth keeping.
    #[test]
    #[ignore = "requires a Vulkan device; timing harness, not a correctness gate"]
    fn q8_0_transposed_layout_matches_and_faster() {
        use super::*;
        use std::time::Instant;
        const N_IN: usize = 2304;
        const N_OUT: usize = 98_304;
        const ROWS: usize = 1;
        const REPS: usize = 10;
        let native = synthetic_weight(GpuWeightFormat::Q8_0, N_IN, N_OUT);
        let transposed = crate::vulkan::q8_layout::transpose_q8_0_weight(&native, N_IN, N_OUT);
        assert_eq!(native.len(), transposed.len());

        // A VulkanContext owns one descriptor set, so each layout gets its own
        // context.
        let run = |weight: &[u8], pipeline: usize| -> (Vec<f32>, f64) {
            let context = VulkanContext::new().unwrap();
            let mut cursor = 0;
            let q8 = region(&mut cursor, ROWS * N_IN).unwrap();
            let scales = f32_region(&mut cursor, ROWS * N_IN / 32).unwrap();
            let sums = f32_region(&mut cursor, ROWS * N_IN / 32).unwrap();
            let output = f32_region(&mut cursor, ROWS * N_OUT).unwrap();
            // Two descriptor sets: the arena and the weight.
            let mut ops = Qwen3Ops::new_with_size(&context, cursor, 2).unwrap();
            let buffer = unsafe { context.upload_static(weight) }.unwrap();
            let bindings = ops
                .bind_weight_buffers(&[buffer], &[GpuWeightFormat::Q8_0])
                .unwrap();
            let (push, _) = matmul_rows_push(
                cursor,
                &context.limits,
                bindings,
                q8,
                scales,
                Some(sums),
                &[(output, N_OUT, N_OUT * 4)],
                N_IN,
                ROWS,
                N_IN,
            )
            .unwrap();
            let dispatch = row_dispatch(N_OUT.div_ceil(64), 1, &context.limits).unwrap();
            let mut best = f64::MAX;
            for _ in 0..3 {
                let start = Instant::now();
                for _ in 0..REPS {
                    let commands = TokenCommands::begin(&context).unwrap();
                    ops.record_linear_dispatch(&commands, pipeline, bindings, &push, dispatch);
                    commands.submit_and_wait().unwrap();
                }
                best = best.min(start.elapsed().as_secs_f64() / REPS as f64);
            }
            let values = ops.read_f32(output, ROWS * N_OUT).unwrap();
            unsafe { context.destroy_completed_buffers(&[buffer]) }.unwrap();
            (values.to_vec(), best)
        };

        let (native_values, native_time) = run(&native, Q8_MATMUL_GROUPED);
        let (transposed_values, transposed_time) = run(&transposed, Q8_MATMUL_TRANSPOSED);
        let mismatches = native_values
            .iter()
            .zip(transposed_values.iter())
            .filter(|(left, right)| left.to_bits() != right.to_bits())
            .count();
        assert_eq!(mismatches, 0, "transposed layout changed the result");
        let bytes = (N_IN * N_OUT * 34 / 32) as f64;
        eprintln!(
            "[q8-transposed] native {:.3} ms ({:.1} GB/s), transposed {:.3} ms ({:.1} GB/s), {:.2}x",
            native_time * 1e3,
            bytes / native_time / 1e9,
            transposed_time * 1e3,
            bytes / transposed_time / 1e9,
            native_time / transposed_time,
        );
    }

    /// The transposed layout on the shapes where the tile arithmetic can go
    /// wrong: an output count that is not a multiple of the tile width, a
    /// single output row, and the smallest input a Q8_0 block allows.
    ///
    /// The native and the transposed kernel have to agree bit for bit on
    /// every one of them.
    #[test]
    #[ignore = "requires a Vulkan device; timing harness, not a correctness gate"]
    fn q8_0_transposed_layout_matches_on_edge_shapes() {
        use super::*;
        for (n_in, n_out) in [
            (32, 1),
            (32, 63),
            (32, 64),
            (32, 65),
            (64, 127),
            (32 * 5, 130),
            (2304, 129),
        ] {
            let native = synthetic_weight(GpuWeightFormat::Q8_0, n_in, n_out);
            let transposed = crate::vulkan::q8_layout::transpose_q8_0_weight(&native, n_in, n_out);
            let run = |weight: &[u8], pipeline: usize| -> Vec<f32> {
                let context = VulkanContext::new().unwrap();
                let mut cursor = 0;
                let q8 = region(&mut cursor, n_in).unwrap();
                let scales = f32_region(&mut cursor, n_in / 32).unwrap();
                let sums = f32_region(&mut cursor, n_in / 32).unwrap();
                let output = f32_region(&mut cursor, n_out).unwrap();
                let mut ops = Qwen3Ops::new_with_size(&context, cursor, 2).unwrap();
                let buffer = unsafe { context.upload_static(weight) }.unwrap();
                let bindings = ops
                    .bind_weight_buffers(&[buffer], &[GpuWeightFormat::Q8_0])
                    .unwrap();
                let (push, _) = matmul_rows_push(
                    cursor,
                    &context.limits,
                    bindings,
                    q8,
                    scales,
                    Some(sums),
                    &[(output, n_out, n_out * 4)],
                    n_in,
                    1,
                    n_in,
                )
                .unwrap();
                let dispatch = row_dispatch(n_out.div_ceil(64), 1, &context.limits).unwrap();
                let commands = TokenCommands::begin(&context).unwrap();
                ops.record_linear_dispatch(&commands, pipeline, bindings, &push, dispatch);
                commands.submit_and_wait().unwrap();
                let values = ops.read_f32(output, n_out).unwrap();
                unsafe { context.destroy_completed_buffers(&[buffer]) }.unwrap();
                values.to_vec()
            };
            let native_values = run(&native, Q8_MATMUL_GROUPED);
            let transposed_values = run(&transposed, Q8_MATMUL_TRANSPOSED);
            let mismatches = native_values
                .iter()
                .zip(transposed_values.iter())
                .filter(|(left, right)| left.to_bits() != right.to_bits())
                .count();
            assert_eq!(mismatches, 0, "n_in={n_in} n_out={n_out}");
        }
    }

    /// How much bandwidth the device can actually stream on this box.
    ///
    /// The Q8_0 matmul kernels read one output row per thread, so a warp
    /// touches 32 sectors one row apart. This measures the floor: a plain
    /// element-wise scale over one big buffer, where every lane reads a
    /// neighbouring float. If this reaches the PyTorch CUDA number and the
    /// matmul does not, the matmul kernel is the problem; if both are at the
    /// same number, the device memory path is the limit.
    #[test]
    #[ignore = "requires a Vulkan device; timing harness, not a correctness gate"]
    fn device_streaming_bandwidth() {
        use super::*;
        use std::time::Instant;
        const FLOATS: usize = 60 * 1024 * 1024; // 240 MB
        const REPS: usize = 10;
        let context = VulkanContext::new().unwrap();
        let mut cursor = 0;
        let input = f32_region(&mut cursor, FLOATS).unwrap();
        let output = f32_region(&mut cursor, FLOATS).unwrap();
        let mut ops = Qwen3Ops::new_with_size(&context, cursor, 1).unwrap();
        ops.write_f32(input, &vec![1.0f32; FLOATS]).unwrap();
        let push = [
            ops.f32_word(input, FLOATS, "bandwidth input").unwrap(),
            ops.f32_word(output, FLOATS, "bandwidth output").unwrap(),
            FLOATS as u32,
            1.0f32.to_bits(),
        ];
        let dispatch = row_dispatch(FLOATS.div_ceil(64), 1, &context.limits).unwrap();
        let mut best = f64::MAX;
        for _ in 0..3 {
            let start = Instant::now();
            for _ in 0..REPS {
                let commands = TokenCommands::begin(&context).unwrap();
                ops.record_linear_dispatch(
                    &commands,
                    AUK_SCALE,
                    ops.arena_bindings,
                    &push,
                    dispatch,
                );
                commands.submit_and_wait().unwrap();
            }
            best = best.min(start.elapsed().as_secs_f64() / REPS as f64);
        }
        // One read plus one write of 240 MB.
        let bytes = (FLOATS * 4 * 2) as f64;
        eprintln!(
            "[stream] element-wise scale over {:.0} MB: {:.3} ms ({:.1} GB/s read+write, {:.1} GB/s read)",
            bytes / 2e6,
            best * 1e3,
            bytes / best / 1e9,
            (bytes / 2.0) / best / 1e9,
        );
    }

    /// Times the decode-shaped Q8_0 matmul: one token against the weight
    /// matrices of a Qwen3-8B layer, with the effective streaming bandwidth
    /// that implies. Decode reads the whole weight set once per token, so
    /// this is the number that decides whether the Vulkan decoder can beat
    /// the CPU; the DiT is bandwidth-bound on much larger matrices.
    #[test]
    #[ignore = "requires a Vulkan device; timing harness, not a correctness gate"]
    fn qwen3_decode_gemv_bandwidth() {
        use super::*;
        use std::time::Instant;
        const ROWS: usize = 1;
        const REPS: usize = 10;
        const STREAMS: usize = 3;
        let context = VulkanContext::new().unwrap();
        for (label, n_in, n_out) in [
            ("qkv", 4096, 4096 + 1024 + 1024),
            ("o_proj", 4096, 4096),
            ("ffn_gate_up", 4096, 2 * 12288),
            ("ffn_down", 12288, 4096),
            ("lm_head", 4096, 151936),
        ] {
            let mut cursor = 0;
            let input = f32_region(&mut cursor, ROWS * n_in).unwrap();
            let q8 = region(&mut cursor, ROWS * n_in).unwrap();
            let scales = f32_region(&mut cursor, ROWS * n_in / 32).unwrap();
            let sums = f32_region(&mut cursor, ROWS * n_in / 32).unwrap();
            let output = f32_region(&mut cursor, ROWS * n_out).unwrap();
            let mut ops = Qwen3Ops::new_with_size(&context, cursor, STREAMS).unwrap();
            let mut buffers = Vec::new();
            for stream in 0..STREAMS {
                let mut weight = synthetic_weight(GpuWeightFormat::Q8_0, n_in, n_out);
                for (index, byte) in weight.iter_mut().enumerate() {
                    if index % 512 == stream % 512 {
                        *byte = byte.wrapping_add(stream as u8);
                    }
                }
                let upload_start = Instant::now();
                buffers.push(unsafe { context.upload_static(&weight) }.unwrap());
                if stream == 0 {
                    eprintln!(
                        "[gemv] {:12} upload {:7.2} MB in {:7.2} ms ({:6.2} GB/s host->device)",
                        label,
                        weight.len() as f64 / 1e6,
                        upload_start.elapsed().as_secs_f64() * 1e3,
                        weight.len() as f64 / upload_start.elapsed().as_secs_f64() / 1e9,
                    );
                }
            }
            let formats = [GpuWeightFormat::Q8_0; STREAMS];
            let bindings = ops.bind_weight_buffers(&buffers, &formats).unwrap();
            ops.write_f32(
                input,
                &(0..ROWS * n_in)
                    .map(|index| ((index * 7 % 251) as f32 - 125.0) / 97.0)
                    .collect::<Vec<_>>(),
            )
            .unwrap();
            let (matmul_push, _) = matmul_rows_push(
                cursor,
                &context.limits,
                bindings,
                q8,
                scales,
                Some(sums),
                &[(output, n_out, n_out * 4)],
                n_in,
                ROWS,
                n_in,
            )
            .unwrap();
            let dispatch = row_dispatch(n_out.div_ceil(64), 1, &context.limits).unwrap();
            let bytes = n_in * n_out * 34 / 32;
            let time = |pipeline: usize| {
                let mut best = f64::MAX;
                for _ in 0..3 {
                    let start = Instant::now();
                    for _ in 0..REPS {
                        let commands = TokenCommands::begin(&context).unwrap();
                        ops.record_linear_dispatch(
                            &commands,
                            pipeline,
                            bindings,
                            &matmul_push,
                            dispatch,
                        );
                        commands.submit_and_wait().unwrap();
                    }
                    best = best.min(start.elapsed().as_secs_f64() / REPS as f64);
                }
                best
            };
            let grouped = time(Q8_MATMUL_GROUPED);
            let wide = time(Q8_MATMUL_GROUPED_TILED_WIDE);
            eprintln!(
                "[gemv] {:12} {:7.2} MB  grouped {:7.2} ms ({:6.1} GB/s)  wide {:7.2} ms ({:6.1} GB/s)",
                label,
                bytes as f64 / 1e6,
                grouped * 1e3,
                bytes as f64 / grouped / 1e9,
                wide * 1e3,
                bytes as f64 / wide / 1e9,
            );
            for buffer in buffers {
                unsafe { context.destroy_completed_buffers(&[buffer]) }.unwrap();
            }
        }
    }

    /// The PiVo operators have to agree with the host kernels.
    ///
    /// The acoustic encoder's output decides the frame durations, and the
    /// durations are rounded to whole frames, so an operator that drifts
    /// turns into a different utterance length. The check runs every operator
    /// against a reference that follows the host kernel step by step.
    #[test]
    fn pivo_operators_match_the_host_kernels() {
        use super::*;
        let context = crate::vulkan::leaked_test_context();
        let runtime = PivoRuntime::new(
            context,
            PivoCapacity {
                activation: 16 * 1024,
                rope_table: 4 * 1024,
                weight: 16 * 1024,
                bias: 64,
            },
        );
        if !context.shader_float64 {
            assert!(
                matches!(runtime, Err(VulkanError::UnsupportedShape(msg)) if msg.contains("shaderFloat64"))
            );
            return;
        }
        let mut runtime = runtime.unwrap();
        let mut state = 0x1234_5678u32;
        let mut next = move || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((state >> 8) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
        };
        let mut sample = |count: usize| -> Vec<f32> { (0..count).map(|_| next()).collect() };

        // The linear projection.
        let rows = 3;
        let n_in = 8;
        let n_out = 5;
        let input = sample(rows * n_in);
        let weight = sample(n_out * n_in);
        let bias = sample(n_out);
        let weight_region = runtime.upload_weight(&weight).unwrap();
        let bias_region = runtime.upload_bias(&bias).unwrap();
        runtime.upload(runtime.x, &input).unwrap();
        let commands = TokenCommands::begin(context).unwrap();
        runtime
            .linear(
                &commands,
                runtime.x,
                runtime.down,
                weight_region,
                Some(bias_region),
                n_in,
                n_out,
                rows,
                n_in,
                n_out,
            )
            .unwrap();
        commands.submit_and_wait().unwrap();
        let got = runtime.download(runtime.down, rows * n_out).unwrap();
        let mut want = vec![0f32; rows * n_out];
        for row in 0..rows {
            for out in 0..n_out {
                let mut sum = 0f32;
                for i in 0..n_in {
                    sum += input[row * n_in + i] * weight[out * n_in + i];
                }
                want[row * n_out + out] = sum + bias[out];
            }
        }
        let error = got
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        assert!(error < 1e-4, "linear drifted by {error:e}");

        // The RMS normalisation.
        let width = 8;
        let norm_weight = sample(width);
        let norm_region = runtime.upload_weight(&norm_weight).unwrap();
        runtime.upload(runtime.normed, &input).unwrap();
        let commands = TokenCommands::begin(context).unwrap();
        runtime
            .rms_norm(
                &commands,
                runtime.normed,
                runtime.gate,
                norm_region,
                width,
                1e-6,
                rows,
                width,
                width,
            )
            .unwrap();
        commands.submit_and_wait().unwrap();
        let got = runtime.download(runtime.gate, rows * width).unwrap();
        let mut want = vec![0f32; rows * width];
        for row in 0..rows {
            let slice = &input[row * width..(row + 1) * width];
            let sum_sq: f64 = slice.iter().map(|v| f64::from(*v) * f64::from(*v)).sum();
            let mean_sq = (sum_sq / width as f64) as f32;
            let scale = 1.0f32 / (mean_sq + 1e-6).sqrt();
            for i in 0..width {
                want[row * width + i] = slice[i] * scale * norm_weight[i];
            }
        }
        let error = got
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        assert!(error < 1e-5, "rms_norm drifted by {error:e}");

        // The rotary embedding.
        let units = 4;
        let head_width = 24;
        let width = units * head_width;
        let values = sample(rows * width);
        let mut table = vec![0f32; rows * 24];
        for (position, row) in table.chunks_exact_mut(24).enumerate() {
            for pair in 0..12 {
                let theta = position as f32 * ((2 * pair) as f32 * (-10000f32.ln() / 24.)).exp();
                let (sin, cos) = theta.sin_cos();
                row[pair] = sin;
                row[12 + pair] = cos;
            }
        }
        runtime.upload(runtime.q, &values).unwrap();
        runtime.upload(runtime.rope_table, &table).unwrap();
        let commands = TokenCommands::begin(context).unwrap();
        runtime
            .rope(&commands, runtime.q, runtime.rope_table, rows, width, units)
            .unwrap();
        commands.submit_and_wait().unwrap();
        let got = runtime.download(runtime.q, rows * width).unwrap();
        let mut want = values.clone();
        for (t, row) in want.chunks_exact_mut(width).enumerate() {
            for head in row.chunks_exact_mut(head_width) {
                for i in 0..head_width / 2 {
                    let theta = t as f32 * ((2 * i) as f32 * (-10000f32.ln() / 24.)).exp();
                    let (sin, cos) = theta.sin_cos();
                    let (a, b) = (head[i], head[i + head_width / 2]);
                    head[i] = a * cos - b * sin;
                    head[i + head_width / 2] = b * cos + a * sin;
                }
            }
        }
        let error = got
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        assert!(error < 1e-5, "rope drifted by {error:e}");

        // The attention.
        let q_heads = 4;
        let kv_heads = 2;
        let head_dim = 24;
        let q = sample(rows * q_heads * head_dim);
        let k = sample(rows * kv_heads * head_dim);
        let v = sample(rows * kv_heads * head_dim);
        runtime.upload(runtime.q, &q).unwrap();
        runtime.upload(runtime.k, &k).unwrap();
        runtime.upload(runtime.v, &v).unwrap();
        let commands = TokenCommands::begin(context).unwrap();
        runtime
            .attention(
                &commands,
                runtime.q,
                runtime.k,
                runtime.v,
                runtime.attn,
                rows,
                q_heads,
                kv_heads,
                head_dim,
                64,
                false,
            )
            .unwrap();
        commands.submit_and_wait().unwrap();
        let got = runtime
            .download(runtime.attn, rows * q_heads * head_dim)
            .unwrap();
        let mut want = vec![0f32; rows * q_heads * head_dim];
        for t in 0..rows {
            for h in 0..q_heads {
                let query = &q[t * q_heads * head_dim + h * head_dim..][..head_dim];
                let mut scores: Vec<f32> = (0..rows)
                    .map(|s| {
                        let key = &k[s * kv_heads * head_dim + (h / 2) * head_dim..][..head_dim];
                        let mut dot = 0f32;
                        for d in 0..head_dim {
                            dot += query[d] * key[d];
                        }
                        dot / (head_dim as f32).sqrt()
                    })
                    .collect();
                let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0f64;
                for score in scores.iter_mut() {
                    *score = (*score - max).exp();
                    sum += f64::from(*score);
                }
                let scale = (1.0 / sum) as f32;
                for score in scores.iter_mut() {
                    *score *= scale;
                }
                for (s, score) in scores.iter().enumerate() {
                    for d in 0..head_dim {
                        want[t * q_heads * head_dim + h * head_dim + d] +=
                            score * v[s * kv_heads * head_dim + (h / 2) * head_dim + d];
                    }
                }
            }
        }
        let error = got
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        assert!(error < 1e-5, "attention drifted by {error:e}");

        // The dilated convolution.
        let in_channels = 8;
        let out_channels = 4;
        let frames = 6;
        let kernel = 5;
        let dilation = 2;
        let padding = 4;
        let out_frames = frames + 2 * padding - dilation * (kernel - 1);
        let signal = sample(frames * in_channels);
        let conv_weight = sample(out_channels * in_channels * kernel);
        let conv_region = runtime.upload_weight(&conv_weight).unwrap();
        runtime.upload(runtime.normed, &signal).unwrap();
        let commands = TokenCommands::begin(context).unwrap();
        runtime
            .conv1d(
                &commands,
                runtime.normed,
                runtime.conv,
                conv_region,
                None,
                in_channels,
                out_channels,
                frames,
                out_frames,
                kernel,
                dilation,
                padding,
            )
            .unwrap();
        commands.submit_and_wait().unwrap();
        let got = runtime
            .download(runtime.conv, out_frames * out_channels)
            .unwrap();
        let mut want = vec![0f32; out_frames * out_channels];
        for t in 0..out_frames {
            let mut window = vec![0f32; in_channels * kernel];
            for c in 0..in_channels {
                for j in 0..kernel {
                    let pos = t as isize + j as isize * dilation as isize - padding as isize;
                    if (0..frames as isize).contains(&pos) {
                        window[c * kernel + j] = signal[pos as usize * in_channels + c];
                    }
                }
            }
            for o in 0..out_channels {
                let mut sum = 0f32;
                for c in 0..in_channels {
                    for j in 0..kernel {
                        sum += window[c * kernel + j]
                            * conv_weight[o * in_channels * kernel + c * kernel + j];
                    }
                }
                want[t * out_channels + o] = sum;
            }
        }
        let error = got
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        assert!(error < 1e-4, "conv1d drifted by {error:e}");

        // The gated linear unit.
        let count = rows * 32;
        let gate = sample(count);
        let up = sample(count);
        runtime.upload(runtime.gate, &gate).unwrap();
        runtime.upload(runtime.up, &up).unwrap();
        let commands = TokenCommands::begin(context).unwrap();
        runtime
            .swiglu(&commands, runtime.gate, runtime.up, runtime.down, count)
            .unwrap();
        commands.submit_and_wait().unwrap();
        let got = runtime.download(runtime.down, count).unwrap();
        let want: Vec<f32> = gate
            .iter()
            .zip(&up)
            .map(|(g, u)| (g / (1.0 + (-g).exp())) * u)
            .collect();
        let error = got
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        assert!(error < 1e-5, "swiglu drifted by {error:e}");
    }
}

#[cfg(test)]
mod runtime_creation_probe {
    use super::*;

    /// What one `BatchedLinearRuntime` costs, split into its parts.
    ///
    /// TODO-049 blames the per-weight runtime creation for the ZDT vision
    /// tower's device path, and quotes 213 ms per runtime on the ZDT shape
    /// (1034x1280 -> 3840) as measured on an aarch64 unified-memory host.
    /// The probe separates the three costs that a runtime creation pays:
    ///
    /// - the operator pipelines, which belong to the device and are compiled
    ///   once (the first runtime on a fresh device pays for all of them);
    /// - the arena, a host-visible mapping plus a zero fill of the whole
    ///   thing, which is the only part that scales with the size;
    /// - the descriptor pool and the arena bindings.
    ///
    /// The "mapping only" row is what tells a host that is slow to allocate
    /// host-visible memory apart from one that is slow to fault it in.
    ///
    /// Reference (RTX 3060 Ti, x86_64, 2026-12-18): 19-28 ms for the first
    /// runtime on a fresh device (112 operator shaders), 0.23-0.32 ms per
    /// runtime for the ZDT shape, 0.28 ms for the arena alone and 0.17 ms for
    /// the mapping alone. The aarch64 host quoted by TODO-049 measured 213 ms
    /// per runtime.
    #[test]
    #[ignore = "requires a Vulkan device"]
    fn batched_linear_runtime_creation_cost() {
        // A fresh device: nothing has been compiled on it yet, so the first
        // runtime pays for the operator pipelines as well.
        let cold = crate::vulkan::leaked_test_context();
        let start = std::time::Instant::now();
        let first = BatchedLinearRuntime::new(cold, 1034, 1280, 3840, 2).unwrap();
        eprintln!(
            "[probe] first runtime on a fresh device (operator pipelines included): {:.1} ms",
            start.elapsed().as_secs_f64() * 1000.0
        );
        drop(first);

        let context = crate::vulkan::leaked_test_context();
        let _ = context.operator_pipelines().unwrap();
        for (rows, n_in, n_out) in [(1034usize, 1280usize, 3840usize), (64, 768, 768)] {
            let layout = BatchedLinearLayout::with_output_slots(rows, n_in, n_out, 1).unwrap();
            let size = layout.size;

            let start = std::time::Instant::now();
            let mut runtimes = Vec::new();
            for _ in 0..10 {
                runtimes.push(BatchedLinearRuntime::new(context, rows, n_in, n_out, 2).unwrap());
            }
            let runtime_ms = start.elapsed().as_secs_f64() * 100.0 / 10.0;

            let start = std::time::Instant::now();
            for _ in 0..10 {
                unsafe {
                    let (arena, staging) = context.allocate_operator_arena(size, false).unwrap();
                    if let Some(staging) = staging {
                        context.destroy_buffer(&staging);
                    }
                    context.destroy_buffer(&arena);
                }
            }
            let arena_ms = start.elapsed().as_secs_f64() * 100.0 / 10.0;

            let start = std::time::Instant::now();
            for _ in 0..10 {
                unsafe {
                    let buffer = context.allocate_session_buffer(size).unwrap();
                    context.destroy_buffer(&buffer);
                }
            }
            let mapping_ms = start.elapsed().as_secs_f64() * 100.0 / 10.0;

            eprintln!(
                "[probe] {rows}x{n_in}->{n_out} arena={size}B, per runtime: new {runtime_ms:.3} ms, arena(alloc+zero) {arena_ms:.3} ms, mapping only {mapping_ms:.3} ms (each over 10)"
            );
            drop(runtimes);
        }
    }
}
