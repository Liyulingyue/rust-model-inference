//! Vision forward path for EmbeddingGemma-2 (SigLIP-style + axial RoPE).
//!
//! 16-layer ViT with:
//! - patch_size=16, spatial_merge_size=3
//! - hidden_size=768, intermediate_size=3072, head_count=12 (head_dim=64)
//! - axial RoPE with rope_theta=100.0 (rope_type=axial)
//! - position_embedding_size=10240 (max h, w grid positions)
//! - 4-norm sandwich: input_layernorm, post_attention_layernorm,
//!   pre_feedforward_layernorm, post_feedforward_layernorm
//! - Q/K RMSNorm (per-head)
//!
//! Forward: image (H, W, 3) → patch_embed → add 2D positional embeddings →
//! 16 ViT blocks → spatial merge (groups of 3×3 → 1) → 280 soft tokens →
//! `vision_embed.weight` projection to the text hidden space (512).
//!
//! Image preprocessing:
//! - resize to image_size × image_size (default 768)
//! - per-patch: pixel 16×16×3 → linear (3*16*16 → 768) + bias
//! - patches arranged in (n_patches_y, n_patches_x) = (image/patch) grid
//! - patch_pos: rows × cols (each (h, w) gets pos = position_embedding[h, w])
//! - spatial merge: every (merge × merge) block of patches becomes 1 token

use crate::core::tensor::TensorSource;
use crate::core::thread_pool::ComputePool;
use crate::ops::kernel::{QuantizedTensor, Weight};
use std::sync::Arc;

pub const RMS_NORM_EPS: f32 = 1e-6;

/// Queries per attention task. A block of queries shares each K vector, so
/// the key traffic is divided by the block size; the score rows stay one per
/// query, which is what keeps a single (query, head) pair's reduction order.
///
/// 16 measured as good as 8 and 32 on the tower's 768x768 shape (2304
/// patches): the block's score rows are 16 x 2304 floats, which stays in L2,
/// and the K traffic is already divided enough that a wider block only
/// costs score-row traffic.
const ATTENTION_QUERY_BLOCK: usize = 16;

#[derive(Debug, Clone)]
pub struct EmbeddingGemmaVisionConfig {
    pub depth: usize,
    pub embd: usize,
    pub intermediate_size: usize,
    pub head_count: usize,
    pub head_dim: usize,
    pub patch_size: usize,
    pub spatial_merge_size: usize,
    pub projection_dim: usize,
    pub position_embedding_size: usize,
    pub default_output_length: usize,
    pub rope_theta: f32,
    pub image_mean: [f32; 3],
    pub image_std: [f32; 3],
}

fn validate_clip_identity<S: TensorSource + ?Sized>(source: &S) -> Result<(), String> {
    let arch = source
        .metadata("general.architecture")
        .and_then(|value| value.to_string_val())
        .ok_or("mmproj is missing general.architecture")?;
    if arch != "clip" {
        return Err(format!(
            "mmproj architecture {arch:?} is not supported; expected \"clip\""
        ));
    }
    let projector = source
        .metadata("clip.vision.projector_type")
        .and_then(|value| value.to_string_val())
        .ok_or("mmproj is missing clip.vision.projector_type")?;
    if projector != "gemma4v" {
        return Err(format!(
            "mmproj projector {projector:?} is not supported; expected \"gemma4v\""
        ));
    }
    Ok(())
}

impl EmbeddingGemmaVisionConfig {
    pub fn from_metadata<S: TensorSource + ?Sized>(source: &S) -> Result<Self, String> {
        let get = |key: &str| -> Result<usize, String> {
            source
                .metadata(key)
                .and_then(|v| v.to_u64())
                .and_then(|v| v.try_into().ok())
                .ok_or_else(|| format!("Missing metadata: {key}"))
        };
        let depth = get("gemma4-embedding.vision.depth")?;
        let embd = get("gemma4-embedding.vision.embedding_length")?;
        let intermediate_size = get("gemma4-embedding.vision.feed_forward_length")?;
        let head_count = get("gemma4-embedding.vision.attention.head_count")?;
        let patch_size = get("gemma4-embedding.vision.patch_size")?;
        let merge = get("gemma4-embedding.vision.spatial_merge_size")?;
        let projection_dim = get("gemma4-embedding.vision.projection_dim")?;
        let position_embedding_size = get("gemma4-embedding.vision.position_embedding_size")?;
        let default_output_length = get("gemma4-embedding.vision.default_output_length")?;
        let image_mean = [0.5f32, 0.5, 0.5];
        let image_std = [0.5f32, 0.5, 0.5];
        Ok(Self {
            depth,
            embd,
            intermediate_size,
            head_count,
            head_dim: embd / head_count,
            patch_size,
            spatial_merge_size: merge,
            projection_dim,
            position_embedding_size,
            default_output_length,
            rope_theta: 100.0,
            image_mean,
            image_std,
        })
    }

    /// Parse the `clip.vision.*` metadata of a llama.cpp `clip` mmproj whose
    /// `clip.vision.projector_type` is `gemma4v` (WorldSeek-Embedding-Mini).
    ///
    /// Unlike the single-GGUF contract, the mmproj does not carry the merge
    /// size or the soft-token budget: both come from the gemma4v/e2b clip
    /// convention (`pooling_kernel_size = 3`, `max_soft_tokens = 280`), and
    /// the position table size is read from the tensor itself.
    pub fn from_clip_metadata<S: TensorSource + ?Sized>(
        source: &S,
        max_soft_tokens: usize,
    ) -> Result<Self, String> {
        validate_clip_identity(source)?;
        let get = |key: &str| -> Result<usize, String> {
            source
                .metadata(key)
                .and_then(|v| v.to_u64())
                .and_then(|v| v.try_into().ok())
                .ok_or_else(|| format!("Missing metadata: {key}"))
        };
        let depth = get("clip.vision.block_count")?;
        let embd = get("clip.vision.embedding_length")?;
        let intermediate_size = get("clip.vision.feed_forward_length")?;
        let head_count = get("clip.vision.attention.head_count")?;
        let patch_size = get("clip.vision.patch_size")?;
        let projection = get("clip.vision.projection_dim")?;
        let position_size = source
            .tensor_info("v.position_embd.weight")
            .map(|info| info.dims.get(1).copied().unwrap_or(0) as usize)
            .ok_or("Missing tensor: v.position_embd.weight")?;
        Ok(Self {
            depth,
            embd,
            intermediate_size,
            head_count,
            head_dim: embd / head_count,
            patch_size,
            spatial_merge_size: 3,
            projection_dim: projection,
            position_embedding_size: position_size,
            default_output_length: max_soft_tokens,
            rope_theta: 100.0,
            image_mean: [0.0f32, 0.0, 0.0],
            image_std: [1.0f32, 1.0, 1.0],
        })
    }
}

fn decode_f32(data: &[u8], expected: usize) -> Result<Vec<f32>, String> {
    let n = data.len() / 4;
    if n != expected {
        return Err(format!(
            "f32 payload length mismatch: {} != {expected}",
            data.len() / 4
        ));
    }
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let bits = u32::from_le_bytes([
            data[i * 4],
            data[i * 4 + 1],
            data[i * 4 + 2],
            data[i * 4 + 3],
        ]);
        out.push(f32::from_bits(bits));
    }
    Ok(out)
}

/// 1-D BF16 dequant (for RMSNorm/affine weights and 1-D scalars).
fn dequant_bf16_to_f32(raw: &[u8], n: usize) -> Vec<f32> {
    if raw.len() < n * 2 {
        panic!(
            "dequant_bf16_to_f32: payload {} bytes < {} expected",
            raw.len(),
            n * 2
        );
    }
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let bits = u16::from_le_bytes([raw[i * 2], raw[i * 2 + 1]]);
        out.push(f32::from_bits((bits as u32) << 16));
    }
    out
}

/// Linear weight dequant. GGUF stores as `[n_in, n_out]` row-major;
/// transpose to PyTorch `[n_out, n_in]` for our Linear::forward loop.
fn dequant_bf16_to_f32_linear(raw: &[u8], n_in: usize, n_out: usize) -> Vec<f32> {
    let n = n_in * n_out;
    // The converter preserves the source PyTorch [out, in] payload. GGUF
    // reverses only the dimension metadata, so Linear can consume it directly.
    dequant_bf16_to_f32(raw, n)
}

#[cfg(test)]
mod tests {
    use super::{
        dequant_bf16_to_f32_linear, EmbeddingGemmaVisionConfig, EmbeddingGemmaVisionModel, Linear,
        VisionLayer,
    };
    use crate::core::tensor::{GGMLType, MetaValue, TensorInfo, TensorSource};
    use crate::core::thread_pool::ComputePool;
    use crate::ops::kernel::{QuantizedTensor, Weight};
    use std::sync::Arc;

    #[test]
    fn linear_bf16_payload_keeps_pytorch_row_order() {
        let values = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
        let raw: Vec<u8> = values
            .iter()
            .flat_map(|value| half::bf16::from_f32(*value).to_bits().to_le_bytes())
            .collect();
        assert_eq!(dequant_bf16_to_f32_linear(&raw, 3, 2), values);
    }

    /// An empty source: the attention test never reads a tensor.
    struct EmptySource;

    impl TensorSource for EmptySource {
        fn metadata(&self, _: &str) -> Option<&MetaValue> {
            None
        }
        fn tensor_info(&self, _: &str) -> Option<&TensorInfo> {
            None
        }
        fn tensor_slice(&self, _: &str) -> Option<&[u8]> {
            None
        }
    }

    static EMPTY_SOURCE: std::sync::OnceLock<Arc<dyn TensorSource>> = std::sync::OnceLock::new();

    fn empty_source<'a>() -> &'a Arc<dyn TensorSource> {
        EMPTY_SOURCE.get_or_init(|| Arc::new(EmptySource))
    }

    fn pseudo_random_bytes(seed: u64, len: usize) -> Vec<u8> {
        let mut state = seed | 1;
        (0..len)
            .map(|_| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (state >> 33) as u8
            })
            .collect()
    }

    struct OneTensorSource {
        info: TensorInfo,
        data: Vec<u8>,
    }

    impl TensorSource for OneTensorSource {
        fn metadata(&self, _: &str) -> Option<&MetaValue> {
            None
        }
        fn tensor_info(&self, name: &str) -> Option<&TensorInfo> {
            (name == "w").then_some(&self.info)
        }
        fn tensor_slice(&self, name: &str) -> Option<&[u8]> {
            (name == "w").then_some(self.data.as_slice())
        }
    }

    struct ClipIdentitySource {
        arch: Option<MetaValue>,
        projector: Option<MetaValue>,
    }

    impl TensorSource for ClipIdentitySource {
        fn metadata(&self, key: &str) -> Option<&MetaValue> {
            match key {
                "general.architecture" => self.arch.as_ref(),
                "clip.vision.projector_type" => self.projector.as_ref(),
                _ => None,
            }
        }

        fn tensor_info(&self, _: &str) -> Option<&TensorInfo> {
            None
        }

        fn tensor_slice(&self, _: &str) -> Option<&[u8]> {
            None
        }
    }

    #[test]
    fn clip_identity_rejects_wrong_architecture_and_projector() {
        let wrong_arch = ClipIdentitySource {
            arch: Some(MetaValue::String("gemma4-embedding".into())),
            projector: Some(MetaValue::String("gemma4v".into())),
        };
        let error = EmbeddingGemmaVisionConfig::from_clip_metadata(&wrong_arch, 280)
            .expect_err("a single-GGUF model must not load as a clip mmproj");
        assert!(error.contains("architecture") && error.contains("clip"));

        let wrong_projector = ClipIdentitySource {
            arch: Some(MetaValue::String("clip".into())),
            projector: Some(MetaValue::String("qwen3vl_merger".into())),
        };
        let error = EmbeddingGemmaVisionConfig::from_clip_metadata(&wrong_projector, 280)
            .expect_err("another clip projector must be rejected");
        assert!(error.contains("projector") && error.contains("gemma4v"));

        let missing_projector = ClipIdentitySource {
            arch: Some(MetaValue::String("clip".into())),
            projector: None,
        };
        let error = EmbeddingGemmaVisionConfig::from_clip_metadata(&missing_projector, 280)
            .expect_err("a clip mmproj without a projector identity must be rejected");
        assert!(error.contains("clip.vision.projector_type"));
    }

    #[test]
    fn mmproj_loader_keeps_quantized_weights_borrowed() {
        use crate::ops::kernel::Kernel;

        let cases: &[(GGMLType, usize, usize)] = &[
            (GGMLType::Q2K, 256, 4),
            (GGMLType::Q3K, 256, 4),
            (GGMLType::Q4K, 256, 4),
            (GGMLType::Q5K, 256, 4),
            (GGMLType::Q6K, 256, 4),
            (GGMLType::Q8_0, 64, 3),
            (GGMLType::F16, 64, 3),
            (GGMLType::F32, 16, 2),
            (GGMLType::BF16, 16, 2),
        ];
        for (index, &(qtype, n_in, n_out)) in cases.iter().enumerate() {
            let (block_elements, block_bytes) = qtype.type_traits();
            let row_bytes = n_in / block_elements * block_bytes;
            let data = pseudo_random_bytes(0x51A7 + index as u64, n_out * row_bytes);
            let source = OneTensorSource {
                info: TensorInfo {
                    name: "w".to_string(),
                    dims: vec![n_in as u64, n_out as u64],
                    ggml_type: qtype,
                    offset: 0,
                },
                data,
            };
            let linear = super::linear_from_gguf(&source, "w", n_in, n_out).unwrap();
            assert_eq!(linear.weight.ggml_type, qtype, "{qtype:?}");
            assert_eq!(linear.weight.n_in, n_in);
            assert_eq!(linear.weight.n_out, n_out);
            assert_eq!(
                linear.weight.kernel.weight_bytes(),
                Some(source.data.as_slice()),
                "{qtype:?}: the loader must keep the GGUF bytes borrowed"
            );
        }
    }

    /// The pre-blocking attention, kept as the A/B reference. It is one
    /// (query, head) task at a time with a scalar value reduction -- the form
    /// `cpu_attention` had before the query blocks.
    fn reference_attention(
        q: &[f32],
        k: &[f32],
        v: &[f32],
        n_patches: usize,
        embd: usize,
        n_head: usize,
        head_dim: usize,
        attn_out: &mut [f32],
    ) {
        for task in 0..n_patches * n_head {
            let i = task / n_head;
            let head_off = (task % n_head) * head_dim;
            let q_i = &q[i * embd + head_off..][..head_dim];
            let mut scores = vec![0.0f32; n_patches];
            for j in 0..n_patches {
                let k_j = &k[j * embd + head_off..][..head_dim];
                scores[j] = crate::ops::dot_f32(q_i, k_j, head_dim);
            }
            crate::ops::softmax::softmax_inplace(&mut scores);
            let out_i = &mut attn_out[i * embd + head_off..][..head_dim];
            for value in out_i.iter_mut() {
                *value = 0.0;
            }
            for j in 0..n_patches {
                let v_j = &v[j * embd + head_off..][..head_dim];
                for d in 0..head_dim {
                    out_i[d] += scores[j] * v_j[d];
                }
            }
        }
    }

    /// A one-layer tower whose weights borrow the caller's bytes. Only the
    /// attention is exercised, so the projections are zero and the attention
    /// output is the identity projection.
    fn synthetic_model<'a>(
        zero_bytes: &'a [u8],
        identity_bytes: &'a [u8],
        pool: Arc<ComputePool>,
    ) -> EmbeddingGemmaVisionModel<'a> {
        let zero = || Linear {
            weight: Weight::from_quantized(QuantizedTensor::from_bytes(
                zero_bytes,
                GGMLType::F32,
                2,
                2,
            )),
        };
        let identity = || Linear {
            weight: Weight::from_quantized(QuantizedTensor::from_bytes(
                identity_bytes,
                GGMLType::F32,
                2,
                2,
            )),
        };
        EmbeddingGemmaVisionModel {
            config: EmbeddingGemmaVisionConfig {
                depth: 1,
                embd: 2,
                intermediate_size: 2,
                head_count: 1,
                head_dim: 2,
                patch_size: 16,
                spatial_merge_size: 3,
                projection_dim: 2,
                position_embedding_size: 8,
                default_output_length: 1,
                rope_theta: 100.0,
                image_mean: [0.5; 3],
                image_std: [0.5; 3],
            },
            source: empty_source(),
            pool,
            #[cfg(feature = "vulkan")]
            device: std::cell::RefCell::new(None),
            patch_input_proj: zero(),
            position_embedding_table: vec![0.0; 2 * 8 * 2],
            layers: vec![VisionLayer {
                input_layernorm: vec![1.0; 2],
                attn_q_w: zero(),
                attn_k_w: zero(),
                attn_v_w: identity(),
                attn_out: identity(),
                attn_q_norm: vec![1.0; 2],
                attn_k_norm: vec![1.0; 2],
                post_attention_layernorm: vec![1.0; 2],
                pre_ffn_norm: vec![1.0; 2],
                ffn_gate: zero(),
                ffn_up: zero(),
                ffn_down: zero(),
                post_ffn_norm: vec![1.0; 2],
            }],
            vision_embed: zero(),
        }
    }

    fn attention_model(
        embd: usize,
        n_head: usize,
        head_dim: usize,
        pool: Arc<ComputePool>,
    ) -> EmbeddingGemmaVisionModel<'static> {
        let dummy = || Linear {
            weight: Weight::from_quantized(QuantizedTensor::F32 {
                data: vec![0.0],
                n_in: 1,
                n_out: 1,
            }),
        };
        EmbeddingGemmaVisionModel {
            config: EmbeddingGemmaVisionConfig {
                depth: 1,
                embd,
                intermediate_size: embd,
                head_count: n_head,
                head_dim,
                patch_size: 16,
                spatial_merge_size: 3,
                projection_dim: embd,
                position_embedding_size: 8,
                default_output_length: 1,
                rope_theta: 100.0,
                image_mean: [0.5; 3],
                image_std: [0.5; 3],
            },
            source: empty_source(),
            pool,
            #[cfg(feature = "vulkan")]
            device: std::cell::RefCell::new(None),
            patch_input_proj: dummy(),
            position_embedding_table: Vec::new(),
            layers: vec![VisionLayer {
                input_layernorm: vec![1.0; embd],
                attn_q_w: dummy(),
                attn_k_w: dummy(),
                attn_v_w: dummy(),
                attn_out: dummy(),
                attn_q_norm: vec![1.0; head_dim],
                attn_k_norm: vec![1.0; head_dim],
                post_attention_layernorm: vec![1.0; embd],
                pre_ffn_norm: vec![1.0; embd],
                ffn_gate: dummy(),
                ffn_up: dummy(),
                ffn_down: dummy(),
                post_ffn_norm: vec![1.0; embd],
            }],
            vision_embed: dummy(),
        }
    }

    /// The pre-head-major blocked attention, kept as the A/B reference for the
    /// Google single-GGUF vision path that shares `cpu_attention`.
    fn strided_blocked_attention(
        q: &[f32],
        k: &[f32],
        v: &[f32],
        n_patches: usize,
        embd: usize,
        n_head: usize,
        head_dim: usize,
        output: &mut [f32],
    ) {
        let query_blocks = n_patches.div_ceil(super::ATTENTION_QUERY_BLOCK);
        let tasks = query_blocks * n_head;
        let mut rows = vec![0.0f32; super::ATTENTION_QUERY_BLOCK * n_patches];
        for task in 0..tasks {
            let head = task / query_blocks;
            let block = task % query_blocks;
            let query_base = block * super::ATTENTION_QUERY_BLOCK;
            let query_count = (n_patches - query_base).min(super::ATTENTION_QUERY_BLOCK);
            let head_off = head * head_dim;
            for patch in 0..n_patches {
                let key = &k[patch * embd + head_off..][..head_dim];
                for local in 0..query_count {
                    let query = query_base + local;
                    let query_row = &q[query * embd + head_off..][..head_dim];
                    rows[local * n_patches + patch] = crate::ops::dot_f32(query_row, key, head_dim);
                }
            }
            for local in 0..query_count {
                let query = query_base + local;
                let row = &mut rows[local * n_patches..(local + 1) * n_patches];
                crate::ops::softmax::softmax_inplace(row);
                let out = &mut output[query * embd + head_off..][..head_dim];
                out.fill(0.0);
                crate::ops::attention_value_reduce(
                    v, row, out, 0, embd, head_off, n_patches, head_dim,
                );
            }
        }
    }

    fn f32_bytes(rows: [f32; 4]) -> Vec<u8> {
        let mut bytes = Vec::new();
        for value in rows {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        bytes
    }

    /// The FFN activation over the pool must produce the bits the serial
    /// scalar loop produced.
    ///
    /// The old form was `gate[j] = gelu(gate[j]) * up[j]`; the new one is
    /// `up[j] *= gelu(gate[j])`. The product is the same and IEEE
    /// multiplication is commutative, so the two agree bit for bit -- and
    /// the pool width cannot move a bit either, because every element is
    /// independent of every other.
    #[test]
    fn the_pooled_activation_matches_the_serial_one_bitwise() {
        let len = 4099usize;
        let mut state = 0x1234_5678u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let gate: Vec<f32> = (0..len)
            .map(|_| (next() as f32 / u64::MAX as f32) * 12.0 - 6.0)
            .collect();
        let up: Vec<f32> = (0..len)
            .map(|_| (next() as f32 / u64::MAX as f32) * 4.0 - 2.0)
            .collect();

        // The serial form.
        let mut expected = gate.clone();
        for index in 0..len {
            expected[index] = crate::ops::activation::gelu(expected[index]) * up[index];
        }

        for threads in [1usize, 2, 8] {
            let pool = ComputePool::new(threads);
            let mut actual = up.clone();
            let gate_ptr = gate.as_ptr();
            let up_ptr = actual.as_mut_ptr();
            pool.compute(move |ith, nth| {
                let (start, end) = crate::ops::kernel::f32::scalar::row_range(len, ith, nth);
                if start >= end {
                    return;
                }
                unsafe {
                    let gate = std::slice::from_raw_parts(gate_ptr.add(start), end - start);
                    let up = std::slice::from_raw_parts_mut(up_ptr.add(start), end - start);
                    crate::ops::activation::gelu_mul_inplace(gate, up);
                }
            });
            for (index, (a, b)) in actual.iter().zip(&expected).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "pool width {threads} moved element {index}"
                );
            }
        }
    }

    /// The blocked attention must stay within the declared error bound of the
    /// old one, and the pool width must not move it at all.
    ///
    /// The QK products and the softmax are produced in the same order, so the
    /// only difference is the value reduction: the shared
    /// `attention_value_reduce` accumulates with FMA on AVX2, the old form
    /// accumulated `out[d] += score * v[d]`. The bound is the one the device
    /// attention check uses, scaled by the number of keys.
    #[test]
    fn vision_attention_matches_the_reference_order() {
        // 19 patches is one full block of 16 plus a partial one, so the
        // block's tail is exercised too.
        let n_patches = 19usize;
        let embd = 2usize;
        let n_head = 1usize;
        let head_dim = 2usize;
        let mut state = 0x1234_5678u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let q: Vec<f32> = (0..n_patches * embd)
            .map(|_| (next() as f32 / u64::MAX as f32) * 2.0 - 1.0)
            .collect();
        let k = q.clone();
        let v = q.clone();
        let mut expected = vec![0.0f32; n_patches * embd];
        reference_attention(&q, &k, &v, n_patches, embd, n_head, head_dim, &mut expected);
        let scale = expected
            .iter()
            .fold(0.0f32, |peak, value| peak.max(value.abs()))
            .max(1.0e-6);
        let keys = (n_patches as f32 / 64.0).sqrt().max(1.0);
        let limit = 1.0e-4 * scale * keys;

        let zero_bytes = f32_bytes([0.0; 4]);
        let identity_bytes = f32_bytes([1.0, 0.0, 0.0, 1.0]);
        let mut first: Option<Vec<f32>> = None;
        for threads in [1usize, 2, 8] {
            let model = synthetic_model(
                &zero_bytes,
                &identity_bytes,
                Arc::new(ComputePool::new(threads)),
            );
            let mut actual = vec![0.0f32; n_patches * embd];
            model.cpu_attention(&q, &k, &v, n_patches, &mut actual);
            for (index, (a, b)) in actual.iter().zip(&expected).enumerate() {
                let difference = (a - b).abs();
                assert!(
                    difference <= limit,
                    "pool width {threads} moved element {index} by {difference} (limit {limit})"
                );
            }
            // The tasks partition (head, query block), so one worker owns a
            // whole block and the pool width cannot move a bit.
            match &first {
                None => first = Some(actual),
                Some(first) => {
                    for (index, (a, b)) in actual.iter().zip(first).enumerate() {
                        assert_eq!(
                            a.to_bits(),
                            b.to_bits(),
                            "pool width {threads} moved element {index}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn head_major_attention_matches_pre_optimization_bits() {
        let n_patches = 35usize;
        let embd = 768usize;
        let n_head = 12usize;
        let head_dim = 64usize;
        let mut state = 0x5EED_1234u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let values: Vec<f32> = (0..n_patches * embd)
            .map(|_| (next() as f32 / u64::MAX as f32) * 2.0 - 1.0)
            .collect();
        let q = values.clone();
        let k = values.iter().map(|value| value * 0.5).collect::<Vec<_>>();
        let v = values.iter().map(|value| value - 0.25).collect::<Vec<_>>();

        let mut expected = vec![0.0f32; n_patches * embd];
        strided_blocked_attention(&q, &k, &v, n_patches, embd, n_head, head_dim, &mut expected);

        for threads in [1usize, 2, 8] {
            let model =
                attention_model(embd, n_head, head_dim, Arc::new(ComputePool::new(threads)));
            let mut actual = vec![0.0f32; n_patches * embd];
            model.cpu_attention(&q, &k, &v, n_patches, &mut actual);
            for (index, (actual, expected)) in actual.iter().zip(&expected).enumerate() {
                assert_eq!(
                    actual.to_bits(),
                    expected.to_bits(),
                    "threads={threads}, element={index}"
                );
            }
        }
    }

    #[test]
    fn batched_qk_scores_match_dot_f32() {
        let n_patches = 19usize;
        let head_dim = 64usize;
        let query_base = 3usize;
        let query_count = 6usize;
        let mut state = 0xCAFE_BABEu64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let q: Vec<f32> = (0..n_patches * head_dim)
            .map(|_| (next() as f32 / u64::MAX as f32) * 2.0 - 1.0)
            .collect();
        let k: Vec<f32> = (0..n_patches * head_dim)
            .map(|_| (next() as f32 / u64::MAX as f32) * 2.0 - 1.0)
            .collect();
        let mut rows = vec![0.0f32; query_count * n_patches];
        super::qk_scores_block(
            &q,
            &k,
            head_dim,
            n_patches,
            query_base,
            query_count,
            &mut rows,
        );
        for local in 0..query_count {
            let query = &q[(query_base + local) * head_dim..][..head_dim];
            for patch in 0..n_patches {
                let key = &k[patch * head_dim..][..head_dim];
                let expected = crate::ops::dot_f32(query, key, head_dim);
                assert_eq!(
                    rows[local * n_patches + patch].to_bits(),
                    expected.to_bits(),
                    "query {local}, patch {patch}"
                );
            }
        }
    }
}

/// One linear projection over the borrowed GGUF bytes.
///
/// The vision tower's tensors are stored with their GGUF dims reversed
/// (`[n_out, n_in]`, see the converter), so the loader takes the semantic
/// shape and lets `Weight` keep the bytes as they are.
struct Linear<'a> {
    weight: Weight<'a>,
}

impl Linear<'_> {
    /// A single row. The device's per-submission fence costs more than one
    /// row of arithmetic, so this stays on the shared kernel.
    fn forward(&self, input: &[f32], output: &mut [f32]) {
        debug_assert_eq!(input.len(), self.weight.n_in, "Linear::forward input shape");
        debug_assert_eq!(
            output.len(),
            self.weight.n_out,
            "Linear::forward output shape"
        );
        self.weight
            .kernel
            .forward_batched(input, output, self.weight.n_in, self.weight.n_out);
    }

    /// A whole row batch: the device first, then the shared kernel with the
    /// rows partitioned over the pool.
    fn forward_rows(&self, pool: &ComputePool, input: &[f32], output: &mut [f32], rows: usize) {
        debug_assert_eq!(input.len(), rows * self.weight.n_in);
        debug_assert_eq!(output.len(), rows * self.weight.n_out);
        // The GPU K-quant shaders read a whole weight row per token (the
        // Q3_K shader is one token per workgroup; the Q4_K/Q5_K row kernel is
        // the default and the tiled DP4A path is off by default). On a large
        // batch that re-reads every weight row per token and loses to the CPU
        // NEON kernels: the 1584-patch vision tower took ~28 s on the device
        // against ~3 s on the host. Keep big quantized batches on the host.
        #[cfg(feature = "vulkan")]
        let quantized_large_batch = rows >= 64
            && !matches!(
                self.weight.ggml_type,
                crate::core::tensor::GGMLType::F32
                    | crate::core::tensor::GGMLType::F16
                    | crate::core::tensor::GGMLType::BF16
            );
        #[cfg(feature = "vulkan")]
        if !quantized_large_batch && self.weight.try_vulkan_rows(input, output, rows, Some(pool)) {
            return;
        }
        // The batched device path above either took the whole batch or
        // declined it. The per-row CPU kernels hand quantized work to the
        // device one token at a time, which costs far more than the batch
        // they declined, so the fallback stays on the CPU.
        #[cfg(feature = "vulkan")]
        let _cpu_scope = crate::core::thread_pool::ComputePool::disable_gpu_matmul_for_scope();
        let n_in = self.weight.n_in;
        let n_out = self.weight.n_out;
        let input_ptr = input.as_ptr();
        let output_ptr = output.as_mut_ptr();
        pool.compute(move |ith, nth| {
            let (start, end) = crate::ops::kernel::f32::scalar::row_range(rows, ith, nth);
            if start >= end {
                return;
            }
            // SAFETY: the caller checked the lengths; each worker owns a
            // disjoint row range and the kernel writes only its own rows.
            unsafe {
                let input_slice =
                    std::slice::from_raw_parts(input_ptr.add(start * n_in), (end - start) * n_in);
                let output_slice = std::slice::from_raw_parts_mut(
                    output_ptr.add(start * n_out),
                    (end - start) * n_out,
                );
                self.weight
                    .kernel
                    .forward_batched(input_slice, output_slice, n_in, n_out);
            }
        });
    }
}

/// The device-side attention: an arena with the q/k/v and the output.
///
/// The vision tower attends in both directions over every patch, so the
/// runtime is driven with `causal: false` and the unit scale Gemma4 uses.
#[cfg(feature = "vulkan")]
struct DeviceAttention {
    runtime: crate::vulkan::ops::AttentionRuntime,
    rows: usize,
}

#[cfg(feature = "vulkan")]
impl DeviceAttention {
    fn new(config: &EmbeddingGemmaVisionConfig, rows: usize) -> Option<Self> {
        let context = crate::ops::get_vulkan_context()?;
        let heads = config.head_count;
        let width = heads * config.head_dim;
        let runtime =
            crate::vulkan::ops::AttentionRuntime::new(context, (rows * width, rows * width))
                .ok()?;
        Some(Self { runtime, rows })
    }
}

fn linear_from_gguf<'a>(
    source: &'a dyn TensorSource,
    name: &str,
    n_in: usize,
    n_out: usize,
) -> Result<Linear<'a>, String> {
    let info = source
        .tensor_info(name)
        .ok_or_else(|| format!("Missing tensor: {name}"))?;
    if info.dims != [n_in as u64, n_out as u64] {
        return Err(format!(
            "{name}: shape {:?} != [n_in={n_in}, n_out={n_out}]",
            info.dims
        ));
    }
    let bytes = source
        .tensor_slice(name)
        .ok_or_else(|| format!("Missing tensor: {name}"))?;
    let expected = usize::try_from(info.checked_nbytes().unwrap_or(u64::MAX))
        .map_err(|_| format!("Invalid tensor byte size: {name}"))?;
    if bytes.len() != expected {
        return Err(format!("Invalid tensor data length for {name}"));
    }
    Ok(Linear {
        weight: Weight::from_quantized(QuantizedTensor::from_bytes(
            bytes,
            info.ggml_type,
            n_in,
            n_out,
        )),
    })
}

struct VisionLayer<'a> {
    input_layernorm: Vec<f32>,
    attn_q_w: Linear<'a>,
    attn_k_w: Linear<'a>,
    attn_v_w: Linear<'a>,
    attn_out: Linear<'a>,
    attn_q_norm: Vec<f32>,
    attn_k_norm: Vec<f32>,
    post_attention_layernorm: Vec<f32>,
    pre_ffn_norm: Vec<f32>,
    ffn_gate: Linear<'a>,
    ffn_up: Linear<'a>,
    ffn_down: Linear<'a>,
    post_ffn_norm: Vec<f32>,
}

fn qk_scores_block(
    q: &[f32],
    k: &[f32],
    head_dim: usize,
    n_patches: usize,
    query_base: usize,
    query_count: usize,
    rows: &mut [f32],
) {
    let mut local = 0;
    while local + 4 <= query_count {
        let q_start = (query_base + local) * head_dim;
        let queries = &q[q_start..q_start + 4 * head_dim];
        for patch in 0..n_patches {
            let key = &k[patch * head_dim..(patch + 1) * head_dim];
            let scores = crate::ops::dot_f32_4_queries(queries, key, head_dim);
            for (offset, score) in scores.into_iter().enumerate() {
                rows[(local + offset) * n_patches + patch] = score;
            }
        }
        local += 4;
    }
    while local < query_count {
        let query = &q[(query_base + local) * head_dim..][..head_dim];
        for patch in 0..n_patches {
            let key = &k[patch * head_dim..][..head_dim];
            rows[local * n_patches + patch] = crate::ops::dot_f32(query, key, head_dim);
        }
        local += 1;
    }
}

pub struct EmbeddingGemmaVisionModel<'a> {
    pub config: EmbeddingGemmaVisionConfig,
    pub(super) source: &'a Arc<dyn TensorSource>,
    pub(super) pool: Arc<ComputePool>,
    /// The device attention, built on first use. `None` until then and after
    /// any failure, in which case the layer falls back to the CPU.
    #[cfg(feature = "vulkan")]
    device: std::cell::RefCell<Option<DeviceAttention>>,
    pub(super) patch_input_proj: Linear<'a>,
    /// `vision.position_embedding_table` shape `(2, position_embedding_size,
    /// embd)` — separate (h, w) tables. We read it as a flat F32 vector.
    pub(super) position_embedding_table: Vec<f32>,
    pub(super) layers: Vec<VisionLayer<'a>>,
    pub(super) vision_embed: Linear<'a>,
}

impl<'a> EmbeddingGemmaVisionModel<'a> {
    pub fn from_source(
        source: &'a Arc<dyn TensorSource>,
        n_threads: usize,
    ) -> Result<Self, String> {
        let config = EmbeddingGemmaVisionConfig::from_metadata(source.as_ref())?;
        let pool = Arc::new(ComputePool::new(n_threads.max(1)));

        // patch_input_proj: stored as `[embd, in_channels * patch * patch]`.
        // GGUF stores `[embd, 3*16*16]` (reversed: last dim first).
        let pe_info = source
            .tensor_info("vision.patch_input_proj.weight")
            .ok_or("Missing tensor: vision.patch_input_proj.weight")?;
        if pe_info.dims.len() != 2 {
            return Err(format!(
                "vision.patch_input_proj.weight dims {:?} (expected 2)",
                pe_info.dims
            ));
        }
        let pe_raw = source
            .tensor_slice("vision.patch_input_proj.weight")
            .ok_or("Missing tensor: vision.patch_input_proj.weight")?;
        // Convert GGUF storage [embd, in_features] → [out, in].
        let embd = config.embd;
        let in_features = (config.patch_size * config.patch_size * 3) as u64;
        if pe_info.dims[0] as u64 != embd as u64 || pe_info.dims[1] as u64 != in_features {
            return Err(format!(
                "patch_input_proj dims {:?} != [{}, {}]",
                pe_info.dims, embd, in_features
            ));
        }
        let in_features_usize = in_features as usize;
        let patch_input_proj = Linear {
            weight: Weight::from_quantized(QuantizedTensor::from_bytes(
                pe_raw,
                pe_info.ggml_type,
                in_features_usize,
                embd,
            )),
        };

        // position_embedding_table: shape `(2, position_embedding_size, embd)`.
        // Flatten to a 2D access pattern: rows 0..position_embedding_size are h,
        // rows position_embedding_size..2*position_embedding_size are w.
        let pos_raw = source
            .tensor_slice("vision.position_embedding_table")
            .ok_or("Missing tensor: vision.position_embedding_table")?;
        let expected_pos = 2 * config.position_embedding_size * embd;
        let position_embedding_table = dequant_bf16_to_f32(pos_raw, expected_pos);

        let mut layers = Vec::with_capacity(config.depth);
        for i in 0..config.depth {
            let blk =
                |suffix: &str| -> Result<String, String> { Ok(format!("vision.blk.{i}.{suffix}")) };
            let ln1 = decode_f32(
                source
                    .tensor_slice(&blk("ln1.weight")?)
                    .ok_or_else(|| "Missing ln1.weight".to_string())?,
                embd,
            )?;
            // attn_q/k/v are separate (not fused QKV).
            let attn_q_w = linear_from_gguf(source.as_ref(), &blk("attn_q.weight")?, embd, embd)?;
            let attn_k_w = linear_from_gguf(source.as_ref(), &blk("attn_k.weight")?, embd, embd)?;
            let attn_v_w = linear_from_gguf(source.as_ref(), &blk("attn_v.weight")?, embd, embd)?;
            let out = linear_from_gguf(source.as_ref(), &blk("attn_output.weight")?, embd, embd)?;
            let qn = decode_f32(
                source
                    .tensor_slice(&blk("attn_q_norm.weight")?)
                    .ok_or_else(|| "Missing attn_q_norm.weight".to_string())?,
                config.head_dim,
            )?;
            let kn = decode_f32(
                source
                    .tensor_slice(&blk("attn_k_norm.weight")?)
                    .ok_or_else(|| "Missing attn_k_norm.weight".to_string())?,
                config.head_dim,
            )?;
            let post_attn = decode_f32(
                source
                    .tensor_slice(&blk("post_attention_norm.weight")?)
                    .ok_or_else(|| "Missing post_attention_norm.weight".to_string())?,
                embd,
            )?;
            let pre_ffn = decode_f32(
                source
                    .tensor_slice(&blk("pre_ffn_norm.weight")?)
                    .ok_or_else(|| "Missing pre_ffn_norm.weight".to_string())?,
                embd,
            )?;
            let gate = linear_from_gguf(
                source.as_ref(),
                &blk("ffn_gate.weight")?,
                embd,
                config.intermediate_size,
            )?;
            let up = linear_from_gguf(
                source.as_ref(),
                &blk("ffn_up.weight")?,
                embd,
                config.intermediate_size,
            )?;
            let down = linear_from_gguf(
                source.as_ref(),
                &blk("ffn_down.weight")?,
                config.intermediate_size,
                embd,
            )?;
            let post_ffn = decode_f32(
                source
                    .tensor_slice(&blk("post_ffn_norm.weight")?)
                    .ok_or_else(|| "Missing post_ffn_norm.weight".to_string())?,
                embd,
            )?;

            layers.push(VisionLayer {
                input_layernorm: ln1,
                attn_q_w,
                attn_k_w,
                attn_v_w,
                attn_out: out,
                attn_q_norm: qn,
                attn_k_norm: kn,
                post_attention_layernorm: post_attn,
                pre_ffn_norm: pre_ffn,
                ffn_gate: gate,
                ffn_up: up,
                ffn_down: down,
                post_ffn_norm: post_ffn,
            });
        }

        let text_dim = source
            .metadata("gemma4-embedding.embedding_length")
            .and_then(|value| value.to_u64())
            .and_then(|value| usize::try_from(value).ok())
            .ok_or("Missing metadata: gemma4-embedding.embedding_length")?;
        let vision_embed = linear_from_gguf(
            source.as_ref(),
            "vision_embed.weight",
            config.embd,
            text_dim,
        )?;

        Ok(Self {
            config,
            source,
            pool,
            #[cfg(feature = "vulkan")]
            device: std::cell::RefCell::new(None),
            patch_input_proj,
            position_embedding_table,
            layers,
            vision_embed,
        })
    }

    /// Load a llama.cpp `clip` mmproj whose `clip.vision.projector_type` is
    /// `gemma4v` (WorldSeek-Embedding-Mini). The tower math is identical to
    /// the single-GGUF tower; only the tensor names, weight dtypes (the
    /// mmproj carries Q3_K/Q4_K projections and F16 patch/position/projection
    /// tables) and the patch-embedder storage (a 4D F16 conv kernel instead
    /// of a 2D linear) differ.
    pub fn from_clip_source(
        source: &'a Arc<dyn TensorSource>,
        n_threads: usize,
        max_soft_tokens: usize,
    ) -> Result<Self, String> {
        let config =
            EmbeddingGemmaVisionConfig::from_clip_metadata(source.as_ref(), max_soft_tokens)?;
        let pool = Arc::new(ComputePool::new(n_threads.max(1)));

        // `v.patch_embd.weight` is a F16 conv kernel [kw=16, kh=16, in_c=3,
        // out=768] (GGUF dims), stored as PyTorch [out, in_c, kh, kw]
        // row-major bytes. A stride-16 conv is a per-patch linear; reorder the
        // kernel into the `patch_input_proj` [out=768, in=768] layout used
        // by `encode_tower` (in = (kw * ps + kh) * 3 + c).
        let patch_info = source
            .tensor_info("v.patch_embd.weight")
            .ok_or("Missing tensor: v.patch_embd.weight")?;
        if patch_info.dims != [16, 16, 3, 768] {
            return Err(format!(
                "v.patch_embd.weight dims {:?} != [16, 16, 3, 768]",
                patch_info.dims
            ));
        }
        let patch_raw = source
            .tensor_slice("v.patch_embd.weight")
            .ok_or("Missing tensor: v.patch_embd.weight")?;
        if patch_raw.len() != 16 * 16 * 3 * 768 * 2 {
            return Err(format!(
                "v.patch_embd.weight payload {} != {}",
                patch_raw.len(),
                16 * 16 * 3 * 768 * 2
            ));
        }
        let mut patch_linear = vec![0.0f32; 768 * 768];
        for o in 0..768 {
            for c in 0..3 {
                for kh in 0..16 {
                    for kw in 0..16 {
                        let src = ((o * 3 + c) * 16 + kh) * 16 + kw;
                        let bits = u16::from_le_bytes([patch_raw[src * 2], patch_raw[src * 2 + 1]]);
                        let dst = o * 768 + (kh * 16 + kw) * 3 + c;
                        patch_linear[dst] = crate::ops::f16_to_f32(bits);
                    }
                }
            }
        }
        let patch_input_proj = Linear {
            // Owned F32: the reordered conv kernel is built at load time, so it
            // cannot borrow the mmproj bytes like the other linears do.
            weight: Weight::from_quantized(QuantizedTensor::F32 {
                data: patch_linear,
                n_in: 768,
                n_out: 768,
            }),
        };

        // `v.position_embd.weight` is F16 [embd, position_size, 2] (GGUF
        // dims), i.e. PyTorch [2, position_size, embd] row-major bytes — the
        // same flat order the single-GGUF `position_embedding_table` uses.
        let pos_raw = source
            .tensor_slice("v.position_embd.weight")
            .ok_or("Missing tensor: v.position_embd.weight")?;
        let expected_pos = 2 * config.position_embedding_size * config.embd;
        if pos_raw.len() != expected_pos * 2 {
            return Err(format!(
                "v.position_embd.weight payload {} != {}",
                pos_raw.len(),
                expected_pos * 2
            ));
        }
        let mut position_embedding_table = Vec::with_capacity(expected_pos);
        for i in 0..expected_pos {
            let bits = u16::from_le_bytes([pos_raw[i * 2], pos_raw[i * 2 + 1]]);
            position_embedding_table.push(crate::ops::f16_to_f32(bits));
        }

        let mut layers = Vec::with_capacity(config.depth);
        for i in 0..config.depth {
            let blk = |suffix: &str| format!("v.blk.{i}.{suffix}");
            let ln1 = decode_f32(
                source
                    .tensor_slice(&blk("ln1.weight"))
                    .ok_or_else(|| format!("Missing tensor: {}", blk("ln1.weight")))?,
                config.embd,
            )?;
            let attn_q_w = linear_from_gguf(
                source.as_ref(),
                &blk("attn_q.weight"),
                config.embd,
                config.embd,
            )?;
            let attn_k_w = linear_from_gguf(
                source.as_ref(),
                &blk("attn_k.weight"),
                config.embd,
                config.embd,
            )?;
            let attn_v_w = linear_from_gguf(
                source.as_ref(),
                &blk("attn_v.weight"),
                config.embd,
                config.embd,
            )?;
            let out = linear_from_gguf(
                source.as_ref(),
                &blk("attn_out.weight"),
                config.embd,
                config.embd,
            )?;
            let qn = decode_f32(
                source
                    .tensor_slice(&blk("attn_q_norm.weight"))
                    .ok_or_else(|| format!("Missing tensor: {}", blk("attn_q_norm.weight")))?,
                config.head_dim,
            )?;
            let kn = decode_f32(
                source
                    .tensor_slice(&blk("attn_k_norm.weight"))
                    .ok_or_else(|| format!("Missing tensor: {}", blk("attn_k_norm.weight")))?,
                config.head_dim,
            )?;
            let post_attn = decode_f32(
                source
                    .tensor_slice(&blk("attn_post_norm.weight"))
                    .ok_or_else(|| format!("Missing tensor: {}", blk("attn_post_norm.weight")))?,
                config.embd,
            )?;
            let ln2 = decode_f32(
                source
                    .tensor_slice(&blk("ln2.weight"))
                    .ok_or_else(|| format!("Missing tensor: {}", blk("ln2.weight")))?,
                config.embd,
            )?;
            let gate = linear_from_gguf(
                source.as_ref(),
                &blk("ffn_gate.weight"),
                config.embd,
                config.intermediate_size,
            )?;
            let up = linear_from_gguf(
                source.as_ref(),
                &blk("ffn_up.weight"),
                config.embd,
                config.intermediate_size,
            )?;
            let down = linear_from_gguf(
                source.as_ref(),
                &blk("ffn_down.weight"),
                config.intermediate_size,
                config.embd,
            )?;
            let post_ffn = decode_f32(
                source
                    .tensor_slice(&blk("ffn_post_norm.weight"))
                    .ok_or_else(|| format!("Missing tensor: {}", blk("ffn_post_norm.weight")))?,
                config.embd,
            )?;

            layers.push(VisionLayer {
                input_layernorm: ln1,
                attn_q_w,
                attn_k_w,
                attn_v_w,
                attn_out: out,
                attn_q_norm: qn,
                attn_k_norm: kn,
                post_attention_layernorm: post_attn,
                pre_ffn_norm: ln2,
                ffn_gate: gate,
                ffn_up: up,
                ffn_down: down,
                post_ffn_norm: post_ffn,
            });
        }

        let vision_embed = linear_from_gguf(
            source.as_ref(),
            "mm.input_projection.weight",
            config.embd,
            config.projection_dim,
        )?;

        Ok(Self {
            config,
            source,
            pool,
            #[cfg(feature = "vulkan")]
            device: std::cell::RefCell::new(None),
            patch_input_proj,
            position_embedding_table,
            layers,
            vision_embed,
        })
    }

    /// Encode an image to pooled vision-tower tokens (one 768-dim row per
    /// `spatial_merge_size` square), before the multimodal text projector.
    ///
    /// `image_pixels` is `(image_h * patch_size, image_w * patch_size, 3)`
    /// in RGB order. For our test path we accept any shape that's a
    /// multiple of `patch_size` and equal in both dims (the default
    /// produces `default_output_length` merged tokens).
    pub fn encode_tower(
        &self,
        image_pixels: &[f32],
        image_h: usize,
        image_w: usize,
    ) -> Result<Vec<f32>, String> {
        let cfg = &self.config;
        let ps = cfg.patch_size;
        if image_h % ps != 0 || image_w % ps != 0 {
            return Err(format!(
                "image dims ({image_h}, {image_w}) not divisible by patch_size {ps}"
            ));
        }
        if image_pixels.len() != image_h * image_w * 3 {
            return Err(format!(
                "image_pixels len {} != {}",
                image_pixels.len(),
                image_h * image_w * 3
            ));
        }
        let n_patches_y = image_h / ps;
        let n_patches_x = image_w / ps;
        let n_patches = n_patches_y * n_patches_x;
        let in_features = ps * ps * 3;
        let embd = cfg.embd;
        let merge = cfg.spatial_merge_size;
        // After merge: n_tokens = (n_patches_y / merge) * (n_patches_x / merge).
        let merged_y = n_patches_y / merge;
        let merged_x = n_patches_x / merge;
        let n_tokens = merged_y * merged_x;

        // Step 1: patch embed. HF scales RGB values from [0, 1] to [-1, 1]
        // immediately before the learned patch projection.
        //   embed[p] = patch_input_proj @ pixels[p]  (linear in_features → embd)
        // stored as `[embd, in_features]` so it's a matvec.
        let mut patches = vec![0.0f32; n_patches * embd];
        let mut patch_pixels = vec![0.0f32; n_patches * in_features];
        for p in 0..n_patches {
            // Extract patch pixels: a 16x16x3 block starting at row=p/n_patches_x, col=p%n_patches_x.
            let py = p / n_patches_x;
            let px = p % n_patches_x;
            for dy in 0..ps {
                for dx in 0..ps {
                    let img_row = py * ps + dy;
                    let img_col = px * ps + dx;
                    for c in 0..3 {
                        let idx = p * in_features + (dy * ps + dx) * 3 + c;
                        let img_idx = (img_row * image_w + img_col) * 3 + c;
                        patch_pixels[idx] = 2.0 * (image_pixels[img_idx] - 0.5);
                    }
                }
            }
        }
        self.patch_input_proj
            .forward_rows(&self.pool, &patch_pixels, &mut patches, n_patches);

        // Step 2: add 2D position embeddings. `position_embedding_table`
        // stores `[2, position_embedding_size, embd]`. Index 0 is the
        // (h, *) table; index 1 is the (*, w) table. We extract
        // `(py_index, px_index)` for each patch.
        for p in 0..n_patches {
            let py = p / n_patches_x;
            let px = p % n_patches_x;
            if py >= cfg.position_embedding_size || px >= cfg.position_embedding_size {
                return Err("Image exceeds position embedding table".to_string());
            }
            // HF uses position ids in (x, y) order, matching the two table
            // slices in `position_embedding_table`.
            let x_off = px * embd;
            let y_off = cfg.position_embedding_size * embd + py * embd;
            for e in 0..embd {
                patches[p * embd + e] += self.position_embedding_table[x_off + e]
                    + self.position_embedding_table[y_off + e];
            }
        }

        // Step 3: 16 ViT blocks (axial RoPE).
        for il in 0..cfg.depth {
            self.forward_vision_layer(il, &mut patches, n_patches_x, n_patches_y)?;
        }

        // Step 4: spatial pool — HF averages each merge×merge patch block and
        // scales the resulting tower token by sqrt(hidden_size).
        if n_patches_y % merge != 0 || n_patches_x % merge != 0 {
            return Err(format!(
                "patch grid ({n_patches_y}, {n_patches_x}) is not divisible by merge {merge}"
            ));
        }
        let mut pooled = vec![0.0f32; n_tokens * embd];
        for t in 0..n_tokens {
            let my = t / merged_x;
            let mx = t % merged_x;
            for dy in 0..merge {
                for dx in 0..merge {
                    let p = (my * merge + dy) * n_patches_x + (mx * merge + dx);
                    for e in 0..embd {
                        pooled[t * embd + e] += patches[p * embd + e];
                    }
                }
            }
            let scale = (embd as f32).sqrt() / (merge * merge) as f32;
            for e in 0..embd {
                pooled[t * embd + e] *= scale;
            }
        }
        Ok(pooled)
    }

    /// Encode an image to the 512-dim language-space soft tokens consumed by
    /// the EmbeddingGemma multimodal embedder.
    pub fn encode(
        &self,
        image_pixels: &[f32],
        image_h: usize,
        image_w: usize,
    ) -> Result<Vec<f32>, String> {
        let tower = self.encode_tower(image_pixels, image_h, image_w)?;
        let n_tokens = tower.len() / self.config.embd;
        let mut output = vec![0.0f32; n_tokens * self.vision_embed.weight.n_out];
        let mut normalized = tower;
        for row in normalized.chunks_exact_mut(self.config.embd) {
            crate::ops::norm::rms_unit_inplace(row, RMS_NORM_EPS);
        }
        self.vision_embed
            .forward_rows(&self.pool, &normalized, &mut output, n_tokens);
        Ok(output)
    }

    /// Run the bidirectional attention on the device. `false` means the
    /// caller should use the CPU path.
    #[cfg(feature = "vulkan")]
    fn device_attention(
        &self,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        rows: usize,
        attn_out: &mut [f32],
    ) -> bool {
        if std::env::var_os("RMI_GPU_ATTENTION_OFF").is_some() {
            return false;
        }
        // Measured on the 768x512 image (1584 patches, Apple M4/MoltenVK):
        // the device attention took ~0.8 s more than the CPU path because the
        // 16 layers of small submissions are dominated by dispatch and fence
        // latency. Keep large batches on the host; small images can still use
        // the device.
        if rows >= 64 {
            return false;
        }
        let spec = crate::ops::nn::AttentionSpec {
            query_tokens: rows,
            key_tokens: rows,
            query_heads: self.config.head_count,
            key_value_heads: self.config.head_count,
            head_dim: self.config.head_dim,
            causal: false,
            scale: 1.0,
        };
        let mut cell = self.device.borrow_mut();
        if cell.as_ref().is_none_or(|device| device.rows != rows) {
            *cell = DeviceAttention::new(&self.config, rows);
        }
        match cell.as_mut() {
            Some(device) => device.runtime.forward(q, k, v, attn_out, spec).is_ok(),
            None => false,
        }
    }

    /// The CPU attention, blocked over query patches.
    ///
    /// The tower attends in both directions over every patch, so the work is
    /// O(n^2) in the patch count. The arithmetic is not the bottleneck -- 16
    /// layers of 2304^2 x 12 heads x 64 dims is ~130 GFLOP, a fraction of a
    /// second on this box -- but the first implementation paid for it three
    /// times over: one `vec![0.0; n_patches]` allocation per (patch, head)
    /// task, 11 billion `dot_f32` calls of 64 elements each, and a scalar
    /// value reduction. This form keeps the reduction order of one
    /// (query, head) pair (the scores are still produced key-major and the
    /// softmax is the same `softmax_inplace`), so the result is the old one
    /// up to the value reduction's summation order, and it is checked against
    /// the old one in `vision_attention_matches_the_reference_order`.
    ///
    /// The value reduction is the shared `attention_value_reduce`, which is
    /// SIMD (AVX2/NEON) and is what Z-Image, Ming Image and SenseNova already
    /// use. Its AVX2 form accumulates with FMA, so the last-bit rounding
    /// differs from the old `out[d] += score * v[d]`; that is the declared
    /// error bound, not a regression.
    fn cpu_attention(
        &self,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        n_patches: usize,
        attn_out: &mut [f32],
    ) {
        let embd = self.config.embd;
        let n_head = self.config.head_count;
        let head_dim = self.config.head_dim;
        // Head-major copies make each head's Q/K/V contiguous. The attention
        // reduction then walks a 64-wide head row instead of striding by the
        // full hidden width (768) for every token, and the QK loop can reuse
        // one key vector across four queries.
        let head_stride = n_patches * head_dim;
        let mut q_heads = vec![0.0f32; n_head * head_stride];
        let mut k_heads = vec![0.0f32; n_head * head_stride];
        let mut v_heads = vec![0.0f32; n_head * head_stride];
        for head in 0..n_head {
            let head_off = head * head_dim;
            for patch in 0..n_patches {
                let src = patch * embd + head_off;
                let dst = head * head_stride + patch * head_dim;
                q_heads[dst..dst + head_dim].copy_from_slice(&q[src..src + head_dim]);
                k_heads[dst..dst + head_dim].copy_from_slice(&k[src..src + head_dim]);
                v_heads[dst..dst + head_dim].copy_from_slice(&v[src..src + head_dim]);
            }
        }

        // One query block per (head, block) task. A block of queries shares
        // each K vector, so the key traffic is divided by the block size; the
        // score rows stay one per query, which keeps the softmax reduction
        // order of a single (query, head) pair.
        let query_blocks = n_patches.div_ceil(ATTENTION_QUERY_BLOCK);
        let tasks = query_blocks * n_head;
        let q_ptr = q_heads.as_ptr();
        let k_ptr = k_heads.as_ptr();
        let v_ptr = v_heads.as_ptr();
        let out_ptr = attn_out.as_mut_ptr();
        let threads = self.pool.n_threads().max(1);
        // `threads` score rows, each `ATTENTION_QUERY_BLOCK * n_patches`.
        let mut scores = vec![0.0f32; threads * ATTENTION_QUERY_BLOCK * n_patches];
        let scores_ptr = scores.as_mut_ptr();
        self.pool.compute(move |ith, nth| {
            let (start, end) = crate::ops::kernel::f32::scalar::row_range(tasks, ith, nth);
            if start >= end {
                return;
            }
            // SAFETY: `ith` indexes only this worker's score rows, and the
            // tasks partition (head, query block), so no two workers write
            // the same output run.
            let rows = unsafe {
                std::slice::from_raw_parts_mut(
                    scores_ptr.add(ith * ATTENTION_QUERY_BLOCK * n_patches),
                    ATTENTION_QUERY_BLOCK * n_patches,
                )
            };
            for task in start..end {
                let head = task / query_blocks;
                let block = task % query_blocks;
                let query_base = block * ATTENTION_QUERY_BLOCK;
                let query_count = (n_patches - query_base).min(ATTENTION_QUERY_BLOCK);
                let head_off = head * head_dim;
                let head_base = head * head_stride;
                // SAFETY: the pointers come from slices the caller checked.
                unsafe {
                    let q_head = std::slice::from_raw_parts(q_ptr.add(head_base), head_stride);
                    let k_head = std::slice::from_raw_parts(k_ptr.add(head_base), head_stride);
                    let v_head = std::slice::from_raw_parts(v_ptr.add(head_base), head_stride);
                    qk_scores_block(
                        q_head,
                        k_head,
                        head_dim,
                        n_patches,
                        query_base,
                        query_count,
                        &mut rows[..query_count * n_patches],
                    );
                    for local in 0..query_count {
                        let query = query_base + local;
                        let row = &mut rows[local * n_patches..(local + 1) * n_patches];
                        crate::ops::softmax::softmax_inplace(row);
                        let out_q = std::slice::from_raw_parts_mut(
                            out_ptr.add(query * embd + head_off),
                            head_dim,
                        );
                        // The reduction accumulates, so the slice starts at
                        // zero: the device path may have written it first.
                        for value in out_q.iter_mut() {
                            *value = 0.0;
                        }
                        crate::ops::attention_value_reduce(
                            v_head, row, out_q, 0, head_dim, 0, n_patches, head_dim,
                        );
                    }
                }
            }
        });
    }

    fn forward_vision_layer(
        &self,
        il: usize,
        x: &mut [f32],
        n_patches_x: usize,
        n_patches_y: usize,
    ) -> Result<(), String> {
        let cfg = &self.config;
        let embd = cfg.embd;
        let n_patches = n_patches_x * n_patches_y;
        let layer = &self.layers[il];
        let head_dim = cfg.head_dim;
        let n_head = cfg.head_count;
        let rope_freq = cfg.rope_theta;

        // Step a: normed = rms_norm(input_layernorm, x).
        let mut normed = x.to_vec();
        for row in normed.chunks_exact_mut(embd) {
            crate::ops::norm::rms_norm_inplace(row, &layer.input_layernorm, RMS_NORM_EPS);
        }

        // Step b: separate Q, K, V projections.
        let mut q = vec![0.0f32; n_patches * embd];
        let mut k = vec![0.0f32; n_patches * embd];
        let mut v = vec![0.0f32; n_patches * embd];
        layer
            .attn_q_w
            .forward_rows(&self.pool, &normed, &mut q, n_patches);
        layer
            .attn_k_w
            .forward_rows(&self.pool, &normed, &mut k, n_patches);
        layer
            .attn_v_w
            .forward_rows(&self.pool, &normed, &mut v, n_patches);

        // Step c: per-head Q/K RMSNorm + axial RoPE.
        // HF computes head_dim/4 frequencies and repeats each axis' frequency
        // table twice into the [X, X, Y, Y] rotary layout.
        let half = head_dim / 2;
        let quarter = head_dim / 4;
        let spatial_dim = head_dim / 2;
        let mut cos_h = vec![0.0f32; n_patches * half];
        let mut sin_h = vec![0.0f32; n_patches * half];
        let mut cos_w = vec![0.0f32; n_patches * half];
        let mut sin_w = vec![0.0f32; n_patches * half];
        for p in 0..n_patches {
            let py = p / n_patches_x;
            let px = p % n_patches_x;
            for j in 0..half {
                let freq = 1.0 / rope_freq.powf(2.0 * (j % quarter) as f32 / spatial_dim as f32);
                let angle_h = px as f32 * freq;
                let angle_w = py as f32 * freq;
                cos_h[p * half + j] = angle_h.cos();
                sin_h[p * half + j] = angle_h.sin();
                cos_w[p * half + j] = angle_w.cos();
                sin_w[p * half + j] = angle_w.sin();
            }
        }
        // Apply RMSNorm + axial RoPE.
        for p in 0..n_patches {
            for h in 0..n_head {
                let off = p * embd + h * head_dim;
                // Q
                crate::ops::norm::rms_norm_inplace(
                    &mut q[off..off + head_dim],
                    &layer.attn_q_norm,
                    RMS_NORM_EPS,
                );
                apply_axial_rope(
                    &mut q[off..off + head_dim],
                    head_dim,
                    &cos_h[p * half..(p + 1) * half],
                    &sin_h[p * half..(p + 1) * half],
                    &cos_w[p * half..(p + 1) * half],
                    &sin_w[p * half..(p + 1) * half],
                );
                // K
                crate::ops::norm::rms_norm_inplace(
                    &mut k[off..off + head_dim],
                    &layer.attn_k_norm,
                    RMS_NORM_EPS,
                );
                apply_axial_rope(
                    &mut k[off..off + head_dim],
                    head_dim,
                    &cos_h[p * half..(p + 1) * half],
                    &sin_h[p * half..(p + 1) * half],
                    &cos_w[p * half..(p + 1) * half],
                    &sin_w[p * half..(p + 1) * half],
                );
                crate::ops::norm::rms_unit_inplace(&mut v[off..off + head_dim], RMS_NORM_EPS);
            }
        }

        // Step d: full bidirectional attention (no mask). Gemma4 vision uses
        // a unit attention scale; the head dimension is already normalized by
        // the trained projections.
        let mut attn_out = vec![0.0f32; n_patches * embd];
        #[cfg(feature = "vulkan")]
        let device_used = self.device_attention(&q, &k, &v, n_patches, &mut attn_out);
        #[cfg(not(feature = "vulkan"))]
        let device_used = false;
        if !device_used {
            self.cpu_attention(&q, &k, &v, n_patches, &mut attn_out);
        }

        // Step e: output projection.
        let mut proj_out = vec![0.0f32; n_patches * embd];
        layer
            .attn_out
            .forward_rows(&self.pool, &attn_out, &mut proj_out, n_patches);

        // Step f: residual + post_attention_norm.
        for p in 0..n_patches {
            let mut tmp = proj_out[p * embd..(p + 1) * embd].to_vec();
            crate::ops::norm::rms_norm_inplace(
                &mut tmp,
                &layer.post_attention_layernorm,
                RMS_NORM_EPS,
            );
            for e in 0..embd {
                x[p * embd + e] += tmp[e];
            }
        }

        // Step g: pre_ffn_norm.
        let mut ff_x = x.to_vec();
        for row in ff_x.chunks_exact_mut(embd) {
            crate::ops::norm::rms_norm_inplace(row, &layer.pre_ffn_norm, RMS_NORM_EPS);
        }

        // Step h: GeGLU FFN.
        let mut gate_buf = vec![0.0f32; n_patches * cfg.intermediate_size];
        let mut up_buf = vec![0.0f32; n_patches * cfg.intermediate_size];
        let mut ffn_out = vec![0.0f32; n_patches * embd];
        layer
            .ffn_gate
            .forward_rows(&self.pool, &ff_x, &mut gate_buf, n_patches);
        layer
            .ffn_up
            .forward_rows(&self.pool, &ff_x, &mut up_buf, n_patches);
        // The activation is `up *= gelu(gate)` over n_patches *
        // intermediate_size elements -- 7.1 million of them at the tower's
        // default 768x768 shape. It was a serial scalar loop, so one core
        // spent 7% of the whole image on it; over the pool it is 4.3x
        // faster, and the values are bit-for-bit the ones the serial loop
        // produced (the product is the same, and IEEE multiplication is
        // commutative).
        //
        // The shared `gelu_mul_inplace` writes the product into the `up`
        // buffer, so the down projection reads `up_buf` instead of
        // `gate_buf` -- the same convention llama's Gemma-2 branch uses.
        //
        // The shared `gelu_mul_approx_inplace` would be faster still (it
        // runs a vectorised tanh: 3.4 ms against 14.3 ms for this form),
        // but its tanh is a polynomial approximation, so it would make the
        // tower's output differ from the reference. The difference is
        // small (about 1e-8 relative here) but it is a change, and the
        // end-to-end gain does not show on a host whose wall time swings
        // by 12% -- so the exact form is the one that ships.
        let activation_len = gate_buf.len();
        let gate_ptr = gate_buf.as_ptr();
        let up_ptr = up_buf.as_mut_ptr();
        self.pool.compute(move |ith, nth| {
            let (start, end) = crate::ops::kernel::f32::scalar::row_range(activation_len, ith, nth);
            if start >= end {
                return;
            }
            // SAFETY: the pool runs one dispatch at a time, the two buffers
            // hold `activation_len` elements each, and the workers' ranges
            // are disjoint.
            unsafe {
                let gate = std::slice::from_raw_parts(gate_ptr.add(start), end - start);
                let up = std::slice::from_raw_parts_mut(up_ptr.add(start), end - start);
                crate::ops::activation::gelu_mul_inplace(gate, up);
            }
        });
        layer
            .ffn_down
            .forward_rows(&self.pool, &up_buf, &mut ffn_out, n_patches);

        // Step i: post_ffn_norm + residual.
        for p in 0..n_patches {
            let mut tmp = ffn_out[p * embd..(p + 1) * embd].to_vec();
            crate::ops::norm::rms_norm_inplace(&mut tmp, &layer.post_ffn_norm, RMS_NORM_EPS);
            for e in 0..embd {
                x[p * embd + e] += tmp[e];
            }
        }
        Ok(())
    }
}

/// Apply axial RoPE in-place using a precomputed cos/sin table for the
/// height and width axes. Splits head_dim in half: first half rotated by
/// (cos_h, sin_h), second half by (cos_w, sin_w).
fn apply_axial_rope(
    x: &mut [f32],
    head_dim: usize,
    cos_h: &[f32],
    sin_h: &[f32],
    cos_w: &[f32],
    sin_w: &[f32],
) {
    let axis_dim = head_dim / 2;
    let pair_dim = axis_dim / 2;
    debug_assert_eq!(cos_h.len(), axis_dim);
    debug_assert_eq!(sin_h.len(), axis_dim);
    debug_assert_eq!(cos_w.len(), axis_dim);
    debug_assert_eq!(sin_w.len(), axis_dim);
    // HF splits each head into two 32-wide axis chunks, then applies the
    // usual rotate_half within each chunk.  The frequency table is repeated
    // twice in each chunk ([H,H,W,W]), so pairs are separated by 16 here.
    for i in 0..pair_dim {
        let h0 = x[i];
        let h1 = x[i + pair_dim];
        x[i] = h0 * cos_h[i] - h1 * sin_h[i];
        x[i + pair_dim] = h1 * cos_h[i + pair_dim] + h0 * sin_h[i + pair_dim];

        let w0 = x[axis_dim + i];
        let w1 = x[axis_dim + i + pair_dim];
        x[axis_dim + i] = w0 * cos_w[i] - w1 * sin_w[i];
        x[axis_dim + i + pair_dim] = w1 * cos_w[i + pair_dim] + w0 * sin_w[i + pair_dim];
    }
}
