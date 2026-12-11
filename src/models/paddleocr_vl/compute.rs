use crate::compute::linear::LinearExecutor;
use crate::compute::{ComputePolicy, UsedBackend};
use crate::core::tensor::{require_tensor_type, GGMLType, TensorSource};
use crate::core::thread_pool::ComputePool;
use crate::ops::kernel::{QuantizedTensor, Weight};
use crate::ops::nn::{layer_norm_rows, load_float_values, AttentionSpec, Linear};
use crate::ops::{dot_f32, softmax_inplace, vec_add_into, vec_mad_f32};
use rayon::prelude::*;
use std::sync::Arc;

pub(super) const FLOAT: &[GGMLType] = &[GGMLType::F32, GGMLType::F16, GGMLType::BF16];
pub(super) const MATRIX: &[GGMLType] = &[
    GGMLType::F32,
    GGMLType::F16,
    GGMLType::BF16,
    GGMLType::Q8_0,
    GGMLType::Q4_0,
    GGMLType::Q4_1,
    GGMLType::Q4K,
    GGMLType::Q5K,
    GGMLType::Q6K,
    GGMLType::Q2K,
    GGMLType::Q3K,
    GGMLType::IQ4_NL,
    GGMLType::IQ4_XS,
    GGMLType::IQ1_M,
    GGMLType::IQ1_S,
    GGMLType::IQ2_XXS,
    GGMLType::IQ2_XS,
    GGMLType::IQ2_S,
    GGMLType::IQ3_XXS,
    GGMLType::IQ3_S,
];
const LINEAR_BATCH: usize = 128;

pub(super) fn vector(
    source: &dyn TensorSource,
    name: &str,
    width: usize,
) -> Result<Vec<f32>, String> {
    load_float_values(source, name, &[width as u64])
}

pub(super) fn linear<'a>(
    source: &'a dyn TensorSource,
    name: &str,
    input: usize,
    output: usize,
    bias: bool,
) -> Result<Linear<'a>, String> {
    let weight = format!("{name}.weight");
    require_tensor_type(source, &weight, &[input as u64, output as u64], MATRIX)?;
    Linear::from_source(
        source,
        &weight,
        bias.then(|| format!("{name}.bias")).as_deref(),
        input,
        output,
    )
}

/// A non-overlapping 14x14 convolution becomes a matrix over CHW patches.
pub(super) fn patch_linear<'a>(
    source: &'a dyn TensorSource,
    name: &str,
    output: usize,
) -> Result<Linear<'a>, String> {
    let weight = format!("{name}.weight");
    let patch = super::input::PATCH as u64;
    let kind = require_tensor_type(source, &weight, &[patch, patch, 3, output as u64], FLOAT)?;
    let bytes = source
        .tensor_slice(&weight)
        .ok_or_else(|| format!("Missing tensor data: {weight}"))?;
    let input = super::input::PATCH_VALUES;
    if bytes.len() != kind.nbytes(input * output) {
        return Err(format!("Invalid tensor data length for {weight}"));
    }
    Linear::from_weight(
        Weight::from_quantized(QuantizedTensor::from_bytes(bytes, kind, input, output)),
        Some(vector(source, &format!("{name}.bias"), output)?),
    )
}

pub(super) struct Norm {
    weight: Vec<f32>,
    bias: Vec<f32>,
    eps: f32,
}

impl Norm {
    pub fn load(
        source: &dyn TensorSource,
        name: &str,
        width: usize,
        eps: f32,
    ) -> Result<Self, String> {
        Ok(Self {
            weight: vector(source, &format!("{name}.weight"), width)?,
            bias: vector(source, &format!("{name}.bias"), width)?,
            eps,
        })
    }
    pub fn apply(&self, input: &[f32], rows: usize) -> Result<Vec<f32>, String> {
        layer_norm_rows(input, rows, Some(&self.weight), Some(&self.bias), self.eps)
    }

    #[cfg(feature = "vulkan")]
    pub(super) fn params(&self) -> (&[f32], &[f32], f32) {
        (&self.weight, &self.bias, self.eps)
    }
}

pub(super) fn add_residual(hidden: &mut [f32], update: &[f32]) {
    debug_assert_eq!(hidden.len(), update.len());
    vec_add_into(update, hidden);
}

pub(super) fn executor<'m, 'w>(
    linears: &[&'m Linear<'w>],
    rows: usize,
    pool: &Arc<ComputePool>,
    policy: ComputePolicy,
) -> Result<LinearExecutor<'m, 'w>, String> {
    // Keep the activation in F32 for F16 and block-quantized weights. This
    // implements the independent dequantized-weight reference without an
    // extra activation quantizer, including widths with partial SIMD tails.
    let bindings = linears.iter().map(|l| l.weight_only_binding()).collect();
    LinearExecutor::new(policy, bindings, rows.min(LINEAR_BATCH), Arc::clone(pool))
        .map_err(|e| e.to_string())
}

pub(super) fn project<'w, const N: usize>(
    linears: [&Linear<'w>; N],
    executor: &mut LinearExecutor<'_, 'w>,
    input: &[f32],
) -> Result<[Vec<f32>; N], String> {
    let width = linears[0].n_in();
    let rows = input.len() / width;
    let max_rows = executor.max_rows();
    if rows <= max_rows {
        return Linear::forward_group(linears, executor, input, rows);
    }
    let mut outputs = linears.map(|l| Vec::with_capacity(rows * l.n_out()));
    for part in input.chunks(max_rows * width) {
        for (output, chunk) in outputs.iter_mut().zip(Linear::forward_group(
            linears,
            executor,
            part,
            part.len() / width,
        )?) {
            output.extend(chunk);
        }
    }
    Ok(outputs)
}

pub(super) fn projection<'w>(
    linear: &Linear<'w>,
    executor: &mut LinearExecutor<'_, 'w>,
    input: &[f32],
) -> Result<Vec<f32>, String> {
    let [output] = project([linear], executor, input)?;
    Ok(output)
}

pub(super) struct Attention {
    policy: ComputePolicy,
    #[cfg(feature = "vulkan")]
    device: Option<crate::vulkan::ops::AttentionRuntime>,
}

impl Attention {
    pub fn new(policy: ComputePolicy, capacity: (usize, usize)) -> Result<Self, String> {
        #[cfg(feature = "vulkan")]
        let device = policy
            .context()
            .map_err(|e| e.to_string())?
            .map(|context| crate::vulkan::ops::AttentionRuntime::new(context, capacity))
            .transpose();
        #[cfg(feature = "vulkan")]
        let device = match device {
            Ok(device) => device,
            Err(e) if policy == ComputePolicy::Auto => {
                eprintln!(
                    "compute requested=Auto scope=paddleocr_vl.attention backend=Cpu reason={e}"
                );
                None
            }
            Err(e) => return Err(e.to_string()),
        };
        #[cfg(not(feature = "vulkan"))]
        let _ = capacity;
        Ok(Self {
            policy,
            #[cfg(feature = "vulkan")]
            device,
        })
    }

    pub fn forward(
        &mut self,
        pool: &rayon::ThreadPool,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        spec: AttentionSpec,
    ) -> Result<Vec<f32>, String> {
        #[cfg(feature = "vulkan")]
        if let Some(device) = &mut self.device {
            let mut output = vec![0.0; q.len()];
            let result = device.forward(q, k, v, &mut output, spec);
            match result {
                Ok(()) if output.iter().all(|v| v.is_finite()) => {
                    self.policy.trace(
                        "paddleocr_vl.attention",
                        UsedBackend::Vulkan,
                        spec.query_tokens,
                    );
                    return Ok(output);
                }
                Err(e) if self.policy == ComputePolicy::Vulkan => return Err(e.to_string()),
                Ok(()) if self.policy == ComputePolicy::Vulkan => {
                    return Err("Non-finite PaddleOCR-VL Vulkan attention".into())
                }
                fallback => {
                    let reason = fallback
                        .err()
                        .map_or_else(|| "non-finite Vulkan attention".into(), |e| e.to_string());
                    eprintln!("compute requested=Auto scope=paddleocr_vl.attention backend=Cpu reason={reason}");
                    self.device = None;
                }
            }
        }
        self.policy.trace(
            "paddleocr_vl.attention",
            UsedBackend::Cpu,
            spec.query_tokens,
        );
        let scalar = crate::ops::scalar_mode();
        pool.install(|| attention_cpu(q, k, v, spec, scalar))
    }
}

fn attention_cpu(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    spec: AttentionSpec,
    scalar: bool,
) -> Result<Vec<f32>, String> {
    let AttentionSpec {
        query_tokens,
        key_tokens,
        query_heads,
        key_value_heads,
        head_dim,
        causal,
        scale,
    } = spec;
    debug_assert_eq!(q.len(), query_tokens * query_heads * head_dim);
    debug_assert_eq!(k.len(), key_tokens * key_value_heads * head_dim);
    debug_assert_eq!(v.len(), k.len());
    let mut output = vec![0.0; q.len()];
    let group = query_heads / key_value_heads;
    let kv_width = key_value_heads * head_dim;
    output
        .par_chunks_mut(head_dim)
        .enumerate()
        .try_for_each_init(
            || {
                (
                    vec![0.0; key_tokens],
                    crate::ops::ScalarDispatchScope::new(scalar),
                )
            },
            |(scores, _scalar_scope), (index, row)| {
                let (token, head) = (index / query_heads, index % query_heads);
                let key_head = (head / group) * head_dim;
                let count = if causal {
                    key_tokens - query_tokens + token + 1
                } else {
                    key_tokens
                };
                let scores = &mut scores[..count];
                let query = &q[index * head_dim..(index + 1) * head_dim];
                for (key, score) in k.chunks_exact(kv_width).zip(scores.iter_mut()) {
                    *score = dot_f32(query, &key[key_head..key_head + head_dim], head_dim) * scale;
                }
                softmax_inplace(scores);
                if scores.iter().any(|x| !x.is_finite()) {
                    return Err("Non-finite PaddleOCR-VL attention scores".to_string());
                }
                for (value, &score) in v.chunks_exact(kv_width).zip(scores.iter()) {
                    vec_mad_f32(row, &value[key_head..key_head + head_dim], score);
                }
                Ok(())
            },
        )?;
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grouped_causal_decode_uses_the_cache_offset() {
        let q = [0.0; 4];
        let kv = [0.0; 4];
        let values = [1.0, 2.0, 3.0, 4.0];
        let spec = AttentionSpec {
            query_tokens: 1,
            key_tokens: 2,
            query_heads: 2,
            key_value_heads: 1,
            head_dim: 2,
            causal: true,
            scale: 1.0,
        };
        assert_eq!(
            attention_cpu(&q, &kv, &values, spec, false).unwrap(),
            [2.0, 3.0, 2.0, 3.0]
        );
    }
}
