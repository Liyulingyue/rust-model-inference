use crate::compute::linear::{LinearBinding, LinearExecutor};
use crate::compute::{ComputePolicy, UsedBackend};
use crate::core::tensor::{GGMLType, TensorSource};
use crate::ops::kernel::{QuantizedTensor, Weight};
use crate::ops::nn::{load_float_values, AttentionSpec};
use crate::ComputePool;
use std::sync::Mutex;

pub(super) fn bf16(value: f32) -> f32 {
    crate::ops::bf16_to_f32(crate::ops::f32_to_bf16(value))
}

pub(super) use crate::ops::bf16_round_inplace as round;

/// Parallel work uses the worker indices supplied by [`ComputePool::compute`],
/// including worker 0 on the caller. The dispatch lock is not reentrant, so
/// `f` must not dispatch work to the same pool.
pub(super) fn for_each_chunk_mut<T: Send>(
    pool: &ComputePool,
    output: &mut [T],
    chunk_len: usize,
    f: impl Fn(usize, &mut [T]) + Sync,
) {
    assert!(chunk_len > 0, "chunk_len must be positive");
    let chunks = output.len().div_ceil(chunk_len);
    if chunks <= 1 || pool.n_threads() == 1 {
        for (i, chunk) in output.chunks_mut(chunk_len).enumerate() {
            f(i, chunk);
        }
        return;
    }
    let per_worker = chunks.div_ceil(pool.n_threads());
    // Each worker owns a disjoint partition for the duration of the dispatch.
    let partitions: Vec<_> = output
        .chunks_mut(per_worker * chunk_len)
        .map(Mutex::new)
        .collect();
    pool.compute(|worker, _| {
        if let Some(partition) = partitions.get(worker) {
            for (i, chunk) in partition.lock().unwrap().chunks_mut(chunk_len).enumerate() {
                f(worker * per_worker + i, chunk);
            }
        }
    });
}

pub(super) fn floats(
    source: &dyn TensorSource,
    name: &str,
    shape: &[u64],
) -> Result<Vec<f32>, String> {
    let values = load_float_values(source, name, shape)?;
    super::super::common::require_finite(&values, name)?;
    Ok(values)
}

pub(super) struct Projection<'a> {
    weight: Weight<'a>,
    bias: Option<Vec<f32>>,
}

impl<'a> Projection<'a> {
    #[cfg(test)]
    pub(super) fn from_parts(weight: Weight<'a>, bias: Option<Vec<f32>>) -> Self {
        Self { weight, bias }
    }

    #[cfg(test)]
    pub(super) fn weight(&self) -> &Weight<'a> {
        &self.weight
    }

    pub(super) fn load(
        source: &'a dyn TensorSource,
        prefix: &str,
        input_dims: &[u64],
        output: usize,
        bias: bool,
    ) -> Result<Self, String> {
        use GGMLType::*;
        let name = format!("{prefix}.weight");
        let info = source
            .tensor_info(&name)
            .ok_or_else(|| format!("Missing {name}"))?;
        let mut dims = input_dims.to_vec();
        dims.push(output as u64);
        let dtype = info.ggml_type;
        let supported = matches!(dtype, BF16 | F16 | F32)
            || (input_dims.len() == 1 && matches!(dtype, Q8_0 | Q4_0 | Q4_1 | Q4K | Q5K | Q6K));
        if info.dims != dims || !supported {
            return Err(format!(
                "Invalid {name}: got {:?} {dtype:?}, expected {dims:?}",
                info.dims
            ));
        }
        crate::core::tensor::require_tensor_data(source, &name)?;
        let bytes = source
            .tensor_slice(&name)
            .ok_or_else(|| format!("Missing {name} data"))?;
        let input = input_dims.iter().product::<u64>() as usize;
        let weight = if dtype == F32 {
            Weight::from_f32_bytes(bytes, input, output)
                .ok_or_else(|| format!("Invalid F32 matrix storage for {name}"))?
        } else {
            Weight::from_quantized(QuantizedTensor::from_bytes(bytes, dtype, input, output))
        };
        let bias = bias
            .then(|| floats(source, &format!("{prefix}.bias"), &[output as u64]))
            .transpose()?;
        Ok(Self { weight, bias })
    }

    pub(super) fn binding(&self) -> LinearBinding<'_, 'a> {
        LinearBinding::weight_only(&self.weight)
    }

    pub(super) fn project(
        &self,
        exec: &mut LinearExecutor<'_, 'a>,
        input: &[f32],
        output: &mut [f32],
        convolution: bool,
    ) -> Result<(), String> {
        let id = exec.id_for(&self.weight).map_err(|e| e.to_string())?;
        let input_rows = input.chunks_exact(self.weight.n_in);
        let rows = input_rows.len();
        let tile = exec.max_rows();
        debug_assert!(input_rows.remainder().is_empty());
        debug_assert_eq!(output.len(), rows * self.weight.n_out);
        for (x, y) in input
            .chunks(tile * self.weight.n_in)
            .zip(output.chunks_mut(tile * self.weight.n_out))
        {
            exec.run(id, x, x.len() / self.weight.n_in, y)
                .map_err(|e| e.to_string())?;
        }
        finish_projection(output, self.bias.as_deref(), convolution, exec.pool());
        Ok(())
    }

    pub(super) fn forward(
        &self,
        exec: &mut LinearExecutor<'_, 'a>,
        input: &[f32],
    ) -> Result<Vec<f32>, String> {
        let mut output = vec![0.0; input.len() / self.weight.n_in * self.weight.n_out];
        self.project(exec, input, &mut output, false)?;
        Ok(output)
    }

    pub(super) fn forward3(
        projections: [&Projection<'a>; 3],
        exec: &mut LinearExecutor<'_, 'a>,
        input: &[f32],
    ) -> Result<[Vec<f32>; 3], String> {
        let n_in = projections[0].weight.n_in;
        if projections
            .iter()
            .any(|projection| projection.weight.n_in != n_in)
            || n_in == 0
            || !input.len().is_multiple_of(n_in)
        {
            return Err("Kandinsky ImageSR grouped projection shapes disagree".into());
        }
        let rows = input.len() / n_in;
        let mut outputs: [Vec<f32>; 3] =
            std::array::from_fn(|index| vec![0.0; rows * projections[index].weight.n_out]);
        let ids = [
            exec.id_for(&projections[0].weight)
                .map_err(|error| error.to_string())?,
            exec.id_for(&projections[1].weight)
                .map_err(|error| error.to_string())?,
            exec.id_for(&projections[2].weight)
                .map_err(|error| error.to_string())?,
        ];
        let tile = exec.max_rows();
        for (chunk, x) in input.chunks(tile * n_in).enumerate() {
            let chunk_rows = x.len() / n_in;
            let start = chunk * tile;
            let widths = projections.map(|projection| projection.weight.n_out);
            let [output0, output1, output2] = outputs.each_mut();
            let slices: [&mut [f32]; 3] = [
                &mut output0[start * widths[0]..(start + chunk_rows) * widths[0]],
                &mut output1[start * widths[1]..(start + chunk_rows) * widths[1]],
                &mut output2[start * widths[2]..(start + chunk_rows) * widths[2]],
            ];
            exec.run_group(ids, x, chunk_rows, slices)
                .map_err(|error| error.to_string())?;
        }
        for (projection, output) in projections.into_iter().zip(&mut outputs) {
            finish_projection(output, projection.bias.as_deref(), false, exec.pool());
        }
        Ok(outputs)
    }
}

fn round_parallel(pool: &ComputePool, values: &mut [f32]) {
    for_each_chunk_mut(pool, values, 16 * 1024, |_, chunk| round(chunk));
}

fn finish_projection(
    output: &mut [f32],
    bias: Option<&[f32]>,
    convolution: bool,
    pool: &ComputePool,
) {
    if let Some(bias) = bias {
        // PyTorch on CUDA and ROCm materializes the BF16 convolution before adding bias.
        if convolution && !cfg!(target_os = "macos") {
            round_parallel(pool, output);
        }
        for_each_chunk_mut(pool, output, bias.len(), |_, row| {
            crate::ops::vec_add_into(bias, row);
        });
    }
    round_parallel(pool, output);
}

pub(super) struct Attention<'a> {
    pool: &'a ComputePool,
    policy: ComputePolicy,
    #[cfg(feature = "vulkan")]
    gpu: Option<crate::vulkan::ops::AttentionRuntime>,
}

impl<'a> Attention<'a> {
    pub(super) fn new(pool: &'a ComputePool, policy: ComputePolicy) -> Result<Self, String> {
        #[cfg(feature = "vulkan")]
        let gpu = policy
            .context_with(|| {
                let context = ComputePolicy::Vulkan
                    .context()
                    .map_err(|e| e.to_string())?
                    .ok_or("Vulkan attention requires a device")?;
                let max_elements = (super::LATENT * super::LATENT * super::vae::MID_CHANNELS)
                    .max(super::dit::TOKENS * super::dit::WIDTH);
                let mut runtime = crate::vulkan::ops::AttentionRuntime::new(
                    context,
                    (max_elements, max_elements),
                )
                .map_err(|e| e.to_string())?;
                runtime.enable_compact_attention();
                Ok(runtime)
            })
            .map_err(|e| e.to_string())?;
        Ok(Self {
            pool,
            policy,
            #[cfg(feature = "vulkan")]
            gpu,
        })
    }

    pub(super) fn run(
        &mut self,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        heads: usize,
        dim: usize,
    ) -> Result<Vec<f32>, String> {
        let width = heads * dim;
        let tokens = q.len() / width;
        let spec = AttentionSpec {
            query_tokens: tokens,
            key_tokens: tokens,
            query_heads: heads,
            key_value_heads: heads,
            head_dim: dim,
            causal: false,
            scale: (dim as f32).sqrt().recip(),
        };
        #[cfg(feature = "vulkan")]
        if let Some(gpu) = &mut self.gpu {
            let mut out = vec![0.0; q.len()];
            let result = gpu.forward(q, k, v, &mut out, spec);
            if result.is_ok() && out.iter().all(|v| v.is_finite()) {
                // Check sampled rows for stale device output without doing a second full attention.
                if crate::ops::nn::attention_matches_cpu_sampled(
                    q,
                    k,
                    v,
                    &out,
                    spec,
                    &[0, tokens / 2, tokens - 1],
                ) {
                    self.policy
                        .trace("kandinsky_imagesr.attention", UsedBackend::Vulkan, tokens);
                    round_parallel(self.pool, &mut out);
                    return Ok(out);
                }
            }
            if self.policy == ComputePolicy::Vulkan {
                return Err(match result {
                    Ok(()) => {
                        "Kandinsky ImageSR Vulkan attention failed the CPU sample check".into()
                    }
                    Err(e) => e.to_string(),
                });
            }
            self.gpu = None;
        }
        self.policy
            .trace("kandinsky_imagesr.attention", UsedBackend::Cpu, tokens);
        let batch_width = width * 32;
        let mut chunks = vec![Ok(Vec::new()); q.len().div_ceil(batch_width)];
        for_each_chunk_mut(self.pool, &mut chunks, 1, |batch, chunk| {
            let start = batch * batch_width;
            let queries = &q[start..(start + batch_width).min(q.len())];
            chunk[0] = crate::ops::nn::attention_on_cpu_batched(
                queries,
                k,
                v,
                AttentionSpec {
                    query_tokens: queries.len() / width,
                    ..spec
                },
            );
        });
        let mut output = Vec::with_capacity(q.len());
        for chunk in chunks {
            output.extend(chunk?);
        }
        round_parallel(self.pool, &mut output);
        Ok(output)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::nn::attention_on_cpu;

    #[test]
    #[should_panic(expected = "chunk_len must be positive")]
    fn rejects_zero_chunk_length() {
        for_each_chunk_mut(&ComputePool::new(1), &mut [0.0], 0, |_, _| {});
    }

    #[test]
    fn chunk_helper_covers_each_chunk_once_across_pool_widths() {
        for (threads, len, chunk_len) in [
            (1, 17, 3),
            (3, 17, 3),
            (8, 17, 3),
            (3, 2, 1),
            (3, 9, 9),
            (3, 100, 3),
        ] {
            let pool = ComputePool::new(threads);
            let mut output = vec![0.0; len];
            for_each_chunk_mut(&pool, &mut output, chunk_len, |chunk_index, chunk| {
                for (offset, value) in chunk.iter_mut().enumerate() {
                    *value = (chunk_index * chunk_len + offset) as f32;
                }
            });
            let expected: Vec<_> = (0..len).map(|index| index as f32).collect();
            assert_eq!(
                output, expected,
                "threads={threads} len={len} chunk={chunk_len}"
            );
        }
    }

    #[test]
    fn cpu_attention_preserves_query_order_with_a_partial_batch() {
        let tokens = 65;
        let (heads, dim) = (2, 4);
        let values: Vec<_> = (0..tokens * heads * dim)
            .map(|i| (i % 73) as f32 / 32.0 - 1.0)
            .collect();
        let spec = AttentionSpec {
            query_tokens: tokens,
            key_tokens: tokens,
            query_heads: heads,
            key_value_heads: heads,
            head_dim: dim,
            causal: false,
            scale: (dim as f32).sqrt().recip(),
        };
        let mut expected = attention_on_cpu(&values, &values, &values, spec).unwrap();
        round(&mut expected);
        let pool = ComputePool::new(3);
        let mut attention = Attention::new(&pool, ComputePolicy::Cpu).unwrap();
        let actual = attention
            .run(&values, &values, &values, heads, dim)
            .unwrap();
        assert_eq!(actual.len(), expected.len());
        for (i, (actual, expected)) in actual.into_iter().zip(expected).enumerate() {
            assert!(
                (actual - expected).abs() < 1e-5,
                "element {i}: {actual} vs {expected}"
            );
        }
        assert!(attention
            .run(&values, &values, &values[..8], heads, dim)
            .is_err());
    }

    #[test]
    fn convolution_matches_the_reference_bias_cast() {
        let pool = ComputePool::new(1);
        let mut conv = [1.003];
        let mut linear = conv;
        finish_projection(&mut conv, Some(&[-1.0]), true, &pool);
        finish_projection(&mut linear, Some(&[-1.0]), false, &pool);
        let expected = if cfg!(target_os = "macos") {
            linear[0]
        } else {
            0.0
        };
        assert!((conv[0] - expected).abs() < 1e-5, "{conv:?}");
        assert!(linear[0] > 0.0029);
    }

    #[test]
    fn grouped_projection_matches_separate_projections_bitwise() {
        let pool = std::sync::Arc::new(ComputePool::new(2));
        let n_in = 7;
        let n_out = 5;
        let rows = 19;
        let projections: Vec<_> = (0..3)
            .map(|projection| {
                let weight = Weight::from_quantized(QuantizedTensor::F32 {
                    data: (0..n_in * n_out)
                        .map(|index| (index + projection * 11) as f32 * 0.013 - 0.4)
                        .collect(),
                    n_in,
                    n_out,
                });
                Projection::from_parts(weight, Some(vec![projection as f32 * 0.07 - 0.1; n_out]))
            })
            .collect();
        let input: Vec<_> = (0..rows * n_in)
            .map(|index| (index as f32 * 0.19).sin())
            .collect();
        let bindings: Vec<_> = projections.iter().map(Projection::binding).collect();
        let mut grouped = LinearExecutor::new(
            ComputePolicy::Cpu,
            bindings.clone(),
            8,
            std::sync::Arc::clone(&pool),
        )
        .unwrap();
        let actual = Projection::forward3(
            [&projections[0], &projections[1], &projections[2]],
            &mut grouped,
            &input,
        )
        .unwrap();
        let mut separate = LinearExecutor::new(ComputePolicy::Cpu, bindings, 8, pool).unwrap();
        let expected: Vec<_> = projections
            .iter()
            .map(|projection| projection.forward(&mut separate, &input).unwrap())
            .collect();
        for (actual, expected) in actual.into_iter().zip(expected) {
            assert_eq!(actual, expected);
        }
    }

    #[cfg(feature = "vulkan")]
    #[test]
    #[ignore = "requires a Vulkan device"]
    fn grouped_projection_gpu_matches_separate_projections_bitwise() {
        crate::ops::enable_gpu();
        let _scope = ComputePolicy::Vulkan.enter_legacy_scope();
        let pool = std::sync::Arc::new(ComputePool::new(2));
        let n_in = 128;
        let n_out = 64;
        let rows = 37;
        let storage: Vec<_> = (0..3)
            .map(|projection| {
                (0..n_out * n_in)
                    .flat_map(|index| {
                        let value = ((index * 17 + projection * 13) % 97) as f32 / 32.0 - 1.5;
                        crate::ops::f32_to_bf16(value).to_le_bytes()
                    })
                    .collect::<Vec<_>>()
            })
            .collect();
        let projections: Vec<_> = storage
            .iter()
            .map(|bytes| {
                let weight = Weight::from_quantized(QuantizedTensor::from_bytes(
                    bytes,
                    GGMLType::BF16,
                    n_in,
                    n_out,
                ));
                Projection::from_parts(weight, None)
            })
            .collect();
        let input: Vec<_> = (0..rows * n_in)
            .map(|index| (index as f32 * 0.113).sin())
            .collect();
        let bindings: Vec<_> = projections.iter().map(Projection::binding).collect();
        let mut grouped = LinearExecutor::new(
            ComputePolicy::Vulkan,
            bindings.clone(),
            16,
            std::sync::Arc::clone(&pool),
        )
        .unwrap();
        let actual = Projection::forward3(
            [&projections[0], &projections[1], &projections[2]],
            &mut grouped,
            &input,
        )
        .unwrap();
        let mut separate = LinearExecutor::new(ComputePolicy::Vulkan, bindings, 16, pool).unwrap();
        let expected: Vec<_> = projections
            .iter()
            .map(|projection| projection.forward(&mut separate, &input).unwrap())
            .collect();
        for (projection, (actual, expected)) in actual.into_iter().zip(expected).enumerate() {
            assert_eq!(
                actual
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>(),
                expected
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>(),
                "projection={projection}"
            );
        }
    }
}
