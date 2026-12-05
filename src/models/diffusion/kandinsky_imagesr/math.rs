use crate::compute::linear::{LinearBinding, LinearExecutor};
use crate::compute::{ComputePolicy, UsedBackend};
use crate::core::tensor::{GGMLType, TensorSource};
use crate::ops::kernel::{QuantizedTensor, Weight};
use crate::ops::nn::{attention_on_cpu, load_float_values, AttentionSpec};
use rayon::prelude::*;

pub(super) fn bf16(value: f32) -> f32 {
    crate::ops::bf16_to_f32(crate::ops::f32_to_bf16(value))
}

pub(super) use crate::ops::bf16_round_inplace as round;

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
        finish_projection(output, self.bias.as_deref(), convolution);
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
}

fn finish_projection(output: &mut [f32], bias: Option<&[f32]>, convolution: bool) {
    if let Some(bias) = bias {
        // PyTorch on CUDA and ROCm materializes the BF16 convolution before adding bias.
        if convolution && !cfg!(target_os = "macos") {
            round(output);
        }
        for row in output.chunks_exact_mut(bias.len()) {
            crate::ops::vec_add_into(bias, row);
        }
    }
    round(output);
}

pub(super) struct Attention<'a> {
    cpu: &'a rayon::ThreadPool,
    policy: ComputePolicy,
    #[cfg(feature = "vulkan")]
    gpu: Option<crate::vulkan::ops::AttentionRuntime>,
}

impl<'a> Attention<'a> {
    pub(super) fn new(cpu: &'a rayon::ThreadPool, policy: ComputePolicy) -> Result<Self, String> {
        #[cfg(feature = "vulkan")]
        let gpu = policy
            .context_with(|| {
                let context = ComputePolicy::Vulkan
                    .context()
                    .map_err(|e| e.to_string())?
                    .ok_or("Vulkan attention requires a device")?;
                let max_elements = (super::LATENT * super::LATENT * 512)
                    .max(super::dit::TOKENS * super::dit::WIDTH);
                crate::vulkan::ops::AttentionRuntime::new(context, (max_elements, max_elements))
                    .map_err(|e| e.to_string())
            })
            .map_err(|e| e.to_string())?;
        Ok(Self {
            cpu,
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
                    round(&mut out);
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
        let chunks = self.cpu.install(|| {
            q.par_chunks(width * 16)
                .map(|queries| {
                    attention_on_cpu(
                        queries,
                        k,
                        v,
                        AttentionSpec {
                            query_tokens: queries.len() / width,
                            ..spec
                        },
                    )
                })
                .collect::<Result<Vec<_>, _>>()
        })?;
        let mut output: Vec<_> = chunks.into_iter().flatten().collect();
        round(&mut output);
        Ok(output)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn convolution_matches_the_reference_bias_cast() {
        let mut conv = [1.003];
        let mut linear = conv;
        finish_projection(&mut conv, Some(&[-1.0]), true);
        finish_projection(&mut linear, Some(&[-1.0]), false);
        let expected = if cfg!(target_os = "macos") {
            linear[0]
        } else {
            0.0
        };
        assert!((conv[0] - expected).abs() < 1e-5, "{conv:?}");
        assert!(linear[0] > 0.0029);
    }
}
