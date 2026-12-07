//! Explicit component offload. Layout, pointwise functions and sampling stay on the host.
use crate::compute::linear::{LinearBinding, LinearMode};
use crate::{compute::ComputePolicy, core::thread_pool::ComputePool, ops::nn::Linear};

pub(super) struct Execution {
    policy: ComputePolicy,
    weight_only_projections: bool,
    #[cfg(feature = "vulkan")]
    gpu: std::sync::Mutex<Option<super::device::Device>>,
}

impl Execution {
    pub fn attention(
        &self,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        heads: usize,
    ) -> Result<Option<Vec<f32>>, String> {
        #[cfg(feature = "vulkan")]
        return self.run("sophon_attention", |gpu| gpu.attention(q, k, v, heads));
        #[cfg(not(feature = "vulkan"))]
        {
            let _ = (q, k, v, heads);
            Ok(None)
        }
    }

    pub fn log_mel(&self, samples: &[f32]) -> Result<crate::ops::audio::frontend::LogMel, String> {
        use crate::ops::audio::frontend;
        #[cfg(feature = "vulkan")]
        if let Some(raw) = self.run("sophon_frontend", |gpu| {
            let padded = frontend::reflect_pad(samples).map_err(|e| format!("{e:?}"))?;
            let frames = samples.len() / frontend::HOP;
            let power = gpu.spectrum(
                &padded,
                &frontend::periodic_hann_window(),
                frames,
                frontend::HOP,
                true,
            )?;
            let filters = frontend::mel_filters().map_err(|e| format!("{e:?}"))?;
            let count = frames
                .checked_mul(frontend::MEL_BINS)
                .ok_or("mel size overflow")?;
            gpu.custom(
                4,
                &[&power, filters],
                count,
                &[u32::try_from(frames).map_err(|_| "mel frames overflow")?],
                count.div_ceil(64),
            )
        })? {
            let maximum = raw.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let normalized = raw
                .iter()
                .map(|v| (v.max(maximum - 8.0) + 4.0) / 4.0)
                .collect();
            return Ok(frontend::LogMel {
                frames: samples.len() / frontend::HOP,
                raw,
                normalized,
            });
        }
        frontend::compute_log_mel_trimmed(samples).map_err(|e| format!("Sophon frontend: {e:?}"))
    }

    pub fn cpu() -> Self {
        Self {
            policy: ComputePolicy::Cpu,
            weight_only_projections: false,
            #[cfg(feature = "vulkan")]
            gpu: std::sync::Mutex::new(None),
        }
    }

    pub fn new(policy: ComputePolicy) -> Result<Self, String> {
        policy.check_build().map_err(|e| e.to_string())?;
        #[cfg(feature = "vulkan")]
        let gpu = if crate::ops::scalar_mode() {
            policy.context_with(|| Err("Sophon scalar mode requires CPU".into()))
        } else {
            policy.context()
        }
        .map_err(|e| e.to_string())?
        .map(super::device::Device::new);
        Ok(Self {
            policy,
            weight_only_projections: false,
            #[cfg(feature = "vulkan")]
            gpu: std::sync::Mutex::new(gpu),
        })
    }

    pub(super) fn with_weight_only_projections(mut self) -> Self {
        self.weight_only_projections = true;
        self
    }

    #[cfg(feature = "vulkan")]
    pub fn run(
        &self,
        stage: &str,
        op: impl FnOnce(&mut super::device::Device) -> Result<Vec<f32>, String>,
    ) -> Result<Option<Vec<f32>>, String> {
        let mut guard = self.gpu.lock().map_err(|_| "Sophon device lock poisoned")?;
        let Some(gpu) = guard.as_mut() else {
            if self.policy == ComputePolicy::Vulkan {
                return Err("Sophon Vulkan execution is unavailable".into());
            }
            return Ok(None);
        };
        match op(gpu) {
            Ok(values) if values.iter().all(|v| v.is_finite()) => {
                self.policy
                    .trace(stage, crate::compute::UsedBackend::Vulkan, values.len());
                Ok(Some(values))
            }
            result => {
                let error = result
                    .err()
                    .unwrap_or_else(|| "nonfinite device result".into());
                if self.policy == ComputePolicy::Vulkan {
                    return Err(format!("{stage}: {error}"));
                }
                log::warn!("{stage}: CPU fallback: {error}");
                *guard = None;
                Ok(None)
            }
        }
    }

    pub fn project(
        &self,
        binding: LinearBinding<'_, '_>,
        input: &[f32],
        rows: usize,
    ) -> Result<Option<Vec<f32>>, String> {
        #[cfg(feature = "vulkan")]
        return self.run("sophon_projection", |gpu| {
            gpu.project(binding, input, rows, self.weight_only_projections)
        });
        #[cfg(not(feature = "vulkan"))]
        {
            let _ = (binding, input, rows, self.policy);
            Ok(None)
        }
    }

    pub fn linear(
        &self,
        linear: &Linear<'_>,
        pool: &ComputePool,
        input: &[f32],
        rows: usize,
    ) -> Result<Vec<f32>, String> {
        let mut binding = linear.binding();
        if self.weight_only_projections {
            binding = LinearBinding::weight_only(binding.weight);
        }
        let mut output = match self.project(binding, input, rows)? {
            Some(output) => output,
            None if binding.mode == LinearMode::WeightOnly => {
                use crate::ops::nn::checked_len;
                if input.len() != checked_len("Sophon projection input", &[rows, linear.n_in()])? {
                    return Err("invalid Sophon projection input shape".into());
                }
                let mut output =
                    vec![0.0; checked_len("Sophon projection output", &[rows, linear.n_out()])?];
                binding
                    .weight
                    .matmul_weight_only(input, &mut output, pool)?;
                output
            }
            None => {
                let _scope = ComputePolicy::Cpu.cpu_scope();
                return linear.forward(pool, input, rows);
            }
        };
        if let Some(bias) = linear.bias() {
            for row in output.chunks_exact_mut(linear.n_out()) {
                for (v, b) in row.iter_mut().zip(bias) {
                    *v += b;
                }
            }
        }
        Ok(output)
    }
}

#[cfg(test)]
fn check_weight_only_projection(execution: Execution) {
    use crate::ops::kernel::{QuantizedTensor, Weight};

    let width = 192;
    let mut block = [0u8; 34];
    block[..2].copy_from_slice(&crate::ops::f32_to_f16(1.0).to_le_bytes());
    block[2] = 3;
    let bytes = block.repeat(width / 32);
    let weight = Weight::from_quantized(QuantizedTensor::from_bytes(
        &bytes,
        crate::GGMLType::Q8_0,
        width,
        1,
    ));
    let linear = Linear::from_weight(weight, Some(vec![0.25])).unwrap();
    let mut row = vec![0.0; width];
    row[0] = 0.002;
    row[31] = 8.0;
    let mut input = row.repeat(33);
    let tail = &mut input[32 * width..];
    tail.fill(0.0);
    tail[0] = 1e8;
    tail[64] = 1.0;
    tail[128] = -1e8;
    let output = execution
        .with_weight_only_projections()
        .linear(&linear, &ComputePool::new(2), &input, 33)
        .unwrap();
    assert_eq!(output.len(), 33);
    assert!(output[..32]
        .iter()
        .all(|value| (value - 0.256).abs() < 1e-6));
    assert!((output[32] - 3.25).abs() < 1e-6, "{}", output[32]);
}

#[test]
fn packed_flow_projection_keeps_f32_activations_on_cpu() {
    check_weight_only_projection(Execution::cpu());
}

#[cfg(all(test, feature = "vulkan"))]
mod tests {
    use super::*;
    use crate::models::sophon_realtime::tests::assert_close;
    use crate::ops::kernel::{QuantizedTensor, Weight};

    #[test]
    #[ignore = "requires a hardware Vulkan device"]
    fn packed_flow_projection_keeps_f32_activations_on_vulkan() {
        check_weight_only_projection(Execution::new(ComputePolicy::Vulkan).unwrap());
    }

    #[test]
    #[ignore = "requires Vulkan; also run on Lavapipe in CI"]
    fn packed_flow_projection_retains_the_rounding_residual() {
        let width = 320;
        let mut block = [0x88; 18];
        block[..2].copy_from_slice(&crate::ops::f32_to_f16(1.0).to_le_bytes());
        block[2] = 0x89;
        let bytes = block.repeat(width / 32);
        let weight = Weight::from_quantized(QuantizedTensor::from_bytes(
            &bytes,
            crate::GGMLType::Q4_0,
            width,
            1,
        ));
        let linear = Linear::from_weight(weight, None).unwrap();
        // Each row accumulates in one lane. The residual matters after
        // cancellation and when the sum falls just past an F32 midpoint.
        let half_ulp = f32::EPSILON * 0.5;
        let large = 33_554_432.0;
        let terms = [
            [1.0, half_ulp, half_ulp * half_ulp * 0.5, 0.0, 0.0],
            [large, 1.0, half_ulp * 0.5, -large, half_ulp - 1.0],
            [large, 1.0, half_ulp, -large, -0.125 - half_ulp * 0.25],
        ];
        let mut input = vec![0.0; terms.len() * width];
        for (row, terms) in input.chunks_exact_mut(width).zip(terms) {
            for (lane, term) in row.iter_mut().step_by(64).zip(terms) {
                *lane = term;
            }
        }
        // Exercise the shader on Lavapipe as well as hardware Vulkan.
        let context = Box::leak(Box::new(crate::vulkan::VulkanContext::new().unwrap()));
        let execution = Execution {
            policy: ComputePolicy::Vulkan,
            weight_only_projections: false,
            gpu: std::sync::Mutex::new(Some(super::super::device::Device::new(context))),
        };
        let output = execution
            .with_weight_only_projections()
            .linear(&linear, &ComputePool::new(1), &input, terms.len())
            .unwrap();
        assert_eq!(output.len(), terms.len());
        for (terms, value) in terms.into_iter().zip(output) {
            let expected: f64 = terms.into_iter().map(f64::from).sum();
            let rounded = expected as f32;
            let tolerance = f64::from(rounded.next_up() - rounded) * 0.5;
            let error = (f64::from(value) - expected).abs();
            assert!(error <= tolerance, "error {error}, expected {expected}");
        }
    }

    #[test]
    fn strict_unavailable_device_cannot_fall_back() {
        let strict = Execution {
            policy: ComputePolicy::Vulkan,
            weight_only_projections: false,
            gpu: std::sync::Mutex::new(None),
        };
        assert!(strict.run("test", |_| Ok(vec![1.0])).is_err());
        assert!(Execution::cpu()
            .run("test", |_| panic!("CPU initialized device"))
            .unwrap()
            .is_none());
    }

    #[test]
    #[ignore = "requires a hardware Vulkan device"]
    fn vulkan_frontend_matches_cpu_short_and_boundary_audio() {
        let gpu = Execution::new(ComputePolicy::Vulkan).unwrap();
        for length in [320, 4000, 16001] {
            let samples: Vec<_> = (0..length)
                .map(|n| (n as f32 * 0.173).sin() * 0.25 + (n as f32 * 0.019).cos() * 0.1)
                .collect();
            let expected = Execution::cpu().log_mel(&samples).unwrap();
            let actual = gpu.log_mel(&samples).unwrap();
            assert_eq!(actual.frames, expected.frames);
            assert_close(&actual.normalized, &expected.normalized);
        }
    }

    #[test]
    #[ignore = "requires a hardware Vulkan device"]
    fn vulkan_f16_projection_keeps_opted_in_f32_activations_across_batches() {
        let gpu = Execution::new(ComputePolicy::Vulkan).unwrap();
        let bytes: Vec<_> = (0..128 * 7)
            .flat_map(|n| {
                crate::ops::f32_to_f16(((n * 17 % 127) as f32 - 63.0) / 64.0).to_le_bytes()
            })
            .collect();
        let weight = Weight::from_quantized(QuantizedTensor::from_bytes(
            &bytes,
            crate::GGMLType::F16,
            128,
            7,
        ));
        assert!(!weight.kernel.keeps_f32_activation());
        let linear = Linear::from_weight(weight, None)
            .unwrap()
            .with_f32_activations();
        let weight = linear.binding().weight;
        assert!(weight.kernel.keeps_f32_activation());
        let input: Vec<_> = (0..65 * 128)
            .map(|n| ((n * 23 % 163) as f32 - 81.0) / 113.0)
            .collect();
        for rows in [1, 32, 65, 3] {
            let actual = gpu
                .project(linear.binding(), &input[..rows * 128], rows)
                .unwrap()
                .unwrap();
            let mut expected = vec![0.0; rows * 7];
            for (x, y) in input[..rows * 128]
                .chunks_exact(128)
                .zip(expected.chunks_exact_mut(7))
            {
                weight
                    .kernel
                    .forward_prepared(x, &[], &[], None, y, 128, 7, 0, 1);
            }
            assert_close(&actual, &expected);
        }
        for width in [16, 24, 31, 64] {
            let bytes = crate::ops::f32_to_f16(1.0).to_le_bytes().repeat(width * 8);
            let weight = Weight::from_quantized(QuantizedTensor::from_bytes(
                &bytes,
                crate::GGMLType::F16,
                width,
                8,
            ));
            let linear = Linear::from_weight(weight, Some(vec![1.0; 8]))
                .unwrap()
                .with_f32_activations();
            let mut input = vec![0.0; 33 * width];
            for row in input.chunks_exact_mut(width) {
                for (index, value) in [(0, 1e8), (4, 1.0), (8, -1e8), (12, 1.0), (width - 1, 1.0)] {
                    row[index] = value;
                }
            }
            let expected = Execution::cpu()
                .linear(&linear, &ComputePool::new(2), &input, 33)
                .unwrap();
            let actual = gpu
                .linear(&linear, &ComputePool::new(2), &input, 33)
                .unwrap();
            assert_close(&actual, &expected);
        }
    }

    #[test]
    #[ignore = "requires a hardware Vulkan device"]
    fn vulkan_f32_projection_preserves_cancellation_for_speech() {
        let gpu = Execution::new(ComputePolicy::Vulkan).unwrap();
        let bytes = 1.0f32.to_le_bytes().repeat(64 * 7);
        let weight = Weight::from_f32_bytes(&bytes, 64, 7).unwrap();
        let linear = Linear::from_weight(weight, None).unwrap();
        let mut input = vec![0.0; 33 * 64];
        for row in input.chunks_exact_mut(64) {
            row[..4].copy_from_slice(&[16_777_216.0, 1.0, -16_777_216.0, 1.0]);
            row[63] = 1.0;
        }
        if crate::ops::has_avx512_fma() {
            // Two 16-lane accumulators preserve both unit terms across these four blocks.
            let row = &mut input[32 * 64..];
            row.fill(0.0);
            for (index, value) in [(0, 1e8), (16, 1.0), (32, -1e8), (48, 1.0)] {
                row[index] = value;
            }
        }
        let expected = Execution::cpu()
            .linear(&linear, &ComputePool::new(2), &input, 33)
            .unwrap();
        let actual = gpu
            .linear(&linear, &ComputePool::new(2), &input, 33)
            .unwrap();
        assert_close(&actual, &expected);
    }

    #[test]
    #[ignore = "requires a hardware Vulkan device"]
    fn vulkan_attention_normalizes_before_cancelling_values() {
        let gpu = Execution::new(ComputePolicy::Vulkan).unwrap();
        let q = vec![0.0; 64];
        let k = vec![0.0; 5 * 64];
        let v: Vec<_> = [1e7, 1.0, -1e7, 1.0, 0.0]
            .into_iter()
            .flat_map(|value| [value; 64])
            .collect();
        let expected = crate::ops::nn::attention_on_cpu(
            &q,
            &k,
            &v,
            crate::ops::nn::AttentionSpec {
                query_tokens: 1,
                key_tokens: 5,
                query_heads: 1,
                key_value_heads: 1,
                head_dim: 64,
                causal: false,
                scale: 0.125,
            },
        )
        .unwrap();
        let actual = gpu.attention(&q, &k, &v, 1).unwrap().unwrap();
        assert_close(&actual, &expected);
    }

    #[test]
    #[ignore = "requires a hardware Vulkan device"]
    fn vulkan_attention_preserves_exponential_near_midpoint() {
        let gpu = Execution::new(ComputePolicy::Vulkan).unwrap();
        let score = -1.014_980_2_f32;
        let exp = f64::from(score).exp() as f32;
        let mut q = vec![0.0; 64];
        let mut k = vec![0.0; 3 * 64];
        q[0] = 1.0;
        k[0] = 8.0 * score;
        let v: Vec<_> = [1.0e7, -exp * 1.0e7, 2.0]
            .into_iter()
            .flat_map(|value| [value; 64])
            .collect();
        let spec = crate::ops::nn::AttentionSpec {
            query_tokens: 1,
            key_tokens: 3,
            query_heads: 1,
            key_value_heads: 1,
            head_dim: 64,
            causal: false,
            scale: 0.125,
        };
        let expected = crate::ops::nn::attention_on_cpu_with_f64_exp(&q, &k, &v, spec).unwrap();
        let actual = gpu.attention(&q, &k, &v, 1).unwrap().unwrap();
        assert_close(&actual, &expected);
    }

    #[test]
    #[ignore = "requires a hardware Vulkan device"]
    fn auto_discards_nonfinite_output_and_disables_failed_component() {
        let auto = Execution::new(ComputePolicy::Auto).unwrap();
        assert!(auto.gpu.lock().unwrap().is_some());
        assert!(auto
            .run("test", |_| Ok(vec![1.0, f32::NAN]))
            .unwrap()
            .is_none());
        assert!(auto
            .run("test", |_| panic!("failed device reused"))
            .unwrap()
            .is_none());
        let strict = Execution::new(ComputePolicy::Vulkan).unwrap();
        assert!(strict
            .run("test", |_| Err("injected failure".into()))
            .unwrap_err()
            .contains("injected failure"));
        let bytes = 2.0f32.to_le_bytes().repeat(4);
        let weight = Weight::from_f32_bytes(&bytes, 2, 2).unwrap();
        let linear = Linear::from_weight(weight, Some(vec![0.5, 1.0])).unwrap();
        assert_eq!(
            auto.linear(&linear, &ComputePool::new(2), &[1.0, 3.0], 1)
                .unwrap(),
            vec![8.5, 9.0]
        );
    }
}
