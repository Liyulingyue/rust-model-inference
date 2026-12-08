//! Experimental mixed execution of Qwen4's stateless vocabulary projection.
//!
//! The CPU owns the trunk and all sequence state. This adapter is an explicit
//! exception to the legacy matmul fence, not a Qwen35VulkanSession.

use crate::compute::{ComputePolicy, UsedBackend};
use crate::ops::kernel::Weight;
use crate::vulkan::ops::{BatchedLinearRuntime, GpuMatmulSpec, GpuWeightFormat};

pub(crate) struct VulkanHead {
    runtime: BatchedLinearRuntime,
    spec: GpuMatmulSpec,
}

impl VulkanHead {
    pub(crate) fn for_session(policy: ComputePolicy, weight: &Weight<'_>) -> Option<Self> {
        if policy != ComputePolicy::Auto
            || std::env::var("RMI_QWEN4_VULKAN_HEAD").as_deref() != Ok("1")
        {
            return None;
        }
        let context = match policy.context() {
            Ok(Some(context)) => context,
            Ok(None) => return None,
            Err(error) => {
                eprintln!("[Qwen4 Vulkan head] CPU fallback: {error}");
                return None;
            }
        };
        match Self::new(context, weight) {
            Ok(head) => Some(head),
            Err(error) => {
                eprintln!("[Qwen4 Vulkan head] CPU fallback: {error}");
                None
            }
        }
    }

    fn new(
        context: &'static crate::vulkan::VulkanContext,
        weight: &Weight<'_>,
    ) -> Result<Self, String> {
        let spec = GpuMatmulSpec::prepared(weight).map_err(|e| e.to_string())?;
        match spec.format {
            GpuWeightFormat::Q6_K => context.validate_q8_k_activation_contract()?,
            GpuWeightFormat::Q8_0 => context.validate_q8_0_activation_contract()?,
            other => return Err(format!("unvalidated output projection format {other:?}")),
        }
        let runtime = BatchedLinearRuntime::new(context, 1, weight.n_in, weight.n_out, 2)
            .map_err(|e| e.to_string())?;
        Ok(Self { runtime, spec })
    }

    /// On error, discard the device result and disable this projection for
    /// the rest of the session. The caller still owns the exact CPU hidden row.
    pub(crate) fn try_forward(
        head: &mut Option<Self>,
        weight: &Weight<'_>,
        hidden: &[f32],
        logits: &mut [f32],
    ) -> bool {
        let Some(device) = head else { return false };
        let started = std::time::Instant::now();
        match device.forward(weight, hidden, logits) {
            Ok(()) => {
                ComputePolicy::Auto.trace("qwen4.output", UsedBackend::Vulkan, 1);
                if std::env::var_os("RMI_COMPUTE_TRACE").is_some() {
                    eprintln!(
                        "qwen4.output elapsed_us={} state=cpu_trunk",
                        started.elapsed().as_micros()
                    );
                }
                true
            }
            Err(error) => {
                eprintln!("[Qwen4 Vulkan head] CPU fallback: {error}");
                *head = None;
                false
            }
        }
    }

    fn forward(
        &mut self,
        weight: &Weight<'_>,
        hidden: &[f32],
        logits: &mut [f32],
    ) -> Result<(), String> {
        if crate::vulkan::gpu_broken() {
            return Err("Vulkan disabled after a queue failure".into());
        }
        if hidden.len() != weight.n_in
            || logits.len() != weight.n_out
            || hidden.iter().any(|v| !v.is_finite())
        {
            return Err("invalid hidden row or output shape".into());
        }
        let bytes = weight
            .kernel
            .weight_bytes()
            .ok_or("output has no packed weight bytes")?;
        self.runtime
            .matmul_rows(
                bytes,
                self.spec,
                hidden,
                1,
                weight.n_in,
                weight.n_out,
                logits,
            )
            .map_err(|e| e.to_string())?;
        if logits.iter().any(|v| !v.is_finite()) {
            return Err("device returned non-finite logits".into());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::tensor::GGMLType;
    use crate::ops::kernel::QuantizedTensor;

    #[test]
    #[ignore = "requires a real Vulkan compute device"]
    fn mixed_head_reuses_resident_weights_and_discards_failed_projection() {
        let context = ComputePolicy::Auto
            .context()
            .unwrap()
            .expect("hardware Vulkan device");
        let n_in = 256;
        let n_out = 8;
        // A valid Q8_0 block: 32 signed values and an f16 scale. Make
        // every row/block distinct and exercise resident reuse on 3 inputs.
        let mut bytes = vec![0u8; n_out * (n_in / 32) * 34];
        for (i, block) in bytes.chunks_exact_mut(34).enumerate() {
            block[..2].copy_from_slice(&0x3400u16.to_le_bytes());
            for (j, q) in block[2..].iter_mut().enumerate() {
                *q = (((i * 13 + j * 17) % 113) as i8 - 56) as u8;
            }
        }
        let weight = Weight::from_quantized(QuantizedTensor::from_bytes(
            &bytes,
            GGMLType::Q8_0,
            n_in,
            n_out,
        ));
        let mut head = Some(VulkanHead::new(context, &weight).unwrap());
        let mut logits = vec![0.0; n_out];
        let mut observed = Vec::new();
        for step in 0..3 {
            let input = (0..n_in)
                .map(|i| ((i + step) as f32 * 0.173).sin())
                .collect::<Vec<_>>();
            let expected = {
                let _cpu = ComputePolicy::Cpu.cpu_scope();
                weight.matmul(&input)
            };
            assert!(VulkanHead::try_forward(
                &mut head,
                &weight,
                &input,
                &mut logits
            ));
            let upper = expected
                .iter()
                .fold(0f64, |sum, &value| sum + f64::from(value).powi(2));
            let error = expected.iter().zip(&logits).fold(0f64, |sum, (&a, &b)| {
                sum + (f64::from(a) - f64::from(b)).powi(2)
            });
            assert!((error / upper).sqrt() < 3e-3, "{expected:?} vs {logits:?}");
            observed.push(logits.clone());
        }
        assert_ne!(observed[0], observed[1]);
        let before = context.submission_count();
        head.as_mut().unwrap().runtime.begin_commands =
            |_| Err(crate::vulkan::VulkanError::Timeout);
        let previous = logits.clone();
        assert!(!VulkanHead::try_forward(
            &mut head,
            &weight,
            &[0.0; 256],
            &mut logits
        ));
        assert_eq!(context.submission_count(), before);
        assert_eq!(logits, previous);
        assert!(head.is_none());
        assert!(!VulkanHead::try_forward(
            &mut head,
            &weight,
            &[0.0; 256],
            &mut logits
        ));
    }
}
