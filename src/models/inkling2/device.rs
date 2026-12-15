//! Shared Vulkan linear execution for the language-model head.
use crate::compute::ComputePolicy;
use crate::ops::kernel::Weight;

pub(super) struct OutputProjection {
    policy: ComputePolicy,
    #[cfg(feature = "vulkan")]
    device: Option<Device>,
}

#[cfg(feature = "vulkan")]
struct Device {
    runtime: crate::vulkan::ops::BatchedLinearRuntime,
    spec: crate::vulkan::ops::GpuMatmulSpec,
    widened_iq4: Option<Vec<u8>>,
}

impl OutputProjection {
    pub(super) fn new(policy: ComputePolicy, output: &Weight<'_>) -> Result<Self, String> {
        policy.check_build()?;
        #[cfg(feature = "vulkan")]
        let device = match policy.context().map_err(|e| e.to_string())? {
            Some(context) => match Device::new(context, output) {
                Ok(device) => Some(device),
                Err(error) if policy == ComputePolicy::Auto => {
                    eprintln!("Inkling 2 output on CPU: {error}");
                    None
                }
                Err(error) => return Err(error),
            },
            None => None,
        };
        #[cfg(not(feature = "vulkan"))]
        let _ = output;
        Ok(Self {
            policy,
            #[cfg(feature = "vulkan")]
            device,
        })
    }

    pub(super) fn try_forward(
        &mut self,
        weight: &Weight<'_>,
        input: &[f32],
    ) -> Result<Option<Vec<f32>>, String> {
        use crate::compute::UsedBackend;
        #[cfg(feature = "vulkan")]
        if let Some(device) = &mut self.device {
            let bytes = device
                .widened_iq4
                .as_deref()
                .or_else(|| weight.kernel.weight_bytes())
                .ok_or("Inkling 2 output has no accessible storage")?;
            let mut out = vec![0.0; weight.n_out];
            match device.runtime.matmul_rows(
                bytes,
                device.spec,
                input,
                1,
                weight.n_in,
                weight.n_out,
                &mut out,
                None,
            ) {
                Ok(()) => {
                    self.policy.trace("inkling2.output", UsedBackend::Vulkan, 1);
                    return Ok(Some(out));
                }
                Err(error) if self.policy == ComputePolicy::Auto => {
                    eprintln!("Inkling 2 output on CPU: {error}");
                    self.device = None;
                }
                Err(error) => return Err(format!("Inkling 2 Vulkan output: {error}")),
            }
        }
        #[cfg(not(feature = "vulkan"))]
        let _ = (weight, input);
        self.policy.trace("inkling2.output", UsedBackend::Cpu, 1);
        Ok(None)
    }
}

#[cfg(feature = "vulkan")]
impl Device {
    fn new(
        context: &'static crate::vulkan::VulkanContext,
        output: &Weight<'_>,
    ) -> Result<Self, String> {
        use crate::vulkan::ops::{BatchedLinearRuntime, GpuMatmulSpec, GpuWeightFormat};
        use crate::GGMLType;
        let runtime = BatchedLinearRuntime::new(context, 1, output.n_in, output.n_out, 2)
            .map_err(|e| e.to_string())?;
        let (spec, widened_iq4) = if output.ggml_type == GGMLType::IQ4_NL {
            let bytes = output
                .kernel
                .weight_bytes()
                .ok_or("Missing Inkling 2 IQ4_NL output bytes")?;
            (GpuWeightFormat::Q8_0.into(), Some(widen_iq4(bytes)))
        } else {
            (
                GpuMatmulSpec::prepared(output).map_err(|e| e.to_string())?,
                None,
            )
        };
        Ok(Self {
            runtime,
            spec,
            widened_iq4,
        })
    }
}

#[cfg(feature = "vulkan")]
fn widen_iq4(bytes: &[u8]) -> Vec<u8> {
    use crate::ops::quant::iq_tables::KVALUES_IQ4NL;
    // Both layouts have one FP16 scale per 32 values. The IQ4_NL codebook
    // already fits in signed bytes, so this expansion preserves every weight.
    let mut widened = vec![0; bytes.len() / 18 * 34];
    for (src, dst) in bytes.chunks_exact(18).zip(widened.chunks_exact_mut(34)) {
        dst[..2].copy_from_slice(&src[..2]);
        for (i, &q) in src[2..].iter().enumerate() {
            dst[2 + i] = KVALUES_IQ4NL[(q & 15) as usize] as u8;
            dst[18 + i] = KVALUES_IQ4NL[(q >> 4) as usize] as u8;
        }
    }
    widened
}

#[cfg(all(test, feature = "vulkan"))]
#[test]
fn widened_iq4_weights_decode_exactly() {
    let mut weight = [0x78; 18];
    weight[..2].copy_from_slice(&0x3c00u16.to_le_bytes());
    let widened = widen_iq4(&weight);
    let mut expected = [0.0; 32];
    let mut actual = [0.0; 32];
    crate::ops::quant::dequantize_row_iq4_nl(&weight, &mut expected);
    crate::ops::embedding::embedding_lookup_q8_0(&widened, 0, 32, &mut actual);
    assert_eq!(expected, actual);
}
