//! The FMA throughput of the device.
//!
//! Every rate in this repository is compared against a ceiling, and the
//! FP32 ceiling was the last one still estimated: the notes said the
//! convolution kernels reach 1.9 T MAC/s, "a small part of the FP32 peak",
//! with the peak worked out from a core count and a clock that nobody
//! checked on this machine. This probe is the denominator: pure FMAs and no
//! memory traffic, so what limits the rate is the FP32 pipe itself.

use super::{as_u32, BatchedLinearLayout, BatchedLinearRuntime, GpuWeightFormat, OperatorBindings};
use crate::vulkan::dense::UploadedBuffers;

/// The probe: four independent chains of FMAs per lane.
const FMA_PROBE: &[u8] = include_bytes!("../../../shaders/bin/fma_probe.spv");

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compute::ComputePolicy;
    use crate::vulkan::VulkanContext;

    fn context() -> &'static VulkanContext {
        ComputePolicy::Auto
            .context()
            .unwrap()
            .expect("requires Vulkan device")
    }

    /// The rate at which the device does FMAs, with no memory in the way.
    ///
    /// The grid sweeps the number of 64-lane workgroups: the device has
    /// some number of multiprocessors and each holds some number of these
    /// workgroups, so the rate rises until the device is full and then it
    /// stands still. The saturation point is that product.
    #[test]
    #[ignore = "requires a physical Vulkan device"]
    fn the_device_does_fma_at_what_rate() {
        let context = context();
        // The arena holds one output word per group, and the runtime's own
        // layout comes first; the group count stays inside it.
        let mut layout = BatchedLinearLayout::new(1, 64, 64).unwrap();
        layout.size = layout.size.max(4096 * 4 + 1024);
        let mut runtime = BatchedLinearRuntime::with_layout(context, layout, 4).unwrap();
        let mut buffers = UploadedBuffers::new(context);
        let data = vec![0x5au8; 4096];
        let buffer = buffers.upload(&data).unwrap();
        let bindings: OperatorBindings = runtime
            .ops
            .bind_weight_buffers(&[buffer], &[GpuWeightFormat::Q8_0])
            .unwrap();
        let pipeline = runtime.ops.add_shader(FMA_PROBE).unwrap();

        // Enough iterations that one dispatch is well past the cost of the
        // dispatch itself.
        let iters = 1u32 << 18;
        let mut best = 0.0f64;
        for groups in [48u32, 96, 192, 384, 768, 1536, 3072] {
            let push = [
                iters,
                0u32,
                as_u32(groups as usize, "probe groups").unwrap(),
            ];
            let dispatch = [groups, 1, 1];
            // The dispatch is repeated inside one command buffer, so the
            // fence is not part of the rate. The best of the runs, because
            // the clock is the one thing a single run can catch cold.
            let repeats = 5;
            let mut best_seconds = f64::INFINITY;
            for _ in 0..8 {
                let start = std::time::Instant::now();
                let commands = super::super::TokenCommands::begin(context).unwrap();
                for _ in 0..repeats {
                    runtime
                        .ops
                        .record_custom(&commands, pipeline, Some(bindings), &push, dispatch)
                        .unwrap();
                }
                commands.submit_and_wait().unwrap();
                best_seconds = best_seconds.min(start.elapsed().as_secs_f64() / repeats as f64);
            }
            // Each lane does four FMAs per iteration: one MAC each, and two
            // FLOPs.
            let macs = (groups as f64) * 64.0 * (iters as f64) * 4.0;
            let rate = macs / best_seconds;
            best = best.max(rate);
            eprintln!(
                "fma probe: groups {groups:>5}  {:.4} ms  {:.2} T MAC/s  {:.2} TFLOP/s",
                best_seconds * 1e3,
                rate / 1e12,
                rate * 2.0 / 1e12,
            );
        }
        eprintln!(
            "fma probe: best {:.2} T MAC/s ({:.2} TFLOP/s)",
            best / 1e12,
            best * 2.0 / 1e12
        );
    }
}
