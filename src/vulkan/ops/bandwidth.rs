//! The read bandwidth of the device.
//!
//! Every rate measured in this repository is a rate against a ceiling
//! that nobody has measured on this machine. The host peaks at 121 GB/s
//! and the projections reach 90-100 GB/s, but that does not say whether
//! the link itself goes faster than that: without the ceiling, a kernel
//! that is at the hardware limit looks the same as a kernel that is not.
//!
//! The probe reads a buffer and sums it. The reads are coalesced and the
//! sum is a tree reduction, so the only thing that limits the rate is
//! the memory system.

use super::{as_u32, BatchedLinearLayout, BatchedLinearRuntime, GpuWeightFormat, OperatorBindings};
use crate::vulkan::dense::UploadedBuffers;

/// The probe: a grid-stride read of a weight buffer.
const BANDWIDTH_PROBE: &[u8] = include_bytes!("../../../shaders/bin/bandwidth_probe.spv");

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

    /// The rate at which the device reads a buffer it has to go to memory
    /// for.
    ///
    /// The buffer is larger than any cache on the machine, so the number
    /// is the link and not the cache. The dispatch is repeated inside one
    /// command buffer, so the fence is not part of the rate.
    #[test]
    #[ignore = "requires a physical Vulkan device"]
    fn the_device_reads_at_what_rate() {
        let context = context();
        // Four sizes: the small ones fit in the cache, the large ones do
        // not, and the difference between them is the cache's share.
        for megabytes in [16usize, 64, 256, 1024] {
            let bytes = megabytes << 20;
            let words = bytes / 4;
            let mut layout = BatchedLinearLayout::new(1, 64, 64).unwrap();
            // Room for the per-group sums.
            layout.size = layout.size.max(4096 * 4 + 1024);
            let mut runtime = BatchedLinearRuntime::with_layout(context, layout, 4).unwrap();
            let mut buffers = UploadedBuffers::new(context);
            let data = vec![0x5au8; bytes];
            let buffer = buffers.upload(&data).unwrap();
            let bindings: OperatorBindings = runtime
                .ops
                .bind_weight_buffers(&[buffer], &[GpuWeightFormat::Q8_0])
                .unwrap();
            let pipeline = runtime.ops.add_shader(BANDWIDTH_PROBE).unwrap();

            // Enough groups to fill the device, and no more.
            let groups = (words / (64 * 64)).clamp(1, 4096);
            let push = [
                as_u32(words, "probe words").unwrap(),
                0u32,
                as_u32(groups, "probe groups").unwrap(),
            ];
            let dispatch = [as_u32(groups, "probe dispatch").unwrap(), 1, 1];

            // The dispatch, repeated: the rate is the work, not the fence.
            let repeats = 20;
            let mut best = f64::INFINITY;
            for _ in 0..20 {
                let start = std::time::Instant::now();
                let commands = super::super::TokenCommands::begin(context).unwrap();
                for _ in 0..repeats {
                    runtime
                        .ops
                        .record_custom(&commands, pipeline, Some(bindings), &push, dispatch)
                        .unwrap();
                }
                commands.submit_and_wait().unwrap();
                best = best.min(start.elapsed().as_secs_f64() / repeats as f64);
            }
            eprintln!(
                "device read: {megabytes:>5} MB in {:.4} ms = {:.1} GB/s",
                best * 1e3,
                bytes as f64 / best / 1e9,
            );
        }
    }

    /// Does the driver take a plain file's descriptor?
    ///
    /// A file the device can page in would let the expert tables be read
    /// straight from the model's mapping: no copy, no extra memory, and no
    /// upload. The probe asks the driver what it can do with the
    /// descriptor before anything is built on the answer.
    #[test]
    #[ignore = "requires a physical Vulkan device"]
    fn the_driver_takes_a_files_descriptor() {
        use std::os::unix::io::AsRawFd;
        let context = context();
        let path = std::env::var("RMI_PROBE_FILE").unwrap_or_else(|_| {
            "/tmp/rmi-qwen4-weights/Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf".into()
        });
        let Ok(file) = std::fs::File::open(&path) else {
            eprintln!("probe: no file at {path}");
            return;
        };
        let fd = file.as_raw_fd();
        let Some(external) = context.external_memory_fd() else {
            eprintln!("probe: the device has no external memory fd extension");
            return;
        };
        match unsafe {
            external.get_memory_fd_properties(ash::vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD, fd)
        } {
            Ok(properties) => eprintln!(
                "probe: {path} is importable, memory types {:#x}",
                properties.memory_type_bits
            ),
            Err(error) => eprintln!("probe: {path} is not importable: {error:?}"),
        }
    }
}
