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
        for megabytes in [16usize, 20, 24, 28, 32, 40, 48, 64, 96, 128] {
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

    /// The keep-alive: the work the device does while the host is busy.
    ///
    /// The device drops to a low clock when it has nothing to do, and the
    /// wake-up costs more than the work itself: a read that takes 60
    /// microseconds at full clock takes 450 after the device has been
    /// idle for a millisecond. The keep-alive gives the device something
    /// to do while the host is busy, and this measures what that is
    /// worth.
    ///
    /// The measurement is a repeated read with an idle period between
    /// the rounds, with and without a keep-alive covering the idle
    /// period. The keep-alive's length is a round count, so the sweep
    /// finds the count that covers the idle period.
    #[test]
    #[ignore = "requires a physical Vulkan device"]
    fn the_keep_alive_holds_the_clock() {
        let context = context();
        let bytes = 64usize << 20;
        let words = bytes / 4;
        let mut layout = BatchedLinearLayout::new(1, 64, 64).unwrap();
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
        let groups = (words / (64 * 64)).clamp(1, 4096);
        let push = [
            as_u32(words, "probe words").unwrap(),
            0u32,
            as_u32(groups, "probe groups").unwrap(),
        ];
        let dispatch = [as_u32(groups, "probe dispatch").unwrap(), 1, 1];

        // The device's queues: one queue is one stream of work, and the
        // keep-alive on it queues behind the real work instead of
        // running beside it.
        eprintln!("{}", context.queue_report());
        eprintln!("{}", context.memory_report());

        // The keep-alive's length, measured.
        for rounds in [1_000u32, 10_000, 100_000, 1_000_000] {
            let start = std::time::Instant::now();
            context.start_keepalive(rounds).unwrap();
            context.wait_keepalive().unwrap();
            eprintln!(
                "keep-alive {rounds} rounds: {:.3} ms",
                start.elapsed().as_secs_f64() * 1e3
            );
        }

        // The measurement: rounds of one read each, with an idle
        // period between them. The keep-alive covers the idle period.
        let rounds = 20u64;
        let idle_us = 1000u64;
        for keepalive_rounds in [0u32, 10_000, 100_000, 1_000_000] {
            let mut best = f64::INFINITY;
            for _ in 0..3 {
                let start = std::time::Instant::now();
                for _ in 0..rounds {
                    let commands = super::super::TokenCommands::begin(context).unwrap();
                    runtime
                        .ops
                        .record_custom(&commands, pipeline, Some(bindings), &push, dispatch)
                        .unwrap();
                    commands.submit_and_wait().unwrap();
                    if keepalive_rounds > 0 {
                        context.start_keepalive(keepalive_rounds).unwrap();
                    }
                    let until =
                        std::time::Instant::now() + std::time::Duration::from_micros(idle_us);
                    while std::time::Instant::now() < until {
                        std::hint::spin_loop();
                    }
                    if keepalive_rounds > 0 {
                        context.wait_keepalive().unwrap();
                    }
                }
                best = best.min(start.elapsed().as_secs_f64());
            }
            let total = (bytes as f64) * rounds as f64;
            eprintln!(
                "read with {idle_us} us idle, keep-alive {keepalive_rounds} rounds: \
                 {rounds} rounds, {} MB in {:.4} ms = {:.1} GB/s",
                total / 1e6,
                best * 1e3,
                total / best / 1e9,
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
    #[cfg(unix)]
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
