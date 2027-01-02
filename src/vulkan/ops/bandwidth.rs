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

/// Discard one warmup and time five submissions. Each repeats exactly
/// the same operation four times to amortize the host wait.
fn median_dispatch_us(
    context: &super::VulkanContext,
    record: impl Fn(&super::TokenCommands<'_>),
) -> f64 {
    const REPEATS: usize = 4;
    let mut samples = [0.0; 6];
    for us in &mut samples {
        let start = std::time::Instant::now();
        let commands = super::TokenCommands::begin(context).unwrap();
        for _ in 0..REPEATS {
            record(&commands);
        }
        commands.submit_and_wait().unwrap();
        *us = start.elapsed().as_secs_f64() * 1e6 / REPEATS as f64;
    }
    samples[1..].sort_by(f64::total_cmp);
    samples[3]
}

/// Time the recurrent (GDN) update on the decode shape.
///
/// The MoE and the dense projections have probes; the recurrent update did
/// not, and a hybrid model spends most of its layers on it -- the state
/// update is a chain over the state columns, so it is latency bound and its
/// cost does not follow the weight bytes. The dimensions below are the
/// ones a Qwen3.5 MoE checkpoint uses (16 key heads, 32 value heads, a
/// 128-wide head). Timing is diagnostic, never a correctness gate.
///
/// Run one probe at a time (`--test-threads=1`): the probes are
/// `#[ignore]`d, but a filtered run still runs the selected tests in
/// parallel, and on one device they measure each other.
#[test]
#[ignore = "requires a physical Vulkan device"]
fn recurrent_ssm_projection_timings() {
    use super::{f32_region, GpuBuffer, Qwen3Ops};
    let context = crate::vulkan::leaked_test_context();
    const K_HEADS: usize = 16;
    const V_HEADS: usize = 32;
    const DIM: usize = 128;
    for rows in [1usize, 8] {
        let mut cursor = 0;
        let q = f32_region(&mut cursor, rows * K_HEADS * DIM).unwrap();
        let k = f32_region(&mut cursor, rows * K_HEADS * DIM).unwrap();
        let v = f32_region(&mut cursor, rows * V_HEADS * DIM).unwrap();
        let gate = f32_region(&mut cursor, rows * V_HEADS * DIM).unwrap();
        let beta = f32_region(&mut cursor, rows * V_HEADS).unwrap();
        let alpha = f32_region(&mut cursor, rows * V_HEADS).unwrap();
        let output = f32_region(&mut cursor, rows * V_HEADS * DIM).unwrap();
        let state = f32_region(&mut cursor, V_HEADS * DIM * DIM).unwrap();
        let norm = vec![1.0f32; DIM];
        let zero = vec![0.0f32; V_HEADS];
        let buffers: Vec<GpuBuffer> = [&zero[..], &zero[..], &norm[..]]
            .into_iter()
            .map(|values| unsafe { context.upload_static(bytemuck::cast_slice(values)) }.unwrap())
            .collect();
        let mut ops = Qwen3Ops::new_with_size(context, cursor, 2).unwrap();
        let bindings = ops.bind_buffers(&buffers).unwrap();
        let median_us = median_dispatch_us(context, |commands| {
            ops.record_qwen35_recurrent_ssm_layout(
                commands,
                bindings,
                q,
                k,
                v,
                gate,
                beta,
                alpha,
                output,
                state,
                0,
                1,
                K_HEADS,
                V_HEADS,
                DIM,
                1e-6,
                rows,
                false,
                false,
            )
            .unwrap();
        });
        println!(
            "op=recurrent_ssm rows={rows} v_heads={V_HEADS} head_dim={DIM} median_us={median_us:.2}"
        );
    }
}

/// What the barrier after every dispatch costs.
///
/// Every dispatch in the operator arena is followed by a device-wide
/// memory barrier, so two dispatches cannot overlap: the second one
/// starts after the first one has finished everywhere on the device.
/// This probe records the same projection twice -- once with that
/// barrier and once without it -- so the barrier's share of a dispatch
/// is visible. The output is not read: a dispatch without a barrier may
/// read what the previous one has not written yet, and this probe is
/// about the time, not about the numbers. Timing is diagnostic, never a
/// correctness gate.
#[test]
#[ignore = "requires a physical Vulkan device"]
fn barrier_cost_per_dispatch() {
    use super::{f32_region, region, synthetic_weight, Qwen3Ops, TokenCommands};
    const N: usize = 2048;
    const COLUMNS: usize = 2048;
    const ROWS: usize = 1;
    const ROUNDS: usize = 9;
    let context = crate::vulkan::leaked_test_context();
    for format in [GpuWeightFormat::Q4_K, GpuWeightFormat::Q6_K] {
        let storage = synthetic_weight(format, N, COLUMNS);
        let mut buffers = UploadedBuffers::new(context);
        let weights = vec![buffers.upload(&storage).unwrap()];
        let mut cursor = 0;
        let input = f32_region(&mut cursor, ROWS * N).unwrap();
        let codes = region(&mut cursor, ROWS * N).unwrap();
        let scales = f32_region(&mut cursor, ROWS * N / 256).unwrap();
        let outputs = vec![(
            f32_region(&mut cursor, ROWS * COLUMNS).unwrap(),
            COLUMNS,
            COLUMNS * 4,
        )];
        let used = cursor;
        let values: Vec<_> = (0..ROWS * N)
            .map(|i| ((i * 17 % 193) as f32 - 96.0) / 77.0)
            .collect();
        let mut ops = Qwen3Ops::new_with_size(context, used.max(16 << 20), 4).unwrap();
        let bindings = ops.bind_weight_buffers(&weights, &[format]).unwrap();
        ops.write_f32(input, &values).unwrap();
        let commands = TokenCommands::begin(context).unwrap();
        ops.record_quantize_q8_k_rows(&commands, input, codes, scales, N, ROWS, N)
            .unwrap();
        commands.submit_and_wait().unwrap();
        let (push, ordinary) = super::matmul_rows_push(
            used,
            &context.limits,
            bindings,
            codes,
            scales,
            None,
            &outputs,
            N,
            ROWS,
            N,
        )
        .unwrap();
        let pipeline = format.layout().2;
        let mut with_barrier: Vec<f64> = Vec::new();
        let mut without_barrier: Vec<f64> = Vec::new();
        for _ in 0..ROUNDS {
            with_barrier.push(median_dispatch_us(context, |commands| {
                ops.record_linear_dispatch(commands, pipeline, bindings, &push, ordinary);
            }));
            without_barrier.push(median_dispatch_us(context, |commands| {
                ops.record_linear_dispatch_deferred(commands, pipeline, bindings, &push, ordinary);
            }));
        }
        with_barrier.sort_by(f64::total_cmp);
        without_barrier.sort_by(f64::total_cmp);
        println!(
            "op=barrier_cost format={format:?} with_barrier_min_us={:.2} without_barrier_min_us={:.2} ratio={:.2}",
            with_barrier[0],
            without_barrier[0],
            with_barrier[0] / without_barrier[0]
        );
        println!(
            "op=barrier_cost format={format:?} with_barrier_median_us={:.2} without_barrier_median_us={:.2} ratio={:.2}",
            with_barrier[with_barrier.len() / 2],
            without_barrier[without_barrier.len() / 2],
            with_barrier[with_barrier.len() / 2] / without_barrier[without_barrier.len() / 2]
        );
    }
}

/// The same dispatch on a small arena and on a huge one.
///
/// The barrier between two dispatches is a device-wide memory barrier, so
/// the question is whether the arena's size is part of what a dispatch
/// costs. This probe records the same projection with the arena at several
/// sizes. Every arena is built once and every round measures every arena,
/// so a clock that drifts between the samples does not turn into a
/// difference between the sizes. The minimum is the number to read: it is
/// the one sample that ran at the device's best clock. Timing is
/// diagnostic, never a correctness gate.
///
/// Run one probe at a time (`--test-threads=1`): the probes are
/// `#[ignore]`d, but a filtered run still runs the selected tests in
/// parallel, and on one device they measure each other.
#[test]
#[ignore = "requires a physical Vulkan device"]
fn dispatch_cost_against_the_arena_size() {
    use super::{f32_region, region, synthetic_weight, Qwen3Ops, TokenCommands};
    const N: usize = 2048;
    const COLUMNS: usize = 2048;
    const ROWS: usize = 1;
    const ROUNDS: usize = 9;
    let context = crate::vulkan::leaked_test_context();
    for format in [GpuWeightFormat::Q4_K, GpuWeightFormat::Q6_K] {
        let storage = synthetic_weight(format, N, COLUMNS);
        let mut buffers = UploadedBuffers::new(context);
        let weights = vec![buffers.upload(&storage).unwrap()];
        let mut cursor = 0;
        let input = f32_region(&mut cursor, ROWS * N).unwrap();
        let codes = region(&mut cursor, ROWS * N).unwrap();
        let scales = f32_region(&mut cursor, ROWS * N / 256).unwrap();
        let outputs = vec![(
            f32_region(&mut cursor, ROWS * COLUMNS).unwrap(),
            COLUMNS,
            COLUMNS * 4,
        )];
        let used = cursor;
        let values: Vec<_> = (0..ROWS * N)
            .map(|i| ((i * 17 % 193) as f32 - 96.0) / 77.0)
            .collect();
        // Build every arena once. A fresh allocation per round would move
        // the buffer the dispatch reads, which is a confound of its own.
        let mut arenas: Vec<(u64, Box<Qwen3Ops<'static>>, super::OperatorBindings)> = Vec::new();
        for arena_mb in [16u64, 64, 256, 1024] {
            let arena = (arena_mb as usize * 1024 * 1024).max(used);
            // The device caps the arena at `max_storage_buffer_range`; past
            // that the probe has nothing left to say, so it stops instead
            // of failing the run.
            let Ok(mut ops) = Qwen3Ops::new_with_size(context, arena, 4) else {
                println!(
                    "op=dense_projection format={format:?} arena_mb={arena_mb} the device refuses this arena"
                );
                break;
            };
            let bindings = ops.bind_weight_buffers(&weights, &[format]).unwrap();
            ops.write_f32(input, &values).unwrap();
            let commands = TokenCommands::begin(context).unwrap();
            ops.record_quantize_q8_k_rows(&commands, input, codes, scales, N, ROWS, N)
                .unwrap();
            commands.submit_and_wait().unwrap();
            arenas.push((arena_mb, Box::new(ops), bindings));
        }
        let mut samples: Vec<(u64, Vec<f64>)> = arenas
            .iter()
            .map(|(mb, _, _)| (*mb, Vec::new()))
            .collect();
        for _ in 0..ROUNDS {
            for (index, (_, ops, bindings)) in arenas.iter().enumerate() {
                let (push, ordinary) = super::matmul_rows_push(
                    used,
                    &context.limits,
                    *bindings,
                    codes,
                    scales,
                    None,
                    &outputs,
                    N,
                    ROWS,
                    N,
                )
                .unwrap();
                let pipeline = format.layout().2;
                let measured = median_dispatch_us(context, |commands| {
                    ops.record_linear_dispatch(commands, pipeline, *bindings, &push, ordinary);
                });
                samples[index].1.push(measured);
            }
        }
        for (arena_mb, mut list) in samples {
            list.sort_by(f64::total_cmp);
            println!(
                "op=dense_projection format={format:?} arena_mb={arena_mb} min_us={:.2} median_us={:.2} max_us={:.2}",
                list[0],
                list[list.len() / 2],
                list[list.len() - 1]
            );
        }
    }
}

#[test]
#[ignore = "times resident H3-shaped operators, requires a physical Vulkan device"]
fn h3_resident_operator_timings() {
    use super::{
        synthetic_weight, vk, AttentionRuntime, BatchedLinearRuntime, GpuMatmulMode, TokenCommands,
    };
    use crate::ops::nn::AttentionSpec;
    let context = crate::vulkan::leaked_test_context();
    let valid_bits = unsafe {
        context
            .instance
            .get_physical_device_queue_family_properties(context._physical_device)
            [context.queue_family as usize]
            .timestamp_valid_bits
    };
    assert!(valid_bits > 0, "compute queue does not support timestamps");
    let mask = u64::MAX >> (64 - valid_bits);
    let query_info = vk::QueryPoolCreateInfo::builder()
        .query_type(vk::QueryType::TIMESTAMP)
        .query_count(2);
    let queries = unsafe { context.device.create_query_pool(&query_info, None) }.unwrap();
    let measure = |record: &dyn Fn(&TokenCommands<'_>)| {
        let mut device_ms = [0.0; 6];
        let mut wall_ms = [0.0; 6];
        for (device_ms, wall_ms) in device_ms.iter_mut().zip(&mut wall_ms) {
            let start = std::time::Instant::now();
            let commands = TokenCommands::begin(context).unwrap();
            unsafe {
                context
                    .device
                    .cmd_reset_query_pool(commands.command, queries, 0, 2);
                context.device.cmd_write_timestamp(
                    commands.command,
                    vk::PipelineStageFlags::TOP_OF_PIPE,
                    queries,
                    0,
                );
            }
            record(&commands);
            unsafe {
                context.device.cmd_write_timestamp(
                    commands.command,
                    vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                    queries,
                    1,
                );
            }
            commands.submit_and_wait().unwrap();
            *wall_ms = start.elapsed().as_secs_f64() * 1000.0;
            let mut ticks = [0_u64; 2];
            unsafe {
                context
                    .device
                    .get_query_pool_results(
                        queries,
                        0,
                        2,
                        &mut ticks,
                        vk::QueryResultFlags::TYPE_64,
                    )
                    .unwrap();
            }
            *device_ms = (ticks[1].wrapping_sub(ticks[0]) & mask) as f64
                * f64::from(context.limits.timestamp_period)
                / 1e6;
        }
        device_ms[1..].sort_by(f64::total_cmp);
        wall_ms[1..].sort_by(f64::total_cmp);
        (device_ms[3], wall_ms[3])
    };
    let rows = 256;
    let format = GpuWeightFormat::Q8_0.with_mode(GpuMatmulMode::WeightOnly);
    for (n_in, n_out) in [(2048, 16384), (8192, 2048), (5376, 28672), (14336, 5376)] {
        let weight = synthetic_weight(GpuWeightFormat::Q8_0, n_in, n_out);
        let mut runtime = BatchedLinearRuntime::new(context, rows, n_in, n_out, 3).unwrap();
        let (key, _) = runtime
            .ensure_weight(&weight, format, n_in, n_out, None)
            .unwrap();
        let bindings = runtime.weights[&key].1;
        let input: Vec<_> = (0..rows * n_in)
            .map(|i| ((i * 11 % 257) as f32 - 128.0) / 64.0)
            .collect();
        runtime.write_input(&input).unwrap();
        for tiled in [false, true] {
            if tiled {
                runtime.enable_tiled_q8_0_weight_only();
                if !runtime.ops.tiled_q8_0_weight_only {
                    break;
                }
            }
            let (device_ms, wall_ms) = measure(&|commands| {
                runtime
                    .record_projection(
                        commands,
                        bindings,
                        format,
                        runtime.layout.input,
                        runtime.layout.output,
                        rows,
                        n_in,
                        n_out,
                    )
                    .unwrap();
            });
            println!(
                "q8_0 {n_in}x{n_out} rows={rows} tiled={tiled} device={device_ms:.3}ms wall={wall_ms:.3}ms"
            );
        }
    }
    for (tokens, heads, head_dim) in [(1797, 32, 64), (4059, 56, 128)] {
        let width = heads * head_dim;
        let elements = tokens * width;
        let runtime = AttentionRuntime::new(context, (elements, elements)).unwrap();
        let input: Vec<_> = (0..elements)
            .map(|i| ((i * 13 % 257) as f32 - 128.0) / 64.0)
            .collect();
        for region in [runtime.q, runtime.k, runtime.v] {
            runtime.ops.write_f32(region, &input).unwrap();
        }
        let spec = AttentionSpec {
            query_tokens: tokens,
            key_tokens: tokens,
            query_heads: heads,
            key_value_heads: heads,
            head_dim,
            causal: false,
            scale: (head_dim as f32).sqrt().recip(),
        };
        let (device_ms, wall_ms) = measure(&|commands| {
            runtime
                .ops
                .record_online_attention(
                    commands,
                    runtime.q,
                    runtime.k,
                    runtime.v,
                    runtime.output,
                    spec,
                    0,
                    0,
                    width,
                    false,
                    false,
                )
                .unwrap();
        });
        println!("attention tokens={tokens} heads={heads} head_dim={head_dim} device={device_ms:.3}ms wall={wall_ms:.3}ms");
    }
    unsafe { context.device.destroy_query_pool(queries, None) };
}

/// Compare the same resident expert matrices with the ordinary, packed
/// and grouped recorders. Timing is diagnostic, never a correctness gate.
#[test]
#[ignore = "requires a physical Vulkan device"]
fn packed_expert_projection_timings() {
    use super::{
        f32_region, region, synthetic_weight, ExpertActivationLayout, ExpertSelection, Qwen3Ops,
        TokenCommands,
    };
    const EXPERTS: usize = 160;
    const K: usize = 16;
    const BATCH: usize = 8;
    let context = crate::vulkan::leaked_test_context();
    for format in [
        GpuWeightFormat::Q4_K,
        GpuWeightFormat::Q5_K,
        GpuWeightFormat::Q6_K,
    ] {
        for (width, columns, activation, group) in [
            (2048, 512, ExpertActivationLayout::Shared, 2),
            (512, 2048, ExpertActivationLayout::PerSlot, 1),
        ] {
            let storage = synthetic_weight(format, width, columns).repeat(EXPERTS);
            let mut buffers = UploadedBuffers::new(context);
            let weights: Vec<_> = (0..group)
                .map(|_| buffers.upload(&storage).unwrap())
                .collect();
            let input_rows = if group == 2 { BATCH } else { BATCH * K };
            let mut cursor = 0;
            let input = f32_region(&mut cursor, input_rows * width).unwrap();
            let codes = region(&mut cursor, input_rows * width).unwrap();
            let scales = f32_region(&mut cursor, input_rows * (width / 256)).unwrap();
            let ids = f32_region(&mut cursor, BATCH * K).unwrap();
            let scratch = f32_region(&mut cursor, BATCH * K).unwrap();
            let outputs: Vec<_> = (0..group)
                .map(|_| {
                    (
                        f32_region(&mut cursor, BATCH * K * columns).unwrap(),
                        columns,
                        columns * K * 4,
                    )
                })
                .collect();
            let mut ops = Qwen3Ops::new_with_size(context, cursor, 4).unwrap();
            let bindings = ops
                .bind_weight_buffers(&weights, &[format; 2][..group])
                .unwrap();
            let selected = ExpertSelection {
                ids,
                count: EXPERTS,
                used: K,
                slot: 0,
            };
            let values: Vec<_> = (0..width * input_rows)
                .map(|i| ((i * 17 % 193) as f32 - 96.0) / 77.0)
                .collect();
            // Adjacent rows overlap by nine experts, at different ranks.
            let indices: Vec<_> = (0..K * BATCH)
                .map(|i| f32::from_bits((7 * (i / K) + i % K) as u32))
                .collect();
            ops.write_f32(input, &values).unwrap();
            ops.write_f32(ids, &indices).unwrap();
            let commands = TokenCommands::begin(context).unwrap();
            ops.record_quantize_q8_k_rows(
                &commands, input, codes, scales, width, input_rows, width,
            )
            .unwrap();
            commands.submit_and_wait().unwrap();
            for rows in [1, BATCH] {
                for (name, packed, paired) in [
                    ("ordinary", false, false),
                    ("packed", true, false),
                    ("grouped", true, true),
                ] {
                    if rows == 1 && paired {
                        continue;
                    }
                    ops.paired_k = packed;
                    let median_us = median_dispatch_us(context, |commands| {
                        let pairs = if paired {
                            ops.record_expert_pairs(commands, selected, rows, scratch, [format; 3])
                                .unwrap()
                        } else {
                            None
                        };
                        ops.record_selected_all_slots_prequantized_matmul_rows(
                            commands,
                            bindings,
                            super::ExpertQ8 {
                                codes,
                                scales,
                                sums: None,
                            },
                            &outputs,
                            width,
                            rows,
                            selected,
                            activation,
                            pairs,
                        )
                        .unwrap();
                    });
                    println!("op=experts format={format:?} width={width} rows={rows} kernel={name} median_us={median_us:.2}");
                }
            }
        }
    }
}

#[test]
#[ignore = "requires a physical Vulkan device"]
fn gated_attention_window_timings() {
    use super::{f32_region, CachedAttentionRegions, CachedAttentionShape, Qwen3Ops};
    use crate::core::scratchpad::KvFormat;
    const BATCH: usize = 8;
    const WIDTH: usize = 32 * 128;
    let context = crate::vulkan::leaked_test_context();
    for format in [KvFormat::F32, KvFormat::F16] {
        let shape = CachedAttentionShape::new(8192, BATCH, None, 32, 2, 128, format).unwrap();
        let mut size = 0;
        let mut regions = CachedAttentionRegions {
            q: f32_region(&mut size, BATCH * WIDTH).unwrap(),
            new_k: f32_region(&mut size, BATCH * 256).unwrap(),
            new_v: f32_region(&mut size, BATCH * 256).unwrap(),
            output: f32_region(&mut size, BATCH * WIDTH).unwrap(),
            k: f32_region(&mut size, shape.cache_words()).unwrap(),
            v: f32_region(&mut size, shape.cache_words()).unwrap(),
            gate: Some(f32_region(&mut size, BATCH * WIDTH).unwrap()),
            partials: None,
        };
        let scratch = f32_region(&mut size, shape.partial_words().unwrap()).unwrap();
        let ops = Qwen3Ops::new_with_size(context, size, 1).unwrap();
        for region in [
            regions.q,
            regions.gate.unwrap(),
            regions.k,
            regions.v,
            regions.new_k,
            regions.new_v,
        ] {
            let input: Vec<_> = (0..region.size / 4)
                .map(|i| {
                    let x = ((i * 17 % 193) as f32 - 96.0) / 77.0;
                    if matches!(format, KvFormat::F16)
                        && [regions.k.offset, regions.v.offset].contains(&region.offset)
                    {
                        f32::from_bits(u32::from(crate::ops::f32_to_f16(x)) * 0x10001)
                    } else {
                        x
                    }
                })
                .collect();
            ops.write_f32(region, &input).unwrap();
        }
        for rows in [1, BATCH] {
            for end in [32, 128, 256, 1024, 4096, 8192] {
                let selected = if end <= 128 { "short" } else { "paired" };
                for (name, partials) in [("serial", None), (selected, Some(scratch))] {
                    regions.partials = partials;
                    let median_us = median_dispatch_us(context, |commands| {
                        ops.record_cached_attention(commands, shape, regions, end - rows, rows)
                            .unwrap();
                    });
                    println!("op=gated_attention kv={format:?} rows={rows} end={end} kernel={name} median_us={median_us:.2}");
                }
            }
        }
    }
}

/// Force the two alternative pipelines on the same inputs to evaluate
/// crossover points, even for shapes the production dispatch skips.
#[test]
#[ignore = "requires a physical Vulkan device"]
fn dense_k_projection_timings() {
    use super::{f32_region, region, synthetic_weight, Qwen3Ops, TokenCommands};
    const N: usize = 2048;
    let context = crate::vulkan::leaked_test_context();
    for format in [
        GpuWeightFormat::Q4_K,
        GpuWeightFormat::Q5_K,
        GpuWeightFormat::Q6_K,
    ] {
        for (columns, group, rows) in [
            (4096, 2, 8),
            (512, 2, 8),
            (2048, 1, 8),
            (4096, 2, 1),
            (512, 2, 1),
            (2048, 1, 1),
            (130560, 1, 1),
        ] {
            if columns == 130560 && format != GpuWeightFormat::Q6_K {
                continue;
            }
            let storage = synthetic_weight(format, N, columns);
            let mut buffers = UploadedBuffers::new(context);
            let weights: Vec<_> = (0..group)
                .map(|_| buffers.upload(&storage).unwrap())
                .collect();
            let mut cursor = 0;
            let input = f32_region(&mut cursor, rows * N).unwrap();
            let codes = region(&mut cursor, rows * N).unwrap();
            let scales = f32_region(&mut cursor, rows * N / 256).unwrap();
            let outputs: Vec<_> = (0..group)
                .map(|_| {
                    (
                        f32_region(&mut cursor, rows * columns).unwrap(),
                        columns,
                        columns * 4,
                    )
                })
                .collect();
            let mut ops = Qwen3Ops::new_with_size(context, cursor, 4).unwrap();
            let bindings = ops
                .bind_weight_buffers(&weights, &[format; 2][..group])
                .unwrap();
            let values: Vec<_> = (0..rows * N)
                .map(|i| ((i * 17 % 193) as f32 - 96.0) / 77.0)
                .collect();
            ops.write_f32(input, &values).unwrap();
            let commands = TokenCommands::begin(context).unwrap();
            ops.record_quantize_q8_k_rows(&commands, input, codes, scales, N, rows, N)
                .unwrap();
            commands.submit_and_wait().unwrap();
            let (push, ordinary) = super::matmul_rows_push(
                cursor,
                &context.limits,
                bindings,
                codes,
                scales,
                None,
                &outputs,
                N,
                rows,
                N,
            )
            .unwrap();
            ops.paired_k = true;
            let kernel = ops.paired_k_pipeline(format.layout().2).unwrap();
            let packed = super::matmul_dispatch(
                columns.div_ceil(16),
                rows.div_ceil(2),
                group,
                &context.limits,
            )
            .unwrap();
            ops.paired_k = false;
            let mut med = [0.0; 2];
            for (i, (pipeline, dispatch)) in [(format.layout().2, ordinary), (kernel, packed)]
                .into_iter()
                .enumerate()
            {
                med[i] = median_dispatch_us(context, |commands| {
                    ops.record_linear_dispatch(commands, pipeline, bindings, &push, dispatch);
                });
            }
            println!("op=dense format={format:?} columns={columns} rows={rows} ordinary_us={:.2} paired_us={:.2} ratio={:.3}", med[0], med[1], med[0] / med[1]);
        }
    }
}

#[test]
#[ignore = "requires a physical Vulkan device"]
fn f32_router_projection_timings() {
    use super::{f32_region, synthetic_weight, Qwen3Ops};
    const N: usize = 2048;
    const E: usize = 160;
    let context = crate::vulkan::leaked_test_context();
    let format = GpuWeightFormat::F32;
    let mut buffers = UploadedBuffers::new(context);
    let buffer = buffers.upload(&synthetic_weight(format, N, E)).unwrap();
    for rows in [1, 8, 64] {
        let mut cursor = 0;
        let input = f32_region(&mut cursor, rows * N).unwrap();
        let output = f32_region(&mut cursor, rows * E).unwrap();
        let mut ops = Qwen3Ops::new_with_size(context, cursor, 4).unwrap();
        let values: Vec<_> = (0..rows * N)
            .map(|i| ((i * 17 % 193) as f32 - 96.0) / 77.0)
            .collect();
        ops.write_f32(input, &values).unwrap();
        for mode in [
            super::GpuMatmulMode::Prepared,
            super::GpuMatmulMode::F32Dot16,
        ] {
            let bindings = ops
                .bind_weight_buffers_mode(&[buffer], &[format], mode)
                .unwrap();
            let (push, grid) = super::matmul_rows_push(
                cursor,
                &context.limits,
                bindings,
                input,
                input,
                None,
                &[(output, E, E * 4)],
                N,
                rows,
                N,
            )
            .unwrap();
            let timing = median_dispatch_us(context, |commands| {
                ops.record_linear_dispatch(commands, format.layout().2, bindings, &push, grid);
            });
            println!("op=router rows={rows} mode={mode:?} median_us={timing:.2}");
        }
    }
}
