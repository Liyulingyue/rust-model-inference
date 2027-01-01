//! Benches for the two kernels the Wan's denoising step spends its time in.
//!
//! The Wan's self attention is the largest single cost of a step on the
//! default canvas, and the projections are the other half. Two things
//! about the Wan path are worth a number of their own:
//!
//! - the attention kernel's workgroup holds forty-eight queries and reads
//!   the whole key and value history, so the traffic is the number of
//!   workgroups times the history;
//! - both kernels run in tiles, and a tile that is too small leaves the
//!   device without workgroups to run.
//!
//! This prints the time of one call for a range of tile sizes, so the two
//! can be told apart.

use std::time::Instant;

use crate::ops::nn::AttentionSpec;
use crate::vulkan::ops::GpuWeightFormat;
use crate::vulkan::ops::{AttentionRuntime, BatchedLinearRuntime, GpuMatmulMode, GpuMatmulSpec};
use crate::vulkan::VulkanContext;
#[cfg(target_arch = "aarch64")]
use crate::vulkan::VulkanError;

/// The Wan's self attention on the default canvas.
const TOKENS: usize = 32_760;
const HEADS: usize = 12;
const HEAD_DIM: usize = 128;
const WIDTH: usize = HEADS * HEAD_DIM;
/// The Wan's hidden size.
const DIM: usize = 1536;

/// A deterministic tensor, so two runs compare.
fn synth(len: usize, seed: u32) -> Vec<f32> {
    (0..len)
        .map(|index| {
            let bits = 0x3f00_0000u32
                .wrapping_add((index as u32).wrapping_mul(2_654_435_761) % 0x0400_0000)
                .wrapping_add(seed);
            f32::from_bits(bits) * 0.01
        })
        .collect()
}

/// A Q4_K weight of `n_out` rows and `n_in` columns, in the GGUF layout.
///
/// The scales are F16 and the minima are zero, so the decoded values stay
/// finite: a bench measures time, not values.
fn synthetic_q4_k(n_in: usize, n_out: usize) -> Vec<u8> {
    let blocks = n_in / 256;
    let mut data = vec![0u8; n_out * blocks * 144];
    for row in 0..n_out {
        for block in 0..blocks {
            let offset = (row * blocks + block) * 144;
            data[offset..offset + 2].copy_from_slice(&crate::ops::f32_to_f16(0.01).to_le_bytes());
            data[offset + 2..offset + 4]
                .copy_from_slice(&crate::ops::f32_to_f16(0.0).to_le_bytes());
            for (index, value) in data[offset + 4..offset + 16].iter_mut().enumerate() {
                *value = ((row * 31 + block * 17 + index * 37 + 11) & 255) as u8;
            }
            for (index, value) in data[offset + 16..offset + 144].iter_mut().enumerate() {
                let low = ((row * 7 + block * 13 + index * 3 + 1) & 15) as u8;
                let high = ((row * 11 + block * 5 + index * 9 + 6) & 15) as u8;
                *value = low | (high << 4);
            }
        }
    }
    data
}

#[test]
#[ignore = "requires a Vulkan device"]
fn wan_attention_tile_sizes() {
    let context: &'static VulkanContext = crate::vulkan::leaked_test_context();
    println!("device: {}", context.device_name());

    let q = synth(TOKENS * WIDTH, 0);
    let k = synth(TOKENS * WIDTH, 1);
    let v = synth(TOKENS * WIDTH, 2);
    let spec = AttentionSpec {
        query_tokens: TOKENS,
        key_tokens: TOKENS,
        query_heads: HEADS,
        key_value_heads: HEADS,
        head_dim: HEAD_DIM,
        causal: false,
        scale: (HEAD_DIM as f32).sqrt().recip(),
    };

    for tile in [128usize, 256, 512, 1024, 1056, 2112, 4224, 8448] {
        let mut runtime = AttentionRuntime::new(context, (tile * WIDTH, TOKENS * WIDTH)).unwrap();
        let mut output = vec![0.0; TOKENS * WIDTH];
        // The first call uploads the keys and the values, so it is not the
        // number to compare.
        runtime
            .forward_noncausal_tiled(&q, &k, &v, &mut output, spec)
            .unwrap();
        let started = Instant::now();
        runtime
            .forward_noncausal_tiled(&q, &k, &v, &mut output, spec)
            .unwrap();
        let seconds = started.elapsed().as_secs_f64();
        let groups = (tile as f64 / 48.0).ceil();
        println!(
            "tile {tile:5} tokens: {seconds:7.3} s  ({:.1} ms per query group, \
             {groups:.0} query groups)",
            seconds * 1000.0 / groups,
        );
    }
}

/// The Wan's q, k and v projection: one input, three weights, one dispatch.
#[test]
#[ignore = "requires a Vulkan device"]
fn wan_projection_row_chunks() {
    let context: &'static VulkanContext = crate::vulkan::leaked_test_context();
    println!("device: {}", context.device_name());

    let format = GpuWeightFormat::Q4_K;
    let spec: GpuMatmulSpec = format.with_mode(GpuMatmulMode::WeightOnly);
    let weights: Vec<Vec<u8>> = (0..3).map(|_| synthetic_q4_k(DIM, DIM)).collect();

    for rows in [128usize, 512, 2048, 8192, 32760] {
        let mut runtime =
            BatchedLinearRuntime::with_output_slots(context, rows, DIM, DIM, 16, 3).unwrap();
        runtime.enable_tiled_weight_only(rows);
        let input = synth(rows * DIM, 7);
        let specs: Vec<(&[u8], GpuMatmulSpec, usize, usize)> = weights
            .iter()
            .map(|weight| (weight.as_slice(), spec, DIM, DIM))
            .collect();
        let mut outputs: Vec<Vec<f32>> = (0..3).map(|_| vec![0.0; rows * DIM]).collect();
        // The first call uploads the weights, so it is not the number to
        // compare.
        runtime
            .matmul_rows_group(
                &specs,
                &input,
                rows,
                &mut outputs
                    .iter_mut()
                    .map(Vec::as_mut_slice)
                    .collect::<Vec<_>>(),
                None,
            )
            .unwrap();
        let started = Instant::now();
        runtime
            .matmul_rows_group(
                &specs,
                &input,
                rows,
                &mut outputs
                    .iter_mut()
                    .map(Vec::as_mut_slice)
                    .collect::<Vec<_>>(),
                None,
            )
            .unwrap();
        let seconds = started.elapsed().as_secs_f64();
        let macs = 3.0 * rows as f64 * DIM as f64 * DIM as f64;
        println!(
            "rows {rows:6}: {seconds:7.3} s  ({:.3} T MAC/s, {:.1} ms per chunk of \
             the 32760 rows)",
            macs / seconds / 1e12,
            seconds * 1000.0 * (TOKENS as f64 / rows as f64),
        );
    }
}

/// The Wan's projections: the query/key/value one and the two feed-forward
/// ones, at the row counts the model runs them with.
/// The device's GELU against the host's, in time as well as in bits.
///
/// The feed-forward layer's activation is the one value of the step that
/// the host spends the most time on, so the device has to be faster than
/// the host for the intermediate to stay on the device.
#[test]
#[ignore = "requires a Vulkan device"]
#[cfg(target_arch = "aarch64")]
fn wan_gelu_exact_speed() {
    use crate::vulkan::ops::{ArenaRegion, Qwen3Ops, TokenCommands};
    let context: &'static VulkanContext = crate::vulkan::leaked_test_context();
    if !context.supports_shader_float64() {
        eprintln!("Wan GELU timing requires shaderFloat64");
        return;
    }
    let count = 1 << 26;
    let ops = Qwen3Ops::new_device_local_with_size(context, count * 4 + (1 << 20), 1).unwrap();
    let region = ArenaRegion {
        offset: 0,
        size: count * 4,
    };
    let mut values: Vec<f32> = Vec::with_capacity(count);
    let mut state = 0x1234_5678u32;
    while values.len() < count {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        values.push(((state >> 8) as f32 / 16_777_216.0) * 40.0 - 20.0);
    }
    ops.write_f32(region, &values).unwrap();
    // The device.
    let commands = TokenCommands::begin(context).unwrap();
    let started = std::time::Instant::now();
    ops.record_gelu_exact(&commands, region, count).unwrap();
    commands.submit_and_wait().unwrap();
    let device = started.elapsed().as_secs_f64();
    // The host, over the pool's threads.
    let pool = crate::core::thread_pool::ComputePool::new(8);
    let mut host_values = values.clone();
    let started = std::time::Instant::now();
    crate::ops::gelu_inplace(&mut host_values);
    let host = started.elapsed().as_secs_f64();
    println!(
        "GELU {count} values: device {device:.3} s ({:.2} G/s), host {host:.3} s ({:.2} G/s)",
        count as f64 / device / 1e9,
        count as f64 / host / 1e9,
    );
    let _ = pool;
}

/// The feed-forward layer's activation against the host's, bit for bit.
///
/// The device adds the bias and applies the GELU in the arena, where the
/// host adds the bias to its own copy and applies its GELU there. The
/// layer's numbers are the host's numbers only when the two agree on every
/// value.
#[test]
#[ignore = "requires a Vulkan device"]
#[cfg(target_arch = "aarch64")]
fn wan_ffn_act_matches_the_host_bit_for_bit() {
    use crate::vulkan::ops::{ArenaRegion, Qwen3Ops, TokenCommands};
    let context: &'static VulkanContext = crate::vulkan::leaked_test_context();
    let (rows, width) = (257usize, 320usize);
    let mut values: Vec<f32> = Vec::with_capacity(rows * width);
    let mut state = 0x1234_5678u32;
    while values.len() < rows * width {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        values.push(((state >> 8) as f32 / 16_777_216.0) * 40.0 - 20.0);
    }
    let mut bias: Vec<f32> = Vec::with_capacity(width);
    while bias.len() < width {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        bias.push(((state >> 8) as f32 / 16_777_216.0) * 4.0 - 2.0);
    }
    let ops =
        Qwen3Ops::new_device_local_with_size(context, rows * width * 4 + width * 4 + (1 << 20), 1)
            .unwrap();
    let activation = ArenaRegion {
        offset: 0,
        size: rows * width * 4,
    };
    let bias_region = ArenaRegion {
        offset: rows * width * 4,
        size: width * 4,
    };
    ops.write_f32(activation, &values).unwrap();
    ops.write_f32(bias_region, &bias).unwrap();
    let commands = TokenCommands::begin(context).unwrap();
    let result = ops.record_ffn_act(&commands, activation, bias_region, width, rows, true, true);
    if !context.supports_shader_float64() {
        assert!(
            matches!(result, Err(VulkanError::UnsupportedShape(s)) if s.contains("shaderFloat64"))
        );
        return;
    }
    result.unwrap();
    commands.submit_and_wait().unwrap();
    let got = ops.read_f32(activation, rows * width).unwrap();
    // The host's own path: the bias, then the GELU.
    let mut expected = values.clone();
    for row in expected.chunks_exact_mut(width) {
        crate::ops::vec_add_into(&bias, row);
        crate::ops::gelu_inplace(row);
    }
    let mut mismatches = 0usize;
    for (index, (got, expected)) in got.iter().zip(expected.iter()).enumerate() {
        if got.to_bits() != expected.to_bits() {
            mismatches += 1;
            if mismatches < 10 {
                eprintln!(
                    "activation mismatch at {index}: got {got:e} ({:08x}), expected {expected:e} ({:08x})",
                    got.to_bits(),
                    expected.to_bits()
                );
            }
        }
    }
    assert_eq!(
        mismatches, 0,
        "the device's activation differs from the host's"
    );
}

/// The device's GELU against the host's, bit for bit.
///
/// The device's kernel is the host's arithmetic with the platform's
/// tangent, so the two have to agree on every value: the Wan's video is
/// the file the host's numbers make.
#[test]
#[ignore = "requires a Vulkan device"]
#[cfg(target_arch = "aarch64")]
fn wan_gelu_exact_matches_the_host_bit_for_bit() {
    use crate::vulkan::ops::{ArenaRegion, Qwen3Ops, TokenCommands};
    let context: &'static VulkanContext = crate::vulkan::leaked_test_context();
    // The values the feed-forward produces, and the edges of the ranges
    // the platform's tangent splits at.
    let mut values: Vec<f32> = Vec::with_capacity(1 << 20);
    let mut state = 0x1234_5678u32;
    while values.len() < (1 << 20) - 64 {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        values.push(((state >> 8) as f32 / 16_777_216.0) * 40.0 - 20.0);
    }
    for edge in [
        0.0f32,
        -0.0,
        1e-45,
        -1e-45,
        1e-30,
        -1e-30,
        0.5,
        -0.5,
        1.0,
        -1.0,
        7.9,
        -7.9,
        8.0,
        -8.0,
        19.7,
        -19.7,
        22.0,
        -22.0,
        22.5,
        -22.5,
        1e30,
        -1e30,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
    ] {
        values.push(edge);
        values.push(-edge);
    }
    let count = values.len();
    let ops = Qwen3Ops::new_device_local_with_size(context, count * 4 + (1 << 20), 1).unwrap();
    let region = ArenaRegion {
        offset: 0,
        size: count * 4,
    };
    ops.write_f32(region, &values).unwrap();
    let commands = TokenCommands::begin(context).unwrap();
    let result = ops.record_gelu_exact(&commands, region, count);
    if !context.supports_shader_float64() {
        assert!(
            matches!(result, Err(VulkanError::UnsupportedShape(s)) if s.contains("shaderFloat64"))
        );
        return;
    }
    result.unwrap();
    commands.submit_and_wait().unwrap();
    let got = ops.read_f32(region, count).unwrap();
    let mut expected = values.clone();
    crate::ops::gelu_inplace(&mut expected);
    let mut mismatches = 0usize;
    for (index, (got, expected)) in got.iter().zip(expected.iter()).enumerate() {
        if got.to_bits() != expected.to_bits() {
            mismatches += 1;
            if mismatches < 10 {
                eprintln!(
                    "GELU mismatch at {index}: got {got:e} ({:08x}), expected {expected:e} ({:08x})",
                    got.to_bits(),
                    expected.to_bits()
                );
            }
        }
    }
    assert_eq!(mismatches, 0, "the device's GELU differs from the host's");
}

#[test]
#[ignore = "requires a Vulkan device"]
fn wan_projection_shapes() {
    let context: &'static VulkanContext = crate::vulkan::leaked_test_context();
    println!("device: {}", context.device_name());

    let format = GpuWeightFormat::Q4_K;
    let spec: GpuMatmulSpec = format.with_mode(GpuMatmulMode::WeightOnly);
    // (label, n_in, n_out, weights)
    for (label, n_in, n_out, count) in [
        ("qkv   ", DIM, DIM, 3usize),
        ("attn_o", DIM, DIM, 1),
        ("ffn_up", DIM, 8960, 1),
        ("ffn_dn", 8960, DIM, 1),
    ] {
        let weights: Vec<Vec<u8>> = (0..count).map(|_| synthetic_q4_k(n_in, n_out)).collect();
        for rows in [128usize, 1024, 2048, 4096] {
            let mut runtime =
                BatchedLinearRuntime::with_output_slots(context, rows, n_in, n_out, 16, 3).unwrap();
            runtime.enable_tiled_weight_only(rows);
            let input = synth(rows * n_in, 7);
            let specs: Vec<(&[u8], GpuMatmulSpec, usize, usize)> = weights
                .iter()
                .map(|weight| (weight.as_slice(), spec, n_in, n_out))
                .collect();
            let mut outputs: Vec<Vec<f32>> = (0..count).map(|_| vec![0.0; rows * n_out]).collect();
            let mut samples = Vec::new();
            for _ in 0..5 {
                runtime
                    .matmul_rows_group(
                        &specs,
                        &input,
                        rows,
                        &mut outputs
                            .iter_mut()
                            .map(Vec::as_mut_slice)
                            .collect::<Vec<_>>(),
                        None,
                    )
                    .unwrap();
                let started = Instant::now();
                runtime
                    .matmul_rows_group(
                        &specs,
                        &input,
                        rows,
                        &mut outputs
                            .iter_mut()
                            .map(Vec::as_mut_slice)
                            .collect::<Vec<_>>(),
                        None,
                    )
                    .unwrap();
                samples.push(started.elapsed().as_secs_f64());
            }
            samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let seconds = samples[samples.len() / 2];
            let macs = count as f64 * rows as f64 * n_in as f64 * n_out as f64;
            println!(
                "{label} rows {rows:6}: {seconds:7.4} s  ({:.3} T MAC/s)",
                macs / seconds / 1e12,
            );
        }
    }
}

/// The VAE decoder's convolutions, at the shapes the default canvas runs.
///
/// The decoder's residual blocks are most of its time, and every one of
/// them is a 3x3x3 convolution of a few hundred channels over a hundred
/// thousand pixels. The bench measures one call of each shape, so the
/// kernel can be worked on without a whole decode.
/// The decoder's own convolutions, at the shapes the decoder gives them.
///
/// The decoder joins the shortcut and the residual along the depth, so the
/// input is deeper than the output, and the canvas grows by two in each
/// direction at every stage. These are the shapes the decoder spends its
/// time in, so they are the ones worth a number.
/// The decoder's own convolutions, at the shapes the decoder gives them.
///
/// The decoder joins the shortcut and the residual along the depth, so the
/// input is deeper than the output, and the canvas grows by two in each
/// direction at every stage. These are the shapes the decoder spends its
/// time in, so they are the ones worth a number.
#[test]
#[ignore = "requires a Vulkan device"]
fn wan_vae_decoder_convolutions() {
    use crate::ops::nn::Conv3dSpec;
    let context: &'static VulkanContext = crate::vulkan::leaked_test_context();
    println!("device: {}", context.device_name());

    // (label, in_channels, out_channels, kernel, input depth, height, width)
    for (label, in_c, out_c, kernel, depth, height, width) in [
        (
            "stage0",
            384usize,
            384usize,
            [3usize, 3, 3],
            3usize,
            60usize,
            104usize,
        ),
        ("stage1", 384, 384, [3, 3, 3], 4, 120, 208),
        ("stage2", 192, 192, [3, 3, 3], 6, 240, 416),
        ("stage3", 96, 96, [3, 3, 3], 6, 480, 832),
        ("head", 96, 3, [3, 3, 3], 6, 480, 832),
        ("point", 384, 384, [1, 1, 1], 1, 60, 104),
    ] {
        let wshape = [out_c, in_c, kernel[0], kernel[1], kernel[2]];
        let weight: Vec<f32> = (0..wshape.iter().product())
            .map(|i| (i as f32 * 0.31).cos())
            .collect();
        let bias: Vec<f32> = (0..out_c).map(|i| i as f32 * 0.01).collect();
        let input: Vec<f32> = (0..in_c * depth * height * width)
            .map(|i| (i as f32 * 0.17).sin())
            .collect();
        let spec = Conv3dSpec {
            padding: [0, kernel[1] / 2, kernel[2] / 2],
            ..Default::default()
        };
        let out_shape = [out_c, depth - kernel[0] + 1, height, width];
        let out_len: usize = out_shape.iter().product();
        let mut runtime = crate::vulkan::ops::Conv3dRuntime::new(
            context,
            [input.len(), weight.len(), out_len, out_c],
        )
        .unwrap();
        let mut output = vec![0.0; out_len];
        runtime
            .forward(
                &input,
                &weight,
                Some(&bias),
                &mut output,
                [in_c, depth, height, width],
                wshape,
                out_shape,
                spec,
            )
            .unwrap();
        let started = Instant::now();
        let repeats = 3;
        for _ in 0..repeats {
            runtime
                .forward(
                    &input,
                    &weight,
                    Some(&bias),
                    &mut output,
                    [in_c, depth, height, width],
                    wshape,
                    out_shape,
                    spec,
                )
                .unwrap();
        }
        let seconds = started.elapsed().as_secs_f64() / repeats as f64;
        let macs = (out_c * in_c * kernel[0] * kernel[1] * kernel[2]) as f64
            * (out_shape[1] * out_shape[2] * out_shape[3]) as f64;
        let bytes = (input.len() + out_len) as f64 * 4.0;
        println!(
            "{label:6} {out_c}x{in_c}x{kernel:?}: {seconds:7.3} s  ({:.3} T MAC/s, {:.1} GB/s)",
            macs / seconds / 1e12,
            bytes / seconds / 1e9,
        );
    }
}

#[test]
#[ignore = "requires a Vulkan device"]
fn wan_vae_convolutions() {
    use crate::ops::nn::Conv3dSpec;
    let context: &'static VulkanContext = crate::vulkan::leaked_test_context();
    println!("device: {}", context.device_name());

    // (label, in_channels, out_channels, kernel, output shape)
    for (label, in_c, out_c, kernel, shape) in [
        (
            "stage0",
            384usize,
            384usize,
            [3usize, 3, 3],
            [384usize, 1, 60, 104],
        ),
        ("stage1", 384, 384, [3, 3, 3], [384, 1, 120, 208]),
        ("stage2", 192, 192, [3, 3, 3], [192, 1, 240, 416]),
        ("stage3", 96, 96, [3, 3, 3], [96, 1, 480, 832]),
        ("head", 96, 3, [3, 3, 3], [3, 1, 480, 832]),
    ] {
        let wshape = [out_c, in_c, kernel[0], kernel[1], kernel[2]];
        let weight: Vec<f32> = (0..wshape.iter().product())
            .map(|i| (i as f32 * 0.31).cos())
            .collect();
        let bias: Vec<f32> = (0..out_c).map(|i| i as f32 * 0.01).collect();
        let input: Vec<f32> = (0..shape.iter().product())
            .map(|i| (i as f32 * 0.17).sin())
            .collect();
        let spec = Conv3dSpec {
            padding: [0, kernel[1] / 2, kernel[2] / 2],
            ..Default::default()
        };
        let mut runtime = crate::vulkan::ops::Conv3dRuntime::new(
            context,
            [input.len(), weight.len(), input.len(), out_c],
        )
        .unwrap();
        let mut output = vec![0.0; input.len()];
        let out_shape = [
            out_c,
            shape[1],
            shape[2] * (kernel[1] / 2 * 2 + 1) / 2,
            shape[3] * (kernel[2] / 2 * 2 + 1) / 2,
        ];
        runtime
            .forward(
                &input,
                &weight,
                Some(&bias),
                &mut output,
                shape,
                wshape,
                out_shape,
                spec,
            )
            .unwrap();
        let started = Instant::now();
        let repeats = 3;
        for _ in 0..repeats {
            runtime
                .forward(
                    &input,
                    &weight,
                    Some(&bias),
                    &mut output,
                    shape,
                    wshape,
                    out_shape,
                    spec,
                )
                .unwrap();
        }
        let seconds = started.elapsed().as_secs_f64() / repeats as f64;
        let macs = (out_c * in_c * kernel[0] * kernel[1] * kernel[2]) as f64
            * (out_shape[1] * out_shape[2] * out_shape[3]) as f64;
        println!(
            "{label:6} {out_c}x{in_c}x{kernel:?}: {seconds:7.3} s  ({:.3} T MAC/s)",
            macs / seconds / 1e12,
        );
    }
}

/// Does the number of rows a projection call carries change its numbers?
#[test]
#[ignore = "requires a Vulkan device"]
fn wan_projection_rows_change_nothing() {
    let context: &'static VulkanContext = crate::vulkan::leaked_test_context();
    let format = GpuWeightFormat::Q4_K;
    let spec: GpuMatmulSpec = format.with_mode(GpuMatmulMode::WeightOnly);
    let weight = synthetic_q4_k(DIM, DIM);
    let rows = 1024usize;
    let input = synth(rows * DIM, 7);

    let mut whole_runtime =
        BatchedLinearRuntime::with_output_slots(context, rows, DIM, DIM, 16, 3).unwrap();
    whole_runtime.enable_tiled_weight_only(rows);
    let mut whole = vec![0.0; rows * DIM];
    whole_runtime
        .matmul_rows_group(
            &[(&weight[..], spec, DIM, DIM)],
            &input,
            rows,
            &mut [&mut whole[..]],
            None,
        )
        .unwrap();

    for tile in [16usize, 32, 64, 128, 256, 512] {
        let mut runtime =
            BatchedLinearRuntime::with_output_slots(context, tile, DIM, DIM, 16, 3).unwrap();
        runtime.enable_tiled_weight_only(tile);
        let mut pieces = vec![0.0; rows * DIM];
        for (index, part) in input.chunks(tile * DIM).enumerate() {
            let mut out = vec![0.0; tile * DIM];
            runtime
                .matmul_rows_group(
                    &[(&weight[..], spec, DIM, DIM)],
                    part,
                    tile,
                    &mut [&mut out[..]],
                    None,
                )
                .unwrap();
            let start = index * tile * DIM;
            pieces[start..start + tile * DIM].copy_from_slice(&out);
        }
        let mut worst = 0.0f32;
        let mut at = 0usize;
        for (index, (a, b)) in whole.iter().zip(pieces.iter()).enumerate() {
            let difference = (a - b).abs();
            if difference > worst {
                worst = difference;
                at = index;
            }
        }
        println!(
            "tile {tile:5} rows: max |diff| {worst:e} (row {})",
            at / DIM
        );
    }
}

/// Does the number of rows change the numbers of the staged path (the one
/// a single projection takes)?
#[test]
#[ignore = "requires a Vulkan device"]
fn wan_staged_projection_rows_change_nothing() {
    let context: &'static VulkanContext = crate::vulkan::leaked_test_context();
    let format = GpuWeightFormat::Q4_K;
    let spec: GpuMatmulSpec = format.with_mode(GpuMatmulMode::WeightOnly);
    let weight = synthetic_q4_k(DIM, DIM);
    let rows = 1024usize;
    let input = synth(rows * DIM, 7);

    let mut runtime =
        BatchedLinearRuntime::with_output_slots(context, rows, DIM, DIM, 16, 3).unwrap();
    runtime.enable_tiled_weight_only(rows);
    runtime.write_input(&input).unwrap();
    let regions = runtime
        .record_group_matmul(&[(&weight[..], spec, rows, DIM)], DIM, None)
        .unwrap();
    let whole = runtime
        .read_output(regions[0], rows * DIM)
        .unwrap()
        .to_vec();

    for tile in [16usize, 32, 64, 128, 256, 512] {
        let mut runtime =
            BatchedLinearRuntime::with_output_slots(context, tile, DIM, DIM, 16, 3).unwrap();
        runtime.enable_tiled_weight_only(tile);
        let mut pieces = vec![0.0; rows * DIM];
        for (index, part) in input.chunks(tile * DIM).enumerate() {
            runtime.write_input(part).unwrap();
            let regions = runtime
                .record_group_matmul(&[(&weight[..], spec, tile, DIM)], DIM, None)
                .unwrap();
            let out = runtime.read_output(regions[0], tile * DIM).unwrap();
            let start = index * tile * DIM;
            pieces[start..start + tile * DIM].copy_from_slice(out);
        }
        let mut worst = 0.0f32;
        let mut at = 0usize;
        for (index, (a, b)) in whole.iter().zip(pieces.iter()).enumerate() {
            let difference = (a - b).abs();
            if difference > worst {
                worst = difference;
                at = index;
            }
        }
        println!(
            "staged tile {tile:5} rows: max |diff| {worst:e} (row {})",
            at / DIM
        );
    }
}
