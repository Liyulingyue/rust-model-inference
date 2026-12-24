use super::{ComputePool, Conv3dSpec};

/// Compute dense 3×3×3 convolutions over contiguous CDHW rows. Causal
/// video encoders and decoders have already prefixed temporal context.
/// Adjacent pixels reuse the same three coefficients. Handle the two
/// boundary pixels separately to keep the interior loop vectorizable.
#[allow(clippy::too_many_arguments)]
pub(super) fn run(
    pool: &ComputePool,
    input: &[f32],
    weight: &[f32],
    bias: Option<&[f32]>,
    output: &mut [f32],
    input_shape: [usize; 4],
    weight_shape: [usize; 5],
    spec: Conv3dSpec,
) -> Option<()> {
    let [channels, depth, height, width] = input_shape;
    if weight_shape[2..] != [3, 3, 3]
        || channels <= 1
        || spec.groups != 1
        || spec.stride != [1; 3]
        || spec.dilation != [1; 3]
        || spec.padding != [0, 1, 1]
        || width < 2
        || crate::ops::scalar_mode()
    {
        return None;
    }
    // Lengths and the valid output shape were checked by conv3d_with_options.
    let plane = height * width;
    let frames = depth - 2;
    let filter_size = channels * 27;
    // The iterator hands each worker a disjoint plane. The lock is only
    // held when taking work and never while reading or accumulating pixels.
    let planes = std::sync::Mutex::new(output.chunks_exact_mut(plane).enumerate());
    pool.compute(|_, _| loop {
        let job = planes.lock().unwrap().next();
        let Some((index, dst)) = job else { break };
        let channel = index / frames;
        let time = index % frames;
        let filters = &weight[channel * filter_size..(channel + 1) * filter_size];
        dst.fill(bias.map_or(0.0, |b| b[channel]));
        for (volume, filter) in input
            .chunks_exact(depth * plane)
            .zip(filters.chunks_exact(27))
        {
            let window = &volume[time * plane..(time + 3) * plane];
            for (frame, kernel) in window.chunks_exact(plane).zip(filter.chunks_exact(9)) {
                for (ky, taps) in kernel.chunks_exact(3).enumerate() {
                    let src = &frame[ky.saturating_sub(1) * width..];
                    let out = &mut dst[1usize.saturating_sub(ky) * width..];
                    let (a, b, c) = (taps[0], taps[1], taps[2]);
                    for (row, values) in src.chunks_exact(width).zip(out.chunks_exact_mut(width)) {
                        values[0] += b * row[0] + c * row[1];
                        for x in 1..width - 1 {
                            values[x] += a * row[x - 1] + b * row[x] + c * row[x + 1];
                        }
                        values[width - 1] += a * row[width - 2] + b * row[width - 1];
                    }
                }
            }
        }
    });
    Some(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::nn::conv3d_generic_cpu;
    use std::time::{Duration, Instant};

    fn compare(
        pool: &ComputePool,
        shape: [usize; 4],
        channels: usize,
        with_bias: bool,
    ) -> [Duration; 2] {
        let [inputs, depth, height, width] = shape;
        let weights = [channels, inputs, 3, 3, 3];
        let result = [channels, depth - 2, height, width];
        let spec = Conv3dSpec {
            padding: [0, 1, 1],
            ..Default::default()
        };
        let data = |len: usize| {
            (0..len)
                .map(|i| ((i * 37 % 167) as f32 - 83.0) / 251.0)
                .collect::<Vec<_>>()
        };
        let input = data(shape.iter().product());
        let weight = data(weights.iter().product());
        let bias = with_bias.then(|| data(channels));
        let mut expected = vec![0.0; result.iter().product()];
        let mut actual = vec![f32::NAN; expected.len()];
        let start = Instant::now();
        conv3d_generic_cpu(
            pool,
            &input,
            &weight,
            bias.as_deref(),
            &mut expected,
            shape,
            weights,
            result,
            spec,
        );
        let generic = start.elapsed();
        let start = Instant::now();
        run(
            pool,
            &input,
            &weight,
            bias.as_deref(),
            &mut actual,
            shape,
            weights,
            spec,
        )
        .unwrap();
        let rows = start.elapsed();
        for (a, b) in actual.iter().zip(&expected) {
            assert!(a.is_finite() && b.is_finite());
            assert!((a - b).abs() <= 1e-5 * (1.0 + b.abs()), "{a} vs {b}");
        }
        [generic, rows]
    }

    #[test]
    fn spatial_edges_temporal_windows_and_unaligned_widths() {
        if crate::ops::scalar_mode() {
            return;
        }
        for threads in [1, 4] {
            let pool = ComputePool::new(threads);
            compare(&pool, [2, 3, 1, 8], 1, true);
            compare(&pool, [4, 3, 2, 2], 3, true);
            compare(&pool, [5, 6, 3, 13], 7, false);
            compare(&pool, [3, 5, 18, 25], 5, true);
        }
    }

    #[test]
    fn other_layouts_and_scalar_mode_fall_back() {
        let pool = ComputePool::new(2);
        let spec = Conv3dSpec {
            padding: [0, 1, 1],
            ..Default::default()
        };
        let skipped = |options| {
            run(
                &pool,
                &[0.0; 96],
                &[0.0; 54],
                None,
                &mut [0.0; 16],
                [2, 3, 2, 8],
                [1, 2, 3, 3, 3],
                options,
            )
            .is_none()
        };
        assert!(skipped(Conv3dSpec { groups: 2, ..spec }));
        assert!(skipped(Conv3dSpec {
            stride: [1, 2, 2],
            ..spec
        }));
        assert!(skipped(Conv3dSpec {
            dilation: [1, 2, 1],
            ..spec
        }));
        assert!(skipped(Conv3dSpec {
            padding: [1; 3],
            ..spec
        }));
        let _scope = crate::ops::ScalarDispatchScope::new(true);
        assert!(skipped(spec));
    }

    #[test]
    #[ignore = "CPU timing probe with a reduced channel count"]
    fn dense_video_convolution_cost() {
        if crate::ops::scalar_mode() {
            return;
        }
        let pool = ComputePool::new(4);
        for (shape, channels) in [
            ([64, 3, 18, 25], 32),
            ([48, 3, 36, 50], 24),
            ([16, 3, 72, 100], 16),
            ([8, 3, 144, 200], 8),
        ] {
            let mut times = [[Duration::ZERO; 5]; 2];
            for i in 0..5 {
                let [generic, rows] = compare(&pool, shape, channels, true);
                times[0][i] = generic;
                times[1][i] = rows;
            }
            for values in &mut times {
                values.sort_unstable();
            }
            eprintln!(
                "Dense Conv3D {shape:?} -> {channels} generic={:?} rows={:?}",
                times[0][2], times[1][2]
            );
        }
    }
}
