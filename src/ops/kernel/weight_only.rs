use super::Weight;
use crate::core::thread_pool::ComputePool;

mod tiled;

fn dot_wide(a: &[f32], b: &[f32]) -> f32 {
    let (a, a_tail) = a.as_chunks::<8>();
    let (b, b_tail) = b.as_chunks::<8>();
    // Independent F64 sums let the compiler vectorize the widened accumulation.
    let mut sums = [0.0f64; 8];
    for (a, b) in a.iter().zip(b) {
        for i in 0..8 {
            sums[i] += f64::from(a[i] * b[i]);
        }
    }
    let mut sum = sums.into_iter().sum::<f64>();
    for (&a, &b) in a_tail.iter().zip(b_tail) {
        sum += f64::from(a * b);
    }
    sum as f32
}

impl Weight<'_> {
    /// Multiply packed weights by unrounded F32 activations. Decode a weight
    /// row once per batch and keep only one unpacked row per active worker.
    ///
    /// Returns an error for formats whose kernel has no `embedding_lookup`.
    /// The loader rejects those before this point, but direct callers of this
    /// method must not reach the trait's panicking default.
    pub(crate) fn matmul_weight_only(
        &self,
        input: &[f32],
        output: &mut [f32],
        pool: &ComputePool,
    ) -> Result<(), String> {
        if !self.supports_embedding_lookup() {
            return Err(format!(
                "weight-only projection does not support {:?}",
                self.ggml_type
            ));
        }
        let (width, columns) = (self.n_in, self.n_out);
        assert!(width > 0 && columns > 0 && columns <= u32::MAX as usize);
        assert!(input.len().is_multiple_of(width) && output.len().is_multiple_of(columns));
        assert_eq!(input.len() / width, output.len() / columns);
        let out = output.as_mut_ptr();
        pool.compute(|worker, workers| {
            let count = columns.div_ceil(workers);
            let start = worker * count;
            let end = columns.min(start + count);
            if start >= end {
                return;
            }
            let mut unpacked = vec![0.0; width];
            for col in start..end {
                self.embedding_lookup(col as u32, &mut unpacked);
                for (row, x) in input.chunks_exact(width).enumerate() {
                    let value = dot_wide(x, &unpacked);
                    // Each worker owns disjoint columns in every output row.
                    // The checked shapes bound the offset and compute joins all workers.
                    unsafe { out.add(row * columns + col).write(value) }
                }
            }
        });
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::kernel::QuantizedTensor;
    use crate::GGMLType;

    #[test]
    fn packed_projection_retains_small_activations_across_rows_and_partitions() {
        let (width, columns) = (32, 5);
        let mut bytes = vec![0u8; columns * 34];
        for (col, block) in bytes.chunks_exact_mut(34).enumerate() {
            block[..2].copy_from_slice(&crate::ops::f32_to_f16(0.5).to_le_bytes());
            block[2 + col] = 6;
        }
        let weight = Weight::from_quantized(QuantizedTensor::from_bytes(
            &bytes,
            GGMLType::Q8_0,
            width,
            columns,
        ));
        let mut input = vec![0.0; 3 * width];
        for (row, x) in input.chunks_exact_mut(width).enumerate() {
            x[width - 1] = 20.0; // A Q8 activation block would round the small values to zero.
            for (col, value) in x[..columns].iter_mut().enumerate() {
                *value = (col as f32 - 2.5) * (row + 1) as f32 * 0.001;
            }
        }
        for workers in [1, 3, 8] {
            let mut output = vec![f32::NAN; 3 * columns];
            weight
                .matmul_weight_only(&input, &mut output, &ComputePool::new(workers))
                .unwrap();
            for (x, y) in input.chunks_exact(width).zip(output.chunks_exact(columns)) {
                for (actual, input) in y.iter().zip(x) {
                    assert!((actual - 3.0 * input).abs() < 1e-7);
                }
            }
        }
    }
}

/// The CPU cost of the wide (F64) accumulation against the SIMD dot it
/// replaced.
///
/// The weight-only projection path is shared: Aion is the pre-existing
/// caller, so the change from `dot_f32` (SIMD) to `dot_wide` (eight
/// independent F64 accumulators) is a shared CPU cost and not a Sophon-only
/// one. The width is the projection's input width.
///
/// Reproduce with
/// `cargo test --profile release-fast --lib ops::kernel::weight_only::microbench -- --ignored --nocapture`.
#[cfg(test)]
mod microbench {
    use super::dot_wide;
    use crate::ops::dot_f32;
    use std::time::Instant;

    #[test]
    #[ignore = "microbenchmark"]
    fn weight_only_dot_width_cost() {
        for width in [1024usize, 2048, 4096] {
            let a: Vec<f32> = (0..width).map(|i| (i as f32 * 0.37).sin()).collect();
            let b: Vec<f32> = (0..width).map(|i| (i as f32 * 0.11).cos()).collect();
            for _ in 0..200 {
                std::hint::black_box(dot_f32(&a, &b, width));
                std::hint::black_box(dot_wide(&a, &b));
            }
            // The minimum over batches: the most stable estimator when the
            // host's clock and cache state drift between batches.
            let iterations = 20_000usize;
            let mut simd = f64::MAX;
            for _ in 0..5 {
                let start = Instant::now();
                for _ in 0..iterations {
                    std::hint::black_box(dot_f32(&a, &b, width));
                }
                simd = simd.min(start.elapsed().as_secs_f64() / iterations as f64);
            }
            let mut wide = f64::MAX;
            for _ in 0..5 {
                let start = Instant::now();
                for _ in 0..iterations {
                    std::hint::black_box(dot_wide(&a, &b));
                }
                wide = wide.min(start.elapsed().as_secs_f64() / iterations as f64);
            }
            println!(
                "width={width} dot_f32 {:.0} ns, dot_wide {:.0} ns, ratio {:.2}x",
                simd * 1e9,
                wide * 1e9,
                wide / simd
            );
        }
    }

    /// The whole shared projection path, current (F64) against the SIMD dot
    /// it replaced.
    ///
    /// This is the number a caller cares about: the weight-only projection is
    /// shared, so the dequantization work is paid by every caller and only
    /// the dot changed.
    #[test]
    #[ignore = "microbenchmark"]
    fn weight_only_projection_path_cost() {
        use crate::core::thread_pool::ComputePool;
        use crate::ops::kernel::{QuantizedTensor, Weight};
        use crate::GGMLType;

        for (width, columns, rows) in [(2048usize, 2048usize, 8usize), (4096, 4096, 8)] {
            // A Q8_0 projection: 32 values per 34-byte block, one column
            // after the other.
            let blocks = width / 32;
            let mut bytes = vec![0u8; columns * blocks * 34];
            for col in 0..columns {
                for index in 0..blocks {
                    let base = col * blocks * 34 + index * 34;
                    bytes[base..base + 2]
                        .copy_from_slice(&crate::ops::f32_to_f16(0.5).to_le_bytes());
                    bytes[base + 2 + (index % 16)] = (col % 251) as u8;
                }
            }
            let weight = Weight::from_quantized(QuantizedTensor::from_bytes(
                &bytes,
                GGMLType::Q8_0,
                width,
                columns,
            ));
            let input: Vec<f32> = (0..rows * width)
                .map(|index| (index as f32 * 0.001).sin())
                .collect();
            let pool = ComputePool::new(4);
            let mut output = vec![0.0f32; rows * columns];

            // The pre-#233 loop: the same dequantization, the SIMD dot.
            fn simd_loop(
                weight: &Weight,
                input: &[f32],
                output: &mut [f32],
                pool: &ComputePool,
                width: usize,
                columns: usize,
            ) {
                let out = output.as_mut_ptr();
                pool.compute(|worker, workers| {
                    let count = columns.div_ceil(workers);
                    let start = worker * count;
                    let end = columns.min(start + count);
                    if start >= end {
                        return;
                    }
                    let mut unpacked = vec![0.0; width];
                    for col in start..end {
                        weight.embedding_lookup(col as u32, &mut unpacked);
                        for (row, x) in input.chunks_exact(width).enumerate() {
                            let value = dot_f32(x, &unpacked, width);
                            unsafe { out.add(row * columns + col).write(value) }
                        }
                    }
                });
            }

            let iterations = 20usize;
            for _ in 0..3 {
                simd_loop(&weight, &input, &mut output, &pool, width, columns);
                weight
                    .matmul_weight_only(&input, &mut output, &pool)
                    .unwrap();
            }
            let mut simd = f64::MAX;
            for _ in 0..5 {
                let start = Instant::now();
                for _ in 0..iterations {
                    simd_loop(&weight, &input, &mut output, &pool, width, columns);
                }
                simd = simd.min(start.elapsed().as_secs_f64() / iterations as f64);
            }
            let mut wide = f64::MAX;
            for _ in 0..5 {
                let start = Instant::now();
                for _ in 0..iterations {
                    weight
                        .matmul_weight_only(&input, &mut output, &pool)
                        .unwrap();
                }
                wide = wide.min(start.elapsed().as_secs_f64() / iterations as f64);
            }
            println!(
                "width={width} projection path: SIMD dot {:.1} ms, wide dot {:.1} ms, ratio {:.2}x",
                simd * 1e3,
                wide * 1e3,
                wide / simd
            );
        }
    }
}
