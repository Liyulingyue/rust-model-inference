//! Weight-only matrix products with F32 activations and F64 block reductions.
//! The activation panel is packed once per call. Each worker decodes eight
//! output channels at a time and reuses them across the whole token batch.

#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
mod small;

use super::{ComputePool, Weight};
use crate::GGMLType;

const TILE: usize = 8;
const BLOCK: usize = 32;
type Panel = [f32; TILE];
type Tile = [Panel; TILE];
type Kernel = unsafe fn(&[Panel], &[Panel]) -> Tile;

fn kernel() -> Option<Kernel> {
    #[cfg(target_arch = "aarch64")]
    if crate::ops::has_neon() {
        return Some(neon);
    }
    #[cfg(target_arch = "x86_64")]
    if crate::ops::has_avx2_fma() {
        return Some(avx2);
    }
    None
}

impl Weight<'_> {
    pub(crate) fn matmul_weight_only_tiled(
        &self,
        input: &[f32],
        output: &mut [f32],
        pool: &ComputePool,
    ) -> Result<(), String> {
        let (width, columns) = (self.n_in, self.n_out);
        let kernel = kernel().filter(|_| {
            self.ggml_type == GGMLType::Q4_0
                && self.supports_embedding_lookup()
                && width > 0
                && width.is_multiple_of(BLOCK)
                && columns >= TILE
                && columns <= u32::MAX as usize
                && !input.is_empty()
        });
        let Some(kernel) = kernel else {
            return self.matmul_weight_only(input, output, pool);
        };
        let rows = input.len() / width;
        if !input.len().is_multiple_of(width)
            || !output.len().is_multiple_of(columns)
            || output.len() / columns != rows
        {
            return Err("tiled weight-only projection has inconsistent shapes".into());
        }
        #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
        if rows <= TILE {
            if let Some(bytes) = self.kernel.weight_bytes() {
                // The kernel selector above checked NEON or AVX2 + FMA.
                return unsafe { small::project(input, bytes, output, rows, columns, pool) };
            }
            return self.matmul_weight_only(input, output, pool);
        }
        self.project_panels(input, output, pool, kernel)
    }

    /// Dense host projections that accept F32 activations and blocked
    /// reductions. The small-batch microkernel above decodes Q4_0 only.
    pub(crate) fn try_dense_panels(
        &self,
        input: &[f32],
        output: &mut [f32],
        pool: &ComputePool,
    ) -> Result<bool, String> {
        if !matches!(self.ggml_type, GGMLType::F32 | GGMLType::F16)
            || self.n_in == 0
            || !self.n_in.is_multiple_of(BLOCK)
            || self.n_out < TILE
            || self.n_out > u32::MAX as usize
            || input.len() / self.n_in < TILE
            || !self.supports_embedding_lookup()
            || crate::ops::scalar_mode()
        {
            return Ok(false);
        }
        let Some(kernel) = kernel() else {
            return Ok(false);
        };
        if !input.len().is_multiple_of(self.n_in)
            || (input.len() / self.n_in).checked_mul(self.n_out) != Some(output.len())
        {
            return Err("dense panel projection has inconsistent shapes".into());
        }
        self.project_panels(input, output, pool, kernel)?;
        Ok(true)
    }

    fn project_panels(
        &self,
        input: &[f32],
        output: &mut [f32],
        pool: &ComputePool,
        kernel: Kernel,
    ) -> Result<(), String> {
        let (width, columns) = (self.n_in, self.n_out);
        let rows = input.len() / width;
        let mut activation = vec![[0.0; TILE]; rows.div_ceil(TILE) * width];
        for (panel, inputs) in activation
            .chunks_exact_mut(width)
            .zip(input.chunks(TILE * width))
        {
            for (lane, row) in inputs.chunks_exact(width).enumerate() {
                for (dst, &v) in panel.iter_mut().zip(row) {
                    dst[lane] = v;
                }
            }
        }
        let out = output.as_mut_ptr();
        pool.compute(|worker, workers| {
            // Neighboring panels share cache lines. Give each worker a
            // contiguous range so only partition edges can contend.
            let per_worker = columns.div_ceil(TILE).div_ceil(workers) * TILE;
            let start = worker * per_worker;
            if start >= columns {
                return;
            }
            let mut unpacked = vec![0.0; width];
            let mut weights = vec![[0.0; TILE]; width];
            for col in (start..columns.min(start + per_worker)).step_by(TILE) {
                let live = (columns - col).min(TILE);
                for lane in 0..live {
                    self.embedding_lookup((col + lane) as u32, &mut unpacked);
                    for (dst, &v) in weights.iter_mut().zip(&unpacked) {
                        dst[lane] = v;
                    }
                }
                for (i, x) in activation.chunks_exact(width).enumerate() {
                    // Both panels have the same positive, block-aligned width.
                    // The feature check above selects a supported kernel.
                    let tile = unsafe { kernel(x, &weights) };
                    let first = i * TILE;
                    for (lane, values) in tile.iter().take(rows - first).enumerate() {
                        // Workers own disjoint groups of output columns. A
                        // short last panel writes only the remaining columns.
                        unsafe {
                            out.add((first + lane) * columns + col)
                                .copy_from_nonoverlapping(values.as_ptr(), live);
                        }
                    }
                }
            }
        });
        Ok(())
    }
}

// Each SIMD lane belongs to one (token, column) pair. Reset the F32 FMA
// chains at each quantization block and widen before summing the blocks.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn neon(x: &[Panel], w: &[Panel]) -> Tile {
    use std::arch::aarch64::*;
    let mut totals = [[0.0f64; TILE]; TILE];
    for (a, b) in x.chunks_exact(BLOCK).zip(w.chunks_exact(BLOCK)) {
        let mut acc = [[vdupq_n_f32(0.0); 2]; TILE];
        for (values, weights) in a.iter().zip(b) {
            let lo = vld1q_f32(weights.as_ptr());
            let hi = vld1q_f32(weights.as_ptr().add(4));
            for lane in 0..TILE {
                acc[lane][0] = vfmaq_n_f32(acc[lane][0], lo, values[lane]);
                acc[lane][1] = vfmaq_n_f32(acc[lane][1], hi, values[lane]);
            }
        }
        for (row, sums) in totals.iter_mut().zip(acc) {
            for (group, v) in row.chunks_exact_mut(4).zip(sums) {
                let p = group.as_mut_ptr();
                vst1q_f64(p, vaddq_f64(vld1q_f64(p), vcvt_f64_f32(vget_low_f32(v))));
                vst1q_f64(
                    p.add(2),
                    vaddq_f64(vld1q_f64(p.add(2)), vcvt_high_f64_f32(v)),
                );
            }
        }
    }
    totals.map(|row| row.map(|v| v as f32))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn avx2(x: &[Panel], w: &[Panel]) -> Tile {
    use std::arch::x86_64::*;
    let mut totals = [[0.0f64; TILE]; TILE];
    for (a, b) in x.chunks_exact(BLOCK).zip(w.chunks_exact(BLOCK)) {
        let mut acc = [_mm256_setzero_ps(); TILE];
        for (values, weights) in a.iter().zip(b) {
            let v = _mm256_loadu_ps(weights.as_ptr());
            for lane in 0..TILE {
                acc[lane] = _mm256_fmadd_ps(_mm256_set1_ps(values[lane]), v, acc[lane]);
            }
        }
        for (row, sum) in totals.iter_mut().zip(acc) {
            let p = row.as_mut_ptr();
            let lo = _mm256_cvtps_pd(_mm256_castps256_ps128(sum));
            let hi = _mm256_cvtps_pd(_mm256_extractf128_ps::<1>(sum));
            _mm256_storeu_pd(p, _mm256_add_pd(_mm256_loadu_pd(p), lo));
            _mm256_storeu_pd(p.add(4), _mm256_add_pd(_mm256_loadu_pd(p.add(4)), hi));
        }
    }
    totals.map(|row| row.map(|v| v as f32))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::kernel::QuantizedTensor;

    fn fixture(width: usize, columns: usize) -> Vec<u8> {
        let mut data = vec![0; width / BLOCK * 18 * columns];
        for (i, b) in data.chunks_exact_mut(18).enumerate() {
            let scale = ((i % 19) as f32 - 8.0) / 128.0;
            b[..2].copy_from_slice(&crate::ops::f32_to_f16(scale).to_le_bytes());
            for (j, v) in b[2..].iter_mut().enumerate() {
                *v = (i * 103 + 19 * j) as u8;
            }
        }
        data
    }

    #[test]
    fn dense_panels_handle_partial_tiles_and_do_not_decode_small_rows_as_q4() {
        let (rows, width, cols) = (17, 96, 19);
        let weights: Vec<_> = (0..width * cols).map(|i| (i as f32 * 0.2).cos()).collect();
        let x: Vec<_> = (0..rows * width).map(|i| (i as f32 * 0.05).sin()).collect();
        let pool = ComputePool::new(3);
        for ty in [GGMLType::F32, GGMLType::F16] {
            let raw = match ty {
                GGMLType::F32 => weights
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<_>>(),
                _ => weights
                    .iter()
                    .flat_map(|&v| crate::ops::f32_to_f16(v).to_le_bytes())
                    .collect(),
            };
            let w = Weight::from_quantized(QuantizedTensor::from_bytes(&raw, ty, width, cols));
            let mut y = vec![f32::NAN; rows * cols];
            assert!(!w
                .try_dense_panels(&x[..width], &mut y[..cols], &pool)
                .unwrap());
            if w.try_dense_panels(&x, &mut y, &pool).unwrap() {
                let mut target = vec![0.; y.len()];
                w.matmul_weight_only(&x, &mut target, &pool).unwrap();
                for (actual, expected) in y.iter().zip(&target) {
                    assert!((actual - expected).abs() < 1e-4 * (1. + expected.abs()))
                }
                assert!(w.try_dense_panels(&x, &mut y[1..], &pool).is_err());
            }
        }
    }

    #[test]
    fn tiles_cover_odd_rows_columns_and_worker_partitions() {
        for (rows, width, cols) in (1..=9).map(|rows| (rows, 96, 17)).chain([
            (1, 32, 17),
            (8, 96, 8),
            (15, 256, 27),
            (257, 4096, 19),
        ]) {
            let bytes = fixture(width, cols);
            let w = Weight::from_quantized(QuantizedTensor::from_bytes(
                &bytes,
                GGMLType::Q4_0,
                width,
                cols,
            ));
            let x: Vec<_> = (0..rows * width)
                .map(|i| (i as f32 * 0.371).sin())
                .collect();
            let mut host = vec![0.0; rows * cols];
            w.matmul_weight_only(&x, &mut host, &ComputePool::new(1))
                .unwrap();
            for workers in [1, 3, 8] {
                let mut result = vec![f32::NAN; host.len()];
                w.matmul_weight_only_tiled(&x, &mut result, &ComputePool::new(workers))
                    .unwrap();
                for (&a, &b) in host.iter().zip(&result) {
                    assert!((a - b).abs() < 3e-5 + 2e-6 * a.abs(), "{a} vs {b}");
                }
            }
        }
    }

    #[test]
    fn wide_block_sum_survives_cancellation_between_blocks() {
        let Some(run) = kernel() else { return };
        let mut input = [[0.0; TILE]; 3 * BLOCK];
        for (i, value) in [1e9, 1.0, -1e9].into_iter().enumerate() {
            input[i * BLOCK] = [value; TILE];
        }
        let result = unsafe { run(&input, &[[1.0; TILE]; 3 * BLOCK]) };
        assert!(result.iter().flatten().all(|&v| (v - 1.0).abs() < 1e-6));

        let mut block = [0x99; 18];
        block[..2].copy_from_slice(&crate::ops::f32_to_f16(1.0).to_le_bytes());
        let bytes = block.repeat(3 * TILE);
        let w = Weight::from_quantized(QuantizedTensor::from_bytes(
            &bytes,
            GGMLType::Q4_0,
            3 * BLOCK,
            TILE,
        ));
        for rows in [1, 6, 9] {
            let x = input.iter().map(|v| v[0]).collect::<Vec<_>>().repeat(rows);
            let mut y = vec![0.0; rows * TILE];
            w.matmul_weight_only_tiled(&x, &mut y, &ComputePool::new(3))
                .unwrap();
            assert!(y.iter().all(|&v| (v - 1.0).abs() < 1e-6));
        }
    }

    #[test]
    #[ignore = "CPU throughput probe"]
    fn tiled_q4_0_projection_cost() {
        let pool = ComputePool::new(4);
        let (width, columns) = (4096, 4096);
        let bytes = fixture(width, columns);
        let w = Weight::from_quantized(QuantizedTensor::from_bytes(
            &bytes,
            GGMLType::Q4_0,
            width,
            columns,
        ));
        for rows in [1, 4, 6, 8, 24, 64, 256] {
            let x: Vec<_> = (0..rows * width)
                .map(|i| (i as f32 * 0.013).cos())
                .collect();
            let mut y = vec![0.0; rows * columns];
            for tiled in [false, true] {
                let mut times = vec![];
                for _ in 0..5 {
                    let start = std::time::Instant::now();
                    if tiled {
                        w.matmul_weight_only_tiled(&x, &mut y, &pool).unwrap();
                    } else {
                        w.matmul_weight_only(&x, &mut y, &pool).unwrap();
                    }
                    std::hint::black_box(&y);
                    times.push(start.elapsed());
                }
                times.sort();
                eprintln!(
                    "Q4_0 {rows}x{width}x{columns} tiled={tiled}: {:?}",
                    times[2]
                );
            }
        }
    }
}
