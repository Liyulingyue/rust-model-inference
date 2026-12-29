//! Opt in to different floating-point reduction orders in streaming networks.
//! Keep the default projection and convolution paths unchanged.
use super::{checked_len, conv2d, ComputePool, Linear};

#[cfg(target_os = "macos")]
fn product(
    pool: &ComputePool,
    input: &[f32],
    weight: &[f32],
    rows: usize,
    width: usize,
    cols: usize,
    bias: Option<&[f32]>,
) -> Option<Vec<f32>> {
    if crate::ops::scalar_mode()
        || rows.checked_mul(width)? != input.len()
        || width.checked_mul(cols)? != weight.len()
        || bias.is_some_and(|b| b.len() != cols)
        || rows == 0
        || cols == 0
        || width == 0
    {
        return None;
    }
    let mut y = vec![0.; rows.checked_mul(cols)?];
    let address = y.as_mut_ptr() as usize;
    let work = |thread: usize, threads: usize| {
        // Split columns in groups of four. Every worker owns the same
        // disjoint output columns through all rows, including both tails.
        let stride = cols.div_ceil(4).div_ceil(threads) * 4;
        let first = thread * stride;
        let last = (first + stride).min(cols);
        let write = |r: usize, c: usize, value: f32| {
            debug_assert!(r < rows && c >= first && c < last);
            let value = value + bias.map_or(0., |b| b[c]);
            // SAFETY: shape products were checked above. Each column has
            // one writer and pool.compute joins before y is accessed.
            unsafe {
                (address as *mut f32).add(r * cols + c).write(value);
            }
        };
        for c in (first..last).step_by(4) {
            #[cfg(target_arch = "aarch64")]
            let mut r = 0;
            #[cfg(not(target_arch = "aarch64"))]
            let r = 0;
            #[cfg(target_arch = "aarch64")]
            if c + 4 <= last && width.is_multiple_of(4) && crate::ops::has_neon() {
                while r + 4 <= rows {
                    // SAFETY: both matrices contain four complete rows,
                    // and the runtime feature check permits NEON.
                    let tile = unsafe { tile4(&input[r * width..], &weight[c * width..], width) };
                    for (i, row) in tile.iter().enumerate() {
                        for (j, &v) in row.iter().enumerate() {
                            write(r + i, c + j, v);
                        }
                    }
                    r += 4;
                }
            }
            for i in r..rows {
                let x = &input[i * width..][..width];
                for j in c..(c + 4).min(last) {
                    write(
                        i,
                        j,
                        crate::ops::dot_f32(x, &weight[j * width..][..width], width),
                    );
                }
            }
        }
    };
    if rows.saturating_mul(weight.len()) < 32768 || pool.n_threads() == 1 {
        work(0, 1)
    } else {
        pool.compute(work)
    }
    Some(y)
}

// One load of each operand feeds four accumulators. The default kernel
// keeps its scalar accumulation order for callers requiring that contract.
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
#[target_feature(enable = "neon")]
unsafe fn tile4(x: &[f32], w: &[f32], k: usize) -> [[f32; 4]; 4] {
    use std::arch::aarch64::*;
    let mut acc = [[vdupq_n_f32(0.); 4]; 4];
    for offset in (0..k).step_by(4) {
        let b: [_; 4] = std::array::from_fn(|j| vld1q_f32(w.as_ptr().add(j * k + offset)));
        for (i, row) in acc.iter_mut().enumerate() {
            let a = vld1q_f32(x.as_ptr().add(i * k + offset));
            for (sum, v) in row.iter_mut().zip(b) {
                *sum = vfmaq_f32(*sum, a, v);
            }
        }
    }
    acc.map(|row| row.map(|v| vaddvq_f32(v)))
}

impl Linear<'_> {
    pub(crate) fn forward_relaxed(
        &self,
        pool: &ComputePool,
        input: &[f32],
        rows: usize,
    ) -> Result<Vec<f32>, String> {
        #[cfg(target_os = "macos")]
        if let Some(out) = self.weight.kernel.f32_slice().and_then(|w| {
            product(
                pool,
                input,
                w,
                rows,
                self.n_in(),
                self.n_out(),
                self.bias.as_deref(),
            )
        }) {
            return Ok(out);
        }
        self.forward(pool, input, rows)
    }
}

/// Padded stride-two 3x3 convolution. The output is CHW like conv2d.
pub(crate) fn downsample_3x3(
    pool: &ComputePool,
    input: &[f32],
    shape: [usize; 3],
    weight: &[f32],
    bias: &[f32],
) -> Result<(Vec<f32>, [usize; 3]), String> {
    let c = shape[0];
    let n = bias.len();
    if input.len() != checked_len("3x3 input", &shape)?
        || weight.len() != checked_len("3x3 kernel", &[n, c, 9])?
    {
        return Err("Invalid 3x3 convolution".into());
    }
    #[cfg(target_os = "macos")]
    if c >= 8 && !crate::ops::scalar_mode() {
        let [_, h, w] = shape;
        let (oh, ow) = (h.div_ceil(2), w.div_ceil(2));
        let rows = oh * ow;
        let mut cols = vec![0.; checked_len("3x3 columns", &[rows, c, 9])?];
        for (channel, plane) in input.chunks_exact(w * h).enumerate() {
            for (i, row) in cols.chunks_exact_mut(c * 9).enumerate() {
                let patch = &mut row[9 * channel..][..9];
                let x = i % ow * 2;
                let y = i / ow * 2;
                for dy in 0..3 {
                    let iy = (y + dy).wrapping_sub(1);
                    if iy >= h {
                        continue;
                    }
                    for dx in 0..3 {
                        let ix = (x + dx).wrapping_sub(1);
                        if ix < w {
                            patch[dy * 3 + dx] = plane[iy * w + ix];
                        }
                    }
                }
            }
        }
        if let Some(mut output) = product(pool, weight, &cols, n, c * 9, rows, None) {
            for (row, b) in output.chunks_exact_mut(rows).zip(bias) {
                for x in row {
                    *x += b;
                }
            }
            return Ok((output, [n, oh, ow]));
        }
    }
    conv2d(
        pool,
        input,
        shape,
        weight,
        [n, c, 3, 3],
        Some(bias),
        [2; 2],
        [1; 2],
        [1; 2],
        1,
    )
}

#[test]
fn downsampling_preserves_channel_order_and_padding() {
    let pool = ComputePool::new(2);
    for [h, w] in [[5, 7], [6, 8], [1, 1]] {
        let weight: Vec<_> = (0..3 * 8 * 9).map(|i| (i % 17) as f32 / 17.).collect();
        let x: Vec<_> = (0..8 * h * w).map(|i| (i % 19) as f32 / 19.).collect();
        let b = [0., -1., 2.];
        let (actual, shape) = downsample_3x3(&pool, &x, [8, h, w], &weight, &b).unwrap();
        let (want, dims) = conv2d(
            &pool,
            &x,
            [8, h, w],
            &weight,
            [3, 8, 3, 3],
            Some(&b),
            [2; 2],
            [1; 2],
            [1; 2],
            1,
        )
        .unwrap();
        assert_eq!(shape, dims);
        assert!(actual.iter().zip(want).all(|(a, b)| (a - b).abs() < 2e-5));
    }
}

#[cfg(all(test, target_os = "macos"))]
#[test]
fn streaming_product_covers_padded_and_partial_tiles() {
    let pool = ComputePool::new(4);
    for (m, k, n) in [
        (1, 1024, 513),
        (4, 128, 5),
        (7, 129, 31),
        (11, 128, 65),
        (8, 32, 3),
    ] {
        let x: Vec<_> = (0..m * k).map(|i| (i % 17) as f32 / 17. - 0.5).collect();
        let w: Vec<_> = (0..n * k).map(|i| (i % 11) as f32 / 11. - 0.5).collect();
        let b: Vec<_> = (0..n).map(|i| i as f32 / 23.).collect();
        let y = product(&pool, &x, &w, m, k, n, Some(&b)).unwrap();
        for (i, input) in x.chunks_exact(k).enumerate() {
            for (j, weight) in w.chunks_exact(k).enumerate() {
                let expected = input
                    .iter()
                    .zip(weight)
                    .map(|(&x, &w)| f64::from(x) * f64::from(w))
                    .sum::<f64>() as f32
                    + b[j];
                assert!((y[i * n + j] - expected).abs() < 2e-5);
            }
        }
    }
}
