//! Opt in to different floating-point reduction orders in streaming networks.
//! Keep the default projection and convolution paths unchanged.
use super::{checked_len, conv2d, ComputePool, Linear};

#[cfg(target_os = "macos")]
fn product(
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
    let m = i32::try_from(rows).ok()?;
    let k = i32::try_from(width).ok()?;
    let n = i32::try_from(cols).ok()?;
    let mut y = vec![0.; rows.checked_mul(cols)?];
    #[link(name = "Accelerate", kind = "framework")]
    unsafe extern "C" {
        fn cblas_sgemm(
            order: i32,
            trans_a: i32,
            trans_b: i32,
            m: i32,
            n: i32,
            k: i32,
            alpha: f32,
            a: *const f32,
            lda: i32,
            b: *const f32,
            ldb: i32,
            beta: f32,
            c: *mut f32,
            ldc: i32,
        );
    }
    // SAFETY: contiguous row-major [m,k] and [n,k] with checked lengths
    // and strides. The fresh [m,n] output cannot alias either input.
    const ROW_MAJOR: i32 = 101;
    const NO_TRANS: i32 = 111;
    const TRANS: i32 = 112;
    unsafe {
        cblas_sgemm(
            ROW_MAJOR,
            NO_TRANS,
            TRANS,
            m,
            n,
            k,
            1.,
            input.as_ptr(),
            k,
            weight.as_ptr(),
            k,
            0.,
            y.as_mut_ptr(),
            n,
        );
    }
    if let Some(b) = bias {
        for row in y.chunks_exact_mut(cols) {
            super::vec_add_into(b, row);
        }
    }
    Some(y)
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
        if let Some(mut output) = product(weight, &cols, n, c * 9, rows, None) {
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
