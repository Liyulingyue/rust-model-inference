/// Accumulate in input order. Each lane represents a different token, so
/// splitting work across output rows never changes a dot's reduction tree.
/// The ordered mode reduces with fused multiply-add. If the batched kernel
/// is unavailable (including scalar mode), dispatch keeps the native dot's
/// reduction and can round differently.
/// Packing twelve token rows lets six neighboring outputs reuse each load.
///
/// **Contract boundary.** When this path runs it accumulates with `mul_add`,
/// so every product is rounded once, and the result does not depend on
/// whether the host has an FMA instruction: `mul_add` has single-rounding
/// semantics everywhere. The path is only taken on hosts that can tile
/// batches (`supports_token_tiled_batching`); elsewhere dispatch keeps the
/// native dot. The per-token path is that native dot: it uses FMA where the
/// target has it and a separate multiply and add where it does not, so on a
/// host without FMA the two paths differ in the last bits. A model that asks
/// for the ordered reduction therefore gets one reduction order across hosts
/// for its batched projections, and the single-token decode keeps the native
/// dot.
///
/// The weight bytes are decoded by the caller, so the BF16 and F16 kernels
/// share one implementation: both keep the activation in F32 and only the
/// stored weight is widened.
pub(crate) fn ordered_batch<D>(
    weights: &[u8],
    input: &[f32],
    output: &mut [f32],
    n_in: usize,
    n_out: usize,
    tokens: usize,
    start: usize,
    end: usize,
    decode: D,
) where
    D: Fn(u16) -> f32,
{
    const T: usize = 12;
    const C: usize = 6;
    let mut packed = vec![[0.0; T]; n_in];
    for first in (0..tokens).step_by(T) {
        let rows = T.min(tokens - first);
        for row in 0..rows {
            let base = (first + row) * n_in;
            for (x, &v) in packed.iter_mut().zip(&input[base..base + n_in]) {
                x[row] = v;
            }
        }
        for col in (start..end).step_by(C) {
            let count = C.min(end - col);
            let w: [&[u8]; C] = std::array::from_fn(|c| {
                let begin = (col + c.min(count - 1)) * n_in * 2;
                &weights[begin..begin + n_in * 2]
            });
            let mut acc = [[0.0f32; T]; C];
            for (k, x) in packed.iter().enumerate() {
                for c in 0..C {
                    let b = u16::from_le_bytes([w[c][k * 2], w[c][k * 2 + 1]]);
                    let weight = decode(b);
                    for lane in 0..T {
                        acc[c][lane] = x[lane].mul_add(weight, acc[c][lane]);
                    }
                }
            }
            for r in 0..rows {
                for c in 0..count {
                    output[(first + r) * n_out + col + c] = acc[c][r];
                }
            }
        }
    }
}

/// AVX-512 ordered reduction: 16 token lanes per zmm, six output columns
/// unrolled per inner step. Each lane keeps the scalar path's input-order
/// `mul_add` chain (one FMA per `k`), so results are bit-identical to
/// [`ordered_batch`]; the speedup comes from doing 16 tokens at once and
/// decoding each weight row once for all token tiles.
#[cfg(target_arch = "x86_64")]
macro_rules! ordered_avx512_fn {
    ($(#[$attr:meta])* fn $name:ident, $decode_row:ident) => {
        $(#[$attr])*
        unsafe fn $name(
            weights: &[u8],
            input: &[f32],
            output: &mut [f32],
            n_in: usize,
            n_out: usize,
            tokens: usize,
            start: usize,
            end: usize,
        ) {
            use std::arch::x86_64::*;
            const T: usize = 16;
            const C: usize = 6;
            if tokens == 0 || end <= start {
                return;
            }
            let padded = tokens.div_ceil(T) * T;
            let mut packed = vec![0.0f32; n_in * padded];
            for token in 0..tokens {
                let row = &input[token * n_in..(token + 1) * n_in];
                for (k, &v) in row.iter().enumerate() {
                    *packed.get_unchecked_mut(k * padded + token) = v;
                }
            }
            let packed_ptr = packed.as_ptr();
            let mut wbuf = vec![0.0f32; C * n_in];
            let wbuf_ptr = wbuf.as_mut_ptr();
            let w_ptr = weights.as_ptr();
            let out_ptr = output.as_mut_ptr();
            let mut tmp = [[0.0f32; T]; C];
            let mut col = start;
            while col < end {
                let count = C.min(end - col);
                for c in 0..C {
                    // Duplicate the last column for padding lanes so every
                    // FMA reads a valid row; only `count` columns are stored.
                    let row = col + c.min(count - 1);
                    $decode_row(w_ptr.add(row * n_in * 2), n_in, wbuf_ptr.add(c * n_in));
                }
                for first in (0..tokens).step_by(T) {
                    let lanes = T.min(tokens - first);
                    let mut acc = [_mm512_setzero_ps(); C];
                    for k in 0..n_in {
                        let x = _mm512_loadu_ps(packed_ptr.add(k * padded + first));
                        for c in 0..C {
                            let w = _mm512_set1_ps(*wbuf_ptr.add(c * n_in + k));
                            acc[c] = _mm512_fmadd_ps(x, w, acc[c]);
                        }
                    }
                    for c in 0..C {
                        _mm512_storeu_ps(tmp[c].as_mut_ptr(), acc[c]);
                    }
                    for r in 0..lanes {
                        let base = (first + r) * n_out + col;
                        for c in 0..count {
                            *out_ptr.add(base + c) = tmp[c][r];
                        }
                    }
                }
                col += C;
            }
        }
    };
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "avx512bw")]
unsafe fn decode_bf16_row(src: *const u8, n_in: usize, dst: *mut f32) {
    use std::arch::x86_64::*;
    let mut k = 0usize;
    while k + 16 <= n_in {
        let chunk = _mm256_loadu_si256(src.add(k * 2) as *const __m256i);
        let v = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(chunk), 16));
        _mm512_storeu_ps(dst.add(k), v);
        k += 16;
    }
    while k < n_in {
        let bits = u16::from_le_bytes([*src.add(k * 2), *src.add(k * 2 + 1)]);
        *dst.add(k) = f32::from_bits(u32::from(bits) << 16);
        k += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn decode_f16_row(src: *const u8, n_in: usize, dst: *mut f32) {
    use std::arch::x86_64::*;
    let mut k = 0usize;
    while k + 16 <= n_in {
        let chunk = _mm256_loadu_si256(src.add(k * 2) as *const __m256i);
        _mm512_storeu_ps(dst.add(k), _mm512_cvtph_ps(chunk));
        k += 16;
    }
    while k < n_in {
        let bits = u16::from_le_bytes([*src.add(k * 2), *src.add(k * 2 + 1)]);
        *dst.add(k) = crate::ops::f16_to_f32(bits);
        k += 1;
    }
}

#[cfg(target_arch = "x86_64")]
ordered_avx512_fn!(
    #[target_feature(enable = "avx512f", enable = "avx512bw")]
    fn ordered_batch_bf16_avx512,
    decode_bf16_row
);

#[cfg(target_arch = "x86_64")]
ordered_avx512_fn!(
    #[target_feature(enable = "avx512f")]
    fn ordered_batch_f16_avx512,
    decode_f16_row
);

/// Ordered batched F32×BF16 projection (the VoxCPM2 `OrderedF32` path).
pub(crate) fn ordered_batch_bf16(
    weights: &[u8],
    input: &[f32],
    output: &mut [f32],
    n_in: usize,
    n_out: usize,
    tokens: usize,
    start: usize,
    end: usize,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if crate::ops::has_avx512_fma() && crate::ops::has_avx512bw() {
            unsafe {
                ordered_batch_bf16_avx512(weights, input, output, n_in, n_out, tokens, start, end);
            }
            return;
        }
    }
    ordered_batch(
        weights,
        input,
        output,
        n_in,
        n_out,
        tokens,
        start,
        end,
        |bits| f32::from_bits(u32::from(bits) << 16),
    );
}

/// Ordered batched F32×F16 projection (the VoxCPM2 `OrderedF32` path).
pub(crate) fn ordered_batch_f16(
    weights: &[u8],
    input: &[f32],
    output: &mut [f32],
    n_in: usize,
    n_out: usize,
    tokens: usize,
    start: usize,
    end: usize,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if crate::ops::has_avx512_fma() {
            unsafe {
                ordered_batch_f16_avx512(weights, input, output, n_in, n_out, tokens, start, end);
            }
            return;
        }
    }
    ordered_batch(
        weights,
        input,
        output,
        n_in,
        n_out,
        tokens,
        start,
        end,
        crate::ops::f16_to_f32,
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::kernel::Kernel;

    fn bf16(bits: u16) -> f32 {
        f32::from_bits(u32::from(bits) << 16)
    }

    fn check<D>(decode: D, weights: &[u8], n_in: usize, n_out: usize, rows: usize)
    where
        D: Fn(u16) -> f32,
    {
        let x: Vec<f32> = (0..n_in * rows).map(|i| (i as f32 * 0.7).cos()).collect();
        let mut y = vec![f32::NAN; rows * n_out];
        ordered_batch(weights, &x, &mut y, n_in, n_out, rows, 2, 11, &decode);
        for (i, &v) in y.iter().enumerate() {
            let (row, col) = (i / n_out, i % n_out);
            if !(2..11).contains(&col) {
                assert!(v.is_nan());
                continue;
            }
            let mut sum = 0f32;
            for k in 0..n_in {
                let pos = (col * n_in + k) * 2;
                let weight = decode(u16::from_le_bytes([weights[pos], weights[pos + 1]]));
                sum = x[row * n_in + k].mul_add(weight, sum);
            }
            assert!((v - sum).abs() < 1e-6);
        }
    }

    #[test]
    fn input_order_survives_partial_token_tiles_and_worker_boundaries() {
        let (width, rows, columns) = (37, 17, 13);
        let w: Vec<_> = (0..width * columns)
            .flat_map(|i| crate::ops::f32_to_bf16((i as f32 * 0.19).sin()).to_le_bytes())
            .collect();
        check(bf16, &w, width, columns, rows);
    }

    #[test]
    fn the_f16_decoder_keeps_the_same_input_order() {
        let (width, rows, columns) = (37, 17, 13);
        let w: Vec<_> = (0..width * columns)
            .flat_map(|i| crate::ops::f32_to_f16((i as f32 * 0.19).sin()).to_le_bytes())
            .collect();
        check(crate::ops::f16_to_f32, &w, width, columns, rows);
    }

    #[cfg(target_arch = "x86_64")]
    fn assert_wrapper_bit_exact(
        label: &str,
        decode: fn(u16) -> f32,
        bf16: bool,
        n_in: usize,
        n_out: usize,
        tokens: usize,
    ) {
        let weights: Vec<u8> = (0..n_in * n_out)
            .flat_map(|i| {
                let v = (i as f32 * 0.137).sin() * 2.0;
                if bf16 {
                    crate::ops::f32_to_bf16(v).to_le_bytes()
                } else {
                    crate::ops::f32_to_f16(v).to_le_bytes()
                }
            })
            .collect();
        let input: Vec<f32> = (0..tokens * n_in)
            .map(|i| (i as f32 * 0.071).cos())
            .collect();
        let (start, end) = (2usize.min(n_out), (n_out - 1).max(1));
        let mut want = vec![f32::NAN; tokens * n_out];
        let mut got = vec![f32::NAN; tokens * n_out];
        ordered_batch(
            &weights, &input, &mut want, n_in, n_out, tokens, start, end, decode,
        );
        if bf16 {
            ordered_batch_bf16(&weights, &input, &mut got, n_in, n_out, tokens, start, end);
        } else {
            ordered_batch_f16(&weights, &input, &mut got, n_in, n_out, tokens, start, end);
        }
        for (i, (a, b)) in want.iter().zip(got.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "[{label}] index {i}: scalar {a} vs simd {b}"
            );
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn avx512_ordered_bf16_is_bit_exact_with_scalar() {
        if !(crate::ops::has_avx512_fma() && crate::ops::has_avx512bw()) {
            return;
        }
        let decode = |bits| f32::from_bits(u32::from(bits) << 16);
        for &(n_in, n_out, tokens) in &[
            (1, 1, 1),
            (16, 16, 2),
            (17, 13, 17),
            (37, 13, 31),
            (64, 20, 16),
        ] {
            assert_wrapper_bit_exact("bf16", decode, true, n_in, n_out, tokens);
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn avx512_ordered_f16_is_bit_exact_with_scalar() {
        if !crate::ops::has_avx512_fma() {
            return;
        }
        for &(n_in, n_out, tokens) in &[
            (1, 1, 1),
            (16, 16, 2),
            (17, 13, 17),
            (37, 13, 31),
            (64, 20, 16),
        ] {
            assert_wrapper_bit_exact("f16", crate::ops::f16_to_f32, false, n_in, n_out, tokens);
        }
    }

    /// Perf probe (explicit run): ordered scalar vs ordered AVX-512 vs the
    /// default AVX-512 tiled kernel on VoxCPM2 projection shapes.
    #[cfg(target_arch = "x86_64")]
    #[test]
    #[ignore]
    fn ordered_avx512_perf_probe() {
        use crate::ops::kernel::bf16::avx512::matmul_bf16_vs_f32_avx512_tiled;
        if !(crate::ops::has_avx512_fma() && crate::ops::has_avx512bw()) {
            return;
        }
        let shapes = [
            ("voxcpm2-lm-up", 2048usize, 6144usize, 64usize),
            ("voxcpm2-local-up", 1024, 4096, 64),
            ("voxcpm2-local-tokens16", 1024, 4096, 16),
        ];
        for (name, n_in, n_out, tokens) in shapes {
            let weights: Vec<u8> = (0..n_in * n_out)
                .flat_map(|i| crate::ops::f32_to_bf16((i as f32 * 0.01).sin()).to_le_bytes())
                .collect();
            let input: Vec<f32> = (0..tokens * n_in)
                .map(|i| (i as f32 * 0.03).cos())
                .collect();
            let mut out_scalar = vec![0.0f32; tokens * n_out];
            let mut out_ordered = vec![0.0f32; tokens * n_out];
            let mut out_tiled = vec![0.0f32; tokens * n_out];

            let t0 = std::time::Instant::now();
            ordered_batch(
                &weights,
                &input,
                &mut out_scalar,
                n_in,
                n_out,
                tokens,
                0,
                n_out,
                |bits| f32::from_bits(u32::from(bits) << 16),
            );
            let scalar_ms = t0.elapsed().as_secs_f64() * 1000.0;

            let repeats = 5usize;
            let t1 = std::time::Instant::now();
            for _ in 0..repeats {
                ordered_batch_bf16(
                    &weights,
                    &input,
                    &mut out_ordered,
                    n_in,
                    n_out,
                    tokens,
                    0,
                    n_out,
                );
            }
            let ordered_ms = t1.elapsed().as_secs_f64() * 1000.0 / repeats as f64;

            let t2 = std::time::Instant::now();
            for _ in 0..repeats {
                unsafe {
                    matmul_bf16_vs_f32_avx512_tiled(
                        &weights,
                        &input,
                        &mut out_tiled,
                        n_in,
                        n_out,
                        tokens,
                        0,
                        n_out,
                    );
                }
            }
            let tiled_ms = t2.elapsed().as_secs_f64() * 1000.0 / repeats as f64;

            let max_diff_vs_tiled = out_ordered
                .iter()
                .zip(out_tiled.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            for (i, (a, b)) in out_scalar.iter().zip(out_ordered.iter()).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "index {i}: {a} vs {b}");
            }
            eprintln!(
                "{name} ({n_in}x{n_out}, {tokens} tok): ordered-scalar {scalar_ms:.2} ms, ordered-avx512 {ordered_ms:.3} ms, default-tiled {tiled_ms:.3} ms, ordered/tiled {:.2}x, max|ordered-tiled| {max_diff_vs_tiled:.3e}",
                ordered_ms / tiled_ms
            );
        }
    }
}
