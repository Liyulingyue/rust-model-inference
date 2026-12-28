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
}
