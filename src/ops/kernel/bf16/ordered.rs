/// Accumulate in input order. Each lane represents a different token, so
/// splitting work across output rows never changes a dot's reduction tree.
/// The ordered mode uses FMA on SIMD-capable hosts. If the batched kernel
/// is unavailable (including scalar mode), dispatch keeps the native dot's
/// reduction and can round differently.
/// Packing twelve token rows lets six neighboring outputs reuse each load.
#[allow(clippy::too_many_arguments)]
pub(super) fn ordered_batch(
    weights: &[u8],
    input: &[f32],
    output: &mut [f32],
    n_in: usize,
    n_out: usize,
    tokens: usize,
    start: usize,
    end: usize,
) {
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
                    let weight = f32::from_bits(u32::from(b) << 16);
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
    use crate::ops::kernel::bf16::{ActivationMode, BF16Kernel};
    use crate::ops::kernel::Kernel;

    #[test]
    fn input_order_survives_partial_token_tiles_and_worker_boundaries() {
        let (width, rows, columns) = (37, 17, 13);
        let w: Vec<_> = (0..width * columns)
            .flat_map(|i| crate::ops::f32_to_bf16((i as f32 * 0.19).sin()).to_le_bytes())
            .collect();
        let x: Vec<_> = (0..width * rows).map(|i| (i as f32 * 0.7).cos()).collect();
        let mut y = vec![f32::NAN; rows * columns];
        ordered_batch(&w, &x, &mut y, width, columns, rows, 2, 11);
        for (i, &v) in y.iter().enumerate() {
            let (row, col) = (i / columns, i % columns);
            if !(2..11).contains(&col) {
                assert!(v.is_nan());
                continue;
            }
            let mut expected = 0f32;
            for k in 0..width {
                let pos = (col * width + k) * 2;
                let weight = crate::ops::bf16_to_f32(u16::from_le_bytes([w[pos], w[pos + 1]]));
                expected = x[row * width + k].mul_add(weight, expected);
            }
            assert!((v - expected).abs() < 1e-6);
        }
    }

    #[test]
    fn ordering_is_opt_in_and_does_not_override_input_rounding() {
        let data = [0; 64];
        let mut kernel = BF16Kernel::new(&data);
        assert_eq!(kernel.activation, ActivationMode::F32);
        kernel.prefer_ordered_batches();
        assert_eq!(kernel.activation, ActivationMode::OrderedF32);
        assert!(!kernel.rounds_bf16_input());
        for mut other in [
            BF16Kernel::with_rounded_input(&data),
            BF16Kernel::with_bf16_input(&data),
        ] {
            other.prefer_ordered_batches();
            assert!(other.rounds_bf16_input());
        }
    }
}
