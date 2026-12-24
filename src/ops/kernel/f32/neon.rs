//! F32×F32 NEON (aarch64) matmul kernel.
//!
//! Mirrors `bf16/neon.rs` minus the BF16→F32 unpack step. 4-wide FMA
//! per inner iteration, hsum via `vaddvq_f32` at row end.
//!
//! The scalar reference is checked on aarch64: the CI's aarch64 job runs
//! this module's tests on the emulator (`scripts/ci-aarch64-suite.sh`), so
//! the comparison against `super::scalar` happens on every push.

#![cfg(all(target_arch = "aarch64", target_endian = "little"))]

#[target_feature(enable = "neon")]
pub unsafe fn matmul_f32_vs_f32_neon(
    weight: &[u8],
    input: &[f32],
    output: &mut [f32],
    n_in: usize,
    row_start: usize,
    row_end: usize,
) {
    use std::arch::aarch64::*;

    let weight_ptr = weight.as_ptr();
    let input_ptr = input.as_ptr();
    let output_ptr = output.as_mut_ptr();

    for (output_index, row) in (row_start..row_end).enumerate() {
        let row_off = row * n_in;
        let mut total = 0.0f32;
        let mut index = 0;

        // Keep the scalar left-to-right accumulation contract.  A vector
        // accumulator changes the rounding order enough to cross BF16
        // boundaries in the autoregressive depth decoder.
        while index + 4 <= n_in {
            let product = vmulq_f32(
                vld1q_f32(weight_ptr.add((row_off + index) * 4) as *const f32),
                vld1q_f32(input_ptr.add(index)),
            );
            total += vget_lane_f32(vget_low_f32(product), 0);
            total += vget_lane_f32(vget_low_f32(product), 1);
            total += vget_lane_f32(vget_high_f32(product), 0);
            total += vget_lane_f32(vget_high_f32(product), 1);
            index += 4;
        }
        while index < n_in {
            let w = weight_ptr
                .add((row_off + index) * 4)
                .cast::<f32>()
                .read_unaligned();
            total += w * *input_ptr.add(index);
            index += 1;
        }
        *output_ptr.add(output_index) = total;
    }
}

/// Row-partitioned, token-tiled batched F32×F32 matmul (aarch64 NEON).
///
/// Two levels of blocking:
///
/// * the **2D tiles** (row tile × token tile) keep the weight panel and the
///   input panel resident in L2 instead of re-streaming the whole weight
///   matrix once per token (the x86 `avx2_matmul_packed_tiled!` structure);
/// * inside a token tile the **weight vector is loaded once per four
///   tokens** and reused by four accumulator sets, so the weight traffic is
///   divided by four (the BF16 NEON structure).
///
/// The arithmetic per row is the per-token kernel's: the four products of a
/// 4-wide block are added to a *scalar* accumulator in lane order, so the
/// values are bit-identical to the per-token loop — only the loop order
/// changes.  A vector accumulator would reassociate the sum and cross the
/// BF16 boundaries of the autoregressive depth decoder (see the comment in
/// [`matmul_f32_vs_f32_neon`]).
///
/// Only the `[row_start, row_end)` output rows are computed and written:
/// the shared dispatcher (`src/ops/kernel/mod.rs`) hands each pool worker a
/// disjoint row range over a full-size output buffer, and a kernel that
/// writes outside its range races with the worker that owns those rows
/// (docs/develop/PARALLEL_MATMUL_SAFETY.md §4).
#[target_feature(enable = "neon")]
pub unsafe fn matmul_f32_vs_f32_neon_tiled(
    weight: &[u8],
    input: &[f32],
    output: &mut [f32],
    n_in: usize,
    n_out: usize,
    n_tokens: usize,
    row_start: usize,
    row_end: usize,
) {
    use std::arch::aarch64::*;

    const ROW_TILE: usize = 32;
    const TOKEN_TILE: usize = 32;
    const TOKEN_GROUP: usize = 4;

    debug_assert_eq!(weight.len(), n_in * n_out * 4);
    debug_assert_eq!(input.len(), n_tokens * n_in);
    debug_assert_eq!(output.len(), n_tokens * n_out);
    debug_assert!(row_start <= row_end && row_end <= n_out);

    let weight_ptr = weight.as_ptr();
    let input_ptr = input.as_ptr();
    let output_ptr = output.as_mut_ptr();

    let mut row_tile = row_start;
    while row_tile < row_end {
        let row_stop = (row_tile + ROW_TILE).min(row_end);
        let mut token_tile = 0usize;
        while token_tile < n_tokens {
            let token_stop = (token_tile + TOKEN_TILE).min(n_tokens);
            for row in row_tile..row_stop {
                let row_off = row * n_in;
                let mut token_group = token_tile;
                while token_group < token_stop {
                    let group_len = (token_stop - token_group).min(TOKEN_GROUP);
                    let mut totals = [0.0f32; TOKEN_GROUP];
                    let mut index = 0usize;

                    while index + 4 <= n_in {
                        // One weight load, four tokens.
                        let w = vld1q_f32(weight_ptr.add((row_off + index) * 4) as *const f32);
                        for token in 0..group_len {
                            let x = vld1q_f32(input_ptr.add((token_group + token) * n_in + index));
                            let product = vmulq_f32(w, x);
                            totals[token] += vget_lane_f32(vget_low_f32(product), 0);
                            totals[token] += vget_lane_f32(vget_low_f32(product), 1);
                            totals[token] += vget_lane_f32(vget_high_f32(product), 0);
                            totals[token] += vget_lane_f32(vget_high_f32(product), 1);
                        }
                        index += 4;
                    }
                    // The scalar tail: the same order as the per-token kernel.
                    while index < n_in {
                        let w = weight_ptr
                            .add((row_off + index) * 4)
                            .cast::<f32>()
                            .read_unaligned();
                        for token in 0..group_len {
                            totals[token] +=
                                w * *input_ptr.add((token_group + token) * n_in + index);
                        }
                        index += 1;
                    }

                    for token in 0..group_len {
                        *output_ptr.add((token_group + token) * n_out + row) = totals[token];
                    }
                    token_group += group_len;
                }
            }
            token_tile = token_stop;
        }
        row_tile = row_stop;
    }
}

#[cfg(test)]
mod tests {
    use super::{matmul_f32_vs_f32_neon, matmul_f32_vs_f32_neon_tiled};
    use crate::ops::kernel::f32::scalar::forward_f32_rows;

    fn f32_bytes(values: &[f32]) -> Vec<u8> {
        values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect()
    }

    #[test]
    fn neon_matches_scalar_with_tail() {
        let n_in = 13;
        let n_out = 3;
        let weight: Vec<f32> = (0..n_in * n_out)
            .map(|i| ((i % 17) as f32 - 8.0) * 0.125)
            .collect();
        let weight_bytes = f32_bytes(&weight);
        let input: Vec<f32> = (0..n_in).map(|i| ((i % 7) as f32 - 3.0) * 0.25).collect();
        let mut actual = vec![0.0; n_out];
        let mut expected = vec![0.0; n_out];

        unsafe {
            matmul_f32_vs_f32_neon(&weight_bytes, &input, &mut actual, n_in, 0, n_out);
        }
        forward_f32_rows(&weight_bytes, &input, &mut expected, n_in, n_out, 0, 1);

        for (a, e) in actual.into_iter().zip(expected) {
            assert!((a - e).abs() < 1e-5, "{a} != {e}");
        }
    }

    /// The token-tiled batched kernel must be bit-identical to the per-token
    /// loop: same per-(row, token) dot, same reduction order, only the loop
    /// nesting changes.  The shapes cross the 32-row and 32-token tile
    /// boundaries, the four-token group boundaries and the 4-wide tail.
    #[test]
    fn neon_tiled_matches_per_token_loop_bits() {
        for &(n_tokens, n_in, n_out) in &[
            (2usize, 13usize, 3usize),
            (3, 13, 3),
            (4, 13, 3),
            (5, 13, 3),
            (7, 8, 3),
            (9, 4, 1),
            (33, 200, 70),
            (64, 12, 40),
        ] {
            let weight: Vec<f32> = (0..n_in * n_out)
                .map(|i| (((i * 17 + 11) % 101) as f32 - 50.0) * 0.013)
                .collect();
            let weight_bytes = f32_bytes(&weight);
            let input: Vec<f32> = (0..n_tokens * n_in)
                .map(|i| (((i * 29 + 7) % 73) as f32 - 36.0) * 0.017)
                .collect();
            let mut actual = vec![0.0f32; n_tokens * n_out];
            let mut expected = vec![0.0f32; n_tokens * n_out];

            unsafe {
                matmul_f32_vs_f32_neon_tiled(
                    &weight_bytes,
                    &input,
                    &mut actual,
                    n_in,
                    n_out,
                    n_tokens,
                    0,
                    n_out,
                );
                for token in 0..n_tokens {
                    matmul_f32_vs_f32_neon(
                        &weight_bytes,
                        &input[token * n_in..(token + 1) * n_in],
                        &mut expected[token * n_out..(token + 1) * n_out],
                        n_in,
                        0,
                        n_out,
                    );
                }
            }

            for (index, (a, e)) in actual.iter().zip(expected.iter()).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    e.to_bits(),
                    "n_tokens={n_tokens} n_in={n_in} n_out={n_out} element {index}: {a} != {e}"
                );
            }
        }
    }

    /// The row partition: a worker that owns `[row_start, row_end)` writes
    /// exactly those rows and leaves the others untouched (the shared
    /// dispatcher hands every worker a disjoint range).
    #[test]
    fn neon_tiled_writes_only_its_row_range() {
        let n_tokens = 6usize;
        let n_in = 12usize;
        let n_out = 9usize;
        let weight: Vec<f32> = (0..n_in * n_out)
            .map(|i| (((i * 17 + 11) % 101) as f32 - 50.0) * 0.013)
            .collect();
        let weight_bytes = f32_bytes(&weight);
        let input: Vec<f32> = (0..n_tokens * n_in)
            .map(|i| (((i * 29 + 7) % 73) as f32 - 36.0) * 0.017)
            .collect();
        let mut full = vec![0.0f32; n_tokens * n_out];
        let mut part = vec![f32::NAN; n_tokens * n_out];

        unsafe {
            matmul_f32_vs_f32_neon_tiled(
                &weight_bytes,
                &input,
                &mut full,
                n_in,
                n_out,
                n_tokens,
                0,
                n_out,
            );
            matmul_f32_vs_f32_neon_tiled(
                &weight_bytes,
                &input,
                &mut part,
                n_in,
                n_out,
                n_tokens,
                2,
                5,
            );
        }

        for token in 0..n_tokens {
            for row in 0..n_out {
                let value = part[token * n_out + row];
                if (2..5).contains(&row) {
                    assert_eq!(
                        value.to_bits(),
                        full[token * n_out + row].to_bits(),
                        "token={token} row={row}"
                    );
                } else {
                    assert!(value.is_nan(), "token={token} row={row} was written");
                }
            }
        }
    }

    #[test]
    fn neon_matches_scalar_wide() {
        for &n_in in &[32usize, 40, 1152, 2048, 6144] {
            let n_out = 3;
            let weight: Vec<f32> = (0..n_in * n_out)
                .map(|i| (((i * 17 + 11) % 101) as f32 - 50.0) * 0.013)
                .collect();
            let weight_bytes = f32_bytes(&weight);
            let input: Vec<f32> = (0..n_in)
                .map(|i| (((i * 29 + 7) % 73) as f32 - 36.0) * 0.017)
                .collect();
            let mut actual = vec![0.0f32; n_out];
            let mut expected = vec![0.0f32; n_out];
            unsafe {
                matmul_f32_vs_f32_neon(&weight_bytes, &input, &mut actual, n_in, 0, n_out);
            }
            forward_f32_rows(&weight_bytes, &input, &mut expected, n_in, n_out, 0, 1);
            for (a, e) in actual.into_iter().zip(expected) {
                assert_eq!(a.to_bits(), e.to_bits(), "n_in={n_in}: {a} != {e}");
            }
        }
    }
}

/// The kernel microbenchmark harness: `cargo test --lib
/// ops::kernel::f32::neon::microbench -- --ignored --nocapture`.
#[cfg(test)]
mod microbench {
    use super::{matmul_f32_vs_f32_neon, matmul_f32_vs_f32_neon_tiled};
    use std::time::Instant;

    /// One-off kernel microbenchmark (32 tokens x 2048 x 2048), the same
    /// shape as the BF16 NEON measurement in TODO-019.
    #[test]
    #[ignore = "microbenchmark"]
    fn bench_tiled_vs_per_token() {
        let (n_tokens, n_in, n_out) = (32usize, 2048usize, 2048usize);
        let weight: Vec<f32> = (0..n_in * n_out)
            .map(|i| (((i * 17 + 11) % 101) as f32 - 50.0) * 0.0001)
            .collect();
        let weight_bytes: Vec<u8> = weight
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        let input: Vec<f32> = (0..n_tokens * n_in)
            .map(|i| (((i * 29 + 7) % 73) as f32 - 36.0) * 0.001)
            .collect();
        let mut output = vec![0.0f32; n_tokens * n_out];

        let mut per_token = Vec::new();
        let mut tiled = Vec::new();
        for _ in 0..10 {
            let start = Instant::now();
            unsafe {
                for token in 0..n_tokens {
                    matmul_f32_vs_f32_neon(
                        &weight_bytes,
                        &input[token * n_in..(token + 1) * n_in],
                        &mut output[token * n_out..(token + 1) * n_out],
                        n_in,
                        0,
                        n_out,
                    );
                }
            }
            per_token.push(start.elapsed().as_secs_f64());
            let start = Instant::now();
            unsafe {
                matmul_f32_vs_f32_neon_tiled(
                    &weight_bytes,
                    &input,
                    &mut output,
                    n_in,
                    n_out,
                    n_tokens,
                    0,
                    n_out,
                );
            }
            tiled.push(start.elapsed().as_secs_f64());
        }
        per_token.sort_by(|a, b| a.partial_cmp(b).unwrap());
        tiled.sort_by(|a, b| a.partial_cmp(b).unwrap());
        println!(
            "per-token {:.4}s, tiled {:.4}s, speedup {:.2}x",
            per_token[5],
            tiled[5],
            per_token[5] / tiled[5]
        );
    }
}
