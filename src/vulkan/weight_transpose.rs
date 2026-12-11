//! Host transpose for the device weight layout.

use rayon::prelude::*;

/// Output rows per tile.
const ROW_BLOCK: usize = 32;
/// Input columns per tile.
const COL_BLOCK: usize = 128;

/// Transpose a row-major `[n_out][n_in]` matrix of `elem_bytes`-wide
/// elements into the `[n_in][n_out]` layout the tiled float kernel reads.
///
/// The tiled kernel walks the reduction axis with unit stride, so the
/// device copy of a BF16/F32 weight is stored transposed. The scalar
/// element-at-a-time transpose this replaces stores every element on its
/// own, which costs one cache miss per element and ends up slower than the
/// PCIe upload it feeds. This version gathers whole tiles first and
/// scatters them back in contiguous runs, and splits the input columns
/// across the worker pool.
///
/// Only the two element widths the device float kernels read are
/// supported; anything else is left untouched.
pub(crate) fn transpose_matrix(
    packed: &mut [u8],
    weight: &[u8],
    n_in: usize,
    n_out: usize,
    elem_bytes: usize,
) {
    match elem_bytes {
        2 => transpose_matrix_impl::<2>(packed, weight, n_in, n_out),
        4 => transpose_matrix_impl::<4>(packed, weight, n_in, n_out),
        _ => {}
    }
}

fn transpose_matrix_impl<const E: usize>(
    packed: &mut [u8],
    weight: &[u8],
    n_in: usize,
    n_out: usize,
) {
    if n_in == 0 || n_out == 0 {
        return;
    }
    // Each worker owns the destination rows of one column block, which is
    // one contiguous run of the transposed layout.
    let chunk = COL_BLOCK * n_out * E;
    packed
        .par_chunks_mut(chunk)
        .enumerate()
        .for_each(|(index, dst)| {
            let k0 = index * COL_BLOCK;
            let cols = (n_in - k0).min(COL_BLOCK);
            transpose_block::<E>(dst, weight, n_in, n_out, k0, cols);
        });
}

/// Transpose the columns `[k0, k0 + cols)` of the source into `dst`.
///
/// `dst` holds the destination rows of those columns: the transposed
/// layout stores the output row `r` of column `k` at `k * n_out + r`, so
/// the block is `cols` rows of `n_out` elements each.
fn transpose_block<const E: usize>(
    dst: &mut [u8],
    weight: &[u8],
    n_in: usize,
    n_out: usize,
    k0: usize,
    cols: usize,
) {
    let group: usize = 8 / E;
    let mut tile = vec![0u8; ROW_BLOCK * cols * E];
    let mut rb = 0;
    while rb < n_out {
        let rows = (n_out - rb).min(ROW_BLOCK);
        // Gather: one contiguous run of the source per output row.
        for r in 0..rows {
            let source = (rb + r) * n_in + k0;
            let target = r * cols;
            tile[target * E..(target + cols) * E]
                .copy_from_slice(&weight[source * E..(source + cols) * E]);
        }
        // Scatter: one contiguous run of the destination per input column.
        // The elements of a run come from one tile row each, so they are
        // packed into a single store instead of one store per element.
        for k in 0..cols {
            let destination = (k * n_out + rb) * E;
            let mut r = 0;
            while r + group <= rows {
                let mut word = [0u8; 8];
                for g in 0..group {
                    let source = (r + g) * cols + k;
                    word[g * E..(g + 1) * E].copy_from_slice(&tile[source * E..(source + 1) * E]);
                }
                dst[destination + r * E..destination + (r + group) * E]
                    .copy_from_slice(&word[..group * E]);
                r += group;
            }
            while r < rows {
                let source = r * cols + k;
                dst[destination + r * E..destination + (r + 1) * E]
                    .copy_from_slice(&tile[source * E..(source + 1) * E]);
                r += 1;
            }
        }
        rb += ROW_BLOCK;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check(n_in: usize, n_out: usize, elem_bytes: usize) {
        let elements = n_in * n_out;
        let source: Vec<u8> = (0..elements * elem_bytes)
            .map(|v| (v % 251) as u8)
            .collect();
        let mut packed = vec![0u8; elements * elem_bytes];
        transpose_matrix(&mut packed, &source, n_in, n_out, elem_bytes);
        for k in 0..n_in {
            for r in 0..n_out {
                let from = (r * n_in + k) * elem_bytes;
                let to = (k * n_out + r) * elem_bytes;
                assert_eq!(
                    &packed[to..to + elem_bytes],
                    &source[from..from + elem_bytes],
                    "n_in {n_in} n_out {n_out} elem {elem_bytes} at k {k} r {r}",
                );
            }
        }
    }

    #[test]
    fn transposes_the_expected_layout() {
        check(8, 4, 2);
        check(4, 8, 2);
        check(130, 33, 2);
        check(130, 33, 4);
        check(256, 256, 2);
    }
}
