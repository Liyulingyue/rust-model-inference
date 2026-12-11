//! Host transpose for the device weight layout.

use crate::core::thread_pool::ComputePool;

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
/// The pool is the one the inference task already runs on, so the transpose
/// uses the same `--threads` budget as the rest of the task and does not
/// add threads of its own. A task without a pool, and a task that reaches
/// this from inside a job of that very pool -- the dispatch lock is not
/// reentrant -- take the serial path.
///
/// Only the two element widths the device float kernels read are
/// supported; anything else is left untouched.
pub(crate) fn transpose_matrix(
    packed: &mut [u8],
    weight: &[u8],
    n_in: usize,
    n_out: usize,
    elem_bytes: usize,
    pool: Option<&ComputePool>,
) {
    match elem_bytes {
        2 => transpose_matrix_impl::<2>(packed, weight, n_in, n_out, pool),
        4 => transpose_matrix_impl::<4>(packed, weight, n_in, n_out, pool),
        _ => {}
    }
}

fn transpose_matrix_impl<const E: usize>(
    packed: &mut [u8],
    weight: &[u8],
    n_in: usize,
    n_out: usize,
    pool: Option<&ComputePool>,
) {
    if n_in == 0 || n_out == 0 {
        return;
    }
    assert!(
        packed.len() >= n_in * n_out * E,
        "transpose destination is smaller than the matrix"
    );
    // Each worker owns the destination rows of one column block, which is
    // one contiguous run of the transposed layout.
    let blocks = n_in.div_ceil(COL_BLOCK);
    let chunk = COL_BLOCK * n_out * E;
    match pool {
        Some(pool) if pool.n_threads() > 1 && !pool.is_dispatching_here() => {
            let base = packed.as_mut_ptr();
            pool.compute(|ith, nth| {
                let start = blocks * ith / nth;
                let end = blocks * (ith + 1) / nth;
                for index in start..end {
                    let k0 = index * COL_BLOCK;
                    let cols = (n_in - k0).min(COL_BLOCK);
                    // SAFETY: this worker owns the destination rows of the
                    // column blocks in [start, end). The blocks are disjoint
                    // runs of the destination and no other worker writes
                    // them, so the derived slices never overlap.
                    let dst = unsafe {
                        std::slice::from_raw_parts_mut(base.add(index * chunk), cols * n_out * E)
                    };
                    transpose_block::<E>(dst, weight, n_in, n_out, k0, cols);
                }
            });
        }
        _ => {
            for index in 0..blocks {
                let k0 = index * COL_BLOCK;
                let cols = (n_in - k0).min(COL_BLOCK);
                let offset = index * chunk;
                transpose_block::<E>(
                    &mut packed[offset..offset + cols * n_out * E],
                    weight,
                    n_in,
                    n_out,
                    k0,
                    cols,
                );
            }
        }
    }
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
        transpose_matrix(&mut packed, &source, n_in, n_out, elem_bytes, None);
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

    /// The pooled path has to produce the same layout as the serial one.
    #[test]
    fn pooled_transpose_matches_the_serial_one() {
        let (n_in, n_out, elem_bytes) = (260usize, 70usize, 2usize);
        let elements = n_in * n_out;
        let source: Vec<u8> = (0..elements * elem_bytes)
            .map(|v| (v % 251) as u8)
            .collect();
        let mut serial = vec![0u8; elements * elem_bytes];
        transpose_matrix(&mut serial, &source, n_in, n_out, elem_bytes, None);
        let pool = ComputePool::new(4);
        let mut pooled = vec![0u8; elements * elem_bytes];
        transpose_matrix(&mut pooled, &source, n_in, n_out, elem_bytes, Some(&pool));
        assert_eq!(pooled, serial);
    }

    /// A transpose that runs inside a job of the same pool must not
    /// dispatch into it again: the dispatch lock is not reentrant.
    #[test]
    fn transpose_inside_a_pool_job_takes_the_serial_path() {
        let (n_in, n_out, elem_bytes) = (64usize, 32usize, 4usize);
        let elements = n_in * n_out;
        let source: Vec<u8> = (0..elements * elem_bytes)
            .map(|v| (v % 251) as u8)
            .collect();
        let mut packed = vec![0u8; elements * elem_bytes];
        let pool = ComputePool::new(4);
        let base = packed.as_mut_ptr();
        pool.compute(|_, _| {
            assert!(pool.is_dispatching_here());
            // SAFETY: the job owns the destination until the dispatch ends.
            let dst = unsafe { std::slice::from_raw_parts_mut(base, elements * elem_bytes) };
            transpose_matrix(dst, &source, n_in, n_out, elem_bytes, Some(&pool));
        });
        for k in 0..n_in {
            for r in 0..n_out {
                let from = (r * n_in + k) * elem_bytes;
                let to = (k * n_out + r) * elem_bytes;
                assert_eq!(
                    &packed[to..to + elem_bytes],
                    &source[from..from + elem_bytes]
                );
            }
        }
    }
}
