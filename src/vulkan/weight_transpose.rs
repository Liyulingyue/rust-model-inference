//! Host transpose for the device weight layout.

use crate::core::thread_pool::ComputePool;

/// Output rows per tile.
const ROW_BLOCK: usize = 32;
/// Input columns per tile.
const COL_BLOCK: usize = 128;

/// Transpose a row-major `[n_out][n_in]` matrix of `elem_bytes`-wide
/// elements into the `[n_in][n_out]` layout the tiled float kernel reads.
/// Other element widths are left untouched.
///
/// The tiled kernel walks the reduction axis with unit stride, so the
/// device copy of a BF16/F32 weight is stored transposed. A transpose that
/// stores every element on its own costs one cache miss per element and
/// ends up slower than the PCIe upload it feeds. This version gathers
/// whole tiles first and scatters them back in contiguous runs, and splits
/// the input columns across the worker pool.
///
/// A column block reads every source row once, so the source pages are
/// touched once per column block. Consecutive blocks cover the same pages
/// of a row, so the file cache absorbs the repeats. The band variant that
/// read the source once for the whole matrix was measured slower on every
/// shape that fits in the page cache, which is where the device weights
/// live.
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
    let size = n_in
        .checked_mul(n_out)
        .and_then(|n| n.checked_mul(E))
        .expect("transpose dimensions overflow");
    assert!(
        packed.len() >= size && weight.len() >= size,
        "short transpose buffer"
    );
    // Each worker owns the destination rows of one column block, which is
    // one contiguous run of the transposed layout.
    let blocks = n_in.div_ceil(COL_BLOCK);
    let chunk = COL_BLOCK
        .checked_mul(n_out)
        .and_then(|n| n.checked_mul(E))
        .expect("transpose dimensions overflow");
    match pool {
        Some(pool) if pool.n_threads() > 1 && !pool.is_dispatching_here() => {
            let base = packed.as_mut_ptr();
            pool.compute(|ith, nth| {
                let start = blocks * ith / nth;
                let end = blocks * (ith + 1) / nth;
                // The tile is reused across the blocks of this worker.
                let mut tile = vec![0u8; ROW_BLOCK * COL_BLOCK * E];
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
                    transpose_block::<E>(dst, weight, n_in, n_out, k0, cols, &mut tile);
                }
            });
        }
        _ => {
            let mut tile = vec![0u8; ROW_BLOCK * COL_BLOCK * E];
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
                    &mut tile,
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
    tile: &mut [u8],
) {
    // Elements of one store: the destination run of a column is contiguous
    // in the output rows, so a run is written in one go instead of one
    // store per element. The width has to stay a compile time constant:
    // a runtime width turns the packed store into a call per run and
    // costs about four times the throughput.
    let group: usize = 8 / E;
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

    #[test]
    fn pooled_unaligned_transpose_preserves_edges() {
        let pool = ComputePool::new(4);
        // Tile boundary, block boundary, both kinds of edge, and more
        // workers than blocks. An unaligned subslice is legal for either
        // element size.
        for (n_in, n_out) in [(1, 129), (7, 64), (129, 65), (256, 256), (1032, 259)] {
            for e in [2, 4] {
                let n = n_in * n_out * e;
                let src: Vec<u8> = (0..n + 1).map(|v| (v % 251) as u8).collect();
                let mut dst = vec![0xaa; n + 4];
                transpose_matrix(&mut dst[3..], &src[1..], n_in, n_out, e, Some(&pool));
                for r in 0..n_out {
                    for k in 0..n_in {
                        let start = 1 + (r * n_in + k) * e;
                        let out = 3 + (k * n_out + r) * e;
                        assert_eq!(&dst[out..out + e], &src[start..start + e]);
                    }
                }
                assert_eq!(&dst[..3], &[0xaa; 3]);
                assert_eq!(dst[n + 3], 0xaa);
            }
        }
    }

    #[test]
    #[should_panic(expected = "short transpose buffer")]
    fn transpose_checks_source_bounds_before_loading_tiles() {
        transpose_matrix(&mut [0; 128], &[0; 127], 8, 8, 2, None);
    }

    /// The dispatch lock is not reentrant. Invoke the pooled path from each
    /// worker with its own destination to exercise the serial fallback.
    #[test]
    fn transpose_inside_a_pool_job_takes_the_serial_path() {
        let (n_in, n_out, elem_bytes) = (128, 256, 4);
        let elements = n_in * n_out;
        let source: Vec<u8> = (0..elements * elem_bytes)
            .map(|v| (v % 251) as u8)
            .collect();
        let mut expected = vec![0u8; source.len()];
        transpose_matrix(&mut expected, &source, n_in, n_out, elem_bytes, None);
        let pool = ComputePool::new(4);
        pool.compute(|_, _| {
            assert!(pool.is_dispatching_here());
            let mut packed = vec![0u8; source.len()];
            transpose_matrix(&mut packed, &source, n_in, n_out, elem_bytes, Some(&pool));
            assert_eq!(packed, expected);
        });
    }

    /// A tile boundary and a column block boundary in the same matrix: the
    /// gather and the scatter have to agree on where the runs end.
    #[test]
    fn transposes_across_tile_and_column_block_boundaries() {
        for (n_in, n_out) in [(129, 129), (257, 300), (512, 129)] {
            for e in [2, 4] {
                check(n_in, n_out, e);
            }
        }
    }
}
