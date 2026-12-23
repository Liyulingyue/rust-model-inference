//! Host transpose for the device weight layout.

use crate::core::thread_pool::ComputePool;

/// Copy a row-major `[n_out][n_in]` matrix of two- or four-byte elements
/// into the `[n_in][n_out]` layout the tiled float kernels consume.
/// Other element widths are left untouched.
pub(crate) fn transpose_matrix(
    packed: &mut [u8],
    weight: &[u8],
    n_in: usize,
    n_out: usize,
    elem_bytes: usize,
    pool: Option<&ComputePool>,
) {
    match elem_bytes {
        2 => transpose::<2>(packed, weight, n_in, n_out, pool),
        4 => transpose::<4>(packed, weight, n_in, n_out, pool),
        _ => {}
    }
}

// Give each worker consecutive source rows. All columns of a band are
// consumed before moving on, so a mapped matrix much larger than the file
// cache doesn't require a separate pass over its pages per column group.
const ROWS: usize = 128;
const COLS: usize = 8;
const TILE: usize = 4;

fn transpose<const E: usize>(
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
    let src = weight.as_ptr().cast::<[u8; E]>();
    let dst = packed.as_mut_ptr().cast::<[u8; E]>();
    let bands = n_out.div_ceil(ROWS);
    let work = |ith: usize, nth: usize| {
        let (whole, extra) = (bands / nth, bands % nth);
        let start = whole * ith + ith.min(extra);
        let count = whole + usize::from(ith < extra);
        for band in start..start + count {
            let first = band * ROWS;
            let end = (first + ROWS).min(n_out);
            for group in (0..n_in).step_by(COLS) {
                let right = (group + COLS).min(n_in);
                for r in (first..end).step_by(TILE) {
                    for c in (group..right).step_by(TILE) {
                        // SAFETY: both slices cover the whole matrix. Every
                        // worker owns [first, end) in each destination row.
                        // Arrays of bytes have alignment one, even when the
                        // source starts at an odd offset in a mapped file.
                        unsafe {
                            let x = src.add(r * n_in + c);
                            let y = dst.add(c * n_out + r);
                            if end - r >= TILE && right - c >= TILE {
                                let tile: [[[u8; E]; TILE]; TILE] = std::array::from_fn(|i| {
                                    x.add(i * n_in).cast::<[[u8; E]; TILE]>().read()
                                });
                                for j in 0..TILE {
                                    let row = std::array::from_fn(|i| tile[i][j]);
                                    y.add(j * n_out).cast::<[[u8; E]; TILE]>().write(row);
                                }
                            } else {
                                for i in 0..(end - r).min(TILE) {
                                    for j in 0..(right - c).min(TILE) {
                                        y.add(j * n_out + i).write(x.add(i * n_in + j).read());
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    };
    // The inference pool's dispatch lock is not reentrant.
    match pool {
        Some(p) if p.n_threads() > 1 && bands > 1 && !p.is_dispatching_here() => p.compute(work),
        _ => work(0, 1),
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
        // Band boundary, full tiles, both kinds of edge, and more workers
        // than bands. An unaligned subslice is legal for either element size.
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
}
