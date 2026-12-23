//! Signal front-end and shared math for VoxLock, matching `export_onnx.py`.
//!
//! Layout convention throughout: `(..., channel, frame)` with the frame axis
//! last, matching ONNX `(B, C, K)` tensors. Every matrix product uses
//! `crate::ops::dot_f32`.

use super::{CONTEXT_FRAMES, HEADS, HEAD_DIM, NBAND, N_FFT, N_FREQ};
use crate::ops::dot_f32;
use rayon::prelude::*;

/// Matrix multiply `x (rows, k)` by transposed weights `wt (k, cols)`.
///
/// VoxLock applies the same projection to every frame of a band and every
/// band of a frame.  Keeping the weights in `(input, output)` layout lets the
/// inner loop load one contiguous output vector and reuse it across several
/// token rows, which is the difference between a streaming GEMV and a tiled
/// GEMM.  The scalar fallback is also the reference used by the tests.
pub(super) fn matmul_nt_into(
    x: &[f32],
    rows: usize,
    k: usize,
    wt: &[f32],
    cols: usize,
    out: &mut [f32],
) {
    debug_assert_eq!(x.len(), rows * k);
    debug_assert_eq!(wt.len(), k * cols);
    debug_assert_eq!(out.len(), rows * cols);
    if rows == 0 || cols == 0 {
        return;
    }
    let work = rows.saturating_mul(cols).saturating_mul(k);
    let row_chunk = if rows >= 32 && work >= 16_000_000 {
        16
    } else {
        rows
    };
    if row_chunk < rows {
        out.par_chunks_mut(row_chunk * cols)
            .zip(x.par_chunks(row_chunk * k))
            .for_each_init(Vec::new, |scratch, (out_chunk, x_chunk)| {
                let chunk_rows = out_chunk.len() / cols;
                matmul_nt_rows_range_scratch(
                    x_chunk, chunk_rows, k, wt, cols, 0, cols, out_chunk, scratch,
                );
            });
    } else {
        matmul_nt_rows(x, rows, k, wt, cols, out);
    }
}

#[cfg(test)]
pub(super) fn matmul_nt(x: &[f32], rows: usize, k: usize, wt: &[f32], cols: usize) -> Vec<f32> {
    let mut out = vec![0.0; rows * cols];
    matmul_nt_into(x, rows, k, wt, cols, &mut out);
    out
}

pub(super) fn matmul_nt_into_seq(
    x: &[f32],
    rows: usize,
    k: usize,
    wt: &[f32],
    cols: usize,
    out: &mut [f32],
) {
    debug_assert_eq!(x.len(), rows * k);
    debug_assert_eq!(wt.len(), k * cols);
    debug_assert_eq!(out.len(), rows * cols);
    if rows == 0 || cols == 0 {
        return;
    }
    matmul_nt_into_seq_scratch(x, rows, k, wt, cols, out, &mut Vec::new());
}

pub(super) fn matmul_nt_into_seq_scratch(
    x: &[f32],
    rows: usize,
    k: usize,
    wt: &[f32],
    cols: usize,
    out: &mut [f32],
    scratch: &mut Vec<f32>,
) {
    debug_assert_eq!(x.len(), rows * k);
    debug_assert_eq!(wt.len(), k * cols);
    debug_assert_eq!(out.len(), rows * cols);
    if rows == 0 || cols == 0 {
        return;
    }
    matmul_nt_rows_range_scratch(x, rows, k, wt, cols, 0, cols, out, scratch);
}

/// Matrix multiply with a column-major `(cols, rows)` output.
///
/// The recurrent LSTM steps have a small token count and a wide output
/// matrix.  Splitting output columns across workers keeps each worker's
/// weight panel disjoint, while splitting rows would make every worker read
/// the entire recurrent matrix on every step.
#[cfg(test)]
pub(super) fn matmul_nt_colmajor_into(
    x: &[f32],
    rows: usize,
    k: usize,
    wt: &[f32],
    cols: usize,
    out: &mut [f32],
) {
    debug_assert_eq!(x.len(), rows * k);
    debug_assert_eq!(wt.len(), k * cols);
    debug_assert_eq!(out.len(), cols * rows);
    if rows == 0 || cols == 0 {
        return;
    }
    let col_chunk = if cols >= 256 && rows * cols * k >= 2_000_000 {
        64
    } else {
        cols
    };
    if col_chunk < cols {
        out.par_chunks_mut(col_chunk * rows)
            .enumerate()
            .for_each(|(chunk, out_chunk)| {
                let col_start = chunk * col_chunk;
                let chunk_cols = out_chunk.len() / rows;
                matmul_nt_cols(x, rows, k, wt, cols, col_start, chunk_cols, out_chunk);
            });
    } else {
        matmul_nt_cols(x, rows, k, wt, cols, 0, cols, out);
    }
}

#[cfg(test)]
pub(super) fn matmul_nt_colmajor(
    x: &[f32],
    rows: usize,
    k: usize,
    wt: &[f32],
    cols: usize,
) -> Vec<f32> {
    let mut out = vec![0.0; cols * rows];
    matmul_nt_colmajor_into(x, rows, k, wt, cols, &mut out);
    out
}

fn matmul_nt_rows(x: &[f32], rows: usize, k: usize, wt: &[f32], cols: usize, out: &mut [f32]) {
    matmul_nt_rows_range(x, rows, k, wt, cols, 0, cols, out);
}

pub(super) fn matmul_nt_rows_range(
    x: &[f32],
    rows: usize,
    k: usize,
    wt: &[f32],
    cols: usize,
    col_start: usize,
    chunk_cols: usize,
    out: &mut [f32],
) {
    matmul_nt_rows_range_scratch(
        x,
        rows,
        k,
        wt,
        cols,
        col_start,
        chunk_cols,
        out,
        &mut Vec::new(),
    );
}

#[allow(clippy::too_many_arguments)]
fn matmul_nt_rows_range_scratch(
    x: &[f32],
    rows: usize,
    k: usize,
    wt: &[f32],
    cols: usize,
    col_start: usize,
    chunk_cols: usize,
    out: &mut [f32],
    scratch: &mut Vec<f32>,
) {
    debug_assert_eq!(x.len(), rows * k);
    debug_assert_eq!(wt.len(), k * cols);
    debug_assert_eq!(out.len(), rows * chunk_cols);
    #[cfg(not(target_arch = "aarch64"))]
    let _ = scratch;
    #[cfg(target_arch = "aarch64")]
    {
        if crate::ops::has_neon() {
            let len = k * rows;
            if scratch.len() < len {
                scratch.resize(len, 0.0);
            }
            let x_transposed = &mut scratch[..len];
            for row in 0..rows {
                for kk in 0..k {
                    x_transposed[kk * rows + row] = x[row * k + kk];
                }
            }
            // SAFETY: the slice lengths were checked by the caller and NEON
            // availability was checked at runtime.
            unsafe {
                matmul_nt_rows_neon(x_transposed, rows, k, wt, cols, col_start, chunk_cols, out);
            }
            return;
        }
    }
    for row in 0..rows {
        let out_row = &mut out[row * chunk_cols..(row + 1) * chunk_cols];
        out_row.fill(0.0);
        for kk in 0..k {
            let xv = x[row * k + kk];
            let w_row = &wt[kk * cols + col_start..kk * cols + col_start + chunk_cols];
            for (value, &weight) in out_row.iter_mut().zip(w_row) {
                *value += xv * weight;
            }
        }
    }
}

pub(super) fn matmul_nt_cols(
    x: &[f32],
    rows: usize,
    k: usize,
    wt: &[f32],
    cols: usize,
    col_start: usize,
    chunk_cols: usize,
    out: &mut [f32],
) {
    #[cfg(target_arch = "aarch64")]
    {
        if crate::ops::has_neon() {
            // SAFETY: the caller checked the slice lengths and NEON
            // availability.
            unsafe {
                matmul_nt_cols_neon(x, rows, k, wt, cols, col_start, chunk_cols, out);
            }
            return;
        }
    }
    for col in 0..chunk_cols {
        let out_col = &mut out[col * rows..(col + 1) * rows];
        out_col.fill(0.0);
        for kk in 0..k {
            let w = wt[kk * cols + col_start + col];
            for row in 0..rows {
                out_col[row] += x[row * k + kk] * w;
            }
        }
    }
}

const PACKED_PANEL: usize = 12;
/// Keep the transposed activation tile inside a performance core's L1D while
/// a panel loop reuses it across output columns.
const GEMM_ROW_BYTES: usize = 96 * 1024;

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub(super) unsafe fn transpose_rows_4x4(
    source: *const f32,
    row_stride: usize,
    destination: *mut f32,
    destination_stride: usize,
    rows: usize,
    cols: usize,
) {
    use std::arch::aarch64::*;

    let mut row = 0usize;
    while row + 4 <= rows {
        let mut col = 0usize;
        while col + 4 <= cols {
            let block = source.add(row * row_stride + col);
            let r0 = vld1q_f32(block);
            let r1 = vld1q_f32(block.add(row_stride));
            let r2 = vld1q_f32(block.add(2 * row_stride));
            let r3 = vld1q_f32(block.add(3 * row_stride));
            let t0 = vtrn1q_f32(r0, r1);
            let t1 = vtrn2q_f32(r0, r1);
            let t2 = vtrn1q_f32(r2, r3);
            let t3 = vtrn2q_f32(r2, r3);
            let c0 = vcombine_f32(vget_low_f32(t0), vget_low_f32(t2));
            let c1 = vcombine_f32(vget_low_f32(t1), vget_low_f32(t3));
            let c2 = vcombine_f32(vget_high_f32(t0), vget_high_f32(t2));
            let c3 = vcombine_f32(vget_high_f32(t1), vget_high_f32(t3));
            let destination = destination.add(col * destination_stride + row);
            vst1q_f32(destination, c0);
            vst1q_f32(destination.add(destination_stride), c1);
            vst1q_f32(destination.add(2 * destination_stride), c2);
            vst1q_f32(destination.add(3 * destination_stride), c3);
            col += 4;
        }
        while col < cols {
            for offset in 0..4 {
                *destination.add(col * destination_stride + row + offset) =
                    *source.add((row + offset) * row_stride + col);
            }
            col += 1;
        }
        row += 4;
    }
    while row < rows {
        for col in 0..cols {
            *destination.add(col * destination_stride + row) = *source.add(row * row_stride + col);
        }
        row += 1;
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn transpose_add_rows_4x4(
    projected: *const f32,
    projected_stride: usize,
    residual: *const f32,
    destination: *mut f32,
    frame_stride: usize,
    bias: *const f32,
    rows: usize,
    cols: usize,
) {
    use std::arch::aarch64::*;

    let mut row = 0usize;
    while row + 4 <= rows {
        let mut col = 0usize;
        while col + 4 <= cols {
            let block = projected.add(row * projected_stride + col);
            let r0 = vld1q_f32(block);
            let r1 = vld1q_f32(block.add(projected_stride));
            let r2 = vld1q_f32(block.add(2 * projected_stride));
            let r3 = vld1q_f32(block.add(3 * projected_stride));
            let t0 = vtrn1q_f32(r0, r1);
            let t1 = vtrn2q_f32(r0, r1);
            let t2 = vtrn1q_f32(r2, r3);
            let t3 = vtrn2q_f32(r2, r3);
            let c0 = vcombine_f32(vget_low_f32(t0), vget_low_f32(t2));
            let c1 = vcombine_f32(vget_low_f32(t1), vget_low_f32(t3));
            let c2 = vcombine_f32(vget_high_f32(t0), vget_high_f32(t2));
            let c3 = vcombine_f32(vget_high_f32(t1), vget_high_f32(t3));
            for (offset, projected) in [(0usize, c0), (1, c1), (2, c2), (3, c3)] {
                let channel = col + offset;
                let index = channel * frame_stride + row;
                let residual = vld1q_f32(residual.add(index));
                let bias = if bias.is_null() {
                    vdupq_n_f32(0.0)
                } else {
                    vdupq_n_f32(*bias.add(channel))
                };
                vst1q_f32(
                    destination.add(index),
                    vaddq_f32(vaddq_f32(residual, projected), bias),
                );
            }
            col += 4;
        }
        while col < cols {
            for offset in 0..4 {
                let current_row = row + offset;
                let index = col * frame_stride + current_row;
                let bias = if bias.is_null() { 0.0 } else { *bias.add(col) };
                *destination.add(index) = *residual.add(index)
                    + *projected.add(current_row * projected_stride + col)
                    + bias;
            }
            col += 1;
        }
        row += 4;
    }
    while row < rows {
        for col in 0..cols {
            let index = col * frame_stride + row;
            let bias = if bias.is_null() { 0.0 } else { *bias.add(col) };
            *destination.add(index) =
                *residual.add(index) + *projected.add(row * projected_stride + col) + bias;
        }
        row += 1;
    }
}

/// Repack `(k, cols)` transposed weights into 12-column panels whose `k`
/// dimension is contiguous.  A panel stays in L1 while it is reused across
/// every row block, instead of streaming the full matrix once per row block.
pub(super) fn pack_col_panels(wt: &[f32], k: usize, cols: usize) -> Vec<f32> {
    debug_assert_eq!(wt.len(), k * cols);
    let mut packed = Vec::with_capacity(wt.len());
    for col in (0..cols).step_by(PACKED_PANEL) {
        let width = (cols - col).min(PACKED_PANEL);
        for row in 0..k {
            let start = row * cols + col;
            packed.extend_from_slice(&wt[start..start + width]);
        }
    }
    debug_assert_eq!(packed.len(), wt.len());
    packed
}

#[cfg(target_arch = "aarch64")]
pub(super) fn matmul_nt_packed_padded_into_seq(
    x_transposed: &[f32],
    rows_pad: usize,
    k: usize,
    packed: &[f32],
    cols: usize,
    out: &mut [f32],
) {
    matmul_nt_packed_padded_into_seq_out(x_transposed, rows_pad, k, packed, cols, out, rows_pad);
}

#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
pub(super) fn matmul_nt_packed_padded_into_seq_out(
    x_transposed: &[f32],
    rows_pad: usize,
    k: usize,
    packed: &[f32],
    cols: usize,
    out: &mut [f32],
    out_rows: usize,
) {
    debug_assert_eq!(rows_pad % 4, 0);
    debug_assert!(out_rows <= rows_pad);
    debug_assert_eq!(x_transposed.len(), k * rows_pad);
    debug_assert_eq!(packed.len(), k * cols);
    debug_assert_eq!(out.len(), out_rows * cols);
    if rows_pad == 0 || cols == 0 {
        return;
    }
    let output = out.as_mut_ptr();
    for panel in 0..cols.div_ceil(PACKED_PANEL) {
        // SAFETY: the sequential panels own disjoint output columns and the
        // caller supplied slices with the checked dimensions.
        unsafe {
            matmul_nt_packed_panel(
                x_transposed,
                rows_pad,
                out_rows,
                k,
                packed,
                cols,
                panel,
                output,
            );
        }
    }
}

#[cfg(target_arch = "aarch64")]
pub(super) fn matmul_nt_packed_rows_into(
    x: &[f32],
    rows: usize,
    k: usize,
    packed: &[f32],
    cols: usize,
    out: &mut [f32],
) {
    debug_assert_eq!(x.len(), rows * k);
    debug_assert_eq!(packed.len(), k * cols);
    debug_assert_eq!(out.len(), rows * cols);
    if rows == 0 || cols == 0 {
        return;
    }
    let target_rows = (GEMM_ROW_BYTES / (k * std::mem::size_of::<f32>())).max(12);
    let chunk_rows = target_rows.div_ceil(12) * 12;
    out.par_chunks_mut(chunk_rows * cols)
        .zip(x.par_chunks(chunk_rows * k))
        .for_each_init(Vec::new, |transposed, (out_chunk, x_chunk)| {
            let rows = x_chunk.len() / k;
            let rows_pad = rows.div_ceil(12) * 12;
            transposed.resize(k * rows_pad, 0.0);
            // SAFETY: the destination covers `k * rows_pad` elements and the
            // caller selected the aarch64 NEON path.
            unsafe {
                transpose_rows_4x4(
                    x_chunk.as_ptr(),
                    k,
                    transposed.as_mut_ptr(),
                    rows_pad,
                    rows,
                    k,
                );
            }
            for channel in 0..k {
                transposed[channel * rows_pad + rows..(channel + 1) * rows_pad].fill(0.0);
            }
            matmul_nt_packed_padded_into_seq_out(
                transposed, rows_pad, k, packed, cols, out_chunk, rows,
            );
        });
}

pub(super) fn matmul_nt_packed_rows_seq(
    x: &[f32],
    rows: usize,
    k: usize,
    wt: &[f32],
    packed: &[f32],
    cols: usize,
    out: &mut [f32],
) {
    #[cfg(target_arch = "aarch64")]
    if crate::ops::has_neon() {
        let target_rows = (GEMM_ROW_BYTES / (k * std::mem::size_of::<f32>())).max(12);
        let chunk_rows = (target_rows / 12 * 12).max(12);
        let mut transposed = Vec::new();
        for start in (0..rows).step_by(chunk_rows) {
            let chunk = (rows - start).min(chunk_rows);
            let rows_pad = (chunk + 3) & !3;
            transposed.resize(k * rows_pad, 0.0);
            // SAFETY: the destination covers `k * rows_pad` elements and NEON
            // availability was checked by the caller.
            unsafe {
                transpose_rows_4x4(
                    x.as_ptr().add(start * k),
                    k,
                    transposed.as_mut_ptr(),
                    rows_pad,
                    chunk,
                    k,
                );
            }
            for channel in 0..k {
                transposed[channel * rows_pad + chunk..(channel + 1) * rows_pad].fill(0.0);
            }
            matmul_nt_packed_padded_into_seq_out(
                &transposed,
                rows_pad,
                k,
                packed,
                cols,
                &mut out[start * cols..(start + chunk) * cols],
                chunk,
            );
        }
        return;
    }
    let _ = packed;
    matmul_nt_into_seq(x, rows, k, wt, cols, out);
}

#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
unsafe fn matmul_nt_packed_panel(
    x_transposed: &[f32],
    rows: usize,
    out_rows: usize,
    k: usize,
    packed: &[f32],
    cols: usize,
    panel: usize,
    out: *mut f32,
) {
    let col = panel * PACKED_PANEL;
    let width = (cols - col).min(PACKED_PANEL);
    let packed_offset = panel * k * PACKED_PANEL;
    if width == 12 {
        matmul_nt_panel12_neon(
            x_transposed,
            rows,
            out_rows,
            k,
            packed,
            packed_offset,
            cols,
            col,
            out,
        );
    } else if width == 8 {
        matmul_nt_panel8_neon(
            x_transposed,
            rows,
            out_rows,
            k,
            packed,
            packed_offset,
            cols,
            col,
            out,
        );
    } else if width == 4 {
        matmul_nt_panel4_neon(
            x_transposed,
            rows,
            out_rows,
            k,
            packed,
            packed_offset,
            cols,
            col,
            out,
        );
    } else {
        for row in 0..out_rows {
            for j in 0..width {
                let mut sum = 0.0f32;
                for kk in 0..k {
                    sum += x_transposed[kk * rows + row] * packed[packed_offset + kk * width + j];
                }
                *out.add(row * cols + col + j) = sum;
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
unsafe fn matmul_nt_panel12_neon(
    x_transposed: &[f32],
    rows: usize,
    out_rows: usize,
    k: usize,
    packed: &[f32],
    packed_offset: usize,
    cols: usize,
    col: usize,
    out: *mut f32,
) {
    use std::arch::aarch64::*;

    let x_ptr = x_transposed.as_ptr();
    let weight_ptr = packed.as_ptr();
    let mut row = 0usize;
    while row + 8 <= rows {
        let mut a00 = vdupq_n_f32(0.0);
        let mut a01 = vdupq_n_f32(0.0);
        let mut a02 = vdupq_n_f32(0.0);
        let mut a10 = vdupq_n_f32(0.0);
        let mut a11 = vdupq_n_f32(0.0);
        let mut a12 = vdupq_n_f32(0.0);
        let mut a20 = vdupq_n_f32(0.0);
        let mut a21 = vdupq_n_f32(0.0);
        let mut a22 = vdupq_n_f32(0.0);
        let mut a30 = vdupq_n_f32(0.0);
        let mut a31 = vdupq_n_f32(0.0);
        let mut a32 = vdupq_n_f32(0.0);
        let mut a40 = vdupq_n_f32(0.0);
        let mut a41 = vdupq_n_f32(0.0);
        let mut a42 = vdupq_n_f32(0.0);
        let mut a50 = vdupq_n_f32(0.0);
        let mut a51 = vdupq_n_f32(0.0);
        let mut a52 = vdupq_n_f32(0.0);
        let mut a60 = vdupq_n_f32(0.0);
        let mut a61 = vdupq_n_f32(0.0);
        let mut a62 = vdupq_n_f32(0.0);
        let mut a70 = vdupq_n_f32(0.0);
        let mut a71 = vdupq_n_f32(0.0);
        let mut a72 = vdupq_n_f32(0.0);
        for kk in 0..k {
            let weight = weight_ptr.add(packed_offset + kk * PACKED_PANEL);
            let w0 = vld1q_f32(weight);
            let w1 = vld1q_f32(weight.add(4));
            let w2 = vld1q_f32(weight.add(8));
            let x = x_ptr.add(kk * rows + row);
            let x0 = vld1q_f32(x);
            let x1 = vld1q_f32(x.add(4));
            a00 = vfmaq_laneq_f32(a00, w0, x0, 0);
            a01 = vfmaq_laneq_f32(a01, w1, x0, 0);
            a02 = vfmaq_laneq_f32(a02, w2, x0, 0);
            a10 = vfmaq_laneq_f32(a10, w0, x0, 1);
            a11 = vfmaq_laneq_f32(a11, w1, x0, 1);
            a12 = vfmaq_laneq_f32(a12, w2, x0, 1);
            a20 = vfmaq_laneq_f32(a20, w0, x0, 2);
            a21 = vfmaq_laneq_f32(a21, w1, x0, 2);
            a22 = vfmaq_laneq_f32(a22, w2, x0, 2);
            a30 = vfmaq_laneq_f32(a30, w0, x0, 3);
            a31 = vfmaq_laneq_f32(a31, w1, x0, 3);
            a32 = vfmaq_laneq_f32(a32, w2, x0, 3);
            a40 = vfmaq_laneq_f32(a40, w0, x1, 0);
            a41 = vfmaq_laneq_f32(a41, w1, x1, 0);
            a42 = vfmaq_laneq_f32(a42, w2, x1, 0);
            a50 = vfmaq_laneq_f32(a50, w0, x1, 1);
            a51 = vfmaq_laneq_f32(a51, w1, x1, 1);
            a52 = vfmaq_laneq_f32(a52, w2, x1, 1);
            a60 = vfmaq_laneq_f32(a60, w0, x1, 2);
            a61 = vfmaq_laneq_f32(a61, w1, x1, 2);
            a62 = vfmaq_laneq_f32(a62, w2, x1, 2);
            a70 = vfmaq_laneq_f32(a70, w0, x1, 3);
            a71 = vfmaq_laneq_f32(a71, w1, x1, 3);
            a72 = vfmaq_laneq_f32(a72, w2, x1, 3);
        }
        for (r, (v0, v1, v2)) in [
            (a00, a01, a02),
            (a10, a11, a12),
            (a20, a21, a22),
            (a30, a31, a32),
            (a40, a41, a42),
            (a50, a51, a52),
            (a60, a61, a62),
            (a70, a71, a72),
        ]
        .into_iter()
        .enumerate()
        {
            if row + r < out_rows {
                let destination = out.add((row + r) * cols + col);
                vst1q_f32(destination, v0);
                vst1q_f32(destination.add(4), v1);
                vst1q_f32(destination.add(8), v2);
            }
        }
        row += 8;
    }
    while row + 4 <= rows {
        let mut a00 = vdupq_n_f32(0.0);
        let mut a01 = vdupq_n_f32(0.0);
        let mut a02 = vdupq_n_f32(0.0);
        let mut a10 = vdupq_n_f32(0.0);
        let mut a11 = vdupq_n_f32(0.0);
        let mut a12 = vdupq_n_f32(0.0);
        let mut a20 = vdupq_n_f32(0.0);
        let mut a21 = vdupq_n_f32(0.0);
        let mut a22 = vdupq_n_f32(0.0);
        let mut a30 = vdupq_n_f32(0.0);
        let mut a31 = vdupq_n_f32(0.0);
        let mut a32 = vdupq_n_f32(0.0);
        for kk in 0..k {
            let weight = weight_ptr.add(packed_offset + kk * PACKED_PANEL);
            let w0 = vld1q_f32(weight);
            let w1 = vld1q_f32(weight.add(4));
            let w2 = vld1q_f32(weight.add(8));
            let x = x_ptr.add(kk * rows + row);
            let x = vld1q_f32(x);
            a00 = vfmaq_laneq_f32(a00, w0, x, 0);
            a01 = vfmaq_laneq_f32(a01, w1, x, 0);
            a02 = vfmaq_laneq_f32(a02, w2, x, 0);
            a10 = vfmaq_laneq_f32(a10, w0, x, 1);
            a11 = vfmaq_laneq_f32(a11, w1, x, 1);
            a12 = vfmaq_laneq_f32(a12, w2, x, 1);
            a20 = vfmaq_laneq_f32(a20, w0, x, 2);
            a21 = vfmaq_laneq_f32(a21, w1, x, 2);
            a22 = vfmaq_laneq_f32(a22, w2, x, 2);
            a30 = vfmaq_laneq_f32(a30, w0, x, 3);
            a31 = vfmaq_laneq_f32(a31, w1, x, 3);
            a32 = vfmaq_laneq_f32(a32, w2, x, 3);
        }
        for (r, (v0, v1, v2)) in [
            (a00, a01, a02),
            (a10, a11, a12),
            (a20, a21, a22),
            (a30, a31, a32),
        ]
        .into_iter()
        .enumerate()
        {
            if row + r < out_rows {
                let destination = out.add((row + r) * cols + col);
                vst1q_f32(destination, v0);
                vst1q_f32(destination.add(4), v1);
                vst1q_f32(destination.add(8), v2);
            }
        }
        row += 4;
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
unsafe fn matmul_nt_panel8_neon(
    x_transposed: &[f32],
    rows: usize,
    out_rows: usize,
    k: usize,
    packed: &[f32],
    packed_offset: usize,
    cols: usize,
    col: usize,
    out: *mut f32,
) {
    use std::arch::aarch64::*;

    let x_ptr = x_transposed.as_ptr();
    let weight_ptr = packed.as_ptr();
    let mut row = 0usize;
    while row + 8 <= rows {
        let mut a00 = vdupq_n_f32(0.0);
        let mut a01 = vdupq_n_f32(0.0);
        let mut a10 = vdupq_n_f32(0.0);
        let mut a11 = vdupq_n_f32(0.0);
        let mut a20 = vdupq_n_f32(0.0);
        let mut a21 = vdupq_n_f32(0.0);
        let mut a30 = vdupq_n_f32(0.0);
        let mut a31 = vdupq_n_f32(0.0);
        let mut a40 = vdupq_n_f32(0.0);
        let mut a41 = vdupq_n_f32(0.0);
        let mut a50 = vdupq_n_f32(0.0);
        let mut a51 = vdupq_n_f32(0.0);
        let mut a60 = vdupq_n_f32(0.0);
        let mut a61 = vdupq_n_f32(0.0);
        let mut a70 = vdupq_n_f32(0.0);
        let mut a71 = vdupq_n_f32(0.0);
        for kk in 0..k {
            let weight = weight_ptr.add(packed_offset + kk * 8);
            let w0 = vld1q_f32(weight);
            let w1 = vld1q_f32(weight.add(4));
            let x = x_ptr.add(kk * rows + row);
            let x0 = vld1q_f32(x);
            let x1 = vld1q_f32(x.add(4));
            a00 = vfmaq_laneq_f32(a00, w0, x0, 0);
            a01 = vfmaq_laneq_f32(a01, w1, x0, 0);
            a10 = vfmaq_laneq_f32(a10, w0, x0, 1);
            a11 = vfmaq_laneq_f32(a11, w1, x0, 1);
            a20 = vfmaq_laneq_f32(a20, w0, x0, 2);
            a21 = vfmaq_laneq_f32(a21, w1, x0, 2);
            a30 = vfmaq_laneq_f32(a30, w0, x0, 3);
            a31 = vfmaq_laneq_f32(a31, w1, x0, 3);
            a40 = vfmaq_laneq_f32(a40, w0, x1, 0);
            a41 = vfmaq_laneq_f32(a41, w1, x1, 0);
            a50 = vfmaq_laneq_f32(a50, w0, x1, 1);
            a51 = vfmaq_laneq_f32(a51, w1, x1, 1);
            a60 = vfmaq_laneq_f32(a60, w0, x1, 2);
            a61 = vfmaq_laneq_f32(a61, w1, x1, 2);
            a70 = vfmaq_laneq_f32(a70, w0, x1, 3);
            a71 = vfmaq_laneq_f32(a71, w1, x1, 3);
        }
        for (r, (v0, v1)) in [
            (a00, a01),
            (a10, a11),
            (a20, a21),
            (a30, a31),
            (a40, a41),
            (a50, a51),
            (a60, a61),
            (a70, a71),
        ]
        .into_iter()
        .enumerate()
        {
            if row + r < out_rows {
                let destination = out.add((row + r) * cols + col);
                vst1q_f32(destination, v0);
                vst1q_f32(destination.add(4), v1);
            }
        }
        row += 8;
    }
    if row + 4 <= rows {
        let mut a00 = vdupq_n_f32(0.0);
        let mut a01 = vdupq_n_f32(0.0);
        let mut a10 = vdupq_n_f32(0.0);
        let mut a11 = vdupq_n_f32(0.0);
        let mut a20 = vdupq_n_f32(0.0);
        let mut a21 = vdupq_n_f32(0.0);
        let mut a30 = vdupq_n_f32(0.0);
        let mut a31 = vdupq_n_f32(0.0);
        for kk in 0..k {
            let weight = weight_ptr.add(packed_offset + kk * 8);
            let w0 = vld1q_f32(weight);
            let w1 = vld1q_f32(weight.add(4));
            let x = x_ptr.add(kk * rows + row);
            let x = vld1q_f32(x);
            a00 = vfmaq_laneq_f32(a00, w0, x, 0);
            a01 = vfmaq_laneq_f32(a01, w1, x, 0);
            a10 = vfmaq_laneq_f32(a10, w0, x, 1);
            a11 = vfmaq_laneq_f32(a11, w1, x, 1);
            a20 = vfmaq_laneq_f32(a20, w0, x, 2);
            a21 = vfmaq_laneq_f32(a21, w1, x, 2);
            a30 = vfmaq_laneq_f32(a30, w0, x, 3);
            a31 = vfmaq_laneq_f32(a31, w1, x, 3);
        }
        for (r, (v0, v1)) in [(a00, a01), (a10, a11), (a20, a21), (a30, a31)]
            .into_iter()
            .enumerate()
        {
            if row + r < out_rows {
                let destination = out.add((row + r) * cols + col);
                vst1q_f32(destination, v0);
                vst1q_f32(destination.add(4), v1);
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
unsafe fn matmul_nt_panel4_neon(
    x_transposed: &[f32],
    rows: usize,
    out_rows: usize,
    k: usize,
    packed: &[f32],
    packed_offset: usize,
    cols: usize,
    col: usize,
    out: *mut f32,
) {
    use std::arch::aarch64::*;

    let x_ptr = x_transposed.as_ptr();
    let weight_ptr = packed.as_ptr();
    let mut row = 0usize;
    while row + 8 <= rows {
        let mut a0 = vdupq_n_f32(0.0);
        let mut a1 = vdupq_n_f32(0.0);
        let mut a2 = vdupq_n_f32(0.0);
        let mut a3 = vdupq_n_f32(0.0);
        let mut a4 = vdupq_n_f32(0.0);
        let mut a5 = vdupq_n_f32(0.0);
        let mut a6 = vdupq_n_f32(0.0);
        let mut a7 = vdupq_n_f32(0.0);
        for kk in 0..k {
            let weight = vld1q_f32(weight_ptr.add(packed_offset + kk * 4));
            let x = x_ptr.add(kk * rows + row);
            let x0 = vld1q_f32(x);
            let x1 = vld1q_f32(x.add(4));
            a0 = vfmaq_laneq_f32(a0, weight, x0, 0);
            a1 = vfmaq_laneq_f32(a1, weight, x0, 1);
            a2 = vfmaq_laneq_f32(a2, weight, x0, 2);
            a3 = vfmaq_laneq_f32(a3, weight, x0, 3);
            a4 = vfmaq_laneq_f32(a4, weight, x1, 0);
            a5 = vfmaq_laneq_f32(a5, weight, x1, 1);
            a6 = vfmaq_laneq_f32(a6, weight, x1, 2);
            a7 = vfmaq_laneq_f32(a7, weight, x1, 3);
        }
        for (r, value) in [a0, a1, a2, a3, a4, a5, a6, a7].into_iter().enumerate() {
            if row + r < out_rows {
                vst1q_f32(out.add((row + r) * cols + col), value);
            }
        }
        row += 8;
    }
    if row + 4 <= rows {
        let mut a0 = vdupq_n_f32(0.0);
        let mut a1 = vdupq_n_f32(0.0);
        let mut a2 = vdupq_n_f32(0.0);
        let mut a3 = vdupq_n_f32(0.0);
        for kk in 0..k {
            let weight = vld1q_f32(weight_ptr.add(packed_offset + kk * 4));
            let x = vld1q_f32(x_ptr.add(kk * rows + row));
            a0 = vfmaq_laneq_f32(a0, weight, x, 0);
            a1 = vfmaq_laneq_f32(a1, weight, x, 1);
            a2 = vfmaq_laneq_f32(a2, weight, x, 2);
            a3 = vfmaq_laneq_f32(a3, weight, x, 3);
        }
        for (r, value) in [a0, a1, a2, a3].into_iter().enumerate() {
            if row + r < out_rows {
                vst1q_f32(out.add((row + r) * cols + col), value);
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn matmul_nt_cols_neon(
    x: &[f32],
    rows: usize,
    k: usize,
    wt: &[f32],
    cols: usize,
    col_start: usize,
    chunk_cols: usize,
    out: &mut [f32],
) {
    use std::arch::aarch64::*;

    let x_ptr = x.as_ptr();
    let wt_ptr = wt.as_ptr();
    let out_ptr = out.as_mut_ptr();
    let mut row = 0usize;
    while row + 4 <= rows {
        let mut col = 0usize;
        while col + 16 <= chunk_cols {
            let mut a00 = vdupq_n_f32(0.0);
            let mut a01 = vdupq_n_f32(0.0);
            let mut a02 = vdupq_n_f32(0.0);
            let mut a03 = vdupq_n_f32(0.0);
            let mut a10 = vdupq_n_f32(0.0);
            let mut a11 = vdupq_n_f32(0.0);
            let mut a12 = vdupq_n_f32(0.0);
            let mut a13 = vdupq_n_f32(0.0);
            let mut a20 = vdupq_n_f32(0.0);
            let mut a21 = vdupq_n_f32(0.0);
            let mut a22 = vdupq_n_f32(0.0);
            let mut a23 = vdupq_n_f32(0.0);
            let mut a30 = vdupq_n_f32(0.0);
            let mut a31 = vdupq_n_f32(0.0);
            let mut a32 = vdupq_n_f32(0.0);
            let mut a33 = vdupq_n_f32(0.0);
            for kk in 0..k {
                let w_base = wt_ptr.add(kk * cols + col_start + col);
                let w0 = vld1q_f32(w_base);
                let w1 = vld1q_f32(w_base.add(4));
                let w2 = vld1q_f32(w_base.add(8));
                let w3 = vld1q_f32(w_base.add(12));
                let x0 = vdupq_n_f32(*x_ptr.add(row * k + kk));
                let x1 = vdupq_n_f32(*x_ptr.add((row + 1) * k + kk));
                let x2 = vdupq_n_f32(*x_ptr.add((row + 2) * k + kk));
                let x3 = vdupq_n_f32(*x_ptr.add((row + 3) * k + kk));
                a00 = vfmaq_f32(a00, w0, x0);
                a01 = vfmaq_f32(a01, w1, x0);
                a02 = vfmaq_f32(a02, w2, x0);
                a03 = vfmaq_f32(a03, w3, x0);
                a10 = vfmaq_f32(a10, w0, x1);
                a11 = vfmaq_f32(a11, w1, x1);
                a12 = vfmaq_f32(a12, w2, x1);
                a13 = vfmaq_f32(a13, w3, x1);
                a20 = vfmaq_f32(a20, w0, x2);
                a21 = vfmaq_f32(a21, w1, x2);
                a22 = vfmaq_f32(a22, w2, x2);
                a23 = vfmaq_f32(a23, w3, x2);
                a30 = vfmaq_f32(a30, w0, x3);
                a31 = vfmaq_f32(a31, w1, x3);
                a32 = vfmaq_f32(a32, w2, x3);
                a33 = vfmaq_f32(a33, w3, x3);
            }
            let rows4 = [
                [a00, a01, a02, a03],
                [a10, a11, a12, a13],
                [a20, a21, a22, a23],
                [a30, a31, a32, a33],
            ];
            for rr in 0..4 {
                for vector in 0..4 {
                    let mut lanes = [0.0f32; 4];
                    vst1q_f32(lanes.as_mut_ptr(), rows4[rr][vector]);
                    for lane in 0..4 {
                        *out_ptr.add((col + vector * 4 + lane) * rows + row + rr) = lanes[lane];
                    }
                }
            }
            col += 16;
        }
        while col < chunk_cols {
            for rr in 0..4 {
                let mut sum = 0.0f32;
                for kk in 0..k {
                    sum +=
                        *x_ptr.add((row + rr) * k + kk) * *wt_ptr.add(kk * cols + col_start + col);
                }
                *out_ptr.add(col * rows + row + rr) = sum;
            }
            col += 1;
        }
        row += 4;
    }
    while row + 2 <= rows {
        let mut col = 0usize;
        while col + 16 <= chunk_cols {
            let mut a00 = vdupq_n_f32(0.0);
            let mut a01 = vdupq_n_f32(0.0);
            let mut a02 = vdupq_n_f32(0.0);
            let mut a03 = vdupq_n_f32(0.0);
            let mut a10 = vdupq_n_f32(0.0);
            let mut a11 = vdupq_n_f32(0.0);
            let mut a12 = vdupq_n_f32(0.0);
            let mut a13 = vdupq_n_f32(0.0);
            for kk in 0..k {
                let w_base = wt_ptr.add(kk * cols + col_start + col);
                let w0 = vld1q_f32(w_base);
                let w1 = vld1q_f32(w_base.add(4));
                let w2 = vld1q_f32(w_base.add(8));
                let w3 = vld1q_f32(w_base.add(12));
                let x0 = vdupq_n_f32(*x_ptr.add(row * k + kk));
                let x1 = vdupq_n_f32(*x_ptr.add((row + 1) * k + kk));
                a00 = vfmaq_f32(a00, w0, x0);
                a01 = vfmaq_f32(a01, w1, x0);
                a02 = vfmaq_f32(a02, w2, x0);
                a03 = vfmaq_f32(a03, w3, x0);
                a10 = vfmaq_f32(a10, w0, x1);
                a11 = vfmaq_f32(a11, w1, x1);
                a12 = vfmaq_f32(a12, w2, x1);
                a13 = vfmaq_f32(a13, w3, x1);
            }
            let rows2 = [[a00, a01, a02, a03], [a10, a11, a12, a13]];
            for rr in 0..2 {
                for vector in 0..4 {
                    let mut lanes = [0.0f32; 4];
                    vst1q_f32(lanes.as_mut_ptr(), rows2[rr][vector]);
                    for lane in 0..4 {
                        *out_ptr.add((col + vector * 4 + lane) * rows + row + rr) = lanes[lane];
                    }
                }
            }
            col += 16;
        }
        while col < chunk_cols {
            for rr in 0..2 {
                let mut sum = 0.0f32;
                for kk in 0..k {
                    sum +=
                        *x_ptr.add((row + rr) * k + kk) * *wt_ptr.add(kk * cols + col_start + col);
                }
                *out_ptr.add(col * rows + row + rr) = sum;
            }
            col += 1;
        }
        row += 2;
    }
    if row < rows {
        let mut col = 0usize;
        while col + 16 <= chunk_cols {
            let mut a0 = vdupq_n_f32(0.0);
            let mut a1 = vdupq_n_f32(0.0);
            let mut a2 = vdupq_n_f32(0.0);
            let mut a3 = vdupq_n_f32(0.0);
            for kk in 0..k {
                let w_base = wt_ptr.add(kk * cols + col_start + col);
                let x0 = vdupq_n_f32(*x_ptr.add(row * k + kk));
                a0 = vfmaq_f32(a0, vld1q_f32(w_base), x0);
                a1 = vfmaq_f32(a1, vld1q_f32(w_base.add(4)), x0);
                a2 = vfmaq_f32(a2, vld1q_f32(w_base.add(8)), x0);
                a3 = vfmaq_f32(a3, vld1q_f32(w_base.add(12)), x0);
            }
            let rows1 = [a0, a1, a2, a3];
            for vector in 0..4 {
                let mut lanes = [0.0f32; 4];
                vst1q_f32(lanes.as_mut_ptr(), rows1[vector]);
                for lane in 0..4 {
                    *out_ptr.add((col + vector * 4 + lane) * rows + row) = lanes[lane];
                }
            }
            col += 16;
        }
        while col < chunk_cols {
            let mut sum = 0.0f32;
            for kk in 0..k {
                sum += *x_ptr.add(row * k + kk) * *wt_ptr.add(kk * cols + col_start + col);
            }
            *out_ptr.add(col * rows + row) = sum;
            col += 1;
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn matmul_nt_rows_neon(
    x_transposed: &[f32],
    rows: usize,
    k: usize,
    wt: &[f32],
    cols: usize,
    col_start: usize,
    chunk_cols: usize,
    out: &mut [f32],
) {
    use std::arch::aarch64::*;

    let x_ptr = x_transposed.as_ptr();
    let wt_ptr = wt.as_ptr();
    let out_ptr = out.as_mut_ptr();
    let mut row = 0usize;
    while row + 8 <= rows {
        let mut col = 0usize;
        while col + 12 <= chunk_cols {
            let mut a00 = vdupq_n_f32(0.0);
            let mut a01 = vdupq_n_f32(0.0);
            let mut a02 = vdupq_n_f32(0.0);
            let mut a10 = vdupq_n_f32(0.0);
            let mut a11 = vdupq_n_f32(0.0);
            let mut a12 = vdupq_n_f32(0.0);
            let mut a20 = vdupq_n_f32(0.0);
            let mut a21 = vdupq_n_f32(0.0);
            let mut a22 = vdupq_n_f32(0.0);
            let mut a30 = vdupq_n_f32(0.0);
            let mut a31 = vdupq_n_f32(0.0);
            let mut a32 = vdupq_n_f32(0.0);
            let mut a40 = vdupq_n_f32(0.0);
            let mut a41 = vdupq_n_f32(0.0);
            let mut a42 = vdupq_n_f32(0.0);
            let mut a50 = vdupq_n_f32(0.0);
            let mut a51 = vdupq_n_f32(0.0);
            let mut a52 = vdupq_n_f32(0.0);
            let mut a60 = vdupq_n_f32(0.0);
            let mut a61 = vdupq_n_f32(0.0);
            let mut a62 = vdupq_n_f32(0.0);
            let mut a70 = vdupq_n_f32(0.0);
            let mut a71 = vdupq_n_f32(0.0);
            let mut a72 = vdupq_n_f32(0.0);
            for kk in 0..k {
                let w_base = wt_ptr.add(kk * cols + col_start + col);
                let w0 = vld1q_f32(w_base);
                let w1 = vld1q_f32(w_base.add(4));
                let w2 = vld1q_f32(w_base.add(8));
                let x0 = vld1q_f32(x_ptr.add(kk * rows + row));
                let x1 = vld1q_f32(x_ptr.add(kk * rows + row + 4));
                a00 = vfmaq_laneq_f32(a00, w0, x0, 0);
                a01 = vfmaq_laneq_f32(a01, w1, x0, 0);
                a02 = vfmaq_laneq_f32(a02, w2, x0, 0);
                a10 = vfmaq_laneq_f32(a10, w0, x0, 1);
                a11 = vfmaq_laneq_f32(a11, w1, x0, 1);
                a12 = vfmaq_laneq_f32(a12, w2, x0, 1);
                a20 = vfmaq_laneq_f32(a20, w0, x0, 2);
                a21 = vfmaq_laneq_f32(a21, w1, x0, 2);
                a22 = vfmaq_laneq_f32(a22, w2, x0, 2);
                a30 = vfmaq_laneq_f32(a30, w0, x0, 3);
                a31 = vfmaq_laneq_f32(a31, w1, x0, 3);
                a32 = vfmaq_laneq_f32(a32, w2, x0, 3);
                a40 = vfmaq_laneq_f32(a40, w0, x1, 0);
                a41 = vfmaq_laneq_f32(a41, w1, x1, 0);
                a42 = vfmaq_laneq_f32(a42, w2, x1, 0);
                a50 = vfmaq_laneq_f32(a50, w0, x1, 1);
                a51 = vfmaq_laneq_f32(a51, w1, x1, 1);
                a52 = vfmaq_laneq_f32(a52, w2, x1, 1);
                a60 = vfmaq_laneq_f32(a60, w0, x1, 2);
                a61 = vfmaq_laneq_f32(a61, w1, x1, 2);
                a62 = vfmaq_laneq_f32(a62, w2, x1, 2);
                a70 = vfmaq_laneq_f32(a70, w0, x1, 3);
                a71 = vfmaq_laneq_f32(a71, w1, x1, 3);
                a72 = vfmaq_laneq_f32(a72, w2, x1, 3);
            }
            for (r, (v0, v1, v2)) in [
                (a00, a01, a02),
                (a10, a11, a12),
                (a20, a21, a22),
                (a30, a31, a32),
                (a40, a41, a42),
                (a50, a51, a52),
                (a60, a61, a62),
                (a70, a71, a72),
            ]
            .into_iter()
            .enumerate()
            {
                let out_row = out_ptr.add((row + r) * chunk_cols + col);
                vst1q_f32(out_row, v0);
                vst1q_f32(out_row.add(4), v1);
                vst1q_f32(out_row.add(8), v2);
            }
            col += 12;
        }
        while col + 8 <= chunk_cols {
            let mut a00 = vdupq_n_f32(0.0);
            let mut a01 = vdupq_n_f32(0.0);
            let mut a10 = vdupq_n_f32(0.0);
            let mut a11 = vdupq_n_f32(0.0);
            let mut a20 = vdupq_n_f32(0.0);
            let mut a21 = vdupq_n_f32(0.0);
            let mut a30 = vdupq_n_f32(0.0);
            let mut a31 = vdupq_n_f32(0.0);
            let mut a40 = vdupq_n_f32(0.0);
            let mut a41 = vdupq_n_f32(0.0);
            let mut a50 = vdupq_n_f32(0.0);
            let mut a51 = vdupq_n_f32(0.0);
            let mut a60 = vdupq_n_f32(0.0);
            let mut a61 = vdupq_n_f32(0.0);
            let mut a70 = vdupq_n_f32(0.0);
            let mut a71 = vdupq_n_f32(0.0);
            for kk in 0..k {
                let w_base = wt_ptr.add(kk * cols + col_start + col);
                let w0 = vld1q_f32(w_base);
                let w1 = vld1q_f32(w_base.add(4));
                let x0 = vld1q_f32(x_ptr.add(kk * rows + row));
                let x1 = vld1q_f32(x_ptr.add(kk * rows + row + 4));
                a00 = vfmaq_laneq_f32(a00, w0, x0, 0);
                a01 = vfmaq_laneq_f32(a01, w1, x0, 0);
                a10 = vfmaq_laneq_f32(a10, w0, x0, 1);
                a11 = vfmaq_laneq_f32(a11, w1, x0, 1);
                a20 = vfmaq_laneq_f32(a20, w0, x0, 2);
                a21 = vfmaq_laneq_f32(a21, w1, x0, 2);
                a30 = vfmaq_laneq_f32(a30, w0, x0, 3);
                a31 = vfmaq_laneq_f32(a31, w1, x0, 3);
                a40 = vfmaq_laneq_f32(a40, w0, x1, 0);
                a41 = vfmaq_laneq_f32(a41, w1, x1, 0);
                a50 = vfmaq_laneq_f32(a50, w0, x1, 1);
                a51 = vfmaq_laneq_f32(a51, w1, x1, 1);
                a60 = vfmaq_laneq_f32(a60, w0, x1, 2);
                a61 = vfmaq_laneq_f32(a61, w1, x1, 2);
                a70 = vfmaq_laneq_f32(a70, w0, x1, 3);
                a71 = vfmaq_laneq_f32(a71, w1, x1, 3);
            }
            for (r, (v0, v1)) in [
                (a00, a01),
                (a10, a11),
                (a20, a21),
                (a30, a31),
                (a40, a41),
                (a50, a51),
                (a60, a61),
                (a70, a71),
            ]
            .into_iter()
            .enumerate()
            {
                let out_row = out_ptr.add((row + r) * chunk_cols + col);
                vst1q_f32(out_row, v0);
                vst1q_f32(out_row.add(4), v1);
            }
            col += 8;
        }
        if col + 4 <= chunk_cols {
            let mut a0 = vdupq_n_f32(0.0);
            let mut a1 = vdupq_n_f32(0.0);
            let mut a2 = vdupq_n_f32(0.0);
            let mut a3 = vdupq_n_f32(0.0);
            let mut a4 = vdupq_n_f32(0.0);
            let mut a5 = vdupq_n_f32(0.0);
            let mut a6 = vdupq_n_f32(0.0);
            let mut a7 = vdupq_n_f32(0.0);
            for kk in 0..k {
                let w = vld1q_f32(wt_ptr.add(kk * cols + col_start + col));
                let x0 = vld1q_f32(x_ptr.add(kk * rows + row));
                let x1 = vld1q_f32(x_ptr.add(kk * rows + row + 4));
                a0 = vfmaq_laneq_f32(a0, w, x0, 0);
                a1 = vfmaq_laneq_f32(a1, w, x0, 1);
                a2 = vfmaq_laneq_f32(a2, w, x0, 2);
                a3 = vfmaq_laneq_f32(a3, w, x0, 3);
                a4 = vfmaq_laneq_f32(a4, w, x1, 0);
                a5 = vfmaq_laneq_f32(a5, w, x1, 1);
                a6 = vfmaq_laneq_f32(a6, w, x1, 2);
                a7 = vfmaq_laneq_f32(a7, w, x1, 3);
            }
            for (r, value) in [a0, a1, a2, a3, a4, a5, a6, a7].into_iter().enumerate() {
                vst1q_f32(out_ptr.add((row + r) * chunk_cols + col), value);
            }
            col += 4;
        }
        while col < chunk_cols {
            for r in 0..8 {
                let mut sum = 0.0f32;
                for kk in 0..k {
                    sum +=
                        *x_ptr.add(kk * rows + row + r) * *wt_ptr.add(kk * cols + col_start + col);
                }
                *out_ptr.add((row + r) * chunk_cols + col) = sum;
            }
            col += 1;
        }
        row += 8;
    }
    while row + 4 <= rows {
        let mut col = 0usize;
        while col + 16 <= chunk_cols {
            let mut a00 = vdupq_n_f32(0.0);
            let mut a01 = vdupq_n_f32(0.0);
            let mut a02 = vdupq_n_f32(0.0);
            let mut a03 = vdupq_n_f32(0.0);
            let mut a10 = vdupq_n_f32(0.0);
            let mut a11 = vdupq_n_f32(0.0);
            let mut a12 = vdupq_n_f32(0.0);
            let mut a13 = vdupq_n_f32(0.0);
            let mut a20 = vdupq_n_f32(0.0);
            let mut a21 = vdupq_n_f32(0.0);
            let mut a22 = vdupq_n_f32(0.0);
            let mut a23 = vdupq_n_f32(0.0);
            let mut a30 = vdupq_n_f32(0.0);
            let mut a31 = vdupq_n_f32(0.0);
            let mut a32 = vdupq_n_f32(0.0);
            let mut a33 = vdupq_n_f32(0.0);
            for kk in 0..k {
                let w_base = wt_ptr.add(kk * cols + col_start + col);
                let w0 = vld1q_f32(w_base);
                let w1 = vld1q_f32(w_base.add(4));
                let w2 = vld1q_f32(w_base.add(8));
                let w3 = vld1q_f32(w_base.add(12));
                let x = vld1q_f32(x_ptr.add(kk * rows + row));
                a00 = vfmaq_laneq_f32(a00, w0, x, 0);
                a01 = vfmaq_laneq_f32(a01, w1, x, 0);
                a02 = vfmaq_laneq_f32(a02, w2, x, 0);
                a03 = vfmaq_laneq_f32(a03, w3, x, 0);
                a10 = vfmaq_laneq_f32(a10, w0, x, 1);
                a11 = vfmaq_laneq_f32(a11, w1, x, 1);
                a12 = vfmaq_laneq_f32(a12, w2, x, 1);
                a13 = vfmaq_laneq_f32(a13, w3, x, 1);
                a20 = vfmaq_laneq_f32(a20, w0, x, 2);
                a21 = vfmaq_laneq_f32(a21, w1, x, 2);
                a22 = vfmaq_laneq_f32(a22, w2, x, 2);
                a23 = vfmaq_laneq_f32(a23, w3, x, 2);
                a30 = vfmaq_laneq_f32(a30, w0, x, 3);
                a31 = vfmaq_laneq_f32(a31, w1, x, 3);
                a32 = vfmaq_laneq_f32(a32, w2, x, 3);
                a33 = vfmaq_laneq_f32(a33, w3, x, 3);
            }
            let out_row = out_ptr.add(row * chunk_cols + col);
            vst1q_f32(out_row, a00);
            vst1q_f32(out_row.add(4), a01);
            vst1q_f32(out_row.add(8), a02);
            vst1q_f32(out_row.add(12), a03);
            let out_row = out_ptr.add((row + 1) * chunk_cols + col);
            vst1q_f32(out_row, a10);
            vst1q_f32(out_row.add(4), a11);
            vst1q_f32(out_row.add(8), a12);
            vst1q_f32(out_row.add(12), a13);
            let out_row = out_ptr.add((row + 2) * chunk_cols + col);
            vst1q_f32(out_row, a20);
            vst1q_f32(out_row.add(4), a21);
            vst1q_f32(out_row.add(8), a22);
            vst1q_f32(out_row.add(12), a23);
            let out_row = out_ptr.add((row + 3) * chunk_cols + col);
            vst1q_f32(out_row, a30);
            vst1q_f32(out_row.add(4), a31);
            vst1q_f32(out_row.add(8), a32);
            vst1q_f32(out_row.add(12), a33);
            col += 16;
        }
        while col < chunk_cols {
            for rr in 0..4 {
                let mut sum = 0.0f32;
                for kk in 0..k {
                    sum +=
                        *x_ptr.add(kk * rows + row + rr) * *wt_ptr.add(kk * cols + col_start + col);
                }
                *out_ptr.add((row + rr) * chunk_cols + col) = sum;
            }
            col += 1;
        }
        row += 4;
    }
    while row + 2 <= rows {
        let mut col = 0usize;
        while col + 16 <= chunk_cols {
            let mut a00 = vdupq_n_f32(0.0);
            let mut a01 = vdupq_n_f32(0.0);
            let mut a02 = vdupq_n_f32(0.0);
            let mut a03 = vdupq_n_f32(0.0);
            let mut a10 = vdupq_n_f32(0.0);
            let mut a11 = vdupq_n_f32(0.0);
            let mut a12 = vdupq_n_f32(0.0);
            let mut a13 = vdupq_n_f32(0.0);
            for kk in 0..k {
                let w_base = wt_ptr.add(kk * cols + col_start + col);
                let w0 = vld1q_f32(w_base);
                let w1 = vld1q_f32(w_base.add(4));
                let w2 = vld1q_f32(w_base.add(8));
                let w3 = vld1q_f32(w_base.add(12));
                let x0 = vdupq_n_f32(*x_ptr.add(kk * rows + row));
                let x1 = vdupq_n_f32(*x_ptr.add(kk * rows + row + 1));
                a00 = vfmaq_f32(a00, w0, x0);
                a01 = vfmaq_f32(a01, w1, x0);
                a02 = vfmaq_f32(a02, w2, x0);
                a03 = vfmaq_f32(a03, w3, x0);
                a10 = vfmaq_f32(a10, w0, x1);
                a11 = vfmaq_f32(a11, w1, x1);
                a12 = vfmaq_f32(a12, w2, x1);
                a13 = vfmaq_f32(a13, w3, x1);
            }
            let out_row = out_ptr.add(row * chunk_cols + col);
            vst1q_f32(out_row, a00);
            vst1q_f32(out_row.add(4), a01);
            vst1q_f32(out_row.add(8), a02);
            vst1q_f32(out_row.add(12), a03);
            let out_row = out_ptr.add((row + 1) * chunk_cols + col);
            vst1q_f32(out_row, a10);
            vst1q_f32(out_row.add(4), a11);
            vst1q_f32(out_row.add(8), a12);
            vst1q_f32(out_row.add(12), a13);
            col += 16;
        }
        while col < chunk_cols {
            for rr in 0..2 {
                let mut sum = 0.0f32;
                for kk in 0..k {
                    sum +=
                        *x_ptr.add(kk * rows + row + rr) * *wt_ptr.add(kk * cols + col_start + col);
                }
                *out_ptr.add((row + rr) * chunk_cols + col) = sum;
            }
            col += 1;
        }
        row += 2;
    }
    if row < rows {
        let mut col = 0usize;
        while col + 16 <= chunk_cols {
            let mut a0 = vdupq_n_f32(0.0);
            let mut a1 = vdupq_n_f32(0.0);
            let mut a2 = vdupq_n_f32(0.0);
            let mut a3 = vdupq_n_f32(0.0);
            for kk in 0..k {
                let w_base = wt_ptr.add(kk * cols + col_start + col);
                let x0 = vdupq_n_f32(*x_ptr.add(kk * rows + row));
                a0 = vfmaq_f32(a0, vld1q_f32(w_base), x0);
                a1 = vfmaq_f32(a1, vld1q_f32(w_base.add(4)), x0);
                a2 = vfmaq_f32(a2, vld1q_f32(w_base.add(8)), x0);
                a3 = vfmaq_f32(a3, vld1q_f32(w_base.add(12)), x0);
            }
            let out_row = out_ptr.add(row * chunk_cols + col);
            vst1q_f32(out_row, a0);
            vst1q_f32(out_row.add(4), a1);
            vst1q_f32(out_row.add(8), a2);
            vst1q_f32(out_row.add(12), a3);
            col += 16;
        }
        while col < chunk_cols {
            let mut sum = 0.0f32;
            for kk in 0..k {
                sum += *x_ptr.add(kk * rows + row) * *wt_ptr.add(kk * cols + col_start + col);
            }
            *out_ptr.add(row * chunk_cols + col) = sum;
            col += 1;
        }
    }
}

pub(super) static MEL: std::sync::LazyLock<Vec<f32>> = std::sync::LazyLock::new(|| {
    include_bytes!("mel.f32")
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect()
});

fn periodic_hann(n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let angle = (2.0 * std::f64::consts::PI * i as f64 / n as f64) as f32;
            0.5 - 0.5 * angle.cos()
        })
        .collect()
}

pub(super) static HANN: std::sync::LazyLock<Vec<f32>> =
    std::sync::LazyLock::new(|| periodic_hann(N_FFT));
pub(super) static WIN2: std::sync::LazyLock<Vec<f32>> =
    std::sync::LazyLock::new(|| HANN.iter().map(|v| v * v).collect());
pub(super) static FBANK_CR: std::sync::LazyLock<Vec<f32>> = std::sync::LazyLock::new(|| {
    let win = hamming(400);
    dft_basis(400, N_FFT, &win).0
});
pub(super) static FBANK_CI: std::sync::LazyLock<Vec<f32>> = std::sync::LazyLock::new(|| {
    let win = hamming(400);
    dft_basis(400, N_FFT, &win).1
});
pub(super) static FRAME_ISTFT_BR: std::sync::LazyLock<Vec<f32>> =
    std::sync::LazyLock::new(|| istft_basis(false));
pub(super) static FRAME_ISTFT_BI: std::sync::LazyLock<Vec<f32>> =
    std::sync::LazyLock::new(|| istft_basis(true));

pub(super) fn validate_frontend(
    stft_w: &[f32],
    fbank_mel: &[f32],
    tolerance: f32,
) -> Result<(), String> {
    if stft_w.len() != 2 * N_FREQ * N_FFT {
        return Err("VoxLock ONNX stft.w has an unexpected shape".into());
    }
    if fbank_mel.len() != N_FREQ * 80 || MEL.len() != fbank_mel.len() {
        return Err("VoxLock ONNX fbank.mel has an unexpected shape".into());
    }
    let mut max_stft = 0.0f32;
    for bin in 0..N_FREQ {
        for i in 0..N_FFT {
            let angle = (2.0 * std::f64::consts::PI * bin as f64 * i as f64 / N_FFT as f64) as f32;
            let cos = angle.cos() * HANN[i];
            let sin = -angle.sin() * HANN[i];
            max_stft = max_stft.max((stft_w[bin * N_FFT + i] - cos).abs());
            max_stft = max_stft.max((stft_w[(N_FREQ + bin) * N_FFT + i] - sin).abs());
        }
    }
    let max_mel = fbank_mel
        .iter()
        .zip(MEL.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    if max_stft > tolerance || max_mel > tolerance {
        return Err(format!(
            "VoxLock ONNX frontend constants differ: stft={max_stft:.6}, mel={max_mel:.6}, tolerance={tolerance:.6}"
        ));
    }
    Ok(())
}

fn hamming(n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let angle = (2.0 * std::f64::consts::PI * i as f64 / (n - 1) as f64) as f32;
            0.54 - 0.46 * angle.cos()
        })
        .collect()
}

/// `(NF, n_in)` row-major DFT basis with the analysis window applied.
fn dft_basis(n_in: usize, n_fft: usize, window: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let mut cos = vec![0.0; N_FREQ * n_in];
    let mut sin = vec![0.0; N_FREQ * n_in];
    for bin in 0..N_FREQ {
        for i in 0..n_in {
            let angle = (2.0 * std::f64::consts::PI * bin as f64 * i as f64 / n_fft as f64) as f32;
            cos[bin * n_in + i] = angle.cos() * window[i];
            sin[bin * n_in + i] = -angle.sin() * window[i];
        }
    }
    (cos, sin)
}

fn istft_basis(imag: bool) -> Vec<f32> {
    let mut basis = vec![0.0; N_FREQ * N_FFT];
    for bin in 0..N_FREQ {
        let scale = if bin == 0 || bin == N_FREQ - 1 {
            1.0
        } else {
            2.0
        } / N_FFT as f32;
        for i in 0..N_FFT {
            let angle = (2.0 * std::f64::consts::PI * bin as f64 * i as f64 / N_FFT as f64) as f32;
            let value = if imag {
                -angle.sin() * scale * HANN[i]
            } else {
                angle.cos() * scale * HANN[i]
            };
            basis[bin * N_FFT + i] = if imag && (bin == 0 || bin == N_FREQ - 1) {
                0.0
            } else {
                value
            };
        }
    }
    basis
}

pub(super) fn band_widths() -> [usize; NBAND] {
    let mut widths = [0usize; NBAND];
    for item in widths.iter_mut().take(15) {
        *item = 3;
    }
    for item in widths.iter_mut().skip(15).take(10) {
        *item = 6;
    }
    for item in widths.iter_mut().skip(25).take(5) {
        *item = 16;
    }
    widths[30] = 64;
    widths[31] = N_FREQ - widths.iter().sum::<usize>();
    widths
}

/// Equal-width runs of `band_widths()`: `(first_band, count, width, first_bin)`.
pub(super) fn band_groups() -> [(usize, usize, usize, usize); 5] {
    let widths = band_widths();
    let mut groups = [(0usize, 0usize, 0usize, 0usize); 5];
    let mut index = 0;
    let mut bin = 0;
    for group in &mut groups {
        let first = index;
        while index < NBAND && widths[index] == widths[first] {
            index += 1;
        }
        *group = (first, index - first, widths[first], bin);
        bin += (index - first) * widths[first];
    }
    groups
}

pub(super) fn reflect_pad(samples: &[f32], pad: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(samples.len() + 2 * pad);
    for i in (1..=pad).rev() {
        out.push(samples[i]);
    }
    out.extend_from_slice(samples);
    for i in (samples.len() - pad - 1..samples.len() - 1).rev() {
        out.push(samples[i]);
    }
    out
}

/// `ConvSTFT` from `export_onnx.py`: periodic Hann, `(NF, N_FFT)` cosine and
/// minus-sine DFT basis, no centre padding; returns `(NF, frames)`.
pub(super) fn stft(samples: &[f32], hop: usize, window: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let frames = (samples.len() - N_FFT) / hop + 1;
    let mut re = vec![0.0; N_FREQ * frames];
    let mut im = vec![0.0; N_FREQ * frames];
    re.par_chunks_mut(frames)
        .zip(im.par_chunks_mut(frames))
        .enumerate()
        .for_each(|(bin, (re_bin, im_bin))| {
            let mut cos = vec![0.0; N_FFT];
            let mut sin = vec![0.0; N_FFT];
            for i in 0..N_FFT {
                let angle =
                    (2.0 * std::f64::consts::PI * bin as f64 * i as f64 / N_FFT as f64) as f32;
                cos[i] = angle.cos() * window[i];
                sin[i] = -angle.sin() * window[i];
            }
            for t in 0..frames {
                let offset = t * hop;
                re_bin[t] = dot_f32(&samples[offset..offset + N_FFT], &cos, N_FFT);
                im_bin[t] = dot_f32(&samples[offset..offset + N_FFT], &sin, N_FFT);
            }
        });
    (re, im)
}

pub(super) fn frame_istft(
    er: &[f32],
    ei: &[f32],
    br: &[f32],
    bi: &[f32],
    frames: usize,
) -> Vec<f32> {
    let basis_rows = 2 * N_FREQ;
    let mut time_major = vec![0.0; frames * basis_rows];
    for t in 0..frames {
        for bin in 0..N_FREQ {
            time_major[t * basis_rows + bin] = er[bin * frames + t];
            time_major[t * basis_rows + N_FREQ + bin] = ei[bin * frames + t];
        }
    }
    let mut basis = Vec::with_capacity(basis_rows * N_FFT);
    basis.extend_from_slice(br);
    basis.extend_from_slice(bi);
    let mut out = vec![0.0; frames * N_FFT];
    matmul_nt_into(&time_major, frames, basis_rows, &basis, N_FFT, &mut out);
    out
}

/// Kaldi 25/10 ms Hamming fbank (x32768, mean-subtracted, 0.97 pre-emphasis,
/// log mel, per-utterance CMN) matching `KaldiFbank` in `export_onnx.py`.
pub(super) fn kaldi_fbank(samples: &[f32]) -> Result<(Vec<f32>, usize), String> {
    let frames = (samples.len() - 400) / 160 + 1;
    let cr = &FBANK_CR;
    let ci = &FBANK_CI;
    let mut out = vec![0.0; frames * 80];
    out.par_chunks_mut(80)
        .enumerate()
        .for_each(|(t, mel_frame)| {
            let start = t * 160;
            let mut frame = [0.0f32; 400];
            let mut mean = 0.0;
            for i in 0..400 {
                frame[i] = samples[start + i] * 32768.0;
                mean += frame[i];
            }
            mean /= 400.0;
            let mut prev = frame[0] - mean;
            for i in 0..400 {
                let value = (frame[i] - mean) - 0.97 * prev;
                prev = frame[i] - mean;
                frame[i] = value;
            }
            let mut power = [0.0f32; N_FREQ];
            for bin in 0..N_FREQ {
                let mut re = 0.0;
                let mut im = 0.0;
                let row = bin * 400;
                for i in 0..400 {
                    re += frame[i] * cr[row + i];
                    im += frame[i] * ci[row + i];
                }
                power[bin] = re * re + im * im;
            }
            for mel in 0..80 {
                let mut sum = 0.0;
                for bin in 0..N_FREQ {
                    sum += power[bin] * MEL[bin * 80 + mel];
                }
                mel_frame[mel] = sum.max(f32::EPSILON).ln();
            }
        });
    let mut mean = [0.0f32; 80];
    for t in 0..frames {
        for mel in 0..80 {
            mean[mel] += out[t * 80 + mel];
        }
    }
    for value in &mut mean {
        *value /= frames as f32;
    }
    for t in 0..frames {
        for mel in 0..80 {
            out[t * 80 + mel] -= mean[mel];
        }
    }
    Ok((out, frames))
}

/// TFMap.compute with the enrollment spectrum normalized once per call.
/// `mag` is `(NF, K)`, `enroll_n` is `(NF, Fe)`; result is `(NF, K)`.
pub(super) fn tfmap(mag: &[f32], enroll_n: &[f32], frames: usize) -> Vec<f32> {
    tfmap_fast(mag, enroll_n, frames)
}

fn tfmap_fast(mag: &[f32], enroll_n: &[f32], frames: usize) -> Vec<f32> {
    let fe = enroll_n.len() / N_FREQ;
    let mut mix_norm = vec![0.0; frames * N_FREQ];
    for t in 0..frames {
        let norm = (0..N_FREQ)
            .map(|bin| {
                let v = mag[bin * frames + t];
                v * v
            })
            .sum::<f32>()
            .sqrt()
            .max(1e-12);
        for bin in 0..N_FREQ {
            mix_norm[t * N_FREQ + bin] = mag[bin * frames + t] / norm;
        }
    }
    let mut att = vec![0.0; frames * fe];
    matmul_nt_into(&mix_norm, frames, N_FREQ, enroll_n, fe, &mut att);
    for t in 0..frames {
        crate::ops::softmax_approx_inplace(&mut att[t * fe..(t + 1) * fe]);
    }
    let mut enroll_t = vec![0.0; fe * N_FREQ];
    for bin in 0..N_FREQ {
        for e in 0..fe {
            enroll_t[e * N_FREQ + bin] = enroll_n[bin * fe + e];
        }
    }
    let mut tf_time = vec![0.0; frames * N_FREQ];
    matmul_nt_into(&att, frames, fe, &enroll_t, N_FREQ, &mut tf_time);
    let mut tf = vec![0.0; N_FREQ * frames];
    for t in 0..frames {
        for bin in 0..N_FREQ {
            tf[bin * frames + t] = tf_time[t * N_FREQ + bin];
        }
    }
    for t in 0..frames {
        let norm = (0..N_FREQ)
            .map(|bin| tf[bin * frames + t].powi(2))
            .sum::<f32>()
            .sqrt()
            .max(1e-12);
        for bin in 0..N_FREQ {
            tf[bin * frames + t] /= norm;
        }
    }
    let mut out = vec![0.0; N_FREQ * frames];
    for t in 0..frames {
        let scale: f32 = (0..N_FREQ)
            .map(|bin| mag[bin * frames + t] * tf[bin * frames + t])
            .sum();
        for bin in 0..N_FREQ {
            out[bin * frames + t] = scale * tf[bin * frames + t];
        }
    }
    out
}

pub(super) fn softmax(xs: &mut [f32]) {
    let max = xs.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0;
    for x in xs.iter_mut() {
        *x = (*x - max).exp();
        sum += *x;
    }
    for x in xs.iter_mut() {
        *x /= sum;
    }
}

pub(super) fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

pub(super) fn tanh_approx_inplace(values: &mut [f32]) {
    #[cfg(target_arch = "aarch64")]
    {
        if crate::ops::has_neon() {
            // SAFETY: NEON availability was checked and the helper only
            // touches full four-lane blocks plus a scalar tail.
            unsafe { tanh_approx_inplace_neon(values) };
            return;
        }
    }
    for value in values {
        *value = value.tanh();
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub(super) unsafe fn reciprocal_neon(
    x: std::arch::aarch64::float32x4_t,
) -> std::arch::aarch64::float32x4_t {
    use std::arch::aarch64::*;

    let estimate = vrecpeq_f32(x);
    vmulq_f32(estimate, vrecpsq_f32(x, estimate))
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub(super) unsafe fn tanh_approx_neon_clamped(
    x: std::arch::aarch64::float32x4_t,
) -> std::arch::aarch64::float32x4_t {
    use std::arch::aarch64::*;

    let value = vminq_f32(vmaxq_f32(x, vdupq_n_f32(-6.0)), vdupq_n_f32(6.0));
    let square = vmulq_f32(value, value);
    let mut numerator = vdupq_n_f32(1.0);
    numerator = vfmaq_f32(vdupq_n_f32(990.0), numerator, square);
    numerator = vfmaq_f32(vdupq_n_f32(135135.0), numerator, square);
    numerator = vfmaq_f32(vdupq_n_f32(4729725.0), numerator, square);
    numerator = vfmaq_f32(vdupq_n_f32(34459425.0), numerator, square);
    let mut denominator = vdupq_n_f32(45.0);
    denominator = vfmaq_f32(vdupq_n_f32(13860.0), denominator, square);
    denominator = vfmaq_f32(vdupq_n_f32(945945.0), denominator, square);
    denominator = vfmaq_f32(vdupq_n_f32(16216200.0), denominator, square);
    denominator = vfmaq_f32(vdupq_n_f32(34459425.0), denominator, square);
    vmulq_f32(vmulq_f32(value, numerator), reciprocal_neon(denominator))
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub(super) unsafe fn sigmoid_neon_clamped(
    x: std::arch::aarch64::float32x4_t,
) -> std::arch::aarch64::float32x4_t {
    use std::arch::aarch64::*;

    let half = vdupq_n_f32(0.5);
    vfmaq_f32(half, half, tanh_approx_neon_clamped(vmulq_f32(half, x)))
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn tanh_approx_inplace_neon(values: &mut [f32]) {
    use std::arch::aarch64::*;

    let mut index = 0usize;
    while index + 4 <= values.len() {
        let input = vld1q_f32(values.as_ptr().add(index));
        vst1q_f32(
            values.as_mut_ptr().add(index),
            tanh_approx_neon_clamped(input),
        );
        index += 4;
    }
    while index < values.len() {
        values[index] = values[index].tanh();
        index += 1;
    }
}

/// LayerNormalization over the channel axis of `(channels, frames)`.
pub(super) fn channel_layer_norm(
    x: &mut [f32],
    channels: usize,
    frames: usize,
    gamma: &[f32],
    beta: &[f32],
    eps: f32,
) {
    if channels == 0 || frames == 0 {
        return;
    }
    let mut mean = vec![0.0f32; frames];
    for channel in 0..channels {
        let row = &x[channel * frames..(channel + 1) * frames];
        for (sum, value) in mean.iter_mut().zip(row) {
            *sum += *value;
        }
    }
    let inv_channels = 1.0 / channels as f32;
    for value in &mut mean {
        *value *= inv_channels;
    }
    let mut variance = vec![0.0f32; frames];
    for channel in 0..channels {
        let row = &x[channel * frames..(channel + 1) * frames];
        for ((sum, value), mean) in variance.iter_mut().zip(row).zip(&mean) {
            let difference = *value - *mean;
            *sum += difference * difference;
        }
    }
    for value in &mut variance {
        *value = (*value * inv_channels + eps).sqrt().recip();
    }
    for channel in 0..channels {
        let row = &mut x[channel * frames..(channel + 1) * frames];
        let gamma = gamma[channel];
        let beta = beta[channel];
        for ((value, mean), inverse) in row.iter_mut().zip(&mean).zip(&variance) {
            *value = (*value - *mean) * *inverse * gamma + beta;
        }
    }
}

/// `(input, frames) @ (output, input)^T + bias` -> `(output, frames)`.
#[cfg(test)]
pub(super) fn linear_frames(
    x: &[f32],
    input: usize,
    output: usize,
    frames: usize,
    weight: &[f32],
    bias: Option<&[f32]>,
) -> Vec<f32> {
    let mut y = vec![0.0; output * frames];
    for o in 0..output {
        let row = &weight[o * input..(o + 1) * input];
        let bias_value = bias.map_or(0.0, |v| v[o]);
        for t in 0..frames {
            let xrow = &x[t * input..(t + 1) * input];
            y[o * frames + t] = dot_f32(xrow, row, input) + bias_value;
        }
    }
    y
}

/// `(frames, input) @ (input, output) + bias` -> `(output, frames)`.
///
/// This is the channel-major wrapper around the tiled GEMM used by the
/// separator and the band front-end.
pub(super) fn linear_frames_t(
    x: &[f32],
    input: usize,
    output: usize,
    frames: usize,
    wt: &[f32],
    bias: Option<&[f32]>,
) -> Vec<f32> {
    let mut time_major = vec![0.0; frames * output];
    matmul_nt_into(x, frames, input, wt, output, &mut time_major);
    if let Some(bias) = bias {
        for row in time_major.chunks_exact_mut(output) {
            for (value, &b) in row.iter_mut().zip(bias) {
                *value += b;
            }
        }
    }
    transpose2d(&time_major, frames, output)
}

/// Batched channel-major wrapper around [`matmul_nt_into`].
pub(super) fn batched_linear_frames_t(
    x: &[f32],
    bands: usize,
    input: usize,
    output: usize,
    frames: usize,
    wt: &[f32],
    bias: Option<&[f32]>,
) -> Vec<f32> {
    let mut y = vec![0.0; bands * output * frames];
    y.par_chunks_mut(output * frames).enumerate().for_each_init(
        || (Vec::new(), Vec::new()),
        |(time_major_input, time_major), (band, y_band)| {
            time_major_input.resize(frames * input, 0.0);
            time_major.resize(frames * output, 0.0);
            let xb = &x[band * input * frames..(band + 1) * input * frames];
            let wb = &wt[band * input * output..(band + 1) * input * output];
            let bb = bias.map(|v| &v[band * output..(band + 1) * output]);
            for t in 0..frames {
                for c in 0..input {
                    time_major_input[t * input + c] = xb[c * frames + t];
                }
            }
            matmul_nt_into_seq(time_major_input, frames, input, wb, output, time_major);
            if let Some(bias) = bb {
                for row in time_major.chunks_exact_mut(output) {
                    for (value, &b) in row.iter_mut().zip(bias) {
                        *value += b;
                    }
                }
            }
            for t in 0..frames {
                for o in 0..output {
                    y_band[o * frames + t] = time_major[t * output + o];
                }
            }
        },
    );
    y
}

pub(super) fn batched_linear_frames_t_packed(
    x: &[f32],
    bands: usize,
    input: usize,
    output: usize,
    frames: usize,
    wt: &[f32],
    wt_packed: &[f32],
    bias: Option<&[f32]>,
    apply_tanh: bool,
) -> Vec<f32> {
    #[cfg(target_arch = "aarch64")]
    if crate::ops::has_neon() {
        let target_rows = (GEMM_ROW_BYTES / (input * std::mem::size_of::<f32>())).max(12);
        let chunk_rows = target_rows.div_ceil(12) * 12;
        let mut y = vec![0.0; bands * output * frames];
        y.par_chunks_mut(output * frames).enumerate().for_each_init(
            || (Vec::new(), Vec::new()),
            |(time_major_input, time_major), (band, y_band)| {
                let xb = &x[band * input * frames..(band + 1) * input * frames];
                let wb = &wt_packed[band * input * output..(band + 1) * input * output];
                let bb = bias.map(|v| &v[band * output..(band + 1) * output]);
                for start in (0..frames).step_by(chunk_rows) {
                    let rows = (frames - start).min(chunk_rows);
                    let rows_pad = (rows + 3) & !3;
                    time_major_input.resize(input * rows_pad, 0.0);
                    time_major.resize(rows * output, 0.0);
                    for channel in 0..input {
                        let source = &xb[channel * frames + start..channel * frames + start + rows];
                        let destination =
                            &mut time_major_input[channel * rows_pad..channel * rows_pad + rows];
                        destination.copy_from_slice(source);
                        time_major_input[channel * rows_pad + rows..(channel + 1) * rows_pad]
                            .fill(0.0);
                    }
                    matmul_nt_packed_padded_into_seq_out(
                        &time_major_input,
                        rows_pad,
                        input,
                        wb,
                        output,
                        time_major,
                        rows,
                    );
                    if let Some(bias) = bb {
                        for row in time_major.chunks_exact_mut(output) {
                            for (value, &b) in row.iter_mut().zip(bias) {
                                *value += b;
                            }
                        }
                    }
                    if apply_tanh {
                        for row in time_major.chunks_exact_mut(output) {
                            tanh_approx_inplace(row);
                        }
                    }
                    // SAFETY: `time_major` is `rows * output` and `y_band`
                    // covers every output channel across all frames.
                    unsafe {
                        transpose_rows_4x4(
                            time_major.as_ptr(),
                            output,
                            y_band.as_mut_ptr().add(start),
                            frames,
                            rows,
                            output,
                        );
                    }
                }
            },
        );
        return y;
    }
    let _ = wt_packed;
    let mut y = batched_linear_frames_t(x, bands, input, output, frames, wt, bias);
    if apply_tanh {
        tanh_approx_inplace(&mut y);
    }
    y
}

/// Linear projection fused with the channel-major residual add.
///
/// `x` is `(bands, frames, input)` when `frame_major` is false and
/// `(frames, bands, input)` when it is true. The result is added to
/// `residual` and written to `out`, both `(bands, output, frames)`.
#[allow(clippy::too_many_arguments)]
pub(super) fn batched_linear_frames_t_packed_add(
    x: &[f32],
    bands: usize,
    input: usize,
    output: usize,
    frames: usize,
    wt: &[f32],
    wt_packed: &[f32],
    bias: Option<&[f32]>,
    frame_major: bool,
    residual: &[f32],
    out: &mut [f32],
) {
    let band_width = output * frames;
    out.par_chunks_mut(band_width)
        .zip(residual.par_chunks(band_width))
        .enumerate()
        .for_each_init(
            || (Vec::new(), Vec::new(), Vec::new()),
            |(transposed, time_major, projected), (band, (dst, residual))| {
                let wt_band = wt;
                let wt_packed_band = wt_packed;
                #[cfg(not(target_arch = "aarch64"))]
                let _ = wt_packed_band;
                let target_rows = (GEMM_ROW_BYTES / (input * std::mem::size_of::<f32>())).max(12);
                let chunk_rows = target_rows.div_ceil(12) * 12;
                for start in (0..frames).step_by(chunk_rows) {
                    let rows = (frames - start).min(chunk_rows);
                    let rows_pad = (rows + 3) & !3;
                    projected.resize(rows * output, 0.0);
                    #[cfg(target_arch = "aarch64")]
                    let use_neon = crate::ops::has_neon();
                    #[cfg(not(target_arch = "aarch64"))]
                    let use_neon = false;
                    if use_neon {
                        transposed.resize(input * rows_pad, 0.0);
                        let (source_offset, source_stride) = if frame_major {
                            ((start * bands + band) * input, bands * input)
                        } else {
                            ((band * frames + start) * input, input)
                        };
                        // SAFETY: `transposed` holds `input * rows_pad`
                        // elements and the source rows lie within `x`.
                        unsafe {
                            transpose_rows_4x4(
                                x.as_ptr().add(source_offset),
                                source_stride,
                                transposed.as_mut_ptr(),
                                rows_pad,
                                rows,
                                input,
                            );
                        }
                        for channel in 0..input {
                            transposed[channel * rows_pad + rows..(channel + 1) * rows_pad]
                                .fill(0.0);
                        }
                        #[cfg(target_arch = "aarch64")]
                        matmul_nt_packed_padded_into_seq_out(
                            transposed,
                            rows_pad,
                            input,
                            wt_packed_band,
                            output,
                            projected,
                            rows,
                        );
                    } else {
                        let _ = &transposed;
                        time_major.resize(rows * input, 0.0);
                        for row in 0..rows {
                            let frame = start + row;
                            for channel in 0..input {
                                time_major[row * input + channel] = if frame_major {
                                    x[(frame * bands + band) * input + channel]
                                } else {
                                    x[(band * frames + frame) * input + channel]
                                };
                            }
                        }
                        matmul_nt_into_seq(&time_major, rows, input, wt_band, output, projected);
                    }
                    #[cfg(target_arch = "aarch64")]
                    if use_neon {
                        let bias = bias.map_or(std::ptr::null(), |values| values.as_ptr());
                        // SAFETY: the projected tile and both channel-major
                        // buffers cover every row and channel touched here.
                        unsafe {
                            transpose_add_rows_4x4(
                                projected.as_ptr(),
                                output,
                                residual.as_ptr().add(start),
                                dst.as_mut_ptr().add(start),
                                frames,
                                bias,
                                rows,
                                output,
                            );
                        }
                        continue;
                    }
                    for row in 0..rows {
                        let frame = start + row;
                        let projected = &projected[row * output..(row + 1) * output];
                        for channel in 0..output {
                            let bias = bias.map_or(0.0, |values| values[channel]);
                            dst[channel * frames + frame] =
                                residual[channel * frames + frame] + projected[channel] + bias;
                        }
                    }
                }
            },
        );
}

/// `(bands, input, frames) @ (bands, output, input)^T + bias` -> `(bands, output, frames)`.
#[cfg(test)]
pub(super) fn batched_linear_frames(
    x: &[f32],
    bands: usize,
    input: usize,
    output: usize,
    frames: usize,
    weight: &[f32],
    bias: Option<&[f32]>,
) -> Vec<f32> {
    let mut y = vec![0.0; bands * output * frames];
    y.par_chunks_mut(output * frames)
        .enumerate()
        .for_each(|(b, y_band)| {
            let xb = &x[b * input * frames..(b + 1) * input * frames];
            let wb = &weight[b * output * input..(b + 1) * output * input];
            let bb = bias.map(|v| &v[b * output..(b + 1) * output]);
            let mut xb_time_major = vec![0.0; frames * input];
            for t in 0..frames {
                for c in 0..input {
                    xb_time_major[t * input + c] = xb[c * frames + t];
                }
            }
            let out = linear_frames(&xb_time_major, input, output, frames, wb, bb);
            y_band.copy_from_slice(&out);
        });
    y
}

pub(super) fn linear_rows_t_seq(
    x: &[f32],
    frames: usize,
    input: usize,
    output: usize,
    wt: &[f32],
    bias: Option<&[f32]>,
) -> Vec<f32> {
    let mut y = vec![0.0; frames * output];
    matmul_nt_into_seq(x, frames, input, wt, output, &mut y);
    if let Some(bias) = bias {
        for row in y.chunks_exact_mut(output) {
            for (value, &b) in row.iter_mut().zip(bias) {
                *value += b;
            }
        }
    }
    y
}

/// `(frames, input) @ (output, input)^T + bias` -> `(frames, output)`.
pub(super) fn linear_rows(
    x: &[f32],
    frames: usize,
    input: usize,
    output: usize,
    weight: &[f32],
    bias: Option<&[f32]>,
) -> Vec<f32> {
    let mut y = vec![0.0; frames * output];
    let mut col = vec![0.0; frames];
    for o in 0..output {
        let row = &weight[o * input..(o + 1) * input];
        for c in 0..input {
            let w = row[c];
            for t in 0..frames {
                col[t] += w * x[t * input + c];
            }
        }
        let bias_value = bias.map_or(0.0, |v| v[o]);
        for t in 0..frames {
            y[t * output + o] = col[t] + bias_value;
        }
        col.fill(0.0);
    }
    y
}

fn transpose2d(x: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0.0; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            out[c * rows + r] = x[r * cols + c];
        }
    }
    out
}

/// Apply `(bands, heads, dh, context) @ (bands, heads, dh, frames)` attention
/// with precomputed `(k, v)` and query from `feat` `(bands, d, frames)`,
/// returning `(bands, frames, d)`.
pub(super) fn cross_fuse_attention(
    feat: &[f32],
    wq: &[f32],
    bq: &[f32],
    k: &[f32],
    v: &[f32],
    frames: usize,
) -> Vec<f32> {
    cross_fuse_attention_fast(feat, wq, bq, k, v, frames)
}

fn cross_fuse_attention_fast(
    feat: &[f32],
    wq: &[f32],
    bq: &[f32],
    k: &[f32],
    v: &[f32],
    frames: usize,
) -> Vec<f32> {
    let d = HEADS * HEAD_DIM;
    let fe = CONTEXT_FRAMES;
    let padded_fe = (fe + PACKED_PANEL - 1) / PACKED_PANEL * PACKED_PANEL;
    let wq_t = transpose2d(wq, d, d);
    let wq_packed = pack_col_panels(&wq_t, d, d);
    let mut out = vec![0.0; NBAND * frames * d];
    out.par_chunks_mut(frames * d)
        .enumerate()
        .for_each(|(b, band_out)| {
            let feat_b = &feat[b * d * frames..(b + 1) * d * frames];
            let mut time_major = vec![0.0; frames * d];
            for t in 0..frames {
                for c in 0..d {
                    time_major[t * d + c] = feat_b[c * frames + t];
                }
            }
            let mut q_all = vec![0.0; frames * d];
            matmul_nt_packed_rows_seq(&time_major, frames, d, &wq_t, &wq_packed, d, &mut q_all);
            for row in q_all.chunks_exact_mut(d) {
                for (value, &bias) in row.iter_mut().zip(bq) {
                    *value += bias;
                }
            }
            let mut k_pad = vec![0.0; HEAD_DIM * padded_fe];
            let mut v_pad = vec![0.0; padded_fe * HEAD_DIM];
            let mut scores = vec![0.0; frames * padded_fe];
            let mut values = vec![0.0; frames * HEAD_DIM];
            for h in 0..HEADS {
                let k_offset = (b * HEADS + h) * HEAD_DIM * fe;
                let k_slice = &k[k_offset..k_offset + HEAD_DIM * fe];
                for channel in 0..HEAD_DIM {
                    k_pad[channel * padded_fe..channel * padded_fe + fe]
                        .copy_from_slice(&k_slice[channel * fe..(channel + 1) * fe]);
                }
                let mut q_head = vec![0.0; frames * HEAD_DIM];
                for t in 0..frames {
                    let source = t * d + h * HEAD_DIM;
                    q_head[t * HEAD_DIM..(t + 1) * HEAD_DIM]
                        .copy_from_slice(&q_all[source..source + HEAD_DIM]);
                }
                let k_packed = pack_col_panels(&k_pad, HEAD_DIM, padded_fe);
                matmul_nt_packed_rows_seq(
                    &q_head,
                    frames,
                    HEAD_DIM,
                    &k_pad,
                    &k_packed,
                    padded_fe,
                    &mut scores,
                );
                for row in scores.chunks_exact_mut(padded_fe) {
                    crate::ops::softmax_approx_inplace(&mut row[..fe]);
                    row[fe..].fill(0.0);
                }
                let v_offset = (b * HEADS + h) * fe * HEAD_DIM;
                let v_slice = &v[v_offset..v_offset + fe * HEAD_DIM];
                for frame in 0..fe {
                    v_pad[frame * HEAD_DIM..(frame + 1) * HEAD_DIM]
                        .copy_from_slice(&v_slice[frame * HEAD_DIM..(frame + 1) * HEAD_DIM]);
                }
                let v_packed = pack_col_panels(&v_pad, padded_fe, HEAD_DIM);
                matmul_nt_packed_rows_seq(
                    &scores,
                    frames,
                    padded_fe,
                    &v_pad,
                    &v_packed,
                    HEAD_DIM,
                    &mut values,
                );
                for t in 0..frames {
                    let dst = &mut band_out[t * d + h * HEAD_DIM..t * d + (h + 1) * HEAD_DIM];
                    dst.copy_from_slice(&values[t * HEAD_DIM..(t + 1) * HEAD_DIM]);
                }
            }
        });
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn channel_layer_norm_uses_channel_major_layout() {
        let mut x = vec![1.0, 3.0, 3.0, 1.0];
        channel_layer_norm(&mut x, 2, 2, &[1.0, 1.0], &[0.0, 0.0], 0.0);
        let expected = [-1.0, 1.0, 1.0, -1.0];
        for (actual, expected) in x.iter().zip(expected) {
            assert!((actual - expected).abs() < 1e-6, "{x:?}");
        }
    }

    #[test]
    fn reflect_pad_matches_torch() {
        assert_eq!(
            reflect_pad(&[0., 1., 2., 3., 4.], 2),
            vec![2., 1., 0., 1., 2., 3., 4., 3., 2.]
        );
    }

    #[test]
    fn batched_linear_preserves_channel_major_layout() {
        let x = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let weight = vec![1.0, 0.0, 0.0, 1.0];
        let y = batched_linear_frames(&x, 1, 2, 2, 3, &weight, None);
        assert_eq!(y, x);
    }

    #[test]
    #[cfg(target_arch = "aarch64")]
    fn packed_linear_matches_reference_with_tails() {
        if !crate::ops::has_neon() {
            return;
        }
        let bands = 2usize;
        let input = 5usize;
        let output = 7usize;
        let frames = 13usize;
        let x: Vec<f32> = (0..bands * input * frames)
            .map(|index| ((index * 17 % 29) as f32 - 14.0) * 0.01)
            .collect();
        let mut wt = Vec::new();
        let mut wt_packed = Vec::new();
        for band in 0..bands {
            let band_wt: Vec<f32> = (0..input * output)
                .map(|index| ((index * 7 + band * 3) % 19) as f32 * 0.01 - 0.09)
                .collect();
            wt_packed.extend(pack_col_panels(&band_wt, input, output));
            wt.extend(band_wt);
        }
        let bias: Vec<f32> = (0..bands * output)
            .map(|index| (index as f32 - 5.0) * 0.02)
            .collect();
        let actual = batched_linear_frames_t_packed(
            &x,
            bands,
            input,
            output,
            frames,
            &wt,
            &wt_packed,
            Some(&bias),
            true,
        );
        let mut expected =
            batched_linear_frames_t(&x, bands, input, output, frames, &wt, Some(&bias));
        tanh_approx_inplace(&mut expected);
        for (index, (actual, expected)) in actual.iter().zip(&expected).enumerate() {
            assert!(
                (actual - expected).abs() < 1e-4,
                "index={index}: {actual} != {expected}"
            );
        }
    }

    #[test]
    #[cfg(target_arch = "aarch64")]
    fn packed_linear_add_matches_reference_with_tails() {
        if !crate::ops::has_neon() {
            return;
        }
        let bands = 3usize;
        let input = 5usize;
        let output = 7usize;
        let wt: Vec<f32> = (0..input * output)
            .map(|index| ((index * 11 % 23) as f32 - 11.0) * 0.02)
            .collect();
        let wt_packed = pack_col_panels(&wt, input, output);
        let bias: Vec<f32> = (0..output)
            .map(|index| (index as f32 - 3.0) * 0.03)
            .collect();
        for frames in [1usize, 4, 5, 9, 12, 13, 17] {
            let residual: Vec<f32> = (0..bands * output * frames)
                .map(|index| ((index * 13 % 31) as f32 - 15.0) * 0.01)
                .collect();
            for frame_major in [false, true] {
                let mut x = vec![0.0; bands * frames * input];
                for frame in 0..frames {
                    for band in 0..bands {
                        for channel in 0..input {
                            let value =
                                (((frame * 7 + band * 5 + channel * 3) % 29) as f32 - 14.0) * 0.01;
                            let index = if frame_major {
                                (frame * bands + band) * input + channel
                            } else {
                                (band * frames + frame) * input + channel
                            };
                            x[index] = value;
                        }
                    }
                }
                let mut expected = vec![0.0; bands * output * frames];
                for band in 0..bands {
                    for frame in 0..frames {
                        for channel in 0..output {
                            let mut value = bias[channel];
                            for inner in 0..input {
                                let x_value = if frame_major {
                                    x[(frame * bands + band) * input + inner]
                                } else {
                                    x[(band * frames + frame) * input + inner]
                                };
                                value += x_value * wt[inner * output + channel];
                            }
                            let index = (band * output + channel) * frames + frame;
                            expected[index] = residual[index] + value;
                        }
                    }
                }
                let mut actual = vec![0.0; residual.len()];
                batched_linear_frames_t_packed_add(
                    &x,
                    bands,
                    input,
                    output,
                    frames,
                    &wt,
                    &wt_packed,
                    Some(&bias),
                    frame_major,
                    &residual,
                    &mut actual,
                );
                for (index, (actual, expected)) in actual.iter().zip(&expected).enumerate() {
                    assert!(
                        (actual - expected).abs() < 1e-4,
                        "frames={frames} frame_major={frame_major} index={index}: \
                         {actual} != {expected}"
                    );
                }
            }
        }
    }

    #[test]
    #[cfg(target_arch = "aarch64")]
    fn transpose_rows_matches_reference_with_tails() {
        if !crate::ops::has_neon() {
            return;
        }
        for rows in [1usize, 2, 3, 4, 5, 7, 8, 9, 13] {
            for cols in [1usize, 2, 3, 4, 5, 7, 8, 9, 13] {
                let row_stride = cols + 3;
                let destination_stride = rows + 2;
                let source: Vec<f32> = (0..rows * row_stride)
                    .map(|index| index as f32 * 0.01)
                    .collect();
                let mut destination = vec![f32::NAN; cols * destination_stride];
                // SAFETY: both buffers cover every element touched by the
                // transpose and the NEON path was checked above.
                unsafe {
                    transpose_rows_4x4(
                        source.as_ptr(),
                        row_stride,
                        destination.as_mut_ptr(),
                        destination_stride,
                        rows,
                        cols,
                    );
                }
                for col in 0..cols {
                    for row in 0..rows {
                        assert_eq!(
                            destination[col * destination_stride + row],
                            source[row * row_stride + col],
                            "rows={rows} cols={cols} row={row} col={col}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn transposed_matmul_matches_scalar_reference() {
        let rows = 7;
        let k = 13;
        let cols = 19;
        let x: Vec<f32> = (0..rows * k)
            .map(|i| ((i * 11 % 23) as f32 - 11.0) * 0.03)
            .collect();
        let wt: Vec<f32> = (0..k * cols)
            .map(|i| ((i * 7 % 17) as f32 - 8.0) * 0.05)
            .collect();
        let actual = matmul_nt(&x, rows, k, &wt, cols);
        let mut expected = vec![0.0; rows * cols];
        for r in 0..rows {
            for c in 0..cols {
                let mut sum = 0.0;
                for kk in 0..k {
                    sum += x[r * k + kk] * wt[kk * cols + c];
                }
                expected[r * cols + c] = sum;
            }
        }
        for (a, b) in actual.iter().zip(&expected) {
            assert!((a - b).abs() < 2e-5, "{a} != {b}");
        }
        let column_major = matmul_nt_colmajor(&x, rows, k, &wt, cols);
        for r in 0..rows {
            for c in 0..cols {
                assert!((column_major[c * rows + r] - expected[r * cols + c]).abs() < 2e-5);
            }
        }
    }

    #[test]
    fn large_transposed_matmul_matches_scalar_reference() {
        for (rows, k, cols) in [(40, 7, 1024), (8, 256, 1024), (113, 16, 32), (17, 13, 257)] {
            let x: Vec<f32> = (0..rows * k)
                .map(|i| ((i * 11 % 23) as f32 - 11.0) * 0.003)
                .collect();
            let wt: Vec<f32> = (0..k * cols)
                .map(|i| ((i * 7 % 17) as f32 - 8.0) * 0.005)
                .collect();
            let actual = matmul_nt(&x, rows, k, &wt, cols);
            let mut expected = vec![0.0; rows * cols];
            for r in 0..rows {
                for c in 0..cols {
                    let mut sum = 0.0;
                    for kk in 0..k {
                        sum += x[r * k + kk] * wt[kk * cols + c];
                    }
                    expected[r * cols + c] = sum;
                }
            }
            for (index, (a, b)) in actual.iter().zip(&expected).enumerate() {
                assert!(
                    (a - b).abs() < 2e-4,
                    "rows={rows} k={k} cols={cols} index={index}: {a} != {b}"
                );
            }
            if rows <= 8 {
                let column_major = matmul_nt_colmajor(&x, rows, k, &wt, cols);
                for r in 0..rows {
                    for c in 0..cols {
                        let actual = column_major[c * rows + r];
                        let expected = expected[r * cols + c];
                        assert!(
                            (actual - expected).abs() < 2e-4,
                            "column-major rows={rows} k={k} cols={cols} r={r} c={c}: {actual} != {expected}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    #[cfg(target_arch = "aarch64")]
    fn packed_panel_tails_match_scalar_reference() {
        if !crate::ops::has_neon() {
            return;
        }
        let rows = 13;
        let k = 17;
        for cols in [32usize, 64, 128, 512] {
            let x: Vec<f32> = (0..rows * k)
                .map(|index| ((index * 11 % 23) as f32 - 11.0) * 0.003)
                .collect();
            let wt: Vec<f32> = (0..k * cols)
                .map(|index| ((index * 7 % 17) as f32 - 8.0) * 0.005)
                .collect();
            let packed = pack_col_panels(&wt, k, cols);
            let mut actual = vec![0.0; rows * cols];
            matmul_nt_packed_rows_into(&x, rows, k, &packed, cols, &mut actual);
            let mut expected = vec![0.0; rows * cols];
            for row in 0..rows {
                for col in 0..cols {
                    let mut sum = 0.0;
                    for kk in 0..k {
                        sum += x[row * k + kk] * wt[kk * cols + col];
                    }
                    expected[row * cols + col] = sum;
                }
            }
            for (index, (actual, expected)) in actual.iter().zip(&expected).enumerate() {
                assert!(
                    (actual - expected).abs() < 2e-4,
                    "cols={cols} index={index}: {actual} != {expected}"
                );
            }
        }
    }

    #[test]
    #[cfg(target_arch = "aarch64")]
    fn packed_panels_match_scalar_reference_across_row_and_column_tails() {
        if !crate::ops::has_neon() {
            return;
        }
        let k = 17usize;
        for rows_pad in [4usize, 8, 12, 16, 20] {
            for out_rows in [1usize, 3, rows_pad] {
                if out_rows > rows_pad {
                    continue;
                }
                for cols in [1usize, 4, 5, 8, 12, 13, 20, 32, 64] {
                    let x: Vec<f32> = (0..k * rows_pad)
                        .map(|index| ((index * 11 % 23) as f32 - 11.0) * 0.003)
                        .collect();
                    let wt: Vec<f32> = (0..k * cols)
                        .map(|index| ((index * 7 % 17) as f32 - 8.0) * 0.005)
                        .collect();
                    let packed = pack_col_panels(&wt, k, cols);
                    let mut actual = vec![0.0; out_rows * cols];
                    matmul_nt_packed_padded_into_seq_out(
                        &x,
                        rows_pad,
                        k,
                        &packed,
                        cols,
                        &mut actual,
                        out_rows,
                    );
                    for row in 0..out_rows {
                        for col in 0..cols {
                            let expected: f32 = (0..k)
                                .map(|kk| x[kk * rows_pad + row] * wt[kk * cols + col])
                                .sum();
                            let value = actual[row * cols + col];
                            assert!(
                                (value - expected).abs() < 2e-4,
                                "rows_pad={rows_pad} out_rows={out_rows} cols={cols} \
                                 row={row} col={col}: {value} != {expected}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    #[cfg(target_arch = "aarch64")]
    fn pade_tanh_matches_reference() {
        if !crate::ops::has_neon() {
            return;
        }
        let mut max_abs = 0.0f32;
        for step in -1_200..=1_200 {
            let value = step as f32 / 100.0;
            let input = unsafe { std::arch::aarch64::vdupq_n_f32(value) };
            let actual =
                unsafe { std::arch::aarch64::vgetq_lane_f32::<0>(tanh_approx_neon_clamped(input)) };
            max_abs = max_abs.max((actual - value.tanh()).abs());
        }
        assert!(max_abs < 2e-5, "Padé tanh max_abs={max_abs}");
    }

    #[test]
    fn fast_tfmap_matches_reference() {
        let frames = 17;
        let enroll_frames = 13;
        let mag: Vec<f32> = (0..N_FREQ * frames)
            .map(|i| ((i * 11 % 23) as f32 - 11.0) * 0.03)
            .collect();
        let enroll: Vec<f32> = (0..N_FREQ * enroll_frames)
            .map(|i| ((i * 7 % 17) as f32 - 8.0) * 0.02)
            .collect();
        let actual = tfmap(&mag, &enroll, frames);

        let mut mix_norm = vec![0.0; frames * N_FREQ];
        for t in 0..frames {
            let norm = (0..N_FREQ)
                .map(|bin| {
                    let value = mag[bin * frames + t];
                    value * value
                })
                .sum::<f32>()
                .sqrt()
                .max(1e-12);
            for bin in 0..N_FREQ {
                mix_norm[t * N_FREQ + bin] = mag[bin * frames + t] / norm;
            }
        }
        let mut att = vec![0.0; frames * enroll_frames];
        for t in 0..frames {
            for e in 0..enroll_frames {
                let mut score = 0.0;
                for bin in 0..N_FREQ {
                    score += mix_norm[t * N_FREQ + bin] * enroll[bin * enroll_frames + e];
                }
                att[t * enroll_frames + e] = score;
            }
            softmax(&mut att[t * enroll_frames..(t + 1) * enroll_frames]);
        }
        let mut expected = vec![0.0; N_FREQ * frames];
        for bin in 0..N_FREQ {
            for t in 0..frames {
                let mut sum = 0.0;
                for e in 0..enroll_frames {
                    sum += att[t * enroll_frames + e] * enroll[bin * enroll_frames + e];
                }
                expected[bin * frames + t] = sum;
            }
        }
        for t in 0..frames {
            let norm = (0..N_FREQ)
                .map(|bin| expected[bin * frames + t].powi(2))
                .sum::<f32>()
                .sqrt()
                .max(1e-12);
            for bin in 0..N_FREQ {
                expected[bin * frames + t] /= norm;
            }
        }
        let mut scaled = vec![0.0; N_FREQ * frames];
        for t in 0..frames {
            let scale: f32 = (0..N_FREQ)
                .map(|bin| mag[bin * frames + t] * expected[bin * frames + t])
                .sum();
            for bin in 0..N_FREQ {
                scaled[bin * frames + t] = scale * expected[bin * frames + t];
            }
        }
        for (a, b) in actual.iter().zip(&scaled) {
            assert!((a - b).abs() < 1e-5, "{a} != {b}");
        }
    }

    #[test]
    fn fast_istft_matches_reference() {
        let frames = 113;
        let er: Vec<f32> = (0..N_FREQ * frames)
            .map(|i| ((i * 11 % 23) as f32 - 11.0) * 0.003)
            .collect();
        let ei: Vec<f32> = (0..N_FREQ * frames)
            .map(|i| ((i * 7 % 17) as f32 - 8.0) * 0.002)
            .collect();
        let actual = frame_istft(&er, &ei, &FRAME_ISTFT_BR, &FRAME_ISTFT_BI, frames);
        let mut expected = vec![0.0; frames * N_FFT];
        for t in 0..frames {
            for i in 0..N_FFT {
                let mut value = 0.0;
                for bin in 0..N_FREQ {
                    value += er[bin * frames + t] * FRAME_ISTFT_BR[bin * N_FFT + i]
                        + ei[bin * frames + t] * FRAME_ISTFT_BI[bin * N_FFT + i];
                }
                expected[t * N_FFT + i] = value;
            }
        }
        for (a, b) in actual.iter().zip(&expected) {
            assert!((a - b).abs() < 2e-5, "{a} != {b}");
        }
    }
}
