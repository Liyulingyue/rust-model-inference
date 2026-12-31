//! F32 matmul kernel implementation.
//!
//! Phase 2.2 + 2.7-final: F32 weights are rare in production (Q8_0 / Q4_K_M
//! dominate). For tests this kernel still exposes a working f32 matmul on
//! the `forward` path; the production `forward_prequantized` is a placeholder
//! that emits zeros because F32 weights do not appear in `LayerWeights`.
//!
//! Module structure mirrors the BF16 kernel so we get x86_64 AVX2+FMA and
//! aarch64 NEON paths transparently:
//! - `scalar.rs` — scalar fallback (also the reference for SIMD tests).
//! - `avx2.rs`    — AVX2+FMA f32×f32 matmul (Breeze `--quant f32` warm path).
//! - `neon.rs`    — NEON f32×f32 matmul.
//!
//! The three dtypes share one `avx2_matmul_packed!` macro; what stays per
//! dtype is the unpack (F32 is a plain `loadu`), because load/convert is the
//! dtype's own difference.  The convergence plan -- "one
//! `matmul_f32_vs_f32_simd` core for BF16/F16/F32" -- was closed on
//! 2026-12-16 as "the macro is the convergence point": a generic function
//! plus an unpack trait compiles to the same machine code, so it buys
//! nothing measurable while risking the md5 baselines.  See
//! `docs/develop/COMPLETED_NOTES.md` §4.41.

use super::Kernel;
use std::borrow::Cow;
#[cfg(target_arch = "x86_64")]
pub mod avx2;
#[cfg(target_arch = "x86_64")]
pub mod avx2_q8;
#[cfg(target_arch = "x86_64")]
pub mod avx512;
pub mod ggml;
#[cfg(target_arch = "aarch64")]
pub mod neon;
#[cfg(target_arch = "aarch64")]
pub mod neon_q8;
pub mod scalar;

#[derive(Debug)]
pub struct F32Kernel<'a> {
    /// Where the matrix lives.
    storage: F32Storage<'a>,
    /// Decoded rows for `Kernel::f32_slice` when the bytes cannot be cast
    /// directly (BE hosts or an unaligned slice). Matmul never uses this.
    decoded: std::sync::OnceLock<Vec<f32>>,
    n_in: usize,
    n_out: usize,
}

/// Where an F32 kernel's matrix lives.
///
/// The borrowed form is the common one: a GGUF's bytes are already there, and
/// the kernel only reads them. The owned form is for callers that build a
/// matrix in memory: it keeps the `Vec<f32>` **as it is** and derives the
/// little-endian bytes only when a path asks for them. Before this split,
/// building the kernel copied the matrix into bytes (a transient second
/// copy) and `f32_slice` decoded a **third** copy whenever the byte buffer
/// was not four-byte aligned.
#[derive(Debug)]
enum F32Storage<'a> {
    /// Raw little-endian f32 bytes.
    Bytes(Cow<'a, [u8]>),
    /// An owned matrix, with its byte view derived on demand.
    Owned {
        values: Box<[f32]>,
        bytes: std::sync::OnceLock<Vec<u8>>,
    },
}

impl<'a> F32Kernel<'a> {
    pub fn new(weight: Vec<f32>, n_in: usize, n_out: usize) -> Self {
        Self {
            storage: F32Storage::Owned {
                values: weight.into_boxed_slice(),
                bytes: std::sync::OnceLock::new(),
            },
            decoded: std::sync::OnceLock::new(),
            n_in,
            n_out,
        }
    }

    /// The matrix as little-endian bytes.
    ///
    /// The borrowed form hands its bytes over; the owned form derives them
    /// once, on the first path that wants bytes (the matmul paths and the
    /// device upload).
    fn bytes(&self) -> &[u8] {
        match &self.storage {
            F32Storage::Bytes(bytes) => bytes,
            F32Storage::Owned { values, bytes } => {
                bytes.get_or_init(|| f32_slice_to_le_bytes(values))
            }
        }
    }

    /// Borrow packed weights at any byte offset. SIMD tails must also accept
    /// an address that lacks native F32 alignment.
    pub fn from_le_bytes(bytes: &'a [u8], n_in: usize, n_out: usize) -> Option<Self> {
        if bytes.len() != n_in.checked_mul(n_out)?.checked_mul(4)? {
            return None;
        }
        Some(Self {
            storage: F32Storage::Bytes(Cow::Borrowed(bytes)),
            decoded: std::sync::OnceLock::new(),
            n_in,
            n_out,
        })
    }

    /// Borrow an existing `&[f32]` without copying on little-endian hosts.
    ///
    /// `QTensorOwned` holds an in-memory `Vec<f32>` and calls its kernel on
    /// every forward; `new(data.clone(), ..)` would copy the whole matrix
    /// each time. This constructor lets that path borrow the Vec for the
    /// duration of the call. On big-endian hosts the bytes must be swapped,
    /// so it falls back to an owned little-endian copy (BE is rare; the
    /// per-call cost there is accepted until QTensorOwned stores bytes).
    pub fn from_f32_slice(values: &'a [f32], n_in: usize, n_out: usize) -> Self {
        #[cfg(target_endian = "little")]
        {
            Self {
                storage: F32Storage::Bytes(Cow::Borrowed(bytemuck::cast_slice(values))),
                decoded: std::sync::OnceLock::new(),
                n_in,
                n_out,
            }
        }
        #[cfg(target_endian = "big")]
        {
            Self {
                storage: F32Storage::Bytes(Cow::Owned(f32_slice_to_le_bytes(values))),
                decoded: std::sync::OnceLock::new(),
                n_in,
                n_out,
            }
        }
    }
}

/// Decode little-endian f32 bytes. Every read path funnels through this
/// (or an equivalent `f32::from_le_bytes`), so the byte order is explicit
/// on both endiannesses and cannot be silently dropped by deleting a
/// `cfg!` branch.
///
/// The word is assembled with `u32::from_le_bytes` and then reinterpreted,
/// rather than by indexing the four bytes separately. The two are the same
/// value bit for bit -- `f32::from_le_bytes` is exactly
/// `f32::from_bits(u32::from_le_bytes(..))` -- but the separate indexing
/// costs four bounds checks and four byte loads, and the compiler does not
/// fold them back into one 32-bit load. On the host this was measured on,
/// that made the byte-wise read 2.1x slower than reading an `&[f32]` slice
/// (3.3 GB/s against 7.1 GB/s), and the scalar and ggml paths -- the ones
/// that run without AVX2, and the ones the oracle compares against --
/// 2.7x slower end to end (7.7 ms against 2.9 ms for a 2048x2048 weight).
#[inline]
pub(crate) fn f32_at(bytes: &[u8], index: usize) -> f32 {
    let offset = index * 4;
    let word: [u8; 4] = bytes[offset..offset + 4].try_into().unwrap();
    f32::from_bits(u32::from_le_bytes(word))
}

fn f32_slice_to_le_bytes(values: &[f32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    bytes
}

fn decode_f32_le(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|chunk| f32::from_le_bytes(chunk.try_into().unwrap()))
        .collect()
}

impl Kernel for F32Kernel<'_> {
    /// On little-endian hosts with 4-byte aligned bytes this is a zero-copy
    /// view of the original slice. Otherwise (BE, or an unaligned runtime
    /// buffer) the first call decodes once into `decoded`; the returned
    /// pointer is stable for the kernel's lifetime, but it is not the input
    /// byte pointer. Matmul paths never call this.
    fn f32_slice(&self) -> Option<&[f32]> {
        // The owned matrix is handed back as it is: no copy, no decode.
        if let F32Storage::Owned { values, .. } = &self.storage {
            return Some(values);
        }
        #[cfg(target_endian = "little")]
        if let Ok(slice) = bytemuck::try_cast_slice(self.bytes()) {
            return Some(slice);
        }
        Some(self.decoded.get_or_init(|| decode_f32_le(self.bytes())))
    }

    fn weight_bytes(&self) -> Option<&[u8]> {
        Some(self.bytes())
    }

    fn forward_prequantized(
        &self,
        input_q8: &[u8],
        input_scales: &[f32],
        output: &mut [f32],
        n_in: usize,
        n_out: usize,
        ith: usize,
        nth: usize,
    ) {
        let (start, end) = scalar::row_range(n_out, ith, nth);
        if start >= end {
            return;
        }
        #[cfg(target_arch = "x86_64")]
        {
            if crate::ops::has_avx2_fma() {
                unsafe {
                    avx2_q8::matmul_f32_vs_q8_avx2(
                        self.bytes(),
                        input_q8,
                        input_scales,
                        output,
                        n_in,
                        n_out,
                        start,
                        end,
                    );
                }
                return;
            }
        }
        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
        {
            if crate::ops::has_neon() {
                unsafe {
                    neon_q8::matmul_f32_vs_q8_neon(
                        self.bytes(),
                        input_q8,
                        input_scales,
                        output,
                        n_in,
                        n_out,
                        start,
                        end,
                    );
                }
                return;
            }
        }
        scalar::forward_q8_rows_scalar(
            self.bytes(),
            input_q8,
            input_scales,
            output,
            n_in,
            n_out,
            start,
            end,
        );
    }

    fn forward_prepared(
        &self,
        input_f32: &[f32],
        input_q8: &[u8],
        input_scales: &[f32],
        _q8_k: Option<&[crate::ops::quant::BlockQ8K]>,
        output: &mut [f32],
        n_in: usize,
        n_out: usize,
        ith: usize,
        nth: usize,
    ) {
        if input_f32.len() >= n_in {
            forward_f32_rows_dispatch(self.bytes(), input_f32, output, n_in, n_out, ith, nth);
        } else {
            self.forward_prequantized(input_q8, input_scales, output, n_in, n_out, ith, nth);
        }
    }

    /// ggml-parity path: same input as `forward_prepared`, but the F32 dot
    /// uses `ggml_vec_dot_f32`'s four-accumulator NEON reduction. Only the
    /// Nemotron trunk opts in; every other caller keeps the default F32
    /// contract (single scalar accumulator, left-to-right).
    fn forward_prepared_ggml(
        &self,
        input_f32: &[f32],
        input_q8: &[u8],
        input_scales: &[f32],
        q8_k: Option<&[crate::ops::quant::BlockQ8K]>,
        output: &mut [f32],
        n_in: usize,
        n_out: usize,
        ith: usize,
        nth: usize,
    ) {
        if input_f32.len() >= n_in {
            let (start, end) = scalar::row_range(n_out, ith, nth);
            if start < end {
                ggml::forward_f32_rows_ggml(
                    self.bytes(),
                    input_f32,
                    &mut output[start..end],
                    n_in,
                    start,
                    end,
                );
            }
        } else {
            self.forward_prepared(
                input_f32,
                input_q8,
                input_scales,
                q8_k,
                output,
                n_in,
                n_out,
                ith,
                nth,
            );
        }
    }

    /// F32 has a native f32-input path. The trait default impl quantizes
    /// the input to Q8 then calls `forward_prequantized` (zero for F32);
    /// we override here to do the real f32 matmul via SIMD when available.
    fn forward(&self, input: &[f32], output: &mut [f32], n_in: usize, n_out: usize) {
        forward_f32_rows_dispatch(self.bytes(), input, output, n_in, n_out, 0, 1);
    }

    fn forward_batched(&self, input: &[f32], output: &mut [f32], n_in: usize, n_out: usize) {
        let n_tokens = input.len() / n_in;
        debug_assert_eq!(input.len(), n_tokens * n_in);
        debug_assert_eq!(output.len(), n_tokens * n_out);
        // Token-tiled path when available: identical per-(row, token) values,
        // weight rows reused from L1/L2 instead of re-streamed per token.
        if n_tokens >= 2 && self.supports_token_tiled_batching(n_in) {
            self.forward_batched_rows(input, output, n_in, n_out, n_tokens, 0, n_out);
            return;
        }
        for token in 0..n_tokens {
            forward_f32_rows_dispatch(
                self.bytes(),
                &input[token * n_in..(token + 1) * n_in],
                &mut output[token * n_out..(token + 1) * n_out],
                n_in,
                n_out,
                0,
                1,
            );
        }
    }

    fn supports_token_tiled_batching(&self, n_in: usize) -> bool {
        if cfg!(target_arch = "x86_64") && crate::ops::has_avx512_fma() && n_in % 16 == 0 {
            return true;
        }
        if cfg!(target_arch = "x86_64") && n_in % 8 == 0 && crate::ops::has_avx2_fma() {
            return true;
        }
        // The NEON kernel handles any `n_in` (it has a 4-wide tail), like the
        // BF16 NEON path.
        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
        if crate::ops::has_neon() {
            return true;
        }
        false
    }

    /// Token-tiled batching: the AVX-512 (zmm) path when `n_in % 16 == 0`,
    /// otherwise the AVX2 path (same gates as the per-token row kernel).
    fn forward_batched_rows(
        &self,
        input: &[f32],
        output: &mut [f32],
        n_in: usize,
        n_out: usize,
        n_tokens: usize,
        row_start: usize,
        row_end: usize,
    ) -> bool {
        #[cfg(target_arch = "x86_64")]
        {
            if n_in % 16 == 0 && crate::ops::has_avx512_fma() {
                let weight_bytes: &[u8] = self.bytes();
                unsafe {
                    avx512::matmul_f32_vs_f32_avx512_tiled(
                        weight_bytes,
                        input,
                        output,
                        n_in,
                        n_out,
                        n_tokens,
                        row_start,
                        row_end,
                    );
                }
                return true;
            }
            if n_in % 8 == 0 && crate::ops::has_avx2_fma() {
                let weight_bytes: &[u8] = self.bytes();
                unsafe {
                    avx2::matmul_f32_vs_f32_avx2_tiled(
                        weight_bytes,
                        input,
                        output,
                        n_in,
                        n_out,
                        n_tokens,
                        row_start,
                        row_end,
                    );
                }
                return true;
            }
        }
        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
        if crate::ops::has_neon() {
            unsafe {
                neon::matmul_f32_vs_f32_neon_tiled(
                    self.bytes(),
                    input,
                    output,
                    n_in,
                    n_out,
                    n_tokens,
                    row_start,
                    row_end,
                );
            }
            return true;
        }
        false
    }

    fn supports_embedding_lookup(&self) -> bool {
        true
    }

    fn embedding_lookup(&self, token_id: u32, n_embd: usize, output: &mut [f32]) {
        let stride = if self.n_in != 0 { self.n_in } else { n_embd };
        let offset = token_id as usize * stride;
        debug_assert!(
            output.len() >= n_embd,
            "F32 embedding_lookup output buffer too small"
        );
        debug_assert!(
            (offset + n_embd) * 4 <= self.bytes().len(),
            "F32 embedding_lookup token_id {token_id} out of range"
        );
        let start = offset * 4;
        for (value, chunk) in output
            .iter_mut()
            .zip(self.bytes()[start..start + n_embd * 4].chunks_exact(4))
        {
            *value = f32::from_le_bytes(chunk.try_into().unwrap());
        }
    }
}

/// F32×F32 row-dispatch helper that selects AVX2 / NEON / scalar at runtime.
/// Mirrors `bf16::BF16Kernel::forward_f32_rows` and lives here so the BF16 /
/// F32 SIMD paths stay symmetric.  The two dtypes share the
/// `avx2_matmul_packed!` macro; the unpack is the only per-dtype difference
/// (`docs/develop/COMPLETED_NOTES.md` §4.41).
pub(crate) fn forward_f32_rows_dispatch(
    weight: &[u8],
    input: &[f32],
    output: &mut [f32],
    n_in: usize,
    n_out: usize,
    ith: usize,
    nth: usize,
) {
    #[cfg(all(target_arch = "x86_64", target_endian = "little"))]
    {
        if n_in % 16 == 0 && crate::ops::has_avx512_fma() {
            let (start, end) = scalar::row_range(n_out, ith, nth);
            if end > start {
                let my_out = &mut output[start..end];
                unsafe {
                    avx512::matmul_f32_vs_f32_avx512(weight, input, my_out, n_in, start, end);
                    return;
                }
            }
        }
        if n_in % 8 == 0 && crate::ops::has_avx2_fma() {
            let (start, end) = scalar::row_range(n_out, ith, nth);
            if end > start {
                let my_out = &mut output[start..end];
                unsafe {
                    avx2::matmul_f32_vs_f32_avx2(weight, input, my_out, n_in, start, end);
                    return;
                }
            }
        }
    }
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    {
        if crate::ops::has_neon() {
            let (start, end) = scalar::row_range(n_out, ith, nth);
            if end > start {
                let my_out = &mut output[start..end];
                unsafe {
                    neon::matmul_f32_vs_f32_neon(weight, input, my_out, n_in, start, end);
                    return;
                }
            }
        }
    }
    scalar::forward_f32_rows(weight, input, output, n_in, n_out, ith, nth);
}

/// F32 scalar matmul kernel. Phase 2.7-final: moved from `ops::matmul`.
///
/// Stub: only sums each row of the weight matrix. Real f32×f32 dot
/// product happens via `Kernel::forward` (which overrides this and uses
/// the f32-input path). Kept for completeness so a `Box<dyn Kernel>`
/// containing an F32 kernel still produces something deterministic rather
/// than zeros in the LayerWeights hot path.
pub fn matmul_f32_scalar_range(
    weight: &[u8],
    output: &mut [f32],
    n_in: usize,
    n_out: usize,
    ith: usize,
    nth: usize,
) {
    scalar::row_dot_range(weight, output, n_in, n_out, ith, nth);
}

#[cfg(test)]
mod microbench {
    use super::f32_at;
    use std::time::Instant;

    /// The kernel microbenchmark harness: `cargo test --profile release-fast
    /// --lib ops::kernel::f32::microbench -- --ignored --nocapture`.
    ///
    /// The F32 kernel reads its weights from bytes: `f32_at` goes through
    /// `f32::from_le_bytes` element by element, where the code before the
    /// bytes-only change read from an `&[f32]` slice. On little-endian the
    /// compiler turns that byte-wise read into an unaligned load, but nobody
    /// measured it -- and the scalar and ggml paths are the ones that run on a
    /// host without AVX2, while on a big-endian host the byte order has to be
    /// swapped anyway.
    ///
    /// So this measures the read on its own (bytes against the slice it
    /// replaced) and the two forward paths end to end. If the numbers say the
    /// byte-wise read costs nothing on this host, then the scalar and ggml
    /// paths need no aligned fast path here.
    const N_IN: usize = 2048;
    const N_OUT: usize = 2048;

    fn weights() -> (Vec<f32>, Vec<u8>) {
        let values: Vec<f32> = (0..N_IN * N_OUT)
            .map(|i| (((i * 17 + 11) % 101) as f32 - 50.0) * 0.0001)
            .collect();
        let bytes: Vec<u8> = values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        (values, bytes)
    }

    fn gbs(bytes: usize, seconds: f64) -> f64 {
        bytes as f64 / seconds / 1e9
    }

    /// The weight read alone: bytes through `f32_at` against the `&[f32]`
    /// slice it replaced.
    #[test]
    #[ignore = "microbenchmark"]
    fn bench_weight_read_bytes_against_slice() {
        let (values, bytes) = weights();
        let mut best_bytes = f64::INFINITY;
        let mut best_slice = f64::INFINITY;
        for _ in 0..10 {
            let start = Instant::now();
            let mut sum = 0.0f32;
            for index in 0..values.len() {
                sum += f32_at(&bytes, index);
            }
            std::hint::black_box(sum);
            best_bytes = best_bytes.min(start.elapsed().as_secs_f64());

            let start = Instant::now();
            let mut sum = 0.0f32;
            for value in values.iter() {
                sum += *value;
            }
            std::hint::black_box(sum);
            best_slice = best_slice.min(start.elapsed().as_secs_f64());
        }
        let weight_bytes = bytes.len();
        println!(
            "PROBE read bytes: {:.3} ms ({:.1} GB/s)   slice: {:.3} ms ({:.1} GB/s)   ratio {:.2}x",
            best_bytes * 1e3,
            gbs(weight_bytes, best_bytes),
            best_slice * 1e3,
            gbs(weight_bytes, best_slice),
            best_slice / best_bytes,
        );
    }

    /// The two fallback paths end to end, against the same arithmetic over
    /// the `&[f32]` slice the bytes-only change replaced.
    #[test]
    #[ignore = "microbenchmark"]
    fn bench_forward_f32_rows_scalar_and_ggml() {
        let (values, bytes) = weights();
        let input: Vec<f32> = (0..N_IN)
            .map(|i| (((i * 29 + 7) % 73) as f32 - 36.0) * 0.001)
            .collect();
        let mut output = vec![0.0f32; N_OUT];

        let mut best_scalar = f64::INFINITY;
        let mut best_ggml = f64::INFINITY;
        let mut best_slice = f64::INFINITY;
        for _ in 0..10 {
            let start = Instant::now();
            super::scalar::forward_f32_rows(&bytes, &input, &mut output, N_IN, N_OUT, 0, 1);
            best_scalar = best_scalar.min(start.elapsed().as_secs_f64());

            let start = Instant::now();
            super::ggml::forward_f32_rows_ggml(&bytes, &input, &mut output, N_IN, 0, N_OUT);
            best_ggml = best_ggml.min(start.elapsed().as_secs_f64());

            // The shape before the bytes-only change: the same dot product
            // over an `&[f32]` slice.
            let start = Instant::now();
            for (row, out) in output.iter_mut().enumerate() {
                let row_off = row * N_IN;
                let mut sum = 0.0f32;
                for col in 0..N_IN {
                    sum += values[row_off + col] * input[col];
                }
                *out = sum;
            }
            best_slice = best_slice.min(start.elapsed().as_secs_f64());
        }
        let weight_bytes = bytes.len();
        println!(
            "PROBE scalar: {:.3} ms ({:.1} GB/s)   ggml: {:.3} ms ({:.1} GB/s)   \
             slice reference: {:.3} ms ({:.1} GB/s)",
            best_scalar * 1e3,
            gbs(weight_bytes, best_scalar),
            best_ggml * 1e3,
            gbs(weight_bytes, best_ggml),
            best_slice * 1e3,
            gbs(weight_bytes, best_slice),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn borrowed_unaligned_weights_support_vector_and_scalar_tails() {
        // A packed file can place the F32 tensor after a two-byte value.
        // Width 19 exercises the scalar remainder of 4-, 8- and 16-wide dots.
        const WIDTH: usize = 19;
        let mut storage = [0u32; WIDTH * 2 + 1];
        let bytes = &mut bytemuck::cast_slice_mut::<_, u8>(&mut storage)[2..2 + 8 * WIDTH];
        for (i, cell) in bytes.chunks_exact_mut(4).enumerate() {
            let weight = if i < WIDTH { 1.0f32 } else { -2.0 };
            cell.copy_from_slice(&weight.to_le_bytes());
        }
        let kernel = F32Kernel::from_le_bytes(bytes, WIDTH, 2).unwrap();
        let input = [1.0; WIDTH];
        let mut row = [0.0; 2];
        kernel.forward(&input, &mut row, WIDTH, 2);
        assert_eq!(row, [19.0, -38.0]);
        row.fill(f32::NAN);
        kernel.forward_prepared_ggml(&input, &[], &[], None, &mut row, WIDTH, 2, 0, 1);
        assert_eq!(row, [19.0, -38.0]);
        kernel.forward_prequantized(&[2; WIDTH], &[1.0], &mut row, WIDTH, 2, 0, 1);
        assert_eq!(row, [38.0, -76.0]);
        let mut batch = [0.0; 8];
        kernel.forward_batched(&[1.0; WIDTH * 4], &mut batch, WIDTH, 2);
        for pair in batch.chunks_exact(2) {
            assert_eq!(pair, [19.0, -38.0]);
        }
    }

    #[test]
    fn prepared_f32_uses_the_same_dispatch_as_direct_forward() {
        let mut input = [0.0f32; 64];
        input[0] = 16_777_216.0;
        input[4] = 1.0;
        input[8] = -16_777_216.0;
        input[12] = 1.0;
        let kernel = F32Kernel::new(vec![1.0; 64 * 3], 64, 3);
        let mut expected = [0.0; 3];
        kernel.forward(&input, &mut expected, 64, 3);
        for worker in 0..5 {
            let mut output = [f32::NAN; 3];
            kernel.forward_prepared(&input, &[], &[], None, &mut output, 64, 3, worker, 5);
            for row in 0..3 {
                if (3 * worker / 5..3 * (worker + 1) / 5).contains(&row) {
                    assert_eq!(output[row].to_bits(), expected[row].to_bits());
                } else {
                    assert!(output[row].is_nan());
                }
            }
        }
    }

    #[test]
    fn ggml_prepared_f32_writes_only_assigned_rows() {
        let kernel = F32Kernel::new(vec![1.0; 16 * 4], 16, 4);
        let mut output = [-1.0; 4];

        kernel.forward_prepared_ggml(&[2.0; 16], &[], &[], None, &mut output, 16, 4, 1, 2);

        assert_eq!(output, [-1.0, -1.0, 32.0, 32.0]);
    }

    #[test]
    fn f32_kernel_row_sum() {
        let w = vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
        let input = [1.0f32, 1.0, 1.0];
        let mut output = [0.0f32; 2];

        let kernel = F32Kernel::new(w, 0, 0);
        kernel.forward(&input, &mut output, 3, 2);

        assert_eq!(output, [6.0, 15.0]);
    }

    #[test]
    fn f32_kernel_weighted_input() {
        let w = vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
        let input = [10.0f32, 20.0, 30.0];
        let mut output = [0.0f32; 2];

        let kernel = F32Kernel::new(w, 0, 0);
        kernel.forward(&input, &mut output, 3, 2);

        assert_eq!(output, [140.0, 320.0]);
    }

    /// The owned kernel hands back the matrix it was given.
    ///
    /// Before the storage split, `new` copied the matrix into little-endian
    /// bytes (a transient second copy) and `f32_slice` decoded a **third**
    /// copy whenever the byte buffer was not four-byte aligned.
    #[test]
    fn the_owned_kernel_hands_back_the_matrix_it_was_given() {
        let values: Vec<f32> = (0..64).map(|index| index as f32 * 0.5).collect();
        let pointer = values.as_ptr();
        let kernel = F32Kernel::new(values, 8, 8);
        assert_eq!(
            kernel.f32_slice().expect("the matrix").as_ptr(),
            pointer,
            "the owned matrix was copied"
        );
        // The byte view is still there for the matmul and device paths, and
        // it is the little-endian form of the same numbers.
        let bytes = kernel.weight_bytes().expect("the bytes");
        assert_eq!(bytes.len(), 8 * 8 * 4);
        assert_eq!(f32_at(bytes, 3), 1.5);
        // It is derived once: the pointer does not move between calls.
        assert_eq!(
            kernel.weight_bytes().expect("the bytes").as_ptr(),
            bytes.as_ptr()
        );
    }

    #[test]
    fn borrowed_f32_preserves_owned_kernel_bits_without_copying() {
        let values: Vec<f32> = (0..64).map(|i| (i as f32 - 23.) / 7.).collect();
        let le_bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        let bytes = if cfg!(target_endian = "little") {
            bytemuck::cast_slice(&values)
        } else {
            &le_bytes
        };
        let borrowed = F32Kernel::from_le_bytes(bytes, 16, 4).unwrap();
        if cfg!(target_endian = "little") {
            assert_eq!(borrowed.f32_slice().unwrap().as_ptr(), values.as_ptr());
        }
        let owned = F32Kernel::new(values.clone(), 16, 4);
        let input = vec![0.3; 32];
        let (mut actual, mut expected) = (vec![0.; 8], vec![0.; 8]);
        borrowed.forward_batched(&input, &mut actual, 16, 4);
        owned.forward_batched(&input, &mut expected, 16, 4);
        assert_eq!(
            actual.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        assert!(F32Kernel::from_le_bytes(&bytes[..bytes.len() - 1], 16, 4).is_none());
        let mut unaligned = vec![0];
        unaligned.extend_from_slice(bytes);
        let fallback = F32Kernel::from_le_bytes(&unaligned[1..], 16, 4).unwrap();
        assert_eq!(fallback.f32_slice().unwrap(), values);
    }

    #[test]
    fn from_le_bytes_borrows_the_gguf_slice() {
        let values: Vec<f32> = (0..16).map(|i| i as f32 * 0.25).collect();
        let bytes = bytemuck::cast_slice(&values);
        let kernel = F32Kernel::from_le_bytes(bytes, 4, 4).unwrap();
        assert_eq!(kernel.weight_bytes().unwrap().as_ptr(), bytes.as_ptr());
        #[cfg(target_endian = "little")]
        assert_eq!(kernel.f32_slice().unwrap().as_ptr(), values.as_ptr());
    }

    #[test]
    fn from_f32_slice_borrows_the_in_memory_values() {
        let values: Vec<f32> = (0..16).map(|i| i as f32 * 0.5).collect();
        let kernel = F32Kernel::from_f32_slice(&values, 4, 4);
        #[cfg(target_endian = "little")]
        assert_eq!(
            kernel.weight_bytes().unwrap().as_ptr(),
            values.as_ptr() as *const u8
        );
        assert_eq!(kernel.f32_slice().unwrap(), values);
    }

    #[test]
    fn f32_kernel_batched_default_loop() {
        let w = vec![1.0f32, 2.0, 3.0, 4.0];
        let input = [1.0f32, 1.0, 2.0, 2.0, 3.0, 3.0];
        let mut output = [0.0f32; 6];

        let kernel = F32Kernel::new(w, 0, 0);
        kernel.forward_batched(&input, &mut output, 2, 2);

        assert_eq!(output, [3.0, 7.0, 6.0, 14.0, 9.0, 21.0]);
    }
}
