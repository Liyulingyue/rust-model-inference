//! Matmul kernel abstraction.
//!
//! Module layout:
//! - `Kernel` trait — per-dtype matmul dispatch interface (`trait.rs`)
//! - `QuantizedTensor<'a>` — borrowed weight enum, zero-copy from mmap
//!   (`quantized_tensor.rs`)
//! - `QTensorOwned` — reserved owned weight enum for fuse / batch /
//!   weight-side transforms (`qtensor_owned.rs`); do not use for ordinary
//!   model weights because loading it copies the tensor bytes
//! - per-dtype SIMD kernels: `f16`, `f32`, `q4_0`, `q4_1`, `q4_k`, `q5_k`,
//!   `q6_k`, `q8_0`
//!
//! Hot path: `Kernel::forward_prequantized` → per-dtype SIMD kernel.
//! Fuse path (FFN gate+up, attention QKV): `QTensorOwned::fuse_vstack`.
//!
//! Design rule (R1): a single weight enum (`QuantizedTensor<'a>`) is used
//! on the hot path; `QTensorOwned` exists only for cases that need to own
//! weight bytes. Future sharded / distributed inference should add a
//! `Sharded` variant to `QuantizedTensor<'a>` rather than introduce a new
//! top-level type.

pub mod bf16;
pub mod f16;
pub mod f32;
pub mod i2_s;
pub mod iq4_nl;
pub mod iq4_xs;
pub mod mlx_affine;
pub mod nvfp4;
pub(crate) mod ordered;
pub mod q1_0;
pub mod q2_k;
pub mod q3_k;
pub mod q4_0;
pub mod q4_1;
pub mod q4_k;
pub mod q5_0;
pub mod q5_1;
pub mod q5_k;
pub mod q6_k;
pub mod q8_0;
pub mod simd_avx2;
pub mod simd_avx512;
pub mod trellis;

mod qtensor_owned;
mod quantized_tensor;
mod trait_;
#[cfg(feature = "vulkan")]
pub(crate) mod vulkan;
mod weight_only;

/// Whether `RMI_F32_ACTIVATIONS` asks for f32 (unquantised) activations.
///
/// Read once per process, like [`crate::ops::scalar_mode`].
pub(crate) fn f32_activations() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| std::env::var_os("RMI_F32_ACTIVATIONS").is_some())
}

/// Batched Q8_K dot product with cache tiling over output rows and tokens.
///
/// `q8k` holds `n_tokens * blocks` activation blocks and `weight` holds
/// `n_out` rows of `row_bytes`. Walking one output row across the whole
/// batch streams the activation matrix once per row; tiling keeps a small
/// activation slab hot while a tile of weight rows walks it, cutting the
/// activation traffic by roughly `OUT_TILE`.
pub(crate) fn dot_batched_rows<F>(
    weight: &[u8],
    q8k: &[crate::ops::quant::BlockQ8K],
    output: &mut [f32],
    n_tokens: usize,
    blocks: usize,
    n_out: usize,
    row_bytes: usize,
    dot: F,
) where
    F: Fn(&[u8], &[crate::ops::quant::BlockQ8K]) -> f32,
{
    const OUT_TILE: usize = 64;
    const TOKEN_TILE: usize = 64;
    debug_assert_eq!(q8k.len(), n_tokens * blocks);
    debug_assert!(weight.len() >= n_out * row_bytes);
    debug_assert!(output.len() >= n_tokens * n_out);
    for out_base in (0..n_out).step_by(OUT_TILE) {
        let out_end = (out_base + OUT_TILE).min(n_out);
        for token_base in (0..n_tokens).step_by(TOKEN_TILE) {
            let token_end = (token_base + TOKEN_TILE).min(n_tokens);
            for out_idx in out_base..out_end {
                let row = &weight[out_idx * row_bytes..(out_idx + 1) * row_bytes];
                for token in token_base..token_end {
                    let q8 = &q8k[token * blocks..(token + 1) * blocks];
                    output[token * n_out + out_idx] = dot(row, q8);
                }
            }
        }
    }
}

/// The activation quantisation a weight's kernel reads.
///
/// A group of projections may only mix weights that agree here: the Q8_K
/// family and the Q8_0 family round the activation differently, so a group
/// that mixed them would have to quantise the input twice to keep each
/// weight's arithmetic.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum ActivationFormat {
    /// The kernel reads the f32 input directly.
    Direct,
    /// The kernel reads a Q8_0-quantised activation.
    Q8_0,
    /// The kernel reads a Q8_K-quantised activation.
    Q8K,
}

pub(crate) struct PreparedRows {
    max_rows: usize,
    max_n_in: usize,
    rows: usize,
    n_in: usize,
    need_q8: bool,
    need_q8k: bool,
    /// Skip activation quantisation and run the kernel on f32 rows.
    ///
    /// The quantised fast paths lose ~1e-3 relative accuracy per projection
    /// because the *activation* is rounded to Q8_0/Q8_K. That is the right
    /// default for throughput, but a parity harness comparing against a
    /// reference implementation that multiplies f32 activations by dequantised
    /// weights needs the unquantised form. Off unless [`Self::prepare_f32`] is
    /// used, so every existing caller keeps its current arithmetic.
    dequant: bool,
    /// Reduce K dots in integer blocks before applying the floating-point scale.
    pub(crate) blockwise_k: bool,
    q8: Vec<u8>,
    scales: Vec<f32>,
    q8k: Vec<crate::ops::quant::BlockQ8K>,
}

impl PreparedRows {
    pub(crate) fn new(max_rows: usize, max_n_in: usize) -> Self {
        Self {
            max_rows,
            max_n_in,
            rows: 0,
            n_in: 0,
            need_q8: false,
            need_q8k: false,
            blockwise_k: false,
            dequant: false,
            q8: Vec::new(),
            scales: Vec::new(),
            q8k: Vec::new(),
        }
    }

    /// Largest `rows` chunk the buffer can hold.
    pub(crate) fn max_rows(&self) -> usize {
        self.max_rows
    }

    pub(crate) fn prepare(
        &mut self,
        input: &[f32],
        rows: usize,
        n_in: usize,
        need_q8: bool,
        need_q8k: bool,
    ) -> Result<(), String> {
        if rows == 0 || n_in == 0 {
            return Err("prepared rows require non-zero rows and width".into());
        }
        if rows > self.max_rows || n_in > self.max_n_in {
            return Err(format!(
                "prepared rows shape {rows}x{n_in} exceeds maximum {}x{}",
                self.max_rows, self.max_n_in
            ));
        }
        let input_len = rows
            .checked_mul(n_in)
            .ok_or("prepared rows input shape overflow")?;
        if input.len() != input_len {
            return Err(format!(
                "prepared rows input length mismatch: expected {input_len}, got {}",
                input.len()
            ));
        }
        // `RMI_F32_ACTIVATIONS=1` keeps activations in f32 and runs the kernels
        // on dequantised weights instead of rounding the activations to Q8_0 /
        // Q8_K. Opt-in, read once per process, same shape as `RMI_SCALAR`: the
        // default quantised path is unchanged. Used to compare against reference
        // implementations that multiply f32 activations (a quantised activation
        // is ~1e-3 relative away from that, which is invisible for a chat model
        // but not for a 4-step flow model).
        if f32_activations() {
            self.rows = rows;
            self.n_in = n_in;
            self.need_q8 = false;
            self.need_q8k = false;
            self.dequant = true;
            return Ok(());
        }
        if need_q8k && !n_in.is_multiple_of(crate::ops::quant::QK_K) {
            return Err(format!(
                "Q8_K activation width {n_in} must be divisible by {}",
                crate::ops::quant::QK_K
            ));
        }

        if need_q8 {
            let blocks = n_in.div_ceil(32);
            let scale_count = rows
                .checked_mul(blocks)
                .ok_or("prepared rows Q8 scale shape overflow")?;
            self.q8.resize(input_len, 0);
            self.scales.resize(scale_count, 0.0);
            for row in 0..rows {
                crate::ops::quantize_q8_0_into(
                    &input[row * n_in..(row + 1) * n_in],
                    n_in,
                    &mut self.q8[row * n_in..(row + 1) * n_in],
                    &mut self.scales[row * blocks..(row + 1) * blocks],
                );
            }
        }
        if need_q8k {
            let blocks = n_in / crate::ops::quant::QK_K;
            let q8k_count = rows
                .checked_mul(blocks)
                .ok_or("prepared rows Q8_K shape overflow")?;
            self.q8k.resize(
                q8k_count,
                crate::ops::quant::BlockQ8K {
                    d: 0.0,
                    qs: [0; crate::ops::quant::QK_K],
                    bsums: [0; crate::ops::quant::QK_K / 16],
                },
            );
            for row in 0..rows {
                crate::ops::quant::quantize_row_q8_k_into(
                    &input[row * n_in..(row + 1) * n_in],
                    &mut self.q8k[row * blocks..(row + 1) * blocks],
                );
            }
        }

        self.rows = rows;
        self.n_in = n_in;
        self.need_q8 = need_q8;
        self.need_q8k = need_q8k;
        self.dequant = false;
        Ok(())
    }

    /// Record the row geometry without quantising the activations.
    ///
    /// Use with [`Self::matmul_group`]; each row is handed to the kernel as
    /// f32, so the result matches a reference that dequantises the weights and
    /// keeps the activations in f32.
    pub(crate) fn prepare_f32(
        &mut self,
        input: &[f32],
        rows: usize,
        n_in: usize,
    ) -> Result<(), String> {
        if rows == 0 || n_in == 0 {
            return Err("prepared rows require non-zero rows and width".into());
        }
        if rows > self.max_rows || n_in > self.max_n_in {
            return Err(format!(
                "prepared rows shape {rows}x{n_in} exceeds maximum {}x{}",
                self.max_rows, self.max_n_in
            ));
        }
        let input_len = rows
            .checked_mul(n_in)
            .ok_or("prepared rows input shape overflow")?;
        if input.len() != input_len {
            return Err(format!(
                "prepared rows input length mismatch: expected {input_len}, got {}",
                input.len()
            ));
        }
        self.rows = rows;
        self.n_in = n_in;
        self.need_q8 = false;
        self.need_q8k = false;
        self.dequant = true;
        Ok(())
    }

    pub(crate) fn matmul(
        &self,
        weight: &Weight<'_>,
        input: &[f32],
        output: &mut [f32],
        pool: &crate::core::thread_pool::ComputePool,
    ) -> Result<(), String> {
        self.matmul_group(input, [(weight, output)], pool)
    }

    pub(crate) fn matmul_group<const N: usize>(
        &self,
        input: &[f32],
        mut projections: [(&Weight<'_>, &mut [f32]); N],
        pool: &crate::core::thread_pool::ComputePool,
    ) -> Result<(), String> {
        let input_len = self
            .rows
            .checked_mul(self.n_in)
            .ok_or("prepared matmul input shape overflow")?;
        if self.rows == 0 || input.len() != input_len {
            return Err("prepared matmul input shape mismatch".into());
        }
        for (weight, output) in &projections {
            if weight.n_in != self.n_in {
                return Err("prepared rows do not match weight input width".into());
            }
            if !self.dequant
                && ((weight.needs_q8_0_activation() && !self.need_q8)
                    || (weight.uses_q8_k() && !self.need_q8k))
            {
                return Err("prepared activation format does not match weight".into());
            }
            let output_len = self
                .rows
                .checked_mul(weight.n_out)
                .ok_or("prepared matmul output shape overflow")?;
            if output.len() != output_len {
                return Err("prepared matmul output shape mismatch".into());
            }
        }

        if self.dequant {
            // f32 activations, weights dequantised inside the kernel: the
            // reference-arithmetic path. Sequential on purpose -- this exists
            // for parity harnesses, not throughput, and avoiding the raw-pointer
            // worker pattern keeps it obviously free of aliasing hazards.
            let n_in = self.n_in;
            for row in 0..self.rows {
                let input_row = &input[row * n_in..(row + 1) * n_in];
                for index in 0..N {
                    let weight = projections[index].0;
                    let n_out = weight.n_out;
                    let out = weight.matmul(input_row);
                    let output = &mut projections[index].1;
                    output[row * n_out..(row + 1) * n_out].copy_from_slice(&out);
                }
            }
            return Ok(());
        }

        let blocks = self.n_in.div_ceil(32);
        let q8k_blocks = self.n_in / crate::ops::quant::QK_K;
        let projections = projections.map(|(weight, output)| {
            #[cfg(feature = "vulkan")]
            let gpu_done = !(self.blockwise_k && weight.uses_q8_k())
                && weight.try_vulkan_rows(input, output, self.rows, Some(pool));
            #[cfg(not(feature = "vulkan"))]
            let gpu_done = false;
            (weight, output.as_mut_ptr(), gpu_done)
        });
        if projections.iter().all(|(_, _, done)| *done) {
            return Ok(());
        }
        #[cfg(feature = "vulkan")]
        let _cpu_scope = crate::core::thread_pool::ComputePool::disable_gpu_matmul_for_scope();
        // ARM Q4_0 uses the scalar dot contract. Other kernels, including the
        // x86 AVX2 contract, retain their original per-row execution.
        let batched_q4 = self.rows >= 4
            && self.need_q8
            && projections
                .iter()
                .filter(|(_, _, done)| !done)
                .all(|(weight, _, _)| weight.kernel.scalar_q4_0_bytes().is_some());
        // The Q8_0 weights can share their reads between the activation
        // rows of a batch. Without that a batched forward pass reads the
        // whole weight matrix once per token, which is what makes a batch
        // cost as much traffic as that many token-at-a-time passes.
        let batched_q8 = !batched_q4
            && self.rows >= 2
            && self.need_q8
            && projections
                .iter()
                .filter(|(_, _, done)| !done)
                .all(|(weight, _, _)| weight.kernel.batchable_q8_0_bytes().is_some());
        pool.compute(|ith, nth| {
            if batched_q4 {
                for (weight, output_ptr, gpu_done) in projections {
                    if gpu_done {
                        continue;
                    }
                    // SAFETY: output lengths were checked above. Each worker
                    // owns disjoint columns in every row; no full-output
                    // mutable slice is constructed while workers are active.
                    unsafe {
                        q4_0::scalar::matmul_q4_0_batched_scalar_range(
                            weight.kernel.scalar_q4_0_bytes().unwrap(),
                            &self.q8,
                            &self.scales,
                            output_ptr,
                            self.n_in,
                            weight.n_out,
                            self.rows,
                            ith,
                            nth,
                        );
                    }
                }
                return;
            }
            if batched_q8 {
                for (weight, output_ptr, gpu_done) in projections {
                    if gpu_done {
                        continue;
                    }
                    // SAFETY: the output lengths were checked above (the
                    // buffer holds `rows * n_out` values) and each worker
                    // owns a disjoint column range of every row.
                    unsafe {
                        q8_0::dispatch::matmul_q8_0_quantized_batched_range(
                            weight.kernel.batchable_q8_0_bytes().unwrap(),
                            &self.q8,
                            &self.scales,
                            std::slice::from_raw_parts_mut(output_ptr, self.rows * weight.n_out),
                            self.n_in,
                            weight.n_out,
                            self.rows,
                            ith,
                            nth,
                        );
                    }
                }
                return;
            }
            // Token-tiled batching: kernels that opt in process their whole
            // row range for ALL activation rows in one call, keeping the
            // weight panel and the input panel resident in L2 instead of
            // re-streaming the weight matrix once per token. Without an
            // explicit `prefer_ordered_batches` request the per-(row, token)
            // values stay bit-identical to the per-token loop below; an
            // ordered kernel keeps the input order on purpose.
            // Single-token calls keep the generic loop.
            let tiled_batched = !batched_q4
                && !batched_q8
                && self.rows >= 2
                && projections
                    .iter()
                    .filter(|(_, _, done)| !done)
                    .all(|(weight, _, _)| weight.kernel.supports_token_tiled_batching(self.n_in));
            if tiled_batched {
                // Already inside the pool.compute worker closure: (ith, nth)
                // is this worker's row partition. Calling pool.compute here
                // again would deadlock against the pool we are occupying.
                for (weight, output_ptr, gpu_done) in projections {
                    if gpu_done {
                        continue;
                    }
                    let per_thread = (weight.n_out + nth - 1) / nth;
                    let row_start = ith * per_thread;
                    let row_end = (row_start + per_thread).min(weight.n_out);
                    if row_start >= row_end {
                        continue;
                    }
                    // SAFETY: output lengths were checked above (the
                    // buffer holds `rows * n_out` values) and each worker
                    // owns a disjoint row range of every token row — the
                    // audited alias pattern of
                    // docs/develop/PARALLEL_MATMUL_SAFETY.md §4.
                    let out = unsafe {
                        std::slice::from_raw_parts_mut(output_ptr, self.rows * weight.n_out)
                    };
                    let tiled = weight.kernel.forward_batched_rows(
                        input,
                        out,
                        self.n_in,
                        weight.n_out,
                        self.rows,
                        row_start,
                        row_end,
                    );
                    debug_assert!(tiled, "tiled_batched group members must opt in");
                }
                return;
            }
            let mut output_ptrs = projections.map(|(_, output_ptr, _)| output_ptr);
            for row in 0..self.rows {
                let input_row = &input[row * self.n_in..(row + 1) * self.n_in];
                let q8 = if self.need_q8 {
                    &self.q8[row * self.n_in..(row + 1) * self.n_in]
                } else {
                    &[]
                };
                let scales = if self.need_q8 {
                    &self.scales[row * blocks..(row + 1) * blocks]
                } else {
                    &[]
                };
                for ((weight, _, gpu_done), output_ptr) in projections.iter().zip(&mut output_ptrs)
                {
                    if *gpu_done {
                        continue;
                    }
                    let q8k = weight
                        .uses_q8_k()
                        .then(|| &self.q8k[row * q8k_blocks..(row + 1) * q8k_blocks]);
                    // SAFETY: `*output_ptr` is shared across workers via the
                    // closure capture, but each worker iterates `self.rows`
                    // serially within its own stack frame and only constructs
                    // a per-row `&mut [f32]` here. The kernel writes to its
                    // `[start, end)` partition via `(ith, nth)`, so the actual
                    // writes are disjoint across workers. Audited alias
                    // pattern — see
                    // `docs/develop/PARALLEL_MATMUL_SAFETY.md` §4.
                    let row_ptr = *output_ptr;
                    *output_ptr = unsafe { output_ptr.add(weight.n_out) };
                    #[cfg(target_arch = "aarch64")]
                    if self.blockwise_k
                        && q8k.is_some_and(|blocks| {
                            let chunk = weight.n_out.div_ceil(nth);
                            let start = (ith * chunk).min(weight.n_out);
                            let end = (start + chunk).min(weight.n_out);
                            // SAFETY: workers borrow only their disjoint columns.
                            let out = unsafe {
                                std::slice::from_raw_parts_mut(row_ptr.add(start), end - start)
                            };
                            crate::ops::quant::neon_k::block_projection(weight, blocks, out, start)
                        })
                    {
                        continue;
                    }
                    let output_row =
                        unsafe { std::slice::from_raw_parts_mut(row_ptr, weight.n_out) };
                    weight.kernel.forward_prepared(
                        input_row,
                        q8,
                        scales,
                        q8k,
                        output_row,
                        self.n_in,
                        weight.n_out,
                        ith,
                        nth,
                    );
                }
            }
        });
        Ok(())
    }

    pub(crate) fn bytes(&self) -> usize {
        self.q8.capacity()
            + self.scales.capacity() * std::mem::size_of::<f32>()
            + self.q8k.capacity() * std::mem::size_of::<crate::ops::quant::BlockQ8K>()
    }

    #[cfg(test)]
    pub(crate) fn q8_capacity_for_test(&self) -> usize {
        self.q8.capacity()
    }

    #[cfg(test)]
    pub(crate) fn q8_ptr_for_test(&self) -> *const u8 {
        self.q8.as_ptr()
    }
}

/// One output row of a prepared projection in a multi-projection CPU dispatch.
pub(crate) struct PreparedMatmulJob<'weight, 'tensor, 'prepared, 'input, 'output> {
    pub(crate) weight: &'weight Weight<'tensor>,
    pub(crate) prepared: &'prepared PreparedRows,
    pub(crate) input: &'input [f32],
    pub(crate) row: usize,
    pub(crate) output: &'output mut [f32],
}

#[derive(Clone, Copy)]
struct PreparedJobPtr<'weight, 'tensor, 'prepared, 'input> {
    weight: &'weight Weight<'tensor>,
    input: &'input [f32],
    q8: &'prepared [u8],
    scales: &'prepared [f32],
    q8k: &'prepared [crate::ops::quant::BlockQ8K],
    output: *mut f32,
}

/// Run independent single-row projections through one CPU pool dispatch.
///
/// The kernels still receive the same prepared activation bytes and the same
/// row partition as [`PreparedRows::matmul_group`]. Grouping the projections
/// only removes the per-projection thread-pool hand-off; it does not change a
/// dot product or its accumulation order. GPU offload is deliberately left to
/// the caller's existing grouped path.
pub(crate) fn matmul_prepared_jobs(
    jobs: &mut [PreparedMatmulJob<'_, '_, '_, '_, '_>],
    pool: &crate::core::thread_pool::ComputePool,
) -> Result<(), String> {
    if jobs.is_empty() {
        return Ok(());
    }
    let mut prepared_jobs = Vec::with_capacity(jobs.len());
    for job in jobs.iter_mut() {
        let prepared = job.prepared;
        if prepared.dequant {
            return Err("prepared job dispatch requires quantized activations".into());
        }
        if prepared.rows == 0 || prepared.n_in == 0 || job.row >= prepared.rows {
            return Err("prepared job row is outside the prepared activation".into());
        }
        if job.weight.n_in != prepared.n_in {
            return Err("prepared job input width does not match weight".into());
        }
        if (job.weight.needs_q8_0_activation() && !prepared.need_q8)
            || (job.weight.uses_q8_k() && !prepared.need_q8k)
        {
            return Err("prepared job activation format does not match weight".into());
        }
        let input_len = prepared
            .rows
            .checked_mul(prepared.n_in)
            .ok_or("prepared job input shape overflow")?;
        if job.input.len() != input_len {
            return Err("prepared job input shape mismatch".into());
        }
        if job.output.len() != job.weight.n_out {
            return Err("prepared job output shape mismatch".into());
        }

        let n_in = prepared.n_in;
        let q8_blocks = n_in.div_ceil(32);
        let q8k_blocks = n_in / crate::ops::quant::QK_K;
        let row = job.row;
        let q8 = if prepared.need_q8 {
            &prepared.q8[row * n_in..(row + 1) * n_in]
        } else {
            &[][..]
        };
        let scales = if prepared.need_q8 {
            &prepared.scales[row * q8_blocks..(row + 1) * q8_blocks]
        } else {
            &[][..]
        };
        let q8k = if prepared.need_q8k {
            &prepared.q8k[row * q8k_blocks..(row + 1) * q8k_blocks]
        } else {
            &[][..]
        };
        prepared_jobs.push(PreparedJobPtr {
            weight: job.weight,
            input: &job.input[row * n_in..(row + 1) * n_in],
            q8,
            scales,
            q8k,
            output: job.output.as_mut_ptr(),
        });
    }

    #[cfg(feature = "vulkan")]
    let _cpu_scope = crate::core::thread_pool::ComputePool::disable_gpu_matmul_for_scope();
    pool.compute(|ith, nth| {
        for job in &prepared_jobs {
            let n_out = job.weight.n_out;
            // SAFETY: every output was validated to be one row of `n_out`
            // values, and each worker writes only its kernel-defined row
            // partition. This is the audited alias pattern of
            // `docs/develop/PARALLEL_MATMUL_SAFETY.md` §4.
            let output = unsafe { std::slice::from_raw_parts_mut(job.output, n_out) };
            job.weight.kernel.forward_prepared(
                job.input,
                job.q8,
                job.scales,
                (!job.q8k.is_empty()).then_some(job.q8k),
                output,
                job.weight.n_in,
                n_out,
                ith,
                nth,
            );
        }
    });
    Ok(())
}

/// A model weight whose concrete kernel is selected once at load time.
///
/// The kernel retains the borrowed GGUF bytes, so wrapping a
/// [`QuantizedTensor`] keeps the mmap-backed zero-copy representation.
///
/// The metadata fields (`ggml_type`, `n_in`, `n_out`) are populated once
/// at construction time and enable introspection (logging, validation,
/// pre-fuse / pre-transform assertions) without re-dispatching through
/// the kernel. They do **not** enable fuse or weight-side transforms —
/// those still require raw byte access via [`QuantizedTensor`] or
/// [`QTensorOwned`].
pub struct Weight<'a> {
    pub kernel: Box<dyn Kernel + 'a>,
    pub ggml_type: crate::core::tensor::GGMLType,
    pub n_in: usize,
    pub n_out: usize,
}

impl<'a> Weight<'a> {
    pub fn from_f32_bytes(bytes: &'a [u8], n_in: usize, n_out: usize) -> Option<Self> {
        let kernel: Box<dyn Kernel + 'a> =
            Box::new(f32::F32Kernel::from_le_bytes(bytes, n_in, n_out)?);
        let ggml_type = crate::core::tensor::GGMLType::F32;
        #[cfg(feature = "vulkan")]
        let kernel = vulkan::VulkanKernel::wrap(kernel, ggml_type);
        Some(Self {
            kernel,
            ggml_type,
            n_in,
            n_out,
        })
    }

    pub fn from_quantized(tensor: QuantizedTensor<'a>) -> Self {
        let ggml_type = tensor.ggml_type();
        let n_in = tensor.n_in();
        let n_out = tensor.n_rows();
        let kernel = tensor.into_kernel();
        #[cfg(feature = "vulkan")]
        let kernel = vulkan::VulkanKernel::wrap(kernel, ggml_type);
        Self {
            kernel,
            ggml_type,
            n_in,
            n_out,
        }
    }

    pub(crate) fn uses_q8_k(&self) -> bool {
        use crate::core::tensor::GGMLType;

        matches!(
            self.ggml_type,
            GGMLType::Q2K
                | GGMLType::Q3K
                | GGMLType::Q4K
                | GGMLType::Q5K
                | GGMLType::Q6K
                | GGMLType::IQ1_S
                | GGMLType::IQ1_M
                | GGMLType::IQ2_XXS
                | GGMLType::IQ2_XS
                | GGMLType::IQ2_S
                | GGMLType::IQ3_XXS
                | GGMLType::IQ3_S
                | GGMLType::IQ4_NL
                | GGMLType::IQ4_XS
        ) && !self.kernel.keeps_f32_activation()
    }

    pub(crate) fn needs_q8_0_activation(&self) -> bool {
        matches!(
            self.ggml_type,
            crate::core::tensor::GGMLType::Q4_0
                | crate::core::tensor::GGMLType::Q4_1
                | crate::core::tensor::GGMLType::Q5_0
                | crate::core::tensor::GGMLType::Q5_1
                | crate::core::tensor::GGMLType::Q8_0
                | crate::core::tensor::GGMLType::Q1_0
                | crate::core::tensor::GGMLType::NVFP4
        ) && !self.kernel.keeps_f32_activation()
    }

    /// Whether the caller's scratch can hold the activation this kernel
    /// reads.
    ///
    /// The scratch is a hand-written contract: the caller hands over three
    /// buffers and the entry writes the quantised activation into them. The
    /// lengths are runtime values, so nothing but a check stops a caller
    /// that sized the scratch for a narrower projection -- and the check has
    /// to be here, because the alternative is an "index out of bounds" that
    /// says nothing about the cause.
    ///
    /// The grouped entries have the same contract with a second dimension:
    /// they need one activation per member, not one per group.
    fn check_scratch_holds_the_activation(
        &self,
        n_in: usize,
        q8k_buf: &[crate::ops::quant::BlockQ8K],
        q8_buf: &[u8],
        scale_buf: &[f32],
    ) {
        match self.activation_format() {
            // A type with no prepared-matmul path is rejected by the match
            // in the caller, with its own message.
            None => {}
            // The kernel reads the f32 activation directly.
            Some(ActivationFormat::Direct) => {}
            Some(ActivationFormat::Q8_0) => {
                let scales = n_in.div_ceil(32);
                assert!(
                    q8_buf.len() >= n_in && scale_buf.len() >= scales,
                    "the projection scratch is too small: a {n_in}-wide Q8_0 activation needs \
                     {n_in} bytes and {scales} scales, the scratch has {} bytes and {} scales",
                    q8_buf.len(),
                    scale_buf.len(),
                );
            }
            Some(ActivationFormat::Q8K) => {
                let blocks = n_in.div_ceil(crate::ops::quant::QK_K);
                assert!(
                    q8k_buf.len() >= blocks,
                    "the projection scratch is too small: a {n_in}-wide Q8_K activation needs \
                     {blocks} super-blocks, the scratch has {}",
                    q8k_buf.len(),
                );
            }
        }
    }

    /// The activation quantisation this weight's prepared matmul reads.
    ///
    /// `None` for the types that have no prepared-matmul path at all -- the
    /// same types [`Self::quantize_and_matmul_with_scratch`] rejects.
    pub(crate) fn activation_format(&self) -> Option<ActivationFormat> {
        use crate::core::tensor::GGMLType;

        match self.ggml_type {
            ty if ty.trellis_bits().is_some() || self.kernel.keeps_f32_activation() => {
                Some(ActivationFormat::Direct)
            }
            GGMLType::F32 | GGMLType::F16 | GGMLType::BF16 | GGMLType::I32 => {
                Some(ActivationFormat::Direct)
            }
            // Q5_0 and Q5_1 read the Q8_0 activation the same way Q4_0
            // does, so they belong to this arm. Leaving them out made
            // `check_scratch_holds_the_activation` skip them (`None` means
            // "this type has no prepared path"), and the scratch contract
            // is a hand-written one -- see COMPLETED_NOTES §3.17.
            GGMLType::Q4_0
            | GGMLType::Q4_1
            | GGMLType::Q5_0
            | GGMLType::Q5_1
            | GGMLType::Q8_0
            | GGMLType::Q1_0 => Some(ActivationFormat::Q8_0),
            GGMLType::Q2K
            | GGMLType::Q3K
            | GGMLType::Q4K
            | GGMLType::Q5K
            | GGMLType::Q6K
            | GGMLType::IQ1_S
            | GGMLType::IQ1_M
            | GGMLType::IQ2_XXS
            | GGMLType::IQ2_XS
            | GGMLType::IQ2_S
            | GGMLType::IQ3_XXS
            | GGMLType::IQ3_S
            | GGMLType::IQ4_NL
            | GGMLType::IQ4_XS => Some(ActivationFormat::Q8K),
            _ => None,
        }
    }

    /// Quantize-then-matmul using caller-provided scratch buffers.
    ///
    /// Parallel path partitions `output` rows across workers. Each worker
    /// currently derives a full-length `&mut [f32]` slice and relies on the
    /// kernel's internal `row_range(ith, nth)` partition for disjoint
    /// writes — this is the alias pattern audited in
    /// `docs/develop/PARALLEL_MATMUL_SAFETY.md` §1. The disjointness
    /// invariant depends on every kernel `forward_prepared` /
    /// `forward_prequantized` honouring `(ith, nth)`.
    ///
    /// `output.len()` must equal `self.n_out`.
    pub fn quantize_and_matmul_with_scratch(
        &self,
        input: &[f32],
        q8k_buf: &mut [crate::ops::quant::BlockQ8K],
        q8_buf: &mut [u8],
        scale_buf: &mut [f32],
        output: &mut [f32],
        pool: &crate::core::thread_pool::ComputePool,
    ) {
        use crate::core::tensor::GGMLType;

        let n_in = input.len();
        let n_out = self.n_out;
        #[cfg(feature = "vulkan")]
        if self.try_vulkan_rows(input, output, 1, Some(pool)) {
            return;
        }
        #[cfg(feature = "vulkan")]
        let _cpu_scope = crate::core::thread_pool::ComputePool::disable_gpu_matmul_for_scope();
        // The scratch has to hold the activation this kernel reads. A
        // scratch that is too small would be indexed past its end, and the
        // panic would say "index out of bounds" -- which names the symptom,
        // not the cause. The check names the cause.
        self.check_scratch_holds_the_activation(n_in, q8k_buf, q8_buf, scale_buf);
        let (input_q8, input_scales, q8_k) = match self.ggml_type {
            ty if ty.trellis_bits().is_some() || self.kernel.keeps_f32_activation() => {
                (&[][..], &[][..], None)
            }
            GGMLType::F32 | GGMLType::F16 | GGMLType::BF16 | GGMLType::I32 => {
                (&[][..], &[][..], None)
            }
            GGMLType::Q4_0
            | GGMLType::Q4_1
            | GGMLType::Q5_0
            | GGMLType::Q5_1
            | GGMLType::Q8_0
            | GGMLType::Q1_0 => {
                let blocks = n_in.div_ceil(32);
                crate::ops::quantize_q8_0_into(
                    input,
                    n_in,
                    &mut q8_buf[..n_in],
                    &mut scale_buf[..blocks],
                );
                (&q8_buf[..n_in], &scale_buf[..blocks], None)
            }
            GGMLType::Q2K
            | GGMLType::Q3K
            | GGMLType::Q4K
            | GGMLType::Q5K
            | GGMLType::Q6K
            | GGMLType::IQ1_S
            | GGMLType::IQ1_M
            | GGMLType::IQ2_XXS
            | GGMLType::IQ2_XS
            | GGMLType::IQ2_S
            | GGMLType::IQ3_XXS
            | GGMLType::IQ3_S
            | GGMLType::IQ4_NL
            | GGMLType::IQ4_XS => {
                // The K-quant kernel reads the weight's row in whole
                // super-blocks, so a width that is not a multiple of 256
                // would lose its tail: the dot product would be missing
                // the last `n_in % 256` terms. The shared layer refuses
                // such a width (`PreparedRows::prepare`) and so does the
                // grouped entry; this path has to refuse it too rather
                // than compute a number that is quietly wrong.
                assert!(
                    n_in.is_multiple_of(crate::ops::quant::QK_K),
                    "K-quant projection width {n_in} is not a multiple of {}: the kernel reads \
                     whole super-blocks and would drop the tail",
                    crate::ops::quant::QK_K
                );
                // The quantiser rounds the width *up* to whole super-blocks,
                // so the slice has to be long enough for the rounded count.
                let blocks = n_in.div_ceil(crate::ops::quant::QK_K);
                crate::ops::quant::quantize_row_q8_k_into(input, &mut q8k_buf[..blocks]);
                (&[][..], &[][..], Some(&q8k_buf[..blocks]))
            }
            other => panic!("prepared matmul does not support {other:?}"),
        };

        let output_ptr = output.as_mut_ptr();
        pool.compute(|ith, nth| {
            let output = unsafe { std::slice::from_raw_parts_mut(output_ptr, n_out) };
            self.kernel.forward_prepared(
                input,
                input_q8,
                input_scales,
                q8_k,
                output,
                n_in,
                n_out,
                ith,
                nth,
            );
        });
    }

    pub fn matmul(&self, input: &[f32]) -> Vec<f32> {
        let n_out = self.n_out;
        let mut output = vec![0.0; n_out];
        self.kernel.forward(input, &mut output, input.len(), n_out);
        output
    }

    #[cfg(feature = "vulkan")]
    pub(crate) fn try_vulkan_rows(
        &self,
        input: &[f32],
        output: &mut [f32],
        rows: usize,
        pool: Option<&crate::core::thread_pool::ComputePool>,
    ) -> bool {
        self.kernel
            .try_forward_vulkan_rows(input, output, self.n_in, self.n_out, rows, pool)
    }

    /// Finish a whole projection before callers apply activations or residuals.
    pub(crate) fn matmul_prepared(
        &self,
        input: &[f32],
        q8: &[u8],
        scales: &[f32],
        q8k: Option<&[crate::ops::quant::BlockQ8K]>,
        output: &mut [f32],
        pool: &crate::core::thread_pool::ComputePool,
    ) {
        #[cfg(feature = "vulkan")]
        if self.try_vulkan_rows(input, output, 1, Some(pool)) {
            return;
        }
        #[cfg(feature = "vulkan")]
        let _cpu_scope = crate::core::thread_pool::ComputePool::disable_gpu_matmul_for_scope();
        let output_ptr = output.as_mut_ptr();
        let n_out = output.len();
        pool.compute(|ith, nth| {
            let output = unsafe { std::slice::from_raw_parts_mut(output_ptr, n_out) };
            self.kernel.forward_prepared(
                input,
                q8,
                scales,
                q8k,
                output,
                input.len(),
                n_out,
                ith,
                nth,
            );
        });
    }

    /// Whether this weight can serve [`embedding_lookup`] and therefore
    /// `LinearMode::WeightOnly`. See [`Kernel::supports_embedding_lookup`].
    ///
    /// [`embedding_lookup`]: Weight::embedding_lookup
    pub fn supports_embedding_lookup(&self) -> bool {
        self.kernel.supports_embedding_lookup()
    }

    pub fn embedding_lookup(&self, token_id: u32, out: &mut [f32]) {
        assert!(
            self.supports_embedding_lookup(),
            "embedding lookup does not support {:?}",
            self.ggml_type
        );
        self.kernel.embedding_lookup(token_id, self.n_in, out);
    }
}

/// Whether the caller's scratch can hold a group's activations.
///
/// The group entries index the scratch directly -- the Q8_0 bytes at
/// `index * n_in`, the scales at `index * blocks`, the Q8_K blocks at
/// `index * q8k_blocks` -- so a scratch that is too small would be indexed
/// past its end: a panic, not a fallback. The group's *shape* is checked
/// before anything is computed, but the capacity of the scratch was not, and
/// the capacity is the one requirement the grouping adds: the per-input
/// group needs one activation per projection, where the single-projection
/// path needs one.
///
/// A group that does not fit is refused, so the caller falls back to one
/// dispatch per projection -- which needs the smaller scratch and computes
/// the same thing.
fn check_group_scratch(
    format: ActivationFormat,
    n_in: usize,
    count: usize,
    q8k_buf: &[crate::ops::quant::BlockQ8K],
    q8_buf: &[u8],
    scale_buf: &[f32],
) -> Result<(), String> {
    let fits = match format {
        ActivationFormat::Direct => true,
        ActivationFormat::Q8_0 => {
            let blocks = n_in.div_ceil(32);
            count
                .checked_mul(n_in)
                .is_some_and(|need| q8_buf.len() >= need)
                && count
                    .checked_mul(blocks)
                    .is_some_and(|need| scale_buf.len() >= need)
        }
        ActivationFormat::Q8K => {
            let blocks = n_in.div_ceil(crate::ops::quant::QK_K);
            count
                .checked_mul(blocks)
                .is_some_and(|need| q8k_buf.len() >= need)
        }
    };
    if fits {
        return Ok(());
    }
    Err(format!(
        "grouped projection scratch is too small for {count} activation(s) of width {n_in} \
         (q8: {} bytes, scales: {}, q8_k: {} blocks)",
        q8_buf.len(),
        scale_buf.len(),
        q8k_buf.len(),
    ))
}

/// Quantize-then-matmul for a group of weights that share one activation.
///
/// One [`ComputePool::compute`] covers the whole group, so the group pays the
/// dispatch's fixed cost once instead of once per projection. That fixed cost
/// is what TODO-052 is about: a decode step that dispatches per projection
/// pays it hundreds of times per token, and on the Mellum 12B measurement it
/// was about half of the step.
///
/// The arithmetic is the per-projection arithmetic: the same activation
/// quantisation, the same kernel, the same `(ith, nth)` partition. Grouping
/// changes how often the pool is entered, not what is computed.
///
/// Every weight in the group must read the same activation format
/// ([`Weight::activation_format`]) and take the same input width, because the
/// activation is quantised once for the group.
///
/// The scratch has to hold that one activation: `q8_buf` needs `input.len()`
/// bytes, `scale_buf` needs `input.len().div_ceil(32)` scales, and `q8k_buf`
/// needs `input.len().div_ceil(QK_K)` blocks. A scratch that is too small is
/// refused (`Err`), not indexed past its end -- the caller falls back to one
/// dispatch per projection.
pub(crate) fn quantize_and_matmul_group(
    group: &mut [(&Weight<'_>, &mut [f32])],
    input: &[f32],
    q8k_buf: &mut [crate::ops::quant::BlockQ8K],
    q8_buf: &mut [u8],
    scale_buf: &mut [f32],
    pool: &crate::core::thread_pool::ComputePool,
) -> Result<(), String> {
    if group.is_empty() {
        return Ok(());
    }
    let n_in = input.len();
    // First pass: check that the group can be computed as one group. Nothing
    // is written here, so a group that is refused leaves the caller's buffers
    // untouched and the caller can fall back to one dispatch per projection.
    //
    // The shapes are checked **first**, before the activation format. The
    // shapes are what the caller controls -- a group whose members disagree
    // on the input width is a malformed group, and a malformed group is not
    // something a fallback can repair: the fallback has one shared input, so
    // a member that wants a different width has nothing to read. The format
    // is the other way round: a group that disagrees on it can still be
    // computed one projection at a time with the same arithmetic.
    for entry in group.iter() {
        let weight = entry.0;
        if weight.n_in != n_in {
            return Err("grouped projection input width mismatch".into());
        }
        if entry.1.len() != weight.n_out {
            return Err("grouped projection output length mismatch".into());
        }
    }
    let mut format = None;
    for entry in group.iter() {
        let weight = entry.0;
        let weight_format = weight
            .activation_format()
            .ok_or_else(|| format!("grouped matmul does not support {:?}", weight.ggml_type))?;
        match format {
            None => format = Some(weight_format),
            Some(current) if current == weight_format => {}
            Some(_) => return Err("grouped projections must share one activation format".into()),
        }
    }
    let format = format.expect("a non-empty group has a format");
    if format == ActivationFormat::Q8K && !n_in.is_multiple_of(crate::ops::quant::QK_K) {
        return Err(format!(
            "Q8_K activation width {n_in} must be divisible by {}",
            crate::ops::quant::QK_K
        ));
    }
    // The scratch has to hold the group's activation. A scratch that is too
    // small would be indexed past its end -- a panic, not a fallback -- so
    // the group is refused here and the caller projects one weight at a
    // time.
    check_group_scratch(format, n_in, 1, q8k_buf, q8_buf, scale_buf)?;
    // Second pass: the device attempt comes first, exactly as in the
    // single-projection path -- a weight the device takes never reaches the
    // CPU dispatch.
    let mut entries: Vec<(&Weight<'_>, *mut f32, bool)> = Vec::with_capacity(group.len());
    for entry in group.iter_mut() {
        let weight = entry.0;
        let output: &mut [f32] = entry.1;
        #[cfg(feature = "vulkan")]
        let on_device = weight.try_vulkan_rows(input, output, 1, Some(pool));
        #[cfg(not(feature = "vulkan"))]
        let on_device = false;
        entries.push((weight, output.as_mut_ptr(), on_device));
    }

    let (input_q8, input_scales, q8_k): (&[u8], &[f32], Option<&[crate::ops::quant::BlockQ8K]>) =
        match format {
            ActivationFormat::Direct => (&[][..], &[][..], None),
            ActivationFormat::Q8_0 => {
                let blocks = n_in.div_ceil(32);
                crate::ops::quantize_q8_0_into(
                    input,
                    n_in,
                    &mut q8_buf[..n_in],
                    &mut scale_buf[..blocks],
                );
                (&q8_buf[..n_in], &scale_buf[..blocks], None)
            }
            ActivationFormat::Q8K => {
                // The Q8_K quantiser rounds the width *up* to whole
                // super-blocks, so the slice has to be that long -- a floor
                // count would be one block short.
                let blocks = n_in.div_ceil(crate::ops::quant::QK_K);
                crate::ops::quant::quantize_row_q8_k_into(input, &mut q8k_buf[..blocks]);
                (&[][..], &[][..], Some(&q8k_buf[..blocks]))
            }
        };

    #[cfg(feature = "vulkan")]
    let _cpu_scope = crate::core::thread_pool::ComputePool::disable_gpu_matmul_for_scope();
    pool.compute(|ith, nth| {
        for (weight, output_ptr, on_device) in &entries {
            if *on_device {
                continue;
            }
            // SAFETY: the output lengths were checked above, so the slice
            // stays inside the caller's allocation. Every worker writes the
            // same `*output_ptr`, but each kernel partitions it by
            // `(ith, nth)` and writes only its own `[start, end)` range --
            // the audited alias pattern of
            // `docs/develop/PARALLEL_MATMUL_SAFETY.md` §1.
            let output = unsafe { std::slice::from_raw_parts_mut(*output_ptr, weight.n_out) };
            weight.kernel.forward_prepared(
                input,
                input_q8,
                input_scales,
                q8_k,
                output,
                n_in,
                weight.n_out,
                ith,
                nth,
            );
        }
    });
    Ok(())
}

/// Quantize-then-matmul for a group of weights that each take their own
/// activation.
///
/// The experts' down projections are the case this exists for: each expert
/// reads its own SwiGLU product, so the group cannot share one input the way
/// the attention projections do. The activations are still quantised once
/// each -- on the host, before the dispatch -- and the dispatch itself still
/// covers the whole group.
///
/// The scratch buffers hold one activation per projection: the Q8_0 bytes
/// start at `index * n_in`, the scales at `index * blocks` and the Q8_K
/// blocks at `index * q8k_blocks`. The buffers therefore have to be big
/// enough for the whole group -- `group.len()` activations, where the
/// single-projection path needs one. A scratch that is too small is refused
/// (`Err`), not indexed past its end -- the caller falls back to one dispatch
/// per projection.
pub(crate) fn quantize_and_matmul_group_per_input(
    group: &mut [(&Weight<'_>, &mut [f32], &[f32])],
    q8k_buf: &mut [crate::ops::quant::BlockQ8K],
    q8_buf: &mut [u8],
    scale_buf: &mut [f32],
    pool: &crate::core::thread_pool::ComputePool,
) -> Result<(), String> {
    if group.is_empty() {
        return Ok(());
    }
    // First pass: the group has to be computable as one group. Nothing is
    // written here, so a group that is refused leaves the caller's buffers
    // untouched and the caller can fall back to one dispatch per projection.
    //
    // The shapes are checked first, for the same reason as in the
    // shared-input entry: a malformed group is not something a fallback can
    // repair, while a group that disagrees on the activation format still
    // computes the same arithmetic one projection at a time.
    let mut width = None;
    for (weight, output, input) in group.iter() {
        if weight.n_in != input.len() {
            return Err("grouped projection input width mismatch".into());
        }
        if output.len() != weight.n_out {
            return Err("grouped projection output length mismatch".into());
        }
        match width {
            None => width = Some(input.len()),
            Some(current) if current == input.len() => {}
            Some(_) => return Err("grouped projections must share one input width".into()),
        }
    }
    let mut format = None;
    for (weight, _, _) in group.iter() {
        let weight_format = weight
            .activation_format()
            .ok_or_else(|| format!("grouped matmul does not support {:?}", weight.ggml_type))?;
        match format {
            None => format = Some(weight_format),
            Some(current) if current == weight_format => {}
            Some(_) => return Err("grouped projections must share one activation format".into()),
        }
    }
    let n_in = width.expect("a non-empty group has a width");
    let format = format.expect("a non-empty group has a format");
    let blocks = n_in.div_ceil(32);
    // The Q8_K quantiser rounds the width *up* to whole super-blocks, so the
    // stride has to be the rounded count -- a floor count would hand it a
    // slice that is one block short.
    let q8k_blocks = n_in.div_ceil(crate::ops::quant::QK_K);
    if format == ActivationFormat::Q8K && !n_in.is_multiple_of(crate::ops::quant::QK_K) {
        return Err(format!(
            "Q8_K activation width {n_in} must be divisible by {}",
            crate::ops::quant::QK_K
        ));
    }
    // The scratch holds one activation per projection, so it has to hold the
    // whole group -- see `check_group_scratch`. A scratch that is not big
    // enough is refused rather than indexed past its end.
    check_group_scratch(format, n_in, group.len(), q8k_buf, q8_buf, scale_buf)?;

    // Second pass: the device attempt comes first, exactly as in the
    // single-projection path.
    let mut weights: Vec<(&Weight<'_>, *mut f32, bool)> = Vec::with_capacity(group.len());
    for entry in group.iter_mut() {
        let weight = entry.0;
        let output: &mut [f32] = entry.1;
        let input: &[f32] = entry.2;
        #[cfg(feature = "vulkan")]
        let on_device = weight.try_vulkan_rows(input, output, 1, Some(pool));
        #[cfg(not(feature = "vulkan"))]
        let on_device = false;
        weights.push((weight, output.as_mut_ptr(), on_device));
    }

    // Third pass: quantise every activation on the host, before the
    // dispatch. A projection the device took needs no activation.
    for (index, entry) in group.iter_mut().enumerate() {
        if weights[index].2 {
            continue;
        }
        let input: &[f32] = entry.2;
        match format {
            ActivationFormat::Direct => {}
            ActivationFormat::Q8_0 => {
                crate::ops::quantize_q8_0_into(
                    input,
                    n_in,
                    &mut q8_buf[index * n_in..(index + 1) * n_in],
                    &mut scale_buf[index * blocks..(index + 1) * blocks],
                );
            }
            ActivationFormat::Q8K => {
                crate::ops::quant::quantize_row_q8_k_into(
                    input,
                    &mut q8k_buf[index * q8k_blocks..(index + 1) * q8k_blocks],
                );
            }
        }
    }

    // Fourth pass: the views the dispatch reads.
    let mut entries: Vec<(
        &[f32],
        &[u8],
        &[f32],
        Option<&[crate::ops::quant::BlockQ8K]>,
    )> = Vec::with_capacity(group.len());
    for (index, entry) in group.iter_mut().enumerate() {
        let input: &[f32] = entry.2;
        let (input_q8, input_scales, q8_k) = match format {
            ActivationFormat::Direct => (&[][..], &[][..], None),
            ActivationFormat::Q8_0 => (
                &q8_buf[index * n_in..(index + 1) * n_in],
                &scale_buf[index * blocks..(index + 1) * blocks],
                None,
            ),
            ActivationFormat::Q8K => (
                &[][..],
                &[][..],
                Some(&q8k_buf[index * q8k_blocks..(index + 1) * q8k_blocks]),
            ),
        };
        entries.push((input, input_q8, input_scales, q8_k));
    }

    #[cfg(feature = "vulkan")]
    let _cpu_scope = crate::core::thread_pool::ComputePool::disable_gpu_matmul_for_scope();
    pool.compute(|ith, nth| {
        for ((weight, output_ptr, on_device), (input, input_q8, input_scales, q8_k)) in
            weights.iter().zip(&entries)
        {
            if *on_device {
                continue;
            }
            // SAFETY: the output lengths were checked above, so the slice
            // stays inside the caller's allocation. Every worker writes the
            // same `*output_ptr`, but each kernel partitions it by
            // `(ith, nth)` and writes only its own `[start, end)` range --
            // the audited alias pattern of
            // `docs/develop/PARALLEL_MATMUL_SAFETY.md` §1.
            let output = unsafe { std::slice::from_raw_parts_mut(*output_ptr, weight.n_out) };
            weight.kernel.forward_prepared(
                input,
                input_q8,
                input_scales,
                *q8_k,
                output,
                n_in,
                weight.n_out,
                ith,
                nth,
            );
        }
    });
    Ok(())
}

// Re-exports for convenient access from `ops::kernel::*`.
/// Reserved owned-weight representation. Prefer `QuantizedTensor` unless a
/// transform or an independent lifetime requires materialized weight data.
pub use qtensor_owned::QTensorOwned;
pub use quantized_tensor::{BF16Weight, F16Weight, QuantizedTensor};
pub use trait_::Kernel;

#[cfg(test)]
mod prepared_rows_dequant_tests {
    use super::*;
    use crate::core::tensor::GGMLType;
    use crate::core::thread_pool::ComputePool;

    /// Does `compute()` actually run the closure on every worker?
    ///
    /// The matmul probes above show no scaling at all, which is either the
    /// kernel refusing to split or the pool running one worker. This removes
    /// the kernel from the question: a fixed amount of work is split by
    /// `(ith, nth)` the way a kernel splits its rows, so the wall time should
    /// fall with the thread count.
    ///
    /// Run with `cargo test --profile release-fast --lib pool_parallelism
    /// -- --ignored --nocapture`.
    #[test]
    #[ignore = "timing probe; needs a release build and --nocapture"]
    fn pool_parallelism_probe() {
        const TOTAL: u64 = 16_000_000;
        for threads in [1usize, 2, 4, 8] {
            let pool = ComputePool::new(threads);
            // Warm the workers up so the measurement is not the first wake.
            pool.compute(|_, _| {});
            let t = std::time::Instant::now();
            pool.compute(|ith, nth| {
                let mut x = 0.0f64;
                let mut i = ith as u64;
                while i < TOTAL {
                    x += ((i as f64) * 0.5).sqrt();
                    i += nth as u64;
                }
                std::hint::black_box(x);
            });
            eprintln!(
                "PROBE threads={threads:2}: {:?} ({:.2}x vs one thread)",
                t.elapsed(),
                6.7 / t.elapsed().as_secs_f64().max(1e-9)
            );
        }
    }

    /// How the pool's matmul throughput scales with the thread count.
    ///
    /// A decode step is one row against every weight in the model, so this is
    /// bandwidth, not arithmetic: the question is how close `n` threads get
    /// to the memory system's limit. The weight is Q8_0 and the activation is
    /// prepared as Q8_0 -- the real decode path. (An F32 weight takes
    /// `matmul_group`'s dequant branch, which is sequential on purpose, and
    /// measures the reference path instead.)
    ///
    /// Run with `cargo test --profile release-fast --lib thread_scaling
    /// -- --ignored --nocapture`.
    #[test]
    #[ignore = "timing probe; needs a release build and --nocapture"]
    fn thread_scaling_probe() {
        let (n_in, n_out, rows) = (2048usize, 2048usize, 1usize);
        // Q8_0: one f16 scale plus 32 i8 per 32 values.
        let blocks = n_in * n_out / 32;
        let mut bytes = Vec::with_capacity(blocks * 34);
        for block in 0..blocks {
            bytes.extend_from_slice(&crate::ops::f32_to_f16(0.01).to_le_bytes());
            for lane in 0..32 {
                bytes.push((((block * 32 + lane) * 7 % 127) as i8) as u8);
            }
        }
        let weight = Weight::from_quantized(QuantizedTensor::from_bytes(
            &bytes,
            GGMLType::Q8_0,
            n_in,
            n_out,
        ));
        let input: Vec<f32> = (0..rows * n_in).map(|i| (i as f32 * 0.011).cos()).collect();
        let mut prepared = PreparedRows::new(rows, n_in);
        prepared
            .prepare(&input, rows, n_in, true, false)
            .expect("prepare");
        let weight_bytes = bytes.len() as f64;
        let mut best = f64::INFINITY;
        for threads in [1usize, 2, 4, 8, 12, 16] {
            let pool = ComputePool::new(threads);
            let mut out = vec![0.0f32; rows * n_out];
            for _ in 0..8 {
                prepared
                    .matmul_group(&input, [(&weight, &mut out[..])], &pool)
                    .unwrap();
            }
            let reps = 100u32;
            let mut fastest = f64::INFINITY;
            for _ in 0..reps {
                let t = std::time::Instant::now();
                prepared
                    .matmul_group(&input, [(&weight, &mut out[..])], &pool)
                    .unwrap();
                fastest = fastest.min(t.elapsed().as_secs_f64());
            }
            let gbs = weight_bytes / fastest / 1e9;
            best = best.min(fastest);
            eprintln!(
                "PROBE threads={threads:2}: {:.3} ms/projection, {gbs:.1} GB/s \
                 ({:.2}x vs one thread)",
                fastest * 1e3,
                best / fastest,
            );
        }
    }

    /// What one `compute()` dispatch costs on this machine, and what grouping
    /// four projections into it buys, at three projection sizes.
    ///
    /// TODO-052's argument was that a decode step is dispatch-bound: 785
    /// dispatches per token against 12-98 us of work per projection per
    /// worker. The fixed cost does not depend on the shape, so whether
    /// grouping pays depends entirely on how big the projections are -- this
    /// measures both ends.
    ///
    /// The fixed cost that argument rested on, ~26 us per dispatch, was
    /// subtracted out of a measured total rather than measured: on
    /// 2026-12-14 the same probe on an aarch64 shared-memory host put an empty
    /// dispatch at 0.82 us (8 threads), and the end-to-end Mellum decode at
    /// 32.08 -> 30.82 ms/token with grouping -- 4.1%, not the 1.66x the
    /// subtraction had predicted. See TODO-052.
    ///
    /// **The F32 half does not measure a dispatch.** `prepare_f32` selects
    /// the dequant branch of `PreparedRows::matmul_group`, and that branch
    /// returns before it reaches `pool.compute` -- it runs the reference
    /// arithmetic sequentially on purpose. The F32 numbers below are the cost
    /// of a sequential matmul, and their "saved" column is zero by
    /// construction. (The 2026-12-06 commit read the smallest F32 case,
    /// 109 ns, as "a dispatch costs about 0.1 us" -- it is the cost of a
    /// 32x8 sequential matmul.)
    ///
    /// The Q8_0 half is the real decode path: the weight is quantised, the
    /// activation is prepared as Q8_0, and every projection enters the pool.
    /// On this host (Windows x86_64, 8 threads) it puts a dispatch at about
    /// 0.5 us, and grouping four projections saves 64% of a negligible
    /// projection, 5% at 1024x1024 and 1% at 2048x2048 -- the grouping pays
    /// exactly as much as the dispatch's share of the projection.
    ///
    /// The dispatch's cost is what the thread count decides, not the shape:
    /// `examples/pool_dispatch_bench` measures 0.5 us at 8 threads and 12 us
    /// at 16 on the same machine, so the grouping argument is strongest in
    /// the oversubscribed regime the thread sweep documents as regressing.
    ///
    /// Both halves report the **minimum** over the repetitions: the mean
    /// swings by an order of magnitude on the smallest shape, because the
    /// noise is one-sided.
    ///
    /// Run with `cargo test --profile release-fast --lib dispatch_overhead
    /// -- --ignored --nocapture`.
    #[test]
    #[ignore = "timing probe; needs a release build and --nocapture"]
    fn dispatch_overhead_probe() {
        let pool = ComputePool::new(8);
        // (n_in, n_out): negligible work, a small model's projection, a large
        // model's projection. F32 weights: 4 bytes per element.
        for (n_in, n_out) in [(32usize, 8usize), (1024, 1024), (2048, 2048)] {
            let rows = 1usize;
            let data: Vec<f32> = (0..n_in * n_out)
                .map(|i| (((i * 7) % 101) as f32 - 50.0) * 0.01)
                .collect();
            let bytes = f32_weight(&data, n_in, n_out);
            let weight = Weight::from_f32_bytes(&bytes, n_in, n_out).expect("f32 weight");
            let input: Vec<f32> = (0..rows * n_in).map(|i| (i as f32 * 0.011).cos()).collect();
            let mut prepared = PreparedRows::new(rows, n_in);
            prepared
                .prepare_f32(&input, rows, n_in)
                .expect("prepare_f32");

            let mut single = vec![0.0f32; rows * n_out];
            for _ in 0..8 {
                prepared
                    .matmul_group(&input, [(&weight, &mut single[..])], &pool)
                    .unwrap();
            }
            let reps = 300u32;
            let mut one = f64::INFINITY;
            for _ in 0..reps {
                let t = std::time::Instant::now();
                prepared
                    .matmul_group(&input, [(&weight, &mut single[..])], &pool)
                    .unwrap();
                one = one.min(t.elapsed().as_secs_f64());
            }

            let mut a = vec![0.0f32; rows * n_out];
            let mut b = vec![0.0f32; rows * n_out];
            let mut c = vec![0.0f32; rows * n_out];
            let mut d = vec![0.0f32; rows * n_out];
            for _ in 0..8 {
                prepared
                    .matmul_group(
                        &input,
                        [
                            (&weight, &mut a[..]),
                            (&weight, &mut b[..]),
                            (&weight, &mut c[..]),
                            (&weight, &mut d[..]),
                        ],
                        &pool,
                    )
                    .unwrap();
            }
            let mut four = f64::INFINITY;
            for _ in 0..reps {
                let t = std::time::Instant::now();
                prepared
                    .matmul_group(
                        &input,
                        [
                            (&weight, &mut a[..]),
                            (&weight, &mut b[..]),
                            (&weight, &mut c[..]),
                            (&weight, &mut d[..]),
                        ],
                        &pool,
                    )
                    .unwrap();
                four = four.min(t.elapsed().as_secs_f64());
            }

            let separate = one * 4.0;
            eprintln!(
                "PROBE f32 {n_in}x{n_out}: one={:.3}us four_grouped={:.3}us \
                 four_separate~={:.3}us saved={:.0}% (no dispatch on this path)",
                one * 1e6,
                four * 1e6,
                separate * 1e6,
                100.0 * (separate - four) / separate,
            );
        }

        // The Q8_0 half: the real decode path, where every projection enters
        // the pool. This is the number that says what a dispatch costs.
        for (n_in, n_out) in [(32usize, 8usize), (1024, 1024), (2048, 2048)] {
            let rows = 1usize;
            let blocks = n_in * n_out / 32;
            let mut bytes = Vec::with_capacity(blocks * 34);
            for block in 0..blocks {
                bytes.extend_from_slice(&crate::ops::f32_to_f16(0.01).to_le_bytes());
                for lane in 0..32 {
                    bytes.push((((block * 32 + lane) * 7 % 127) as i8) as u8);
                }
            }
            let weight = Weight::from_quantized(QuantizedTensor::from_bytes(
                &bytes,
                GGMLType::Q8_0,
                n_in,
                n_out,
            ));
            let input: Vec<f32> = (0..rows * n_in).map(|i| (i as f32 * 0.011).cos()).collect();
            let mut prepared = PreparedRows::new(rows, n_in);
            prepared
                .prepare(&input, rows, n_in, true, false)
                .expect("prepare");

            let mut single = vec![0.0f32; rows * n_out];
            for _ in 0..8 {
                prepared
                    .matmul_group(&input, [(&weight, &mut single[..])], &pool)
                    .unwrap();
            }
            let reps = 300u32;
            let mut one = f64::INFINITY;
            for _ in 0..reps {
                let t = std::time::Instant::now();
                prepared
                    .matmul_group(&input, [(&weight, &mut single[..])], &pool)
                    .unwrap();
                one = one.min(t.elapsed().as_secs_f64());
            }

            let mut a = vec![0.0f32; rows * n_out];
            let mut b = vec![0.0f32; rows * n_out];
            let mut c = vec![0.0f32; rows * n_out];
            let mut d = vec![0.0f32; rows * n_out];
            for _ in 0..8 {
                prepared
                    .matmul_group(
                        &input,
                        [
                            (&weight, &mut a[..]),
                            (&weight, &mut b[..]),
                            (&weight, &mut c[..]),
                            (&weight, &mut d[..]),
                        ],
                        &pool,
                    )
                    .unwrap();
            }
            let mut four = f64::INFINITY;
            for _ in 0..reps {
                let t = std::time::Instant::now();
                prepared
                    .matmul_group(
                        &input,
                        [
                            (&weight, &mut a[..]),
                            (&weight, &mut b[..]),
                            (&weight, &mut c[..]),
                            (&weight, &mut d[..]),
                        ],
                        &pool,
                    )
                    .unwrap();
                four = four.min(t.elapsed().as_secs_f64());
            }

            let separate = one * 4.0;
            eprintln!(
                "PROBE q8_0 {n_in}x{n_out}: one={:.3}us four_grouped={:.3}us \
                 four_separate~={:.3}us saved={:.0}% dispatch~={:.3}us",
                one * 1e6,
                four * 1e6,
                separate * 1e6,
                100.0 * (separate - four) / separate,
                (one - four / 4.0).max(0.0) * 1e6,
            );
        }
    }

    fn f32_weight(data: &[f32], n_in: usize, n_out: usize) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(data.len() * 4);
        for value in data {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        bytes
    }

    fn run(
        weight: &Weight<'_>,
        input: &[f32],
        rows: usize,
        n_in: usize,
        n_out: usize,
        f32_act: bool,
    ) -> Vec<f32> {
        let pool = ComputePool::new(1);
        let mut prepared = PreparedRows::new(rows, n_in);
        if f32_act {
            prepared
                .prepare_f32(input, rows, n_in)
                .expect("prepare_f32");
        } else {
            let need_q8 = weight.needs_q8_0_activation();
            let need_q8k = weight.uses_q8_k();
            prepared
                .prepare(input, rows, n_in, need_q8, need_q8k)
                .expect("prepare");
        }
        let mut output = vec![0.0f32; rows * n_out];
        prepared
            .matmul_group(input, [(weight, &mut output)], &pool)
            .expect("matmul");
        output
    }

    /// With an F32 weight nothing is quantised either way, so both activation
    /// modes must agree bit for bit -- that is what proves `prepare_f32` wires
    /// the same kernel with the same layout.
    #[test]
    fn f32_weight_agrees_between_activation_modes() {
        let (n_in, n_out, rows) = (64usize, 3usize, 2usize);
        let data: Vec<f32> = (0..n_in * n_out)
            .map(|i| (i as f32 * 0.017).sin())
            .collect();
        let bytes = f32_weight(&data, n_in, n_out);
        let weight = Weight::from_f32_bytes(&bytes, n_in, n_out).expect("f32 weight");
        let input: Vec<f32> = (0..rows * n_in).map(|i| (i as f32 * 0.011).cos()).collect();

        let quantised = run(&weight, &input, rows, n_in, n_out, false);
        let f32_act = run(&weight, &input, rows, n_in, n_out, true);
        assert_eq!(
            quantised, f32_act,
            "F32 weights must not depend on the activation mode"
        );
    }
}

#[cfg(test)]
mod grouped_matmul_tests {
    use super::*;
    use crate::core::tensor::GGMLType;
    use crate::core::thread_pool::ComputePool;

    /// The activation buffers a grouped matmul writes into.
    struct Scratch {
        q8k: Vec<crate::ops::quant::BlockQ8K>,
        q8: Vec<u8>,
        scales: Vec<f32>,
    }

    impl Scratch {
        fn new(max_n_in: usize) -> Self {
            Self {
                q8k: vec![
                    crate::ops::quant::BlockQ8K {
                        d: 0.0,
                        qs: [0; crate::ops::quant::QK_K],
                        bsums: [0; crate::ops::quant::QK_K / 16]
                    };
                    max_n_in / crate::ops::quant::QK_K
                ],
                q8: vec![0u8; max_n_in],
                scales: vec![0.0f32; max_n_in.div_ceil(32)],
            }
        }
    }

    /// A synthetic Q8_0 weight: one f16 scale plus 32 i8 per 32 values.
    fn q8_0_bytes(n_in: usize, n_out: usize) -> Vec<u8> {
        let blocks = n_in * n_out / 32;
        let mut bytes = Vec::with_capacity(blocks * 34);
        for block in 0..blocks {
            bytes.extend_from_slice(&crate::ops::f32_to_f16(0.01).to_le_bytes());
            for lane in 0..32 {
                bytes.push((((block * 32 + lane) * 7 % 127) as i8) as u8);
            }
        }
        bytes
    }

    /// A synthetic Q4_K weight: the ggml block is two f16 (`d`, `dmin`),
    /// twelve scale bytes and 128 packed nibbles.
    fn q4_k_bytes(n_in: usize, n_out: usize) -> Vec<u8> {
        let blocks = n_in * n_out / crate::ops::quant::QK_K;
        let mut bytes = Vec::with_capacity(blocks * crate::ops::quant::BLOCK_Q4K_SIZE);
        for block in 0..blocks {
            bytes.extend_from_slice(&crate::ops::f32_to_f16(0.01).to_le_bytes());
            bytes.extend_from_slice(&crate::ops::f32_to_f16(0.0).to_le_bytes());
            for lane in 0..12 {
                bytes.push((lane as u8).wrapping_mul(31));
            }
            for lane in 0..128 {
                bytes.push(((block * 128 + lane) * 13 % 255) as u8);
            }
        }
        bytes
    }

    /// The grouped path must produce the single-projection path's bits.
    ///
    /// Grouping changes how often the pool is entered, not what is computed:
    /// the same activation quantisation, the same kernel, the same
    /// `(ith, nth)` partition. TODO-052 rests on that, so it is pinned here
    /// for both activation formats, for several output widths, and for more
    /// than one thread count.
    #[test]
    fn grouped_projections_match_the_single_projection_path_bit_for_bit() {
        let n_in = 256usize;
        let n_outs = [64usize, 32, 96];
        let input: Vec<f32> = (0..n_in).map(|i| (i as f32 * 0.031).cos()).collect();

        let cases: [(&str, fn(usize, usize) -> Vec<u8>, GGMLType); 2] = [
            ("q8_0", q8_0_bytes, GGMLType::Q8_0),
            ("q4_k", q4_k_bytes, GGMLType::Q4K),
        ];

        for (label, bytes_for, ggml_type) in cases {
            for threads in [1usize, 4] {
                let pool = ComputePool::new(threads);
                let byte_sets: Vec<Vec<u8>> = n_outs.iter().map(|n| bytes_for(n_in, *n)).collect();
                let weights: Vec<Weight<'_>> = byte_sets
                    .iter()
                    .zip(&n_outs)
                    .map(|(bytes, n_out)| {
                        Weight::from_quantized(QuantizedTensor::from_bytes(
                            bytes, ggml_type, n_in, *n_out,
                        ))
                    })
                    .collect();

                // The single-projection path: one dispatch per weight.
                let mut scratch = Scratch::new(n_in);
                let mut single: Vec<Vec<f32>> = n_outs.iter().map(|n| vec![0.0f32; *n]).collect();
                for (weight, output) in weights.iter().zip(single.iter_mut()) {
                    weight.quantize_and_matmul_with_scratch(
                        &input,
                        &mut scratch.q8k,
                        &mut scratch.q8,
                        &mut scratch.scales,
                        output,
                        &pool,
                    );
                }

                // The grouped path: one dispatch for the whole group.
                let mut grouped: Vec<Vec<f32>> = n_outs.iter().map(|n| vec![0.0f32; *n]).collect();
                {
                    let mut group: Vec<(&Weight<'_>, &mut [f32])> = Vec::new();
                    for (weight, output) in weights.iter().zip(grouped.iter_mut()) {
                        group.push((weight, output.as_mut_slice()));
                    }
                    quantize_and_matmul_group(
                        &mut group,
                        &input,
                        &mut scratch.q8k,
                        &mut scratch.q8,
                        &mut scratch.scales,
                        &pool,
                    )
                    .expect("the group shares one activation format");
                }

                for (index, (one, many)) in single.iter().zip(&grouped).enumerate() {
                    assert_eq!(one.len(), many.len());
                    for (lane, (a, b)) in one.iter().zip(many).enumerate() {
                        assert_eq!(
                            a.to_bits(),
                            b.to_bits(),
                            "{label}: grouped projection {index} differs at lane {lane}"
                        );
                    }
                }
            }
        }
    }

    /// The per-input group must produce the single-projection path's bits.
    ///
    /// The experts' down projections each read their own activation, so the
    /// group cannot share one input. The activations are still quantised the
    /// same way, once per projection, and the dispatch still covers the whole
    /// group -- so the bits have to be the single-projection path's bits.
    #[test]
    fn grouped_projections_with_their_own_inputs_match_the_single_projection_path() {
        // Both activation formats: the Q8_K family rounds the activation into
        // super-blocks, and the grouped path has to hand the quantiser a
        // slice that is long enough for the rounded count.
        for (label, bytes_for, ggml_type) in [
            (
                "q8_0",
                q8_0_bytes as fn(usize, usize) -> Vec<u8>,
                GGMLType::Q8_0,
            ),
            (
                "q4_k",
                q4_k_bytes as fn(usize, usize) -> Vec<u8>,
                GGMLType::Q4K,
            ),
        ] {
            grouped_projections_with_their_own_inputs(label, bytes_for, ggml_type);
        }
    }

    fn grouped_projections_with_their_own_inputs(
        label: &str,
        bytes_for: fn(usize, usize) -> Vec<u8>,
        ggml_type: GGMLType,
    ) {
        let n_in = 256usize;
        let n_outs = [64usize, 32];
        let pool = ComputePool::new(4);
        let inputs: Vec<Vec<f32>> = (0..n_outs.len())
            .map(|index| {
                (0..n_in)
                    .map(|i| (i as f32 * 0.017 * (index as f32 + 1.0)).cos())
                    .collect()
            })
            .collect();
        let byte_sets: Vec<Vec<u8>> = n_outs.iter().map(|n| bytes_for(n_in, *n)).collect();
        let weights: Vec<Weight<'_>> = byte_sets
            .iter()
            .zip(&n_outs)
            .map(|(bytes, n_out)| {
                Weight::from_quantized(QuantizedTensor::from_bytes(bytes, ggml_type, n_in, *n_out))
            })
            .collect();

        // The single-projection path: one dispatch per weight.
        let mut scratch = Scratch::new(n_in);
        let mut single: Vec<Vec<f32>> = n_outs.iter().map(|n| vec![0.0f32; *n]).collect();
        for ((weight, output), input) in weights.iter().zip(single.iter_mut()).zip(&inputs) {
            weight.quantize_and_matmul_with_scratch(
                input,
                &mut scratch.q8k,
                &mut scratch.q8,
                &mut scratch.scales,
                output,
                &pool,
            );
        }

        // The grouped path: one dispatch, one activation per projection.
        let group_len = n_outs.len();
        let blocks = n_in.div_ceil(32);
        let q8k_blocks = n_in.div_ceil(crate::ops::quant::QK_K);
        let mut group_scratch = Scratch::new(n_in);
        // The per-input group holds one activation per projection.
        group_scratch.q8 = vec![0u8; group_len * n_in];
        group_scratch.scales = vec![0.0f32; group_len * blocks];
        group_scratch.q8k = vec![
            crate::ops::quant::BlockQ8K {
                d: 0.0,
                qs: [0; crate::ops::quant::QK_K],
                bsums: [0; crate::ops::quant::QK_K / 16]
            };
            group_len * q8k_blocks
        ];
        let mut grouped: Vec<Vec<f32>> = n_outs.iter().map(|n| vec![0.0f32; *n]).collect();
        {
            let mut group: Vec<(&Weight<'_>, &mut [f32], &[f32])> = Vec::new();
            for ((weight, output), input) in weights.iter().zip(grouped.iter_mut()).zip(&inputs) {
                group.push((weight, output.as_mut_slice(), input.as_slice()));
            }
            quantize_and_matmul_group_per_input(
                &mut group,
                &mut group_scratch.q8k,
                &mut group_scratch.q8,
                &mut group_scratch.scales,
                &pool,
            )
            .expect("the group shares one activation format");
        }

        for (index, (one, many)) in single.iter().zip(&grouped).enumerate() {
            for (lane, (a, b)) in one.iter().zip(many).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "{label}: grouped projection {index} differs at lane {lane}"
                );
            }
        }
    }

    /// A group whose members disagree on the shape is refused.
    ///
    /// The shared-input entry has one input for the whole group, so a member
    /// that wants a different width has nothing to read -- and the caller
    /// cannot repair that by falling back to one dispatch per projection,
    /// because the fallback has the same single input. The shapes are
    /// therefore checked before the activation format: a malformed group is
    /// a caller bug, while a format mismatch is an arithmetic detail that a
    /// fallback handles unchanged.
    #[test]
    fn a_group_whose_members_disagree_on_the_shape_is_refused() {
        let pool = ComputePool::new(2);
        // The first weight reads 256 values; the second reads 128.
        let wide = q8_0_bytes(256, 32);
        let narrow = q8_0_bytes(128, 32);
        let first =
            Weight::from_quantized(QuantizedTensor::from_bytes(&wide, GGMLType::Q8_0, 256, 32));
        let second = Weight::from_quantized(QuantizedTensor::from_bytes(
            &narrow,
            GGMLType::Q8_0,
            128,
            32,
        ));

        let input: Vec<f32> = (0..256).map(|i| (i as f32 * 0.031).cos()).collect();
        let mut scratch = Scratch::new(256);
        let mut first_output = vec![0.0f32; 32];
        let mut second_output = vec![0.0f32; 32];
        let mut group: Vec<(&Weight<'_>, &mut [f32])> = Vec::new();
        group.push((&first, &mut first_output));
        group.push((&second, &mut second_output));
        assert!(
            quantize_and_matmul_group(
                &mut group,
                &input,
                &mut scratch.q8k,
                &mut scratch.q8,
                &mut scratch.scales,
                &pool,
            )
            .is_err(),
            "a group whose members disagree on the width must be refused"
        );
    }

    /// A group that mixes activation formats is refused.
    ///
    /// The Q8_K and the Q8_0 families round the activation differently, so a
    /// group that mixed them would have to quantise the input twice to keep
    /// each weight's arithmetic. The caller falls back to one dispatch per
    /// projection instead.
    #[test]
    fn a_group_may_not_mix_activation_formats() {
        let n_in = 256usize;
        let n_out = 32usize;
        let pool = ComputePool::new(2);
        let input: Vec<f32> = (0..n_in).map(|i| (i as f32 * 0.031).cos()).collect();

        let q8_0 = q8_0_bytes(n_in, n_out);
        let q4_k = q4_k_bytes(n_in, n_out);
        let first = Weight::from_quantized(QuantizedTensor::from_bytes(
            &q8_0,
            GGMLType::Q8_0,
            n_in,
            n_out,
        ));
        let second = Weight::from_quantized(QuantizedTensor::from_bytes(
            &q4_k,
            GGMLType::Q4K,
            n_in,
            n_out,
        ));

        let mut scratch = Scratch::new(n_in);
        let mut first_output = vec![0.0f32; n_out];
        let mut second_output = vec![0.0f32; n_out];
        let mut group: Vec<(&Weight<'_>, &mut [f32])> = Vec::new();
        group.push((&first, &mut first_output));
        group.push((&second, &mut second_output));
        assert!(
            quantize_and_matmul_group(
                &mut group,
                &input,
                &mut scratch.q8k,
                &mut scratch.q8,
                &mut scratch.scales,
                &pool,
            )
            .is_err(),
            "a group that mixes activation formats must be refused"
        );
    }

    /// A group whose scratch cannot hold the activation is refused.
    ///
    /// The group entries index the scratch directly, so a scratch that is
    /// too small would be indexed past its end -- a panic, not a fallback.
    /// The refusal is what lets the caller fall back to one projection at a
    /// time, so the bits have to survive that fallback.
    #[test]
    fn a_group_whose_scratch_is_too_small_is_refused() {
        let n_in = 256usize;
        let n_out = 32usize;
        let pool = ComputePool::new(2);
        let input: Vec<f32> = (0..n_in).map(|i| (i as f32 * 0.031).cos()).collect();

        let bytes = q8_0_bytes(n_in, n_out);
        let weight = Weight::from_quantized(QuantizedTensor::from_bytes(
            &bytes,
            GGMLType::Q8_0,
            n_in,
            n_out,
        ));

        // A scratch sized for a narrower projection: 128 of the 256 bytes
        // the activation needs.
        let mut small = Scratch::new(128);
        let mut refused_output = vec![0.0f32; n_out];
        let mut refused: Vec<(&Weight<'_>, &mut [f32])> = Vec::new();
        refused.push((&weight, &mut refused_output));
        assert!(
            quantize_and_matmul_group(
                &mut refused,
                &input,
                &mut small.q8k,
                &mut small.q8,
                &mut small.scales,
                &pool,
            )
            .is_err(),
            "a group whose scratch cannot hold the activation must be refused"
        );

        // The fallback the refusal invites: one projection at a time, with a
        // scratch that fits.
        let mut scratch = Scratch::new(n_in);
        let mut fallback = vec![0.0f32; n_out];
        weight.quantize_and_matmul_with_scratch(
            &input,
            &mut scratch.q8k,
            &mut scratch.q8,
            &mut scratch.scales,
            &mut fallback,
            &pool,
        );

        // The grouped path with a scratch that fits has to agree with it.
        let mut grouped = vec![0.0f32; n_out];
        let mut group: Vec<(&Weight<'_>, &mut [f32])> = Vec::new();
        group.push((&weight, &mut grouped));
        quantize_and_matmul_group(
            &mut group,
            &input,
            &mut scratch.q8k,
            &mut scratch.q8,
            &mut scratch.scales,
            &pool,
        )
        .expect("a scratch that fits holds the group");
        for (lane, (a, b)) in fallback.iter().zip(&grouped).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "the fallback differs from the grouped path at lane {lane}"
            );
        }
    }

    /// A per-input group whose scratch cannot hold every activation is
    /// refused.
    ///
    /// The per-input group holds one activation per projection, so the
    /// scratch has to be that much larger than the single-projection path's
    /// -- a requirement the grouping adds, and one the caller can get wrong.
    /// A scratch that is not large enough is refused rather than indexed
    /// past its end.
    #[test]
    fn a_per_input_group_whose_scratch_is_too_small_is_refused() {
        let n_in = 256usize;
        let n_out = 32usize;
        let pool = ComputePool::new(2);
        let input: Vec<f32> = (0..n_in).map(|i| (i as f32 * 0.031).cos()).collect();

        let first_bytes = q8_0_bytes(n_in, n_out);
        let second_bytes = q8_0_bytes(n_in, n_out);
        let first = Weight::from_quantized(QuantizedTensor::from_bytes(
            &first_bytes,
            GGMLType::Q8_0,
            n_in,
            n_out,
        ));
        let second = Weight::from_quantized(QuantizedTensor::from_bytes(
            &second_bytes,
            GGMLType::Q8_0,
            n_in,
            n_out,
        ));

        // The group holds two activations of 256 values: the scratch needs
        // 512 bytes, this one holds 256.
        let mut small = Scratch::new(n_in);
        let mut first_output = vec![0.0f32; n_out];
        let mut second_output = vec![0.0f32; n_out];
        let mut group: Vec<(&Weight<'_>, &mut [f32], &[f32])> = Vec::new();
        group.push((&first, &mut first_output, &input));
        group.push((&second, &mut second_output, &input));
        assert!(
            quantize_and_matmul_group_per_input(
                &mut group,
                &mut small.q8k,
                &mut small.q8,
                &mut small.scales,
                &pool,
            )
            .is_err(),
            "a per-input group whose scratch cannot hold every activation must be refused"
        );

        // With a scratch that fits, the group computes -- and the bits are
        // the single-projection path's bits.
        let mut scratch = Scratch::new(n_in * 2);
        let mut grouped_first = vec![0.0f32; n_out];
        let mut grouped_second = vec![0.0f32; n_out];
        let mut group: Vec<(&Weight<'_>, &mut [f32], &[f32])> = Vec::new();
        group.push((&first, &mut grouped_first, &input));
        group.push((&second, &mut grouped_second, &input));
        quantize_and_matmul_group_per_input(
            &mut group,
            &mut scratch.q8k,
            &mut scratch.q8,
            &mut scratch.scales,
            &pool,
        )
        .expect("a scratch that fits holds the group");

        for (index, (weight, grouped)) in [(&first, &grouped_first), (&second, &grouped_second)]
            .into_iter()
            .enumerate()
        {
            let mut single = vec![0.0f32; n_out];
            weight.quantize_and_matmul_with_scratch(
                &input,
                &mut scratch.q8k,
                &mut scratch.q8,
                &mut scratch.scales,
                &mut single,
                &pool,
            );
            for (lane, (a, b)) in single.iter().zip(grouped).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "grouped projection {index} differs at lane {lane}"
                );
            }
        }
    }
}

/// The single-projection path's contract with the caller's scratch.
///
/// The scratch is hand-written: the caller hands over three buffers and the
/// entry writes the quantised activation into them. The lengths are runtime
/// values, so the only thing that keeps a caller honest is a check -- and
/// the check has to name the cause, because "index out of bounds" does not.
#[cfg(test)]
mod single_projection_scratch_tests {
    use super::*;
    use crate::core::tensor::GGMLType;
    use crate::core::thread_pool::ComputePool;

    /// A synthetic Q8_0 weight: one f16 scale plus 32 i8 per 32 values.
    fn q8_0_bytes(n_in: usize, n_out: usize) -> Vec<u8> {
        let blocks = n_in * n_out / 32;
        let mut bytes = Vec::with_capacity(blocks * 34);
        for block in 0..blocks {
            bytes.extend_from_slice(&crate::ops::f32_to_f16(0.01).to_le_bytes());
            for lane in 0..32 {
                bytes.push((((block * 32 + lane) * 7 % 127) as i8) as u8);
            }
        }
        bytes
    }

    /// A synthetic Q4_K weight: the ggml block is two f16 (`d`, `dmin`),
    /// twelve scale bytes and 128 packed nibbles.
    fn q4_k_bytes(n_in: usize, n_out: usize) -> Vec<u8> {
        let blocks = n_in * n_out / crate::ops::quant::QK_K;
        let mut bytes = Vec::with_capacity(blocks * crate::ops::quant::BLOCK_Q4K_SIZE);
        for block in 0..blocks {
            bytes.extend_from_slice(&crate::ops::f32_to_f16(0.01).to_le_bytes());
            bytes.extend_from_slice(&crate::ops::f32_to_f16(0.0).to_le_bytes());
            for lane in 0..12 {
                bytes.push((lane as u8).wrapping_mul(31));
            }
            for lane in 0..128 {
                bytes.push(((block * 128 + lane) * 13 % 255) as u8);
            }
        }
        bytes
    }

    /// A scratch with room for one activation of `n_in` values.
    fn scratch_for(n_in: usize) -> (Vec<crate::ops::quant::BlockQ8K>, Vec<u8>, Vec<f32>) {
        (
            vec![
                crate::ops::quant::BlockQ8K {
                    d: 0.0,
                    qs: [0; crate::ops::quant::QK_K],
                    bsums: [0; crate::ops::quant::QK_K / 16]
                };
                n_in.div_ceil(crate::ops::quant::QK_K)
            ],
            vec![0u8; n_in],
            vec![0.0f32; n_in.div_ceil(32)],
        )
    }

    /// A scratch that cannot hold the activation has to say so.
    ///
    /// The check exists because the alternative is an "index out of bounds"
    /// that names the symptom and not the cause -- and because the grouped
    /// entry refuses a group it cannot hold, so the caller's fallback lands
    /// here.
    #[test]
    #[should_panic(expected = "the projection scratch is too small")]
    fn a_scratch_that_cannot_hold_the_activation_says_so() {
        let n_in = 256usize;
        let n_out = 32usize;
        let pool = ComputePool::new(1);
        let bytes = q8_0_bytes(n_in, n_out);
        let weight = Weight::from_quantized(QuantizedTensor::from_bytes(
            &bytes,
            GGMLType::Q8_0,
            n_in,
            n_out,
        ));
        let input: Vec<f32> = (0..n_in).map(|i| (i as f32 * 0.031).cos()).collect();

        // A scratch sized for half the activation.
        let (mut q8k, mut q8, mut scales) = scratch_for(n_in / 2);
        let mut output = vec![0.0f32; n_out];
        weight.quantize_and_matmul_with_scratch(
            &input,
            &mut q8k,
            &mut q8,
            &mut scales,
            &mut output,
            &pool,
        );
    }

    /// A K-quant width that is not a whole number of super-blocks is
    /// refused.
    ///
    /// The kernel reads the weight's row in whole super-blocks, so the tail
    /// of a 384-wide row would be dropped and the dot product would be
    /// missing its last 128 terms. The shared layer refuses such a width
    /// (`PreparedRows::prepare`), and so does the grouped entry.
    #[test]
    #[should_panic(expected = "is not a multiple of")]
    fn a_k_quant_width_that_is_not_whole_super_blocks_is_refused() {
        let n_in = 384usize;
        let n_out = 32usize;
        let pool = ComputePool::new(1);
        let bytes = q4_k_bytes(n_in, n_out);
        let weight = Weight::from_quantized(QuantizedTensor::from_bytes(
            &bytes,
            GGMLType::Q4K,
            n_in,
            n_out,
        ));
        let input: Vec<f32> = (0..n_in).map(|i| (i as f32 * 0.031).cos()).collect();

        // The scratch is big enough; the width is what is refused.
        let (mut q8k, mut q8, mut scales) = scratch_for(n_in);
        let mut output = vec![0.0f32; n_out];
        weight.quantize_and_matmul_with_scratch(
            &input,
            &mut q8k,
            &mut q8,
            &mut scales,
            &mut output,
            &pool,
        );
    }

    /// An aligned K-quant projection still computes what the grouped path
    /// computes.
    ///
    /// The grouped entry rounds the super-block count up (the quantiser
    /// rounds the width up too), and the single path now does the same; the
    /// two have to agree bit for bit.
    #[test]
    fn an_aligned_k_quant_projection_agrees_with_the_grouped_path() {
        let n_in = 512usize;
        let n_out = 32usize;
        let pool = ComputePool::new(2);
        let bytes = q4_k_bytes(n_in, n_out);
        let weight = Weight::from_quantized(QuantizedTensor::from_bytes(
            &bytes,
            GGMLType::Q4K,
            n_in,
            n_out,
        ));
        let input: Vec<f32> = (0..n_in).map(|i| (i as f32 * 0.031).cos()).collect();

        let (mut q8k, mut q8, mut scales) = scratch_for(n_in);
        let mut single = vec![0.0f32; n_out];
        weight.quantize_and_matmul_with_scratch(
            &input,
            &mut q8k,
            &mut q8,
            &mut scales,
            &mut single,
            &pool,
        );

        let mut grouped = vec![0.0f32; n_out];
        {
            let mut group: Vec<(&Weight<'_>, &mut [f32])> = Vec::new();
            group.push((&weight, &mut grouped));
            quantize_and_matmul_group(&mut group, &input, &mut q8k, &mut q8, &mut scales, &pool)
                .expect("the group shares one activation format");
        }

        for (lane, (a, b)) in single.iter().zip(&grouped).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "the single and grouped paths differ at lane {lane}"
            );
        }
    }
}
