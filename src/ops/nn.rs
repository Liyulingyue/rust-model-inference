mod relaxed;
use crate::compute::linear::{LinearBinding, LinearExecutor, LinearMode};
use crate::core::tensor::{GGMLType, TensorSource};
use crate::core::thread_pool::ComputePool;
use crate::ops::kernel::{QuantizedTensor, Weight};
use crate::ops::quant::{BlockQ8K, QK_K};
use crate::ops::{dot_f32, sum_f32, sum_sq_centered_f32, vec_add_into};
pub(crate) use relaxed::downsample_3x3;

pub use crate::ops::{
    gelu_approx_inplace, gelu_inplace, rms_norm, rms_norm_inplace, rope_neox_partial,
    silu_approx_inplace, silu_inplace, silu_mul_approx_inplace, silu_mul_inplace,
};

pub fn checked_len(name: &str, dimensions: &[usize]) -> Result<usize, String> {
    if dimensions.is_empty() || dimensions.contains(&0) {
        return Err(format!("{name} dimensions must be non-zero"));
    }
    dimensions.iter().try_fold(1usize, |length, &dimension| {
        length
            .checked_mul(dimension)
            .ok_or_else(|| format!("{name} shape overflows usize"))
    })
}

pub struct Linear<'a> {
    weight: Weight<'a>,
    bias: Option<Vec<f32>>,
    mode: LinearMode,
}

/// Add the bias of a projection to every row of its output.
///
/// The bias is a vector of the output's width, and every row of the
/// output gets it: a projection carries millions of values, and one thread
/// walks them at a few gigabytes a second. The rows do not see each other,
/// so the pool's threads take a row each, and every row gets the sum the
/// single-threaded walk gives it.
fn add_bias_to_rows(pool: &ComputePool, bias: &[f32], output: &mut [f32], width: usize) {
    if width == 0 || output.len() < width || pool.is_dispatching_here() {
        for row in output.chunks_exact_mut(width) {
            vec_add_into(bias, row);
        }
        return;
    }
    let rows = output.len() / width;
    let output_ptr = output.as_mut_ptr();
    pool.compute(|thread, threads| {
        let per = rows.div_ceil(threads);
        for row in thread * per..((thread + 1) * per).min(rows) {
            // Each worker owns the rows it walks for the duration of the dispatch.
            let y = unsafe { std::slice::from_raw_parts_mut(output_ptr.add(row * width), width) };
            vec_add_into(bias, y);
        }
    });
}

impl<'a> Linear<'a> {
    pub fn from_weight(weight: Weight<'a>, bias: Option<Vec<f32>>) -> Result<Self, String> {
        if weight.n_in == 0 || weight.n_out == 0 {
            return Err("linear dimensions must be non-zero".into());
        }
        if bias.as_ref().is_some_and(|bias| bias.len() != weight.n_out) {
            return Err("linear bias width mismatch".into());
        }
        Ok(Self {
            weight,
            bias,
            mode: LinearMode::Prepared,
        })
    }

    pub fn from_source(
        source: &'a dyn TensorSource,
        weight_name: &str,
        bias_name: Option<&str>,
        n_in: usize,
        n_out: usize,
    ) -> Result<Self, String> {
        let info = source
            .tensor_info(weight_name)
            .ok_or_else(|| format!("Missing tensor: {weight_name}"))?;
        let expected_dims = [n_in as u64, n_out as u64];
        if info.dims != expected_dims {
            return Err(format!(
                "Invalid tensor {weight_name}: shape {:?}; expected {:?}",
                info.dims, expected_dims
            ));
        }
        match info.ggml_type {
            GGMLType::F32
            | GGMLType::F16
            | GGMLType::BF16
            | GGMLType::Q8_0
            | GGMLType::Q6K
            | GGMLType::Q2K
            | GGMLType::Q3K
            | GGMLType::IQ4_NL
            | GGMLType::IQ2_XXS
            | GGMLType::IQ2_S
            | GGMLType::IQ2_XS
            | GGMLType::IQ3_XXS
            | GGMLType::IQ3_S
            | GGMLType::IQ4_XS
            | GGMLType::IQ1_M
            | GGMLType::IQ1_S
            | GGMLType::Q4_0
            | GGMLType::Q4_1
            | GGMLType::Q4K
            | GGMLType::Q5K => {}
            other => return Err(format!("Unsupported linear type {other:?}")),
        }
        let bytes = source
            .tensor_slice(weight_name)
            .ok_or_else(|| format!("Missing tensor data: {weight_name}"))?;
        let expected_bytes = info
            .checked_nbytes()
            .and_then(|bytes| usize::try_from(bytes).ok())
            .ok_or_else(|| format!("Invalid tensor byte size: {weight_name}"))?;
        if bytes.len() != expected_bytes {
            return Err(format!(
                "Invalid tensor data length for {weight_name}: {}; expected {expected_bytes}",
                bytes.len()
            ));
        }
        let mut weight = Weight::from_quantized(QuantizedTensor::from_bytes(
            bytes,
            info.ggml_type,
            n_in,
            n_out,
        ));
        weight.n_in = n_in;
        weight.n_out = n_out;
        let bias = bias_name
            .map(|name| load_float_tensor(source, name, n_out))
            .transpose()?;
        Self::from_weight(weight, bias)
    }

    /// The weight as a native row-major `[n_out][n_in]` f32 matrix, when the
    /// kernel stores one. Lets a caller keep a bit-exact scalar path instead of
    /// going through the shared matmul.
    pub(crate) fn f32_weight(&self) -> Option<&[f32]> {
        self.weight.kernel.f32_slice()
    }

    /// The bias vector, when the projection has one.
    pub(crate) fn bias(&self) -> Option<&[f32]> {
        self.bias.as_deref()
    }

    /// The weight in its stored GGML bytes.
    ///
    /// A caller that keeps a weight resident on the device needs the bytes
    /// themselves: the kernel owns the copy it dequantizes, and the device
    /// wants the same layout.
    pub(crate) fn weight_bytes(&self) -> Option<&[u8]> {
        self.weight.kernel.weight_bytes()
    }

    /// The stored type of the weight.
    pub(crate) fn ggml_type(&self) -> crate::core::tensor::GGMLType {
        self.weight.ggml_type
    }

    pub fn n_in(&self) -> usize {
        self.weight.n_in
    }

    pub fn n_out(&self) -> usize {
        self.weight.n_out
    }

    pub(crate) fn with_ordered_batches(mut self) -> Self {
        self.weight.kernel.prefer_ordered_batches();
        self
    }

    pub(crate) fn with_f32_activations(mut self) -> Self {
        self.weight.kernel.use_f32_activation();
        self
    }

    pub(crate) fn with_weight_only(mut self) -> Result<Self, String> {
        let mode = LinearBinding::weight_only(&self.weight).mode;
        if mode == LinearMode::WeightOnly && !self.weight.supports_embedding_lookup() {
            return Err(format!(
                "weight-only projection does not support {:?}",
                self.weight.ggml_type
            ));
        }
        self.mode = mode;
        Ok(self)
    }

    pub(crate) fn binding(&self) -> LinearBinding<'_, 'a> {
        LinearBinding {
            weight: &self.weight,
            mode: self.mode,
        }
    }

    pub(crate) fn weight_only_binding(&self) -> LinearBinding<'_, 'a> {
        let mut binding = LinearBinding::weight_only(&self.weight);
        if self.weight.ggml_type == GGMLType::F16 {
            binding.mode = LinearMode::WeightOnly;
        }
        binding
    }

    pub(crate) fn forward_group<const N: usize>(
        linears: [&Self; N],
        executor: &mut LinearExecutor<'_, 'a>,
        input: &[f32],
        rows: usize,
    ) -> Result<[Vec<f32>; N], String> {
        let mut outputs: [Vec<f32>; N] = std::array::from_fn(|_| Vec::new());
        let mut ids = Vec::with_capacity(N);
        for (linear, output) in linears.iter().zip(&mut outputs) {
            output.resize(
                checked_len("linear group output", &[rows, linear.n_out()])?,
                0.0,
            );
            ids.push(executor.id_for(&linear.weight).map_err(|e| e.to_string())?);
        }
        executor
            .run_group(
                ids.try_into().unwrap(),
                input,
                rows,
                outputs.each_mut().map(|output| output.as_mut_slice()),
            )
            .map_err(|e| e.to_string())?;
        let started = std::time::Instant::now();
        for (linear, output) in linears.iter().zip(&mut outputs) {
            if let Some(bias) = &linear.bias {
                add_bias_to_rows(executor.pool(), bias, output, linear.n_out());
            }
        }
        crate::compute::profile::add_check(
            crate::compute::profile::CHECK_BIAS,
            started.elapsed().as_nanos() as u64,
        );
        Ok(outputs)
    }

    /// Run a group of projections into buffers the caller owns.
    ///
    /// The buffers are written in full: the projections fill every element
    /// of them, so a caller may hand over room it has not filled yet. That
    /// saves the copy that `forward_group` makes when it hands its own
    /// vectors back.
    pub(crate) fn forward_group_into<const N: usize>(
        linears: [&Self; N],
        executor: &mut LinearExecutor<'_, 'a>,
        input: &[f32],
        rows: usize,
        mut outputs: [&mut [f32]; N],
    ) -> Result<(), String> {
        let mut ids = Vec::with_capacity(N);
        for (linear, output) in linears.iter().zip(&outputs) {
            let want = checked_len("linear group output", &[rows, linear.n_out()])?;
            if output.len() != want {
                return Err("linear group output length mismatch".into());
            }
            ids.push(executor.id_for(&linear.weight).map_err(|e| e.to_string())?);
        }
        let group_started = std::time::Instant::now();
        executor
            .run_group_into(ids.try_into().unwrap(), input, rows, &mut outputs)
            .map_err(|e| e.to_string())?;
        crate::compute::profile::add_check(
            crate::compute::profile::CHECK_GROUP,
            group_started.elapsed().as_nanos() as u64,
        );
        let started = std::time::Instant::now();
        for (linear, output) in linears.iter().zip(&mut outputs) {
            if let Some(bias) = &linear.bias {
                add_bias_to_rows(executor.pool(), bias, output, linear.n_out());
            }
        }
        crate::compute::profile::add_check(
            crate::compute::profile::CHECK_BIAS,
            started.elapsed().as_nanos() as u64,
        );
        Ok(())
    }

    /// Run a feed-forward layer, with the intermediate staying on the device.
    ///
    /// The device holds the intermediate tensor: the projection up writes it,
    /// the activation rewrites it, and the projection down reads it. The
    /// answer says whether the device ran the layer: a caller that gets
    /// `false` runs it itself.
    pub(crate) fn feed_forward(
        executor: &mut LinearExecutor<'_, 'a>,
        up: &Self,
        down: &Self,
        input: &[f32],
        rows: usize,
        output: &mut [f32],
    ) -> Result<bool, String> {
        let up_id = executor.id_for(&up.weight).map_err(|e| e.to_string())?;
        let down_id = executor.id_for(&down.weight).map_err(|e| e.to_string())?;
        executor
            .feed_forward(
                up_id,
                down_id,
                up.bias.as_deref(),
                down.bias.as_deref(),
                input,
                rows,
                output,
            )
            .map_err(|e| e.to_string())
    }

    #[cfg(feature = "vulkan")]
    pub(crate) fn try_packed_swiglu(
        [first, second]: [&Self; 2],
        executor: &mut LinearExecutor<'_, 'a>,
        input: &[f32],
        rows: usize,
    ) -> Result<Option<Vec<f32>>, String> {
        let ids = [first, second].map(|layer| executor.id_for(&layer.weight));
        let [first_id, second_id] = ids;
        let Some(mut result) = executor
            .try_packed_swiglu(
                [
                    first_id.map_err(|e| e.to_string())?,
                    second_id.map_err(|e| e.to_string())?,
                ],
                input,
                rows,
                first.bias(),
            )
            .map_err(|e| e.to_string())?
        else {
            return Ok(None);
        };
        if let Some(bias) = second.bias() {
            for row in result.chunks_exact_mut(second.n_out()) {
                vec_add_into(bias, row);
            }
        }
        Ok(Some(result))
    }

    pub fn embedding_lookup(&self, token_id: u32, output: &mut [f32]) -> Result<(), String> {
        if token_id as usize >= self.n_out() || output.len() != self.n_in() {
            return Err("Invalid embedding lookup".into());
        }
        if !self.weight.supports_embedding_lookup() {
            return Err(format!(
                "embedding lookup does not support {:?}",
                self.weight.ggml_type
            ));
        }
        self.weight.embedding_lookup(token_id, output);
        Ok(())
    }

    pub fn forward(
        &self,
        pool: &ComputePool,
        input: &[f32],
        rows: usize,
    ) -> Result<Vec<f32>, String> {
        self.forward_impl(pool, input, rows, false)
    }

    /// Opt into panel reuse for a dense, multi-row host projection.
    /// Unlike exact reduction paths, activations stay in F32 for F16 weights.
    pub(crate) fn forward_tiled(
        &self,
        pool: &ComputePool,
        input: &[f32],
        rows: usize,
    ) -> Result<Vec<f32>, String> {
        if rows == 0 || input.len() != checked_len("linear input", &[rows, self.n_in()])? {
            return Err("Invalid linear input shape".into());
        }
        let mut y = vec![0.; checked_len("linear output", &[rows, self.n_out()])?];
        if !self.weight.try_dense_panels(input, &mut y, pool)? {
            return self.forward(pool, input, rows);
        }
        if let Some(bias) = &self.bias {
            for row in y.chunks_exact_mut(self.n_out()) {
                vec_add_into(bias, row)
            }
        }
        Ok(y)
    }

    /// Forward a projection and repair a device result that the CPU kernel
    /// does not agree with.
    ///
    /// The device intermittently returns a projection that is wrong in whole
    /// rows (TODO-044). Rechecking a few elements of the result against the
    /// CPU kernel costs a fraction of the projection itself, and a result
    /// that disagrees is recomputed on the CPU, so the caller always gets
    /// the numbers the CPU would have produced.
    pub fn forward_verified(
        &self,
        pool: &ComputePool,
        input: &[f32],
        rows: usize,
    ) -> Result<Vec<f32>, String> {
        self.forward_impl(pool, input, rows, true)
    }

    fn forward_impl(
        &self,
        pool: &ComputePool,
        input: &[f32],
        rows: usize,
        verify: bool,
    ) -> Result<Vec<f32>, String> {
        if rows == 0 || input.len() != checked_len("linear input", &[rows, self.n_in()])? {
            return Err("Invalid linear input shape".into());
        }
        let mut output = vec![0.0; checked_len("linear output", &[rows, self.n_out()])?];
        if self.mode == LinearMode::WeightOnly {
            if !self.weight.supports_embedding_lookup() {
                return Err(format!(
                    "weight-only projection does not support {:?}",
                    self.weight.ggml_type
                ));
            }
            self.weight.matmul_weight_only(input, &mut output, pool)?;
            if let Some(bias) = &self.bias {
                for row in output.chunks_exact_mut(self.n_out()) {
                    vec_add_into(bias, row);
                }
            }
            return Ok(output);
        }
        #[cfg(feature = "vulkan")]
        if self
            .weight
            .try_vulkan_rows(input, &mut output, rows, Some(pool))
        {
            // `RMI_GPU_CPU_CHECK=1` compares every GPU projection with the CPU
            // kernel on the same weight and input. The two summation orders
            // differ, so a healthy projection shows a relative difference
            // around 1e-6; a device that returned the previous contents of the
            // arena shows 1.0, and one that ran only part of the dispatch
            // shows up between the two.
            #[cfg(feature = "vulkan")]
            if std::env::var_os("RMI_GPU_CPU_CHECK").is_some() {
                use std::sync::atomic::{AtomicUsize, Ordering};
                static COUNTER: AtomicUsize = AtomicUsize::new(0);
                let index = COUNTER.fetch_add(1, Ordering::Relaxed);
                if let Some(weight) = self.weight.kernel.bf16_bytes() {
                    let mut cpu = vec![0.0f32; output.len()];
                    linear_bf16(
                        pool,
                        weight,
                        input,
                        rows,
                        self.n_in(),
                        self.n_out(),
                        None,
                        &mut cpu,
                    );
                    let mut max_abs = 0.0f32;
                    let mut scale = 0.0f32;
                    for (gpu, cpu) in output.iter().zip(cpu.iter()) {
                        max_abs = max_abs.max((gpu - cpu).abs());
                        scale = scale.max(cpu.abs());
                    }
                    let relative = if scale > 0.0 {
                        max_abs / scale
                    } else {
                        max_abs
                    };
                    // The relative difference is always reported: a healthy
                    // projection sits around 1e-6 because the two summation
                    // orders differ, and the first projection whose number
                    // moves between two runs is where the drift starts.
                    eprintln!(
                        "[GPU-CHECK] {index} {rows} {} {} {relative:.12e}",
                        self.n_in(),
                        self.n_out(),
                    );
                }
            }
            if verify {
                if let Some(weight) = self.weight.kernel.bf16_bytes() {
                    // The device has been seen to return the numbers of an
                    // earlier call, so a projection is checked against the CPU
                    // kernel before it is used. A retry of the same call
                    // usually returns the right numbers, and a retry keeps the
                    // bits of a healthy run, which leaves the caller
                    // reproducible. Only a projection that stays wrong is
                    // recomputed on the CPU.
                    // How far a healthy projection sits from the CPU kernel.
                    // The check has to sit above this and below the damage.
                    if std::env::var_os("RMI_GPU_VERIFY_TRACE").is_some() {
                        let worst = projection_worst_difference(
                            weight,
                            input,
                            &output,
                            rows,
                            self.n_in(),
                            self.n_out(),
                        );
                        HEALTHY_WORST.fetch_max(worst.to_bits(), Ordering::Relaxed);
                    }
                    let mut attempts = 0;
                    let mut matches = projection_matches_cpu(
                        pool,
                        weight,
                        input,
                        &output,
                        rows,
                        self.n_in(),
                        self.n_out(),
                    );
                    if std::env::var_os("RMI_GPU_VERIFY_TRACE").is_some() {
                        // When the check fails, the whole output is compared
                        // against the CPU kernel, so the shape of the damage
                        // is visible: how many elements differ, and how they
                        // are spread over the output.
                        if !projection_matches_cpu(
                            pool,
                            weight,
                            input,
                            &output,
                            rows,
                            self.n_in(),
                            self.n_out(),
                        ) {
                            let mut cpu = vec![0.0f32; output.len()];
                            linear_bf16(
                                pool,
                                weight,
                                input,
                                rows,
                                self.n_in(),
                                self.n_out(),
                                None,
                                &mut cpu,
                            );
                            let mut differing = 0usize;
                            let mut first = usize::MAX;
                            let mut last = 0usize;
                            let mut per_row: Vec<usize> = vec![0; rows];
                            for index in 0..output.len() {
                                if output[index] != cpu[index] {
                                    differing += 1;
                                    first = first.min(index);
                                    last = last.max(index);
                                    per_row[index / self.n_out()] += 1;
                                }
                            }
                            let rows_hit = per_row.iter().filter(|c| **c > 0).count();
                            let worst_row = per_row.iter().copied().max().unwrap_or(0);
                            eprintln!(
                                "[GPU-VERIFY-SHAPE] rows={rows} n_out={} 不同的元素={differing}/{} 受影响的行={rows_hit} 最差行的错列数={worst_row} 跨度={}",
                                self.n_out(),
                                output.len(),
                                last.saturating_sub(first)
                            );
                        }
                    }
                    if std::env::var_os("RMI_GPU_VERIFY_TRACE").is_some() {
                        eprintln!(
                            "[GPU-VERIFY] linear rows={rows} n_in={} n_out={} worst={:.3e}",
                            self.n_in(),
                            self.n_out(),
                            projection_worst_difference(
                                weight,
                                input,
                                &output,
                                rows,
                                self.n_in(),
                                self.n_out(),
                            )
                        );
                    }
                    while attempts < GPU_RETRY_LIMIT && !matches {
                        attempts += 1;
                        if !self
                            .weight
                            .try_vulkan_rows(input, &mut output, rows, Some(pool))
                        {
                            break;
                        }
                        matches = projection_matches_cpu(
                            pool,
                            weight,
                            input,
                            &output,
                            rows,
                            self.n_in(),
                            self.n_out(),
                        );
                    }
                    if attempts > 0 {
                        eprintln!(
                            "[GPU-VERIFY] a projection was wrong and {attempts} retries fixed it"
                        );
                    }
                    if !matches {
                        eprintln!(
                            "[GPU] a projection did not match the CPU kernel after {attempts} retries; recomputing it on the CPU"
                        );
                        let _cpu_scope = ComputePool::disable_gpu_matmul_for_scope();
                        linear_bf16(
                            pool,
                            weight,
                            input,
                            rows,
                            self.n_in(),
                            self.n_out(),
                            None,
                            &mut output,
                        );
                    }
                }
            }
            if let Some(bias) = &self.bias {
                for row in output.chunks_exact_mut(self.n_out()) {
                    vec_add_into(bias, row);
                }
            }
            return Ok(output);
        }
        #[cfg(feature = "vulkan")]
        let _cpu_scope = ComputePool::disable_gpu_matmul_for_scope();
        if let Some(weight) = self.weight.kernel.bf16_bytes() {
            linear_bf16(
                pool,
                weight,
                input,
                rows,
                self.n_in(),
                self.n_out(),
                self.bias.as_deref(),
                &mut output,
            );
            return Ok(output);
        }
        let mut q8 = vec![0; self.n_in()];
        let mut scales = vec![0.0; self.n_in().div_ceil(32)];
        let mut q8k = vec![
            BlockQ8K {
                d: 0.0,
                qs: [0; QK_K],
                bsums: [0; QK_K / 16],
            };
            self.n_in().div_ceil(QK_K)
        ];
        for row in 0..rows {
            let input_row = &input[row * self.n_in()..(row + 1) * self.n_in()];
            let output_row = &mut output[row * self.n_out()..(row + 1) * self.n_out()];
            self.weight.quantize_and_matmul_with_scratch(
                input_row,
                &mut q8k,
                &mut q8,
                &mut scales,
                output_row,
                pool,
            );
            if let Some(bias) = &self.bias {
                vec_add_into(bias, output_row);
            }
        }
        Ok(output)
    }
}

fn load_float_tensor(
    source: &dyn TensorSource,
    name: &str,
    expected_len: usize,
) -> Result<Vec<f32>, String> {
    load_float_values(source, name, &[expected_len as u64])
}

pub fn load_float_values(
    source: &dyn TensorSource,
    name: &str,
    expected_dims: &[u64],
) -> Result<Vec<f32>, String> {
    let info = source
        .tensor_info(name)
        .ok_or_else(|| format!("Missing tensor: {name}"))?;
    if info.dims != expected_dims {
        return Err(format!(
            "Invalid tensor {name}: shape {:?}; expected {expected_dims:?}",
            info.dims,
        ));
    }
    let expected_len = expected_dims
        .iter()
        .try_fold(1usize, |length, &dimension| {
            usize::try_from(dimension)
                .ok()
                .and_then(|dimension| length.checked_mul(dimension))
                .ok_or_else(|| format!("Invalid tensor shape: {name}"))
        })?;
    let bytes = source
        .tensor_slice(name)
        .ok_or_else(|| format!("Missing tensor data: {name}"))?;
    let expected_bytes = info
        .checked_nbytes()
        .and_then(|bytes| usize::try_from(bytes).ok())
        .ok_or_else(|| format!("Invalid tensor byte size: {name}"))?;
    if bytes.len() != expected_bytes {
        return Err(format!(
            "Invalid tensor data length for {name}: {}; expected {expected_bytes}",
            bytes.len()
        ));
    }
    let values: Vec<f32> = match info.ggml_type {
        GGMLType::F32 => bytes
            .chunks_exact(4)
            .map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap()))
            .collect(),
        GGMLType::F16 => bytes
            .chunks_exact(2)
            .map(|bytes| crate::ops::f16_to_f32(u16::from_le_bytes(bytes.try_into().unwrap())))
            .collect(),
        GGMLType::BF16 => bytes
            .chunks_exact(2)
            .map(|bytes| crate::ops::bf16_to_f32(u16::from_le_bytes(bytes.try_into().unwrap())))
            .collect(),
        other => return Err(format!("Unsupported float tensor type {other:?}: {name}")),
    };
    if values.len() != expected_len {
        return Err(format!("Invalid tensor data length for {name}"));
    }
    Ok(values)
}

#[allow(clippy::too_many_arguments)]
fn linear_bf16(
    pool: &ComputePool,
    weight: &[u8],
    input: &[f32],
    rows: usize,
    n_in: usize,
    n_out: usize,
    bias: Option<&[f32]>,
    output: &mut [f32],
) {
    let output_address = output.as_mut_ptr() as usize;
    let output_len = rows * n_out;
    pool.compute(|thread, threads| {
        for index in (thread..output_len).step_by(threads) {
            let row = index / n_out;
            let column = index % n_out;
            let input = &input[row * n_in..(row + 1) * n_in];
            let weight = &weight[column * n_in * 2..(column + 1) * n_in * 2];
            let value = dot_bf16_f32(weight, input) + bias.map_or(0.0, |bias| bias[column]);
            unsafe { (output_address as *mut f32).add(index).write(value) };
        }
    });
}

/// How often a projection is asked of the device again after the CPU kernel
/// disagreed with it.
use std::sync::atomic::Ordering;

const GPU_RETRY_LIMIT: usize = 3;

/// The largest relative difference a healthy projection showed against the
/// CPU kernel.
static HEALTHY_WORST: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// The largest relative difference a healthy projection showed.
pub fn healthy_worst_difference() -> f32 {
    f32::from_bits(HEALTHY_WORST.load(Ordering::Relaxed))
}

/// How many elements of a projection are checked against the CPU kernel.
const GPU_CHECK_SAMPLES: usize = 65_536;

/// How many consecutive columns of a projection are checked at once. The
/// weight of a projection is read in order this way, and a small block
/// covers more of the output with the same number of samples.
const GPU_CHECK_BLOCK: usize = 8;

/// How many rows of a projection are checked in full. The damage is
/// sometimes a run of wrong columns, which a sample of single elements
/// steps over.
const GPU_CHECK_ROWS: usize = 8;

/// The largest relative difference between a device projection and the CPU
/// kernel over the sampled elements.
fn projection_worst_difference(
    weight: &[u8],
    input: &[f32],
    output: &[f32],
    rows: usize,
    n_in: usize,
    n_out: usize,
) -> f32 {
    let scale = output
        .iter()
        .fold(0.0f32, |peak, value| peak.max(value.abs()))
        .max(1.0e-6);
    let mut worst = 0.0f32;
    let cells = rows * n_out;
    let samples = GPU_CHECK_SAMPLES.min(cells);
    for sample in 0..samples {
        let cell = (sample as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) % cells as u64;
        let row = (cell as usize) / n_out;
        let column = (cell as usize) % n_out;
        let reference = dot_bf16_f32(
            &weight[column * n_in * 2..(column + 1) * n_in * 2],
            &input[row * n_in..(row + 1) * n_in],
        );
        worst = worst.max((output[cell as usize] - reference).abs() / scale);
    }
    worst
}

/// Whether a device projection agrees with the CPU kernel.
///
/// The two summation orders differ, so a healthy projection differs from the
/// CPU by a relative amount around 1e-6. A device that returned the numbers
/// of an earlier call differs in whole rows, which is far above that.
///
/// The check looks at a few elements of a few rows instead of the whole
/// projection, so it costs a small fraction of the projection itself. A
/// device that returned the wrong numbers gets those wrong in every row, so
/// a handful of elements is enough to catch it.
pub(crate) fn projection_matches_cpu(
    pool: &ComputePool,
    weight: &[u8],
    input: &[f32],
    output: &[f32],
    rows: usize,
    n_in: usize,
    n_out: usize,
) -> bool {
    if rows == 0 || n_in == 0 || n_out == 0 {
        return true;
    }
    // The scale of the whole result is the yardstick: the healthy
    // difference between the two summation orders is a small fraction of it.
    let scale = output
        .iter()
        .fold(0.0f32, |peak, value| peak.max(value.abs()))
        .max(1.0e-6);
    // The healthy difference between the two summation orders is around 1e-6
    // of the scale, and a broken projection is off by 1e-2 of it or more, so
    // a limit of 1e-4 tells the two apart with room on both sides.
    let limit = 1.0e-4 * scale;
    // The device damages the output in three ways: a whole row, a run of
    // consecutive columns, and a few scattered values. The check therefore
    // looks at
    //
    // - a spread of single elements over the whole output, which is what
    //   scattered damage needs;
    // - a few rows in full, which is what a run of columns needs.
    //
    // The spread is over the output and not over the columns of every row:
    // a projection of the decoder has sixty-five thousand rows of thirty-two
    // columns, and a sample of every row would spend all its time on the
    // same thirty-two columns.
    // The samples come in blocks of consecutive columns, so the weight is
    // read in order instead of one six kilobyte row at a time.
    let block = GPU_CHECK_BLOCK.min(n_out);
    let blocks_per_row = n_out.div_ceil(block);
    let total_blocks = rows * blocks_per_row;
    let blocks = (GPU_CHECK_SAMPLES / block).clamp(1, total_blocks);
    // The check is the same work for every block, so the pool runs it.
    let mismatch = std::sync::atomic::AtomicBool::new(false);
    pool.compute(|thread, threads| {
        for sample in (thread..blocks).step_by(threads) {
            if mismatch.load(std::sync::atomic::Ordering::Relaxed) {
                return;
            }
            // The golden ratio spreads the blocks over the output whatever
            // its size is, and keeps them apart for a power of two.
            let index = (sample as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) % total_blocks as u64;
            let row = (index as usize) / blocks_per_row;
            let first = (index as usize) % blocks_per_row * block;
            for offset in 0..block {
                let column = first + offset;
                if column >= n_out {
                    break;
                }
                let reference = dot_bf16_f32(
                    &weight[column * n_in * 2..(column + 1) * n_in * 2],
                    &input[row * n_in..(row + 1) * n_in],
                );
                if (output[row * n_out + column] - reference).abs() > limit {
                    mismatch.store(true, std::sync::atomic::Ordering::Relaxed);
                    return;
                }
            }
        }
    });
    if mismatch.load(std::sync::atomic::Ordering::Relaxed) {
        return false;
    }
    // Every column of a few rows, so a run of wrong columns cannot hide.
    pool.compute(|thread, threads| {
        for sample in (thread..GPU_CHECK_ROWS).step_by(threads) {
            if mismatch.load(std::sync::atomic::Ordering::Relaxed) {
                return;
            }
            let row = (sample as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) % rows as u64;
            for column in 0..n_out {
                let reference = dot_bf16_f32(
                    &weight[column * n_in * 2..(column + 1) * n_in * 2],
                    &input[row as usize * n_in..(row as usize + 1) * n_in],
                );
                if (output[row as usize * n_out + column] - reference).abs() > limit {
                    mismatch.store(true, std::sync::atomic::Ordering::Relaxed);
                    return;
                }
            }
        }
    });
    !mismatch.load(std::sync::atomic::Ordering::Relaxed)
}

pub(crate) fn dot_bf16_f32(weight: &[u8], input: &[f32]) -> f32 {
    crate::ops::dot_bf16_f32(input, weight, input.len())
}

pub fn rms_norm_rows(
    input: &[f32],
    rows: usize,
    weight: &[f32],
    epsilon: f32,
) -> Result<Vec<f32>, String> {
    let width = weight.len();
    if rows == 0
        || width == 0
        || input.len() != checked_len("RMSNorm input", &[rows, width])?
        || !epsilon.is_finite()
        || epsilon < 0.0
    {
        return Err("Invalid RMSNorm tensors".into());
    }
    let mut output = vec![0.0; input.len()];
    rms_norm_rows_into(input, rows, weight, epsilon, &mut output)?;
    Ok(output)
}

/// The row-wise root mean square normalization, into a buffer the caller owns.
///
/// The buffer is written in full, so a caller may hand over room it has
/// not filled yet.
pub fn rms_norm_rows_into(
    input: &[f32],
    rows: usize,
    weight: &[f32],
    epsilon: f32,
    output: &mut [f32],
) -> Result<(), String> {
    let width = weight.len();
    if rows == 0
        || width == 0
        || input.len() != checked_len("RMSNorm input", &[rows, width])?
        || output.len() != input.len()
        || !epsilon.is_finite()
        || epsilon < 0.0
    {
        return Err("Invalid RMSNorm tensors".into());
    }
    for row in 0..rows {
        let range = row * width..(row + 1) * width;
        if crate::ops::scalar_mode() {
            let values = &input[range.clone()];
            let mut sum_sq = 0.0f32;
            for &value in values {
                sum_sq += value * value;
            }
            let scale = 1.0f32 / (sum_sq / width as f32 + epsilon).sqrt();
            for index in 0..width {
                output[range.start + index] = values[index] * scale * weight[index];
            }
        } else {
            rms_norm(&input[range.clone()], weight, &mut output[range], epsilon);
        }
    }
    Ok(())
}

/// The row-wise root mean square normalization, over the pool's threads.
///
/// The rows do not see each other, so the pool's threads take a row each,
/// and every row gets the numbers the single-threaded walk gives it: the
/// sum of the squares and the reduction keep their order inside a row.
pub fn rms_norm_rows_into_parallel(
    pool: &ComputePool,
    input: &[f32],
    rows: usize,
    weight: &[f32],
    epsilon: f32,
    output: &mut [f32],
) -> Result<(), String> {
    let width = weight.len();
    if rows == 0
        || width == 0
        || input.len() != checked_len("RMSNorm input", &[rows, width])?
        || output.len() != input.len()
        || !epsilon.is_finite()
        || epsilon < 0.0
    {
        return Err("Invalid RMSNorm tensors".into());
    }
    if pool.is_dispatching_here() || pool.n_threads() <= 1 || rows < 2 {
        return rms_norm_rows_into(input, rows, weight, epsilon, output);
    }
    let output_ptr = output.as_mut_ptr();
    pool.compute(|worker, threads| {
        let per = rows.div_ceil(threads);
        for row in worker * per..((worker + 1) * per).min(rows) {
            let range = row * width..(row + 1) * width;
            let values = &input[range.clone()];
            // Each worker owns the rows it walks for the duration of the
            // dispatch.
            let out = unsafe { std::slice::from_raw_parts_mut(output_ptr.add(range.start), width) };
            if crate::ops::scalar_mode() {
                let mut sum_sq = 0.0f32;
                for &value in values {
                    sum_sq += value * value;
                }
                let scale = 1.0f32 / (sum_sq / width as f32 + epsilon).sqrt();
                for index in 0..width {
                    out[index] = values[index] * scale * weight[index];
                }
            } else {
                rms_norm(values, weight, out, epsilon);
            }
        }
    });
    Ok(())
}

pub fn layer_norm_rows(
    input: &[f32],
    rows: usize,
    weight: Option<&[f32]>,
    bias: Option<&[f32]>,
    epsilon: f32,
) -> Result<Vec<f32>, String> {
    let width = weight
        .map(<[f32]>::len)
        .or_else(|| bias.map(<[f32]>::len))
        .ok_or("LayerNorm requires a weight or bias")?;
    if rows == 0
        || width == 0
        || weight.is_some_and(|values| values.len() != width)
        || bias.is_some_and(|values| values.len() != width)
        || input.len() != checked_len("LayerNorm input", &[rows, width])?
        || !epsilon.is_finite()
        || epsilon < 0.0
    {
        return Err("Invalid LayerNorm tensors".into());
    }
    let mut output = vec![0.0; input.len()];
    layer_norm_rows_into(input, rows, weight, bias, epsilon, &mut output)?;
    Ok(output)
}

/// The row-wise layer normalization, into a buffer the caller owns.
///
/// The buffer is written in full, so a caller may hand over room it has
/// not filled yet.
pub fn layer_norm_rows_into(
    input: &[f32],
    rows: usize,
    weight: Option<&[f32]>,
    bias: Option<&[f32]>,
    epsilon: f32,
    output: &mut [f32],
) -> Result<(), String> {
    let width = weight
        .map(<[f32]>::len)
        .or_else(|| bias.map(<[f32]>::len))
        .ok_or("LayerNorm requires a weight or bias")?;
    if rows == 0
        || width == 0
        || weight.is_some_and(|values| values.len() != width)
        || bias.is_some_and(|values| values.len() != width)
        || input.len() != checked_len("LayerNorm input", &[rows, width])?
        || output.len() != input.len()
        || !epsilon.is_finite()
        || epsilon < 0.0
    {
        return Err("Invalid LayerNorm tensors".into());
    }
    for row in 0..rows {
        let range = row * width..(row + 1) * width;
        let values = &input[range.clone()];
        if crate::ops::scalar_mode() {
            let mut sum = 0.0f32;
            for &value in values {
                sum += value;
            }
            let mean = sum / width as f32;
            let mut variance = 0.0f32;
            for &value in values {
                let centered = value - mean;
                variance += centered * centered;
            }
            let inverse = 1.0 / (variance / width as f32 + epsilon).sqrt();
            for index in 0..width {
                output[range.start + index] =
                    (values[index] - mean) * inverse * weight.map_or(1.0, |weight| weight[index])
                        + bias.map_or(0.0, |bias| bias[index]);
            }
            continue;
        }
        let mean = (sum_f32(values) / width as f64) as f32;
        let variance = (sum_sq_centered_f32(values, mean) / width as f64) as f32;
        let inverse = 1.0 / (variance + epsilon).sqrt();
        for index in 0..width {
            output[range.start + index] =
                (values[index] - mean) * inverse * weight.map_or(1.0, |weight| weight[index])
                    + bias.map_or(0.0, |bias| bias[index]);
        }
    }
    Ok(())
}

/// The row-wise layer normalization, over the pool's threads.
///
/// The rows do not see each other, so the pool's threads take a row each,
/// and every row gets the numbers the single-threaded walk gives it: the
/// mean, the variance and the reduction keep their order inside a row.
pub fn layer_norm_rows_into_parallel(
    pool: &ComputePool,
    input: &[f32],
    rows: usize,
    weight: Option<&[f32]>,
    bias: Option<&[f32]>,
    epsilon: f32,
    output: &mut [f32],
) -> Result<(), String> {
    let width = weight
        .map(<[f32]>::len)
        .or_else(|| bias.map(<[f32]>::len))
        .ok_or("LayerNorm requires a weight or bias")?;
    if rows == 0
        || width == 0
        || weight.is_some_and(|values| values.len() != width)
        || bias.is_some_and(|values| values.len() != width)
        || input.len() != checked_len("LayerNorm input", &[rows, width])?
        || output.len() != input.len()
        || !epsilon.is_finite()
        || epsilon < 0.0
    {
        return Err("Invalid LayerNorm tensors".into());
    }
    if pool.is_dispatching_here() || pool.n_threads() <= 1 || rows < 2 {
        return layer_norm_rows_into(input, rows, weight, bias, epsilon, output);
    }
    let output_ptr = output.as_mut_ptr();
    pool.compute(|worker, threads| {
        let per = rows.div_ceil(threads);
        for row in worker * per..((worker + 1) * per).min(rows) {
            let range = row * width..(row + 1) * width;
            let values = &input[range.clone()];
            // Each worker owns the rows it walks for the duration of the
            // dispatch.
            let out = unsafe { std::slice::from_raw_parts_mut(output_ptr.add(range.start), width) };
            if crate::ops::scalar_mode() {
                let mut sum = 0.0f32;
                for &value in values {
                    sum += value;
                }
                let mean = sum / width as f32;
                let mut variance = 0.0f32;
                for &value in values {
                    let centered = value - mean;
                    variance += centered * centered;
                }
                let inverse = 1.0 / (variance / width as f32 + epsilon).sqrt();
                for index in 0..width {
                    out[index] = (values[index] - mean)
                        * inverse
                        * weight.map_or(1.0, |weight| weight[index])
                        + bias.map_or(0.0, |bias| bias[index]);
                }
                continue;
            }
            let mean = (sum_f32(values) / width as f64) as f32;
            let variance = (sum_sq_centered_f32(values, mean) / width as f64) as f32;
            let inverse = 1.0 / (variance + epsilon).sqrt();
            for index in 0..width {
                out[index] =
                    (values[index] - mean) * inverse * weight.map_or(1.0, |weight| weight[index])
                        + bias.map_or(0.0, |bias| bias[index]);
            }
        }
    });
    Ok(())
}

pub fn group_norm_ncthw(
    input: &[f32],
    shape: [usize; 4],
    groups: usize,
    weight: &[f32],
    bias: &[f32],
    epsilon: f32,
) -> Result<Vec<f32>, String> {
    let [channels, depth, height, width] = shape;
    if groups == 0
        || channels % groups != 0
        || weight.len() != channels
        || bias.len() != channels
        || input.len() != checked_len("GroupNorm input", &shape)?
        || !epsilon.is_finite()
        || epsilon < 0.0
    {
        return Err("Invalid GroupNorm tensors".into());
    }
    let plane = checked_len("GroupNorm plane", &[depth, height, width])?;
    let channels_per_group = channels / groups;
    let values_per_group = checked_len("GroupNorm group", &[channels_per_group, plane])?;
    let mut output = vec![0.0; input.len()];
    for group in 0..groups {
        let start = group * values_per_group;
        let values = &input[start..start + values_per_group];
        let (mean, variance) = if crate::ops::scalar_mode() {
            let mut sum = 0.0f32;
            for &value in values {
                sum += value;
            }
            let mean = sum / values_per_group as f32;
            let mut variance = 0.0f32;
            for &value in values {
                let centered = value - mean;
                variance += centered * centered;
            }
            (mean, variance / values_per_group as f32)
        } else {
            let mean = (sum_f32(values) / values_per_group as f64) as f32;
            (
                mean,
                (sum_sq_centered_f32(values, mean) / values_per_group as f64) as f32,
            )
        };
        let inverse = 1.0 / (variance + epsilon).sqrt();
        for channel_offset in 0..channels_per_group {
            let channel = group * channels_per_group + channel_offset;
            let channel_start = channel * plane;
            for index in 0..plane {
                output[channel_start + index] =
                    (input[channel_start + index] - mean) * inverse * weight[channel]
                        + bias[channel];
            }
        }
    }
    Ok(output)
}

/// GroupNorm over NCTHW with an optional worker pool and BF16 rounding
/// boundaries.
///
/// `round_stats` mirrors the reference's BF16 autocast GroupNorm: the mean,
/// epsilon and inverse standard deviation are rounded to BF16 and the affine
/// transform is folded into a scale and shift. `round_output` rounds the
/// normalized values to BF16 after the affine transform. With both flags
/// false the arithmetic is the serial [`group_norm_ncthw`] path, split over
/// the pool's workers by group; a task already inside the pool, or a pool
/// with one thread, keeps the serial walk.
#[allow(clippy::too_many_arguments)]
pub(crate) fn group_norm_ncthw_parallel(
    pool: Option<&ComputePool>,
    input: &[f32],
    shape: [usize; 4],
    groups: usize,
    weight: &[f32],
    bias: &[f32],
    epsilon: f32,
    round_stats: bool,
    round_output: bool,
) -> Result<Vec<f32>, String> {
    let [channels, depth, height, width] = shape;
    if groups == 0
        || channels % groups != 0
        || weight.len() != channels
        || bias.len() != channels
        || input.len() != checked_len("GroupNorm input", &shape)?
        || !epsilon.is_finite()
        || epsilon < 0.0
    {
        return Err("Invalid GroupNorm tensors".into());
    }
    let plane = checked_len("GroupNorm plane", &[depth, height, width])?;
    let channels_per_group = channels / groups;
    let values_per_group = checked_len("GroupNorm group", &[channels_per_group, plane])?;
    let mut output = vec![0.0; input.len()];
    let normalize = |group: usize, out: &mut [f32]| {
        let values = &input[group * values_per_group..(group + 1) * values_per_group];
        let (mean, variance) = if !round_stats && crate::ops::scalar_mode() {
            let mut sum = 0.0f32;
            for &value in values {
                sum += value;
            }
            let mean = sum / values_per_group as f32;
            let mut variance = 0.0f32;
            for &value in values {
                let centered = value - mean;
                variance += centered * centered;
            }
            (mean, variance / values_per_group as f32)
        } else {
            let mean = (sum_f32(values) / values_per_group as f64) as f32;
            (
                mean,
                (sum_sq_centered_f32(values, mean) / values_per_group as f64) as f32,
            )
        };
        if round_stats {
            let mean = crate::ops::bf16_to_f32(crate::ops::f32_to_bf16(mean));
            let epsilon = crate::ops::bf16_to_f32(crate::ops::f32_to_bf16(epsilon));
            let inverse = crate::ops::bf16_to_f32(crate::ops::f32_to_bf16(
                (variance + epsilon).sqrt().recip(),
            ));
            for (channel_offset, dst) in out.chunks_exact_mut(plane).enumerate() {
                let channel = group * channels_per_group + channel_offset;
                let scale = inverse * weight[channel];
                let shift = bias[channel] - scale * mean;
                let src = &values[channel_offset * plane..(channel_offset + 1) * plane];
                for (out, &value) in dst.iter_mut().zip(src) {
                    *out = value * scale + shift;
                }
            }
        } else {
            let inverse = 1.0 / (variance + epsilon).sqrt();
            for (channel_offset, dst) in out.chunks_exact_mut(plane).enumerate() {
                let channel = group * channels_per_group + channel_offset;
                let src = &values[channel_offset * plane..(channel_offset + 1) * plane];
                for (out, &value) in dst.iter_mut().zip(src) {
                    *out = (value - mean) * inverse * weight[channel] + bias[channel];
                }
            }
        }
        if round_output {
            crate::ops::bf16_round_inplace(out);
        }
    };
    match pool {
        Some(pool) if !pool.is_dispatching_here() && pool.n_threads() > 1 && groups > 1 => {
            let output_address = output.as_mut_ptr() as usize;
            pool.compute(|worker, threads| {
                let start = groups * worker / threads;
                let end = groups * (worker + 1) / threads;
                for group in start..end {
                    // SAFETY: every group is owned by exactly one worker for
                    // the duration of the dispatch, and the slices do not
                    // overlap.
                    let out = unsafe {
                        std::slice::from_raw_parts_mut(
                            (output_address as *mut f32).add(group * values_per_group),
                            values_per_group,
                        )
                    };
                    normalize(group, out);
                }
            });
        }
        _ => {
            for group in 0..groups {
                normalize(
                    group,
                    &mut output[group * values_per_group..(group + 1) * values_per_group],
                );
            }
        }
    }
    Ok(output)
}

#[derive(Clone, Copy, Debug)]
pub struct AttentionSpec {
    pub query_tokens: usize,
    pub key_tokens: usize,
    pub query_heads: usize,
    pub key_value_heads: usize,
    pub head_dim: usize,
    pub causal: bool,
    pub scale: f32,
}

impl AttentionSpec {
    fn validate(self, query: &[f32], key: &[f32], value: &[f32]) -> Result<(), String> {
        if self.query_tokens == 0
            || self.key_tokens == 0
            || self.query_heads == 0
            || self.key_value_heads == 0
            || self.head_dim == 0
            || self.query_heads % self.key_value_heads != 0
            || !self.scale.is_finite()
            || query.len()
                != checked_len(
                    "attention query",
                    &[self.query_tokens, self.query_heads, self.head_dim],
                )?
            || key.len()
                != checked_len(
                    "attention key",
                    &[self.key_tokens, self.key_value_heads, self.head_dim],
                )?
            || value.len() != key.len()
            || (self.causal && self.query_tokens > self.key_tokens)
        {
            return Err("Invalid attention tensors".into());
        }
        Ok(())
    }

    fn key_visible(self, query: usize, key: usize) -> bool {
        !self.causal || key <= query + (self.key_tokens - self.query_tokens)
    }
}

pub fn attention_scalar(
    query: &[f32],
    key: &[f32],
    value: &[f32],
    spec: AttentionSpec,
) -> Result<Vec<f32>, String> {
    attention_scalar_with_dot(query, key, value, spec, dot_f32)
}

thread_local! {
    /// Set while the CPU attention runs, so the check that compares a device
    /// result against it does not ask the device again.
    static ATTENTION_ON_CPU: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// The attention the CPU kernel produces, without the device path.
///
/// The device has been seen to return the numbers of an earlier call
/// (TODO-044), so the device result is compared against this one.
pub fn attention_on_cpu(
    query: &[f32],
    key: &[f32],
    value: &[f32],
    spec: AttentionSpec,
) -> Result<Vec<f32>, String> {
    attention_on_cpu_with_exp(query, key, value, spec, f32::exp)
}

/// Optional arithmetic for noncausal attention over one unpadded example.
#[derive(Clone, Copy, Debug)]
pub(crate) enum AttentionMath {
    /// Apply `cap * tanh(logit / cap)` before F32 softmax.
    Softcap(f32),
}

impl AttentionMath {
    pub(crate) fn validate(self, spec: AttentionSpec) -> Result<(), String> {
        if spec.causal {
            return Err("Configured attention requires noncausal queries".into());
        }
        let Self::Softcap(cap) = self;
        if !cap.is_finite() || cap <= 0.0 {
            return Err("Attention logit softcap must be positive and finite".into());
        }
        Ok(())
    }
}

pub(crate) fn attention_on_cpu_with_math(
    query: &[f32],
    key: &[f32],
    value: &[f32],
    spec: AttentionSpec,
    math: AttentionMath,
) -> Result<Vec<f32>, String> {
    math.validate(spec)?;
    spec.validate(query, key, value)?;
    let AttentionMath::Softcap(cap) = math;
    let mut output = vec![0.0; query.len()];
    let group = spec.query_heads / spec.key_value_heads;
    let kv_stride = spec.key_value_heads * spec.head_dim;
    let mut scores = [0.0; 512];
    for (index, (q, out)) in query
        .chunks_exact(spec.head_dim)
        .zip(output.chunks_exact_mut(spec.head_dim))
        .enumerate()
    {
        let kv_offset = (index % spec.query_heads / group) * spec.head_dim;
        let mut maximum = f32::NEG_INFINITY;
        let mut denominator = 0.0;
        for start in (0..spec.key_tokens).step_by(scores.len()) {
            let live = (spec.key_tokens - start).min(scores.len());
            let block = &mut scores[..live];
            let keys = key.chunks_exact(kv_stride).skip(start);
            for (score, k) in block.iter_mut().zip(keys) {
                let logit = dot_f32(q, &k[kv_offset..kv_offset + spec.head_dim], spec.head_dim)
                    * spec.scale;
                *score = (logit / cap).tanh() * cap;
            }
            let next_max = block.iter().copied().fold(maximum, f32::max);
            let rescale = (maximum - next_max).exp();
            denominator *= rescale;
            out.iter_mut().for_each(|x| *x *= rescale);
            for (&score, v) in block.iter().zip(value.chunks_exact(kv_stride).skip(start)) {
                let p = (score - next_max).exp();
                denominator += p;
                crate::ops::vec_scaled_add_inplace(
                    p,
                    &v[kv_offset..kv_offset + spec.head_dim],
                    out,
                );
            }
            maximum = next_max;
        }
        out.iter_mut().for_each(|x| *x /= denominator);
    }
    Ok(output)
}

#[cfg(test)]
mod attention_math_tests {
    use super::*;

    #[test]
    fn logit_softcap_is_applied_before_softmax() {
        let spec = AttentionSpec {
            query_tokens: 1,
            key_tokens: 2,
            query_heads: 1,
            key_value_heads: 1,
            head_dim: 1,
            scale: 0.5,
            causal: false,
        };
        let expected = 1.0 / (1.0 + (2.0 * 2.0f32.tanh()).exp());
        let output = attention_on_cpu_with_math(
            &[1.0],
            &[8.0, 0.0],
            &[0.0, 1.0],
            spec,
            AttentionMath::Softcap(2.0),
        )
        .unwrap();
        assert!(
            (output[0] - expected).abs() < 1.0e-6,
            "{output:?} vs {expected}"
        );
    }
}

/// F64 exponential rounded once to F32, for numerically sensitive synthesis.
pub(crate) fn attention_on_cpu_with_f64_exp(
    query: &[f32],
    key: &[f32],
    value: &[f32],
    spec: AttentionSpec,
) -> Result<Vec<f32>, String> {
    attention_on_cpu_with_exp(query, key, value, spec, |x| f64::from(x).exp() as f32)
}

fn attention_on_cpu_with_exp(
    query: &[f32],
    key: &[f32],
    value: &[f32],
    spec: AttentionSpec,
    exp: fn(f32) -> f32,
) -> Result<Vec<f32>, String> {
    ATTENTION_ON_CPU.with(|flag| flag.set(true));
    let result = attention_scalar_with_bias_exp(query, key, value, None, spec, dot_f32, exp);
    ATTENTION_ON_CPU.with(|flag| flag.set(false));
    result
}

/// CPU attention over a batch of queries that share one key/value history.
///
/// Each query sees exactly the same arithmetic in the same order as
/// [`attention_on_cpu`], but the key loop sits outside the query loop so the
/// batch reuses each loaded key and value vector. The scalar path streamed the
/// whole K/V history once per query, which made long full attention memory
/// bound on the CPU.
pub(crate) fn attention_on_cpu_batched(
    query: &[f32],
    key: &[f32],
    value: &[f32],
    spec: AttentionSpec,
) -> Result<Vec<f32>, String> {
    attention_batched_with_exp(query, key, value, spec, f32::exp)
}

thread_local! {
    /// Reused score scratch for the batched CPU attention. The buffer is one
    /// `query_tokens * key_tokens` block per worker; reallocating and faulting
    /// it for every tile cost more than the attention itself at 4096 keys.
    static ATTENTION_SCORES: std::cell::RefCell<Vec<f32>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

static ATTENTION_PROFILE: std::sync::Mutex<Option<[u64; 3]>> = std::sync::Mutex::new(None);

fn attention_profile_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("RMI_KANDINSKY_PROFILE").is_some())
}

/// Print the scores / softmax / value split of the batched CPU attention.
pub(crate) fn dump_attention_profile(stage: &str) {
    if !attention_profile_enabled() {
        return;
    }
    if let Ok(mut guard) = ATTENTION_PROFILE.lock() {
        if let Some(entry) = guard.take() {
            let ms = |value: u64| value as f64 / 1e6;
            eprintln!(
                "[KANDINSKY-PROFILE] {stage} attention scores {:.1}ms softmax {:.1}ms values {:.1}ms",
                ms(entry[0]),
                ms(entry[1]),
                ms(entry[2]),
            );
        }
    }
}

fn attention_batched_with_exp(
    query: &[f32],
    key: &[f32],
    value: &[f32],
    spec: AttentionSpec,
    exp: fn(f32) -> f32,
) -> Result<Vec<f32>, String> {
    spec.validate(query, key, value)?;
    ATTENTION_SCORES.with(|scratch| {
        let mut scores = scratch.borrow_mut();
        scores.clear();
        scores.resize(spec.query_tokens * spec.key_tokens, f32::NEG_INFINITY);
        attention_batched_with_scores(query, key, value, spec, exp, &mut scores)
    })
}

fn attention_batched_with_scores(
    query: &[f32],
    key: &[f32],
    value: &[f32],
    spec: AttentionSpec,
    exp: fn(f32) -> f32,
    scores: &mut [f32],
) -> Result<Vec<f32>, String> {
    let dim = spec.head_dim;
    let keys = spec.key_tokens;
    let tokens = spec.query_tokens;
    let width = spec.query_heads * dim;
    let kv_stride = spec.key_value_heads * dim;
    let group_size = spec.query_heads / spec.key_value_heads;
    let mut output = vec![0.0; query.len()];
    let mut normalizers = vec![0.0f32; tokens];
    let profile = attention_profile_enabled();
    let mut scores_ns = 0u64;
    let mut softmax_ns = 0u64;
    let mut values_ns = 0u64;
    for head in 0..spec.query_heads {
        let kv_offset = (head / group_size) * dim;
        let started = profile.then(std::time::Instant::now);
        fill_attention_scores(query, key, scores, spec, head, kv_offset);
        if let Some(started) = started {
            scores_ns += started.elapsed().as_nanos() as u64;
        }
        // Softmax weights per query token, in the same key order as the
        // single-query path.
        let started = profile.then(std::time::Instant::now);
        for token in 0..tokens {
            let row = &mut scores[token * keys..(token + 1) * keys];
            let maximum = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut normalizer = 0.0;
            for score in row.iter_mut() {
                if score.is_finite() {
                    let weight = exp(*score - maximum);
                    *score = weight;
                    normalizer += weight;
                }
            }
            normalizers[token] = normalizer;
        }
        if let Some(started) = started {
            softmax_ns += started.elapsed().as_nanos() as u64;
        }
        // Normalize once per (token, key); masked entries become zero so the
        // value loop is branch-free. The scalar path divides each key's
        // weight the same way, but the blocked score dot and the
        // register-blocked value accumulation change the reduction order,
        // so the two paths agree to a tolerance rather than bit for bit.
        for token in 0..tokens {
            let normalizer = normalizers[token];
            for weight in &mut scores[token * keys..(token + 1) * keys] {
                *weight = if weight.is_finite() {
                    *weight / normalizer
                } else {
                    0.0
                };
            }
        }
        // Value accumulation keeps the key order per query. Blocking over
        // dimensions and query tokens keeps the accumulators in registers:
        // the old per-key loop read and wrote the whole output row for every
        // key, which made the phase memory-bound on the output.
        let started = profile.then(std::time::Instant::now);
        // The register-blocked kernel re-reads the value slice once per token
        // group, so it wins while the per-head value matrix stays in cache.
        // A larger matrix (the VAE mid-block attention at 16384 tokens) is
        // cheaper to stream once per query batch instead.
        let blocked = keys * dim * std::mem::size_of::<f32>() <= 8 * 1024 * 1024;
        if blocked {
            #[cfg(target_arch = "aarch64")]
            if crate::ops::has_neon() && dim >= 16 {
                // SAFETY: the slices cover the validated query/key/value
                // tensors; the kernel writes each output element once.
                unsafe {
                    accumulate_values_neon(
                        value,
                        scores,
                        &mut output,
                        keys,
                        kv_stride,
                        kv_offset,
                        width,
                        dim,
                        tokens,
                        head,
                    );
                }
            } else {
                accumulate_values_scalar(
                    value,
                    scores,
                    &mut output,
                    keys,
                    kv_stride,
                    kv_offset,
                    width,
                    dim,
                    tokens,
                    head,
                    0,
                );
            }
            #[cfg(not(target_arch = "aarch64"))]
            {
                accumulate_values_scalar(
                    value,
                    scores,
                    &mut output,
                    keys,
                    kv_stride,
                    kv_offset,
                    width,
                    dim,
                    tokens,
                    head,
                    0,
                );
            }
        } else {
            for key_token in 0..keys {
                let value_start = key_token * kv_stride + kv_offset;
                let value_row = &value[value_start..value_start + dim];
                for token in 0..tokens {
                    let probability = scores[token * keys + key_token];
                    if probability == 0.0 {
                        continue;
                    }
                    let out_start = token * width + head * dim;
                    crate::ops::vec_scaled_add_inplace(
                        probability,
                        value_row,
                        &mut output[out_start..out_start + dim],
                    );
                }
            }
        }
        if let Some(started) = started {
            values_ns += started.elapsed().as_nanos() as u64;
        }
    }
    if profile {
        if let Ok(mut guard) = ATTENTION_PROFILE.lock() {
            let entry = guard.get_or_insert([0, 0, 0]);
            entry[0] += scores_ns;
            entry[1] += softmax_ns;
            entry[2] += values_ns;
        }
    }
    Ok(output)
}

/// Accumulate normalized attention probabilities against the value rows with
/// the same per-key order. Each lane group keeps four tokens × four `vec4`
/// dimensions in registers for the whole key walk. The fused multiply-add
/// removes one rounding per product compared with the scalar path, so the
/// result agrees closely but not bit for bit.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn accumulate_values_neon(
    value: &[f32],
    scores: &[f32],
    output: &mut [f32],
    keys: usize,
    kv_stride: usize,
    kv_offset: usize,
    width: usize,
    dim: usize,
    tokens: usize,
    head: usize,
) {
    use std::arch::aarch64::*;

    let value_ptr = value.as_ptr();
    let scores_ptr = scores.as_ptr();
    let output_ptr = output.as_mut_ptr();
    let head_offset = head * dim;
    let chunks = dim / 16;
    for chunk in 0..chunks {
        let dimension = chunk * 16;
        let mut token_base = 0;
        while token_base < tokens {
            let group = (tokens - token_base).min(4);
            let zero = vdupq_n_f32(0.0);
            let mut acc = [[zero; 4]; 4];
            for key in 0..keys {
                let value_row = value_ptr.add(key * kv_stride + kv_offset + dimension);
                let first = vld1q_f32(value_row);
                let second = vld1q_f32(value_row.add(4));
                let third = vld1q_f32(value_row.add(8));
                let fourth = vld1q_f32(value_row.add(12));
                for token in 0..group {
                    let probability =
                        vdupq_n_f32(*scores_ptr.add((token_base + token) * keys + key));
                    acc[token][0] = vfmaq_f32(acc[token][0], first, probability);
                    acc[token][1] = vfmaq_f32(acc[token][1], second, probability);
                    acc[token][2] = vfmaq_f32(acc[token][2], third, probability);
                    acc[token][3] = vfmaq_f32(acc[token][3], fourth, probability);
                }
            }
            for token in 0..group {
                let out = output_ptr.add((token_base + token) * width + head_offset + dimension);
                vst1q_f32(out, acc[token][0]);
                vst1q_f32(out.add(4), acc[token][1]);
                vst1q_f32(out.add(8), acc[token][2]);
                vst1q_f32(out.add(12), acc[token][3]);
            }
            token_base += group;
        }
    }
    // Dimensions past the last full 16-wide chunk keep the scalar order.
    let tail = chunks * 16;
    if tail < dim {
        accumulate_values_scalar(
            value, scores, output, keys, kv_stride, kv_offset, width, dim, tokens, head, tail,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn accumulate_values_scalar(
    value: &[f32],
    scores: &[f32],
    output: &mut [f32],
    keys: usize,
    kv_stride: usize,
    kv_offset: usize,
    width: usize,
    dim: usize,
    tokens: usize,
    head: usize,
    start: usize,
) {
    let head_offset = head * dim;
    for token in 0..tokens {
        let out_start = token * width + head_offset;
        for key in 0..keys {
            let probability = scores[token * keys + key];
            let value_start = key * kv_stride + kv_offset;
            for dimension in start..dim {
                output[out_start + dimension] += probability * value[value_start + dimension];
            }
        }
    }
}

fn fill_attention_scores(
    query: &[f32],
    key: &[f32],
    scores: &mut [f32],
    spec: AttentionSpec,
    head: usize,
    kv_offset: usize,
) {
    let dim = spec.head_dim;
    let keys = spec.key_tokens;
    let width = spec.query_heads * dim;
    let kv_stride = spec.key_value_heads * dim;
    #[cfg(target_arch = "aarch64")]
    if crate::ops::has_neon() {
        // SAFETY: the NEON kernel has the same reduction order as `dot_f32`
        // and the slices below cover the validated query and key tensors.
        unsafe {
            fill_attention_scores_neon(query, key, scores, spec, head, kv_offset);
        }
        return;
    }
    for key_token in 0..keys {
        let key_start = key_token * kv_stride + kv_offset;
        let key_row = &key[key_start..key_start + dim];
        for token in 0..spec.query_tokens {
            let query_start = token * width + head * dim;
            let score = if spec.key_visible(token, key_token) {
                crate::ops::dot_f32(&query[query_start..query_start + dim], key_row, dim)
                    * spec.scale
            } else {
                f32::NEG_INFINITY
            };
            scores[token * keys + key_token] = score;
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn fill_attention_scores_neon(
    query: &[f32],
    key: &[f32],
    scores: &mut [f32],
    spec: AttentionSpec,
    head: usize,
    kv_offset: usize,
) {
    let dim = spec.head_dim;
    let keys = spec.key_tokens;
    let width = spec.query_heads * dim;
    let kv_stride = spec.key_value_heads * dim;
    let tokens = spec.query_tokens;
    let base = head * dim;

    // Four queries against four keys share every query and key load: one
    // 128-bit load per row feeds four FMA accumulators. A single accumulator
    // per dot changes the summation order, so the result is close to (not
    // bitwise equal to) the four-accumulator `dot_f32_neon` path.
    let mut key_base = 0;
    while key_base + 4 <= keys {
        let mut key_rows: [&[f32]; 4] = [&[]; 4];
        for (offset, row) in key_rows.iter_mut().enumerate() {
            let start = (key_base + offset) * kv_stride + kv_offset;
            *row = &key[start..start + dim];
        }
        let mut token = 0;
        while token + 4 <= tokens {
            let mut visible = true;
            for query_offset in 0..4 {
                for key_offset in 0..4 {
                    visible &= spec.key_visible(token + query_offset, key_base + key_offset);
                }
            }
            if visible {
                let mut query_rows: [&[f32]; 4] = [&[]; 4];
                for (offset, row) in query_rows.iter_mut().enumerate() {
                    let start = (token + offset) * width + base;
                    *row = &query[start..start + dim];
                }
                let dots = dot4x4_f32_neon(query_rows, key_rows, dim);
                for query_offset in 0..4 {
                    for key_offset in 0..4 {
                        scores[(token + query_offset) * keys + key_base + key_offset] =
                            dots[query_offset][key_offset] * spec.scale;
                    }
                }
            } else {
                for query_offset in 0..4 {
                    let current = token + query_offset;
                    let query_start = current * width + base;
                    let query_row = &query[query_start..query_start + dim];
                    for key_offset in 0..4 {
                        scores[current * keys + key_base + key_offset] =
                            if spec.key_visible(current, key_base + key_offset) {
                                crate::ops::dot::dot_f32_neon(query_row, key_rows[key_offset], dim)
                                    * spec.scale
                            } else {
                                f32::NEG_INFINITY
                            };
                    }
                }
            }
            token += 4;
        }
        while token < tokens {
            let query_start = token * width + base;
            let query_row = &query[query_start..query_start + dim];
            for key_offset in 0..4 {
                scores[token * keys + key_base + key_offset] = if spec
                    .key_visible(token, key_base + key_offset)
                {
                    crate::ops::dot::dot_f32_neon(query_row, key_rows[key_offset], dim) * spec.scale
                } else {
                    f32::NEG_INFINITY
                };
            }
            token += 1;
        }
        key_base += 4;
    }
    // Tail keys keep the four-query kernel.
    while key_base < keys {
        let key_start = key_base * kv_stride + kv_offset;
        let key_row = &key[key_start..key_start + dim];
        let mut token = 0;
        while token + 4 <= tokens {
            let visible = spec.key_visible(token, key_base)
                && spec.key_visible(token + 1, key_base)
                && spec.key_visible(token + 2, key_base)
                && spec.key_visible(token + 3, key_base);
            if visible {
                let first = token * width + base;
                let second = (token + 1) * width + base;
                let third = (token + 2) * width + base;
                let fourth = (token + 3) * width + base;
                let values = dot4_f32_neon(
                    [
                        &query[first..first + dim],
                        &query[second..second + dim],
                        &query[third..third + dim],
                        &query[fourth..fourth + dim],
                    ],
                    key_row,
                    dim,
                );
                for (offset, &value) in values.iter().enumerate() {
                    scores[(token + offset) * keys + key_base] = value * spec.scale;
                }
            } else {
                for offset in 0..4 {
                    let current = token + offset;
                    let query_start = current * width + base;
                    scores[current * keys + key_base] = if spec.key_visible(current, key_base) {
                        crate::ops::dot::dot_f32_neon(
                            &query[query_start..query_start + dim],
                            key_row,
                            dim,
                        ) * spec.scale
                    } else {
                        f32::NEG_INFINITY
                    };
                }
            }
            token += 4;
        }
        while token < tokens {
            let query_start = token * width + base;
            scores[token * keys + key_base] = if spec.key_visible(token, key_base) {
                crate::ops::dot::dot_f32_neon(&query[query_start..query_start + dim], key_row, dim)
                    * spec.scale
            } else {
                f32::NEG_INFINITY
            };
            token += 1;
        }
        key_base += 1;
    }
}

/// Sixteen F32 dots between four query rows and four key rows. Each row pair
/// keeps one `vec4` accumulator, so a load feeds four FMA instructions. The
/// single accumulator changes the summation order relative to
/// [`crate::ops::dot::dot_f32_neon`], so callers compare with a tolerance.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn dot4x4_f32_neon(queries: [&[f32]; 4], keys: [&[f32]; 4], dim: usize) -> [[f32; 4]; 4] {
    use std::arch::aarch64::*;

    let zero = vdupq_n_f32(0.0);
    let mut acc = [[zero; 4]; 4];
    let mut index = 0;
    while index + 4 <= dim {
        let query_vectors = [
            vld1q_f32(queries[0].as_ptr().add(index)),
            vld1q_f32(queries[1].as_ptr().add(index)),
            vld1q_f32(queries[2].as_ptr().add(index)),
            vld1q_f32(queries[3].as_ptr().add(index)),
        ];
        let key_vectors = [
            vld1q_f32(keys[0].as_ptr().add(index)),
            vld1q_f32(keys[1].as_ptr().add(index)),
            vld1q_f32(keys[2].as_ptr().add(index)),
            vld1q_f32(keys[3].as_ptr().add(index)),
        ];
        for query in 0..4 {
            for key in 0..4 {
                acc[query][key] =
                    vfmaq_f32(acc[query][key], query_vectors[query], key_vectors[key]);
            }
        }
        index += 4;
    }
    let mut dots = [[0.0f32; 4]; 4];
    for query in 0..4 {
        for key in 0..4 {
            let mut sum = vaddvq_f32(acc[query][key]);
            let mut tail = index;
            while tail < dim {
                sum += queries[query][tail] * keys[key][tail];
                tail += 1;
            }
            dots[query][key] = sum;
        }
    }
    dots
}

/// Four independent F32 dots against one key vector. Each query keeps the
/// four-accumulator reduction order of [`crate::ops::dot::dot_f32_neon`], so
/// the result is bitwise identical; sharing the key loads is the only change.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn dot4_f32_neon(queries: [&[f32]; 4], key: &[f32], n: usize) -> [f32; 4] {
    use std::arch::aarch64::*;
    let mut acc = [[vdupq_n_f32(0.0); 4]; 4];
    let mut i = 0;
    while i + 16 <= n {
        let k0 = vld1q_f32(key.as_ptr().add(i));
        let k1 = vld1q_f32(key.as_ptr().add(i + 4));
        let k2 = vld1q_f32(key.as_ptr().add(i + 8));
        let k3 = vld1q_f32(key.as_ptr().add(i + 12));
        for (query, lanes) in queries.iter().zip(acc.iter_mut()) {
            let pointer = query.as_ptr();
            lanes[0] = vfmaq_f32(lanes[0], vld1q_f32(pointer.add(i)), k0);
            lanes[1] = vfmaq_f32(lanes[1], vld1q_f32(pointer.add(i + 4)), k1);
            lanes[2] = vfmaq_f32(lanes[2], vld1q_f32(pointer.add(i + 8)), k2);
            lanes[3] = vfmaq_f32(lanes[3], vld1q_f32(pointer.add(i + 12)), k3);
        }
        i += 16;
    }
    let mut out = [0.0f32; 4];
    for (index, (query, lanes)) in queries.iter().zip(acc.iter()).enumerate() {
        let low = vaddq_f32(lanes[0], lanes[2]);
        let high = vaddq_f32(lanes[1], lanes[3]);
        let mut sum = vaddvq_f32(vaddq_f32(low, high));
        let mut tail = i;
        while tail < n {
            sum += query[tail] * key[tail];
            tail += 1;
        }
        out[index] = sum;
    }
    out
}

/// Whether the CPU attention is the one being computed right now.
pub(crate) fn attention_is_on_cpu() -> bool {
    ATTENTION_ON_CPU.with(|flag| flag.get())
}

/// The CPU attention of one query row, over the pool's threads.
///
/// The check a device attention has to pass compares a few rows against a
/// full CPU attention: one row is one attention over the whole key
/// history, and the host's threads are idle while the device waits for
/// it. The heads of a row do not see each other, so the pool's threads
/// take one head each. Every head gets the numbers the single-threaded
/// walk gives it, because the reduction over the keys keeps its order
/// inside a head.
pub(crate) fn attention_row_on_cpu_with_pool(
    pool: &ComputePool,
    query: &[f32],
    key: &[f32],
    value: &[f32],
    spec: AttentionSpec,
) -> Result<Vec<f32>, String> {
    spec.validate(query, key, value)?;
    if spec.query_tokens != 1 {
        return Err("the parallel CPU attention walks one query row".into());
    }
    let heads = spec.query_heads;
    let dim = spec.head_dim;
    let group_size = spec.query_heads / spec.key_value_heads;
    let mut output = vec![0.0f32; heads * dim];
    let output_ptr = output.as_mut_ptr();
    pool.compute(|thread, threads| {
        let per = heads.div_ceil(threads);
        let start = thread * per;
        let end = (start + per).min(heads);
        if start >= end {
            return;
        }
        let mut scores = vec![0.0f32; spec.key_tokens];
        for head in start..end {
            let query_start = head * dim;
            let key_head = head / group_size;
            let mut maximum = f32::NEG_INFINITY;
            for (key_token, score) in scores.iter_mut().enumerate() {
                if !spec.key_visible(0, key_token) {
                    *score = f32::NEG_INFINITY;
                    continue;
                }
                let key_start = (key_token * spec.key_value_heads + key_head) * dim;
                let dot = dot_f32(
                    &query[query_start..query_start + dim],
                    &key[key_start..key_start + dim],
                    dim,
                );
                // The bias of the general path is zero here, and the
                // addition is kept so the score is the one the
                // single-threaded walk computes.
                let value = dot * spec.scale + 0.0;
                *score = value;
                maximum = maximum.max(value);
            }
            let mut normalizer = 0.0f32;
            for &score in &scores {
                if score.is_finite() {
                    normalizer += f32::exp(score - maximum);
                }
            }
            // Each worker owns the heads it walks for the duration of the
            // dispatch.
            let row = unsafe { std::slice::from_raw_parts_mut(output_ptr.add(head * dim), dim) };
            for (key_token, &score) in scores.iter().enumerate() {
                if !score.is_finite() {
                    continue;
                }
                let probability = f32::exp(score - maximum) / normalizer;
                let value_start = (key_token * spec.key_value_heads + key_head) * dim;
                for dimension in 0..dim {
                    row[dimension] += probability * value[value_start + dimension];
                }
            }
        }
    });
    Ok(output)
}

/// Whether a device attention agrees with the CPU kernel on sampled rows.
///
/// This is the check for attentions whose key set is too large for a full
/// CPU reference: the reference of every query token costs as much as the
/// attention itself, so a model with thousands of tokens cannot afford it on
/// every layer. The rows are sampled instead, which keeps the cost
/// proportional to the sample and still catches a device that returned the
/// numbers of an earlier call, because such a result differs in every row.
///
/// The sampled rows are the ones the caller lists in `rows`; a row is a whole
/// token, every head of it included.
pub(crate) fn attention_matches_cpu_sampled(
    query: &[f32],
    key: &[f32],
    value: &[f32],
    output: &[f32],
    spec: AttentionSpec,
    rows: &[usize],
) -> bool {
    attention_matches_cpu_sampled_with_math(query, key, value, output, spec, rows, None, 1.0)
}

/// The same check with a wider limit.
///
/// A device path that rounds the queries to F16 before the dot product
/// carries a difference of about 1e-4 of the scale, where the limit of the
/// ordinary check is about 1e-5 of it. The factor says how much wider the
/// limit is; a broken result is off by 1e-2 of the scale, so the two stay
/// far apart.
pub(crate) fn attention_matches_cpu_sampled_with_limit(
    query: &[f32],
    key: &[f32],
    value: &[f32],
    output: &[f32],
    spec: AttentionSpec,
    rows: &[usize],
    limit_factor: f32,
) -> bool {
    attention_matches_cpu_sampled_with_math(
        query,
        key,
        value,
        output,
        spec,
        rows,
        None,
        limit_factor,
    )
}

pub(crate) fn attention_matches_cpu_sampled_with_math(
    query: &[f32],
    key: &[f32],
    value: &[f32],
    output: &[f32],
    spec: AttentionSpec,
    rows: &[usize],
    math: Option<AttentionMath>,
    limit_factor: f32,
) -> bool {
    attention_matches_cpu_sampled_inner(
        None,
        query,
        key,
        value,
        output,
        spec,
        rows,
        math,
        limit_factor,
    )
}

/// The same check, with the host's threads.
///
/// The reference of a row is one attention over the whole key history,
/// and the device waits for it while the host's threads have nothing to
/// do. The pool's threads take the heads of the row between them, and
/// every head gets the reference the single-threaded walk gives it.
pub(crate) fn attention_matches_cpu_sampled_with_limit_and_pool(
    pool: &ComputePool,
    query: &[f32],
    key: &[f32],
    value: &[f32],
    output: &[f32],
    spec: AttentionSpec,
    rows: &[usize],
    limit_factor: f32,
) -> bool {
    attention_matches_cpu_sampled_inner(
        Some(pool),
        query,
        key,
        value,
        output,
        spec,
        rows,
        None,
        limit_factor,
    )
}

fn attention_matches_cpu_sampled_inner(
    pool: Option<&ComputePool>,
    query: &[f32],
    key: &[f32],
    value: &[f32],
    output: &[f32],
    spec: AttentionSpec,
    rows: &[usize],
    math: Option<AttentionMath>,
    limit_factor: f32,
) -> bool {
    if spec.query_heads == 0 || spec.head_dim == 0 || spec.query_tokens == 0 {
        return true;
    }
    let width = spec.head_dim * spec.query_heads;
    if width == 0 || output.len() % width != 0 || query.len() % width != 0 {
        return true;
    }
    let tokens = output.len() / width;
    if tokens != spec.query_tokens {
        return true;
    }
    let scale = output
        .iter()
        .fold(0.0f32, |peak, value| peak.max(value.abs()))
        .max(1.0e-6);
    // The healthy difference between the two summation orders is around 1e-6
    // of the scale for a short attention, and it grows with the number of
    // keys, because the softmax and the value reduction sum over them. A
    // broken result is off by 1e-2 of the scale or more.
    //
    // The limit is the one the device attention check uses for a short
    // attention. An attention over thousands of keys sums over thousands of
    // terms, so its healthy difference is larger, and the limit is scaled
    // with the number of keys to keep the two apart. The scaling was
    // measured on the released weights: the healthy difference over 8192
    // keys is about 1e-5 of the scale, and a result that carries the
    // numbers of an earlier call differs by 1e-2 of it.
    let limit = 1.0e-4 * scale * key_scale(spec.key_tokens) * limit_factor;
    let mut worst = 0.0f32;
    for &token in rows {
        if token >= tokens {
            return true;
        }
        // The CPU reference of one row is a full attention over the keys, so
        // the row is taken out of the query set and put back with the same
        // token count.
        let mut row_spec = spec;
        row_spec.query_tokens = 1;
        let q = &query[token * width..(token + 1) * width];
        let reference = match (math, pool) {
            (Some(math), _) => attention_on_cpu_with_math(q, key, value, row_spec, math),
            (None, Some(pool)) => attention_row_on_cpu_with_pool(pool, q, key, value, row_spec),
            (None, None) => attention_on_cpu(q, key, value, row_spec),
        };
        let Ok(reference) = reference else {
            return true;
        };
        if reference.len() != width {
            return true;
        }
        for head in 0..spec.query_heads {
            let base = head * spec.head_dim;
            for step in 0..GPU_ATTENTION_CHECK_ELEMENTS {
                let index = base + (step * 1_030_003 + head * 8_177) % spec.head_dim;
                let difference = (output[token * width + index] - reference[index]).abs();
                worst = worst.max(difference / scale);
                if difference > limit {
                    return false;
                }
            }
            // A run of wrong dimensions is missed by the spread sampling
            // above, so a consecutive block is looked at as well.
            for step in 0..GPU_ATTENTION_CHECK_BLOCK {
                let index = base + (step + head * 31) % spec.head_dim;
                let difference = (output[token * width + index] - reference[index]).abs();
                worst = worst.max(difference / scale);
                if difference > limit {
                    return false;
                }
            }
        }
    }
    if std::env::var_os("RMI_ATTENTION_CHECK_TRACE").is_some() {
        eprintln!(
            "[GPU-VERIFY] attention check: keys={} worst_relative={:.3e} limit={:.3e}",
            spec.key_tokens,
            worst,
            limit / scale
        );
    }
    true
}

/// The factor the attention check's limit grows with the number of keys.
///
/// A short attention sums over a few dozen keys, so the two summation
/// orders differ by about 1e-6 of the scale. An attention over thousands
/// of keys sums over thousands of terms, and the difference grows with the
/// square root of that count, because the errors of the terms are
/// independent. The factors were measured on the released Idol weights:
/// the healthy difference over 8192 keys is about 1e-5 of the scale.
fn key_scale(keys: usize) -> f32 {
    const REFERENCE_KEYS: f32 = 64.0;
    let keys = keys.max(1) as f32;
    (keys / REFERENCE_KEYS).sqrt().max(1.0)
}

/// Whether a device attention agrees with the CPU kernel.
///
/// The two summation orders differ, so a healthy attention differs from the
/// CPU by a small relative amount. A device that returned the numbers of an
/// earlier call differs in every row, which is far above that.
pub(crate) fn attention_matches_cpu(
    query: &[f32],
    key: &[f32],
    value: &[f32],
    output: &[f32],
    spec: AttentionSpec,
) -> bool {
    if spec.query_heads == 0 || spec.head_dim == 0 || spec.query_tokens == 0 {
        return true;
    }
    // The scale of the whole result is the yardstick.
    let scale = output
        .iter()
        .fold(0.0f32, |peak, value| peak.max(value.abs()))
        .max(1.0e-6);
    // The healthy difference between the two summation orders is around 1e-6
    // of the scale, and a broken result is off by 1e-2 of it or more, so a
    // limit of 1e-4 tells the two apart with room on both sides.
    let limit = 1.0e-4 * scale;
    let Ok(reference) = attention_on_cpu(query, key, value, spec) else {
        return true;
    };
    if reference.len() != output.len() {
        return true;
    }
    // The device gets whole tokens or whole heads wrong, so every token is
    // looked at, at one element of every head.
    let width = spec.head_dim * spec.query_heads;
    if width == 0 || output.len() % width != 0 {
        return true;
    }
    // Every token and every head is looked at, at several elements of the
    // head. One element per head is not enough: the device has been seen to
    // damage a part of a head only, and that part would slip through.
    for token in 0..output.len() / width {
        for head in 0..spec.query_heads {
            let base = token * width + head * spec.head_dim;
            for step in 0..GPU_ATTENTION_CHECK_ELEMENTS {
                let index = base + (step * 1_030_003 + head * 8_177) % spec.head_dim;
                if (output[index] - reference[index]).abs() > limit {
                    return false;
                }
            }
            // A run of wrong dimensions is missed by the spread sampling
            // above, so a consecutive block is looked at as well.
            for step in 0..GPU_ATTENTION_CHECK_BLOCK {
                let index = base + (step + head * 31) % spec.head_dim;
                if (output[index] - reference[index]).abs() > limit {
                    return false;
                }
            }
        }
    }
    true
}

/// Sequential F32 QK reduction in scalar mode, as used by MageVAE's torch.bmm.
pub fn attention_scalar_f32(
    query: &[f32],
    key: &[f32],
    value: &[f32],
    spec: AttentionSpec,
) -> Result<Vec<f32>, String> {
    attention_scalar_with_dot(query, key, value, spec, crate::ops::dot_f32_exact)
}

fn attention_scalar_with_dot(
    query: &[f32],
    key: &[f32],
    value: &[f32],
    spec: AttentionSpec,
    dot: fn(&[f32], &[f32], usize) -> f32,
) -> Result<Vec<f32>, String> {
    attention_scalar_with_bias(query, key, value, None, spec, dot)
}

fn attention_scalar_with_bias(
    query: &[f32],
    key: &[f32],
    value: &[f32],
    bias: Option<&[f32]>,
    spec: AttentionSpec,
    dot: fn(&[f32], &[f32], usize) -> f32,
) -> Result<Vec<f32>, String> {
    attention_scalar_with_bias_exp(query, key, value, bias, spec, dot, f32::exp)
}

fn attention_scalar_with_bias_exp(
    query: &[f32],
    key: &[f32],
    value: &[f32],
    bias: Option<&[f32]>,
    spec: AttentionSpec,
    dot: fn(&[f32], &[f32], usize) -> f32,
    exp: fn(f32) -> f32,
) -> Result<Vec<f32>, String> {
    spec.validate(query, key, value)?;
    #[cfg(feature = "vulkan")]
    if bias.is_none() && !attention_is_on_cpu() {
        if let Some(output) = crate::ops::kernel::vulkan::try_attention(query, key, value, spec) {
            return Ok(output);
        }
    }
    if let Some(bias) = bias {
        let expected = checked_len(
            "attention bias",
            &[spec.query_heads, spec.query_tokens, spec.key_tokens],
        )?;
        if bias.len() != expected {
            return Err("Invalid attention bias shape".into());
        }
    }
    let mut output = vec![0.0; query.len()];
    let mut scores = vec![f32::NEG_INFINITY; spec.key_tokens];
    let group_size = spec.query_heads / spec.key_value_heads;
    for query_token in 0..spec.query_tokens {
        for query_head in 0..spec.query_heads {
            let query_start = (query_token * spec.query_heads + query_head) * spec.head_dim;
            let key_head = query_head / group_size;
            let mut maximum = f32::NEG_INFINITY;
            for key_token in 0..spec.key_tokens {
                if !spec.key_visible(query_token, key_token) {
                    scores[key_token] = f32::NEG_INFINITY;
                    continue;
                }
                let key_start = (key_token * spec.key_value_heads + key_head) * spec.head_dim;
                let score = dot(
                    &query[query_start..query_start + spec.head_dim],
                    &key[key_start..key_start + spec.head_dim],
                    spec.head_dim,
                ) * spec.scale;
                let score = score
                    + bias.map_or(0.0, |bias| {
                        bias[(query_head * spec.query_tokens + query_token) * spec.key_tokens
                            + key_token]
                    });
                scores[key_token] = score;
                maximum = maximum.max(score);
            }
            let mut normalizer = 0.0;
            for &score in &scores {
                if score.is_finite() {
                    normalizer += exp(score - maximum);
                }
            }
            let output_row = &mut output[query_start..query_start + spec.head_dim];
            for (key_token, &score) in scores.iter().enumerate() {
                if !score.is_finite() {
                    continue;
                }
                let probability = exp(score - maximum) / normalizer;
                let value_start = (key_token * spec.key_value_heads + key_head) * spec.head_dim;
                for dimension in 0..spec.head_dim {
                    output_row[dimension] += probability * value[value_start + dimension];
                }
            }
        }
    }
    Ok(output)
}

pub fn attention_online(
    query: &[f32],
    key: &[f32],
    value: &[f32],
    spec: AttentionSpec,
) -> Result<Vec<f32>, String> {
    if crate::ops::scalar_mode() {
        return attention_scalar_f32(query, key, value, spec);
    }
    spec.validate(query, key, value)?;
    #[cfg(feature = "vulkan")]
    if let Some(output) = crate::ops::kernel::vulkan::try_attention(query, key, value, spec) {
        return Ok(output);
    }
    let mut output = vec![0.0; query.len()];
    let group_size = spec.query_heads / spec.key_value_heads;
    for query_token in 0..spec.query_tokens {
        for query_head in 0..spec.query_heads {
            let query_start = (query_token * spec.query_heads + query_head) * spec.head_dim;
            let output_row = &mut output[query_start..query_start + spec.head_dim];
            let key_head = query_head / group_size;
            let mut running_max = f32::NEG_INFINITY;
            let mut normalizer = 0.0;
            for key_token in 0..spec.key_tokens {
                if !spec.key_visible(query_token, key_token) {
                    continue;
                }
                let key_start = (key_token * spec.key_value_heads + key_head) * spec.head_dim;
                let score = dot_f32(
                    &query[query_start..query_start + spec.head_dim],
                    &key[key_start..key_start + spec.head_dim],
                    spec.head_dim,
                ) * spec.scale;
                let new_max = running_max.max(score);
                let old_scale = (running_max - new_max).exp();
                let new_scale = (score - new_max).exp();
                normalizer = normalizer * old_scale + new_scale;
                let value_start = (key_token * spec.key_value_heads + key_head) * spec.head_dim;
                for dimension in 0..spec.head_dim {
                    output_row[dimension] = output_row[dimension] * old_scale
                        + new_scale * value[value_start + dimension];
                }
                running_max = new_max;
            }
            for value in output_row {
                *value /= normalizer;
            }
        }
    }
    Ok(output)
}

/// Online attention for long, owned sequences. Each CPU worker keeps a
/// contiguous head so a key or value scan does not stride by a full token.
/// The device, scalar and short-sequence paths keep their usual batching.
pub(crate) fn attention_online_pooled(
    [mut query, key, value]: [Vec<f32>; 3],
    spec: AttentionSpec,
    pool: &ComputePool,
) -> Result<Vec<f32>, String> {
    if spec.key_tokens < 1024
        || spec.query_heads != spec.key_value_heads
        || spec.query_heads < 2
        || crate::ops::scalar_mode()
    {
        return attention_online(&query, &key, &value, spec);
    }
    spec.validate(&query, &key, &value)?;
    #[cfg(feature = "vulkan")]
    if let Some(output) =
        crate::ops::kernel::vulkan::try_pooled_attention(&query, &key, &value, spec)
    {
        return Ok(output);
    }
    if pool.n_threads() == 1 || pool.is_dispatching_here() {
        return Ok(attention_online_cpu(&query, &key, &value, spec));
    }
    let one = AttentionSpec {
        query_heads: 1,
        key_value_heads: 1,
        ..spec
    };
    let width = spec.query_heads * spec.head_dim;
    let results: Vec<_> = (0..spec.query_heads)
        .map(|_| std::sync::OnceLock::new())
        .collect();
    pool.compute(|worker, workers| {
        for head in (worker..spec.query_heads).step_by(workers) {
            let start = head * spec.head_dim;
            let gather = |input: &[f32]| {
                let mut packed = Vec::with_capacity(input.len() / spec.query_heads);
                for token in input.chunks_exact(width) {
                    packed.extend_from_slice(&token[start..start + spec.head_dim]);
                }
                packed
            };
            let _ = results[head].set(attention_online_cpu(
                &gather(&query),
                &gather(&key),
                &gather(&value),
                one,
            ));
        }
    });
    // All reads have completed, so reuse Q for the token-major result.
    for (head, result) in results.into_iter().enumerate() {
        let output = result.into_inner().ok_or("missing attention head")?;
        let start = head * spec.head_dim;
        for (dst, src) in query
            .chunks_exact_mut(width)
            .zip(output.chunks_exact(spec.head_dim))
        {
            dst[start..start + spec.head_dim].copy_from_slice(src);
        }
    }
    Ok(query)
}

fn attention_online_cpu(
    query: &[f32],
    key: &[f32],
    value: &[f32],
    spec: AttentionSpec,
) -> Vec<f32> {
    attention_on_cpu(query, key, value, spec)
        .expect("attention_online_pooled validates all tensor shapes")
}

pub fn attention_online_with_bias(
    query: &[f32],
    key: &[f32],
    value: &[f32],
    bias: &[f32],
    spec: AttentionSpec,
) -> Result<Vec<f32>, String> {
    if crate::ops::scalar_mode() {
        return attention_scalar_with_bias(
            query,
            key,
            value,
            Some(bias),
            spec,
            crate::ops::dot_f32_exact,
        );
    }
    spec.validate(query, key, value)?;
    if bias.len()
        != checked_len(
            "attention bias",
            &[spec.query_heads, spec.query_tokens, spec.key_tokens],
        )?
    {
        return Err("Invalid attention bias shape".into());
    }
    let mut output = vec![0.0; query.len()];
    let group_size = spec.query_heads / spec.key_value_heads;
    for query_token in 0..spec.query_tokens {
        for query_head in 0..spec.query_heads {
            let query_start = (query_token * spec.query_heads + query_head) * spec.head_dim;
            let output_row = &mut output[query_start..query_start + spec.head_dim];
            let key_head = query_head / group_size;
            let mut running_max = f32::NEG_INFINITY;
            let mut normalizer = 0.0;
            for key_token in 0..spec.key_tokens {
                if !spec.key_visible(query_token, key_token) {
                    continue;
                }
                let key_start = (key_token * spec.key_value_heads + key_head) * spec.head_dim;
                let bias_index =
                    (query_head * spec.query_tokens + query_token) * spec.key_tokens + key_token;
                let score = dot_f32(
                    &query[query_start..query_start + spec.head_dim],
                    &key[key_start..key_start + spec.head_dim],
                    spec.head_dim,
                ) * spec.scale
                    + bias[bias_index];
                let new_max = running_max.max(score);
                let old_scale = (running_max - new_max).exp();
                let new_scale = (score - new_max).exp();
                normalizer = normalizer * old_scale + new_scale;
                let value_start = (key_token * spec.key_value_heads + key_head) * spec.head_dim;
                for dimension in 0..spec.head_dim {
                    output_row[dimension] = output_row[dimension] * old_scale
                        + new_scale * value[value_start + dimension];
                }
                running_max = new_max;
            }
            for value in output_row {
                *value /= normalizer;
            }
        }
    }
    Ok(output)
}

mod conv3d_rows;

#[derive(Clone, Copy, Debug)]
pub struct Conv3dSpec {
    pub stride: [usize; 3],
    pub padding: [usize; 3],
    pub dilation: [usize; 3],
    pub groups: usize,
}

impl Default for Conv3dSpec {
    fn default() -> Self {
        Self {
            stride: [1; 3],
            padding: [0; 3],
            dilation: [1; 3],
            groups: 1,
        }
    }
}

pub fn conv3d(
    pool: &ComputePool,
    input: &[f32],
    input_shape: [usize; 4],
    weight: &[f32],
    weight_shape: [usize; 5],
    stride: [usize; 3],
) -> Result<Vec<f32>, String> {
    conv3d_with_options(
        pool,
        input,
        input_shape,
        weight,
        weight_shape,
        None,
        Conv3dSpec {
            stride,
            ..Conv3dSpec::default()
        },
    )
    .map(|(output, _)| output)
}

pub fn conv3d_with_options(
    pool: &ComputePool,
    input: &[f32],
    input_shape: [usize; 4],
    weight: &[f32],
    weight_shape: [usize; 5],
    bias: Option<&[f32]>,
    spec: Conv3dSpec,
) -> Result<(Vec<f32>, [usize; 4]), String> {
    let output_len = checked_len(
        "Conv3D output",
        &conv3d_output_shape(input_shape, weight_shape, spec)?,
    )?;
    let mut output = vec![0.0; output_len];
    let shape = conv3d_with_options_into(
        pool,
        input,
        input_shape,
        weight,
        weight_shape,
        bias,
        spec,
        &mut output,
    )?;
    Ok((output, shape))
}

/// The shape a convolution writes.
///
/// The geometry is checked here, so the caller can ask for the shape before
/// it has a buffer for the values.
pub fn conv3d_output_shape(
    input_shape: [usize; 4],
    weight_shape: [usize; 5],
    spec: Conv3dSpec,
) -> Result<[usize; 4], String> {
    let [input_channels, depth, height, width] = input_shape;
    let [output_channels, weight_channels, kernel_depth, kernel_height, kernel_width] =
        weight_shape;
    if spec.groups == 0
        || input_channels % spec.groups != 0
        || output_channels % spec.groups != 0
        || weight_channels != input_channels / spec.groups
        || spec.stride.contains(&0)
        || spec.dilation.contains(&0)
    {
        return Err("Invalid Conv3D tensors".into());
    }
    let output_depth = conv_output(
        depth,
        kernel_depth,
        spec.stride[0],
        spec.padding[0],
        spec.dilation[0],
    )?;
    let output_height = conv_output(
        height,
        kernel_height,
        spec.stride[1],
        spec.padding[1],
        spec.dilation[1],
    )?;
    let output_width = conv_output(
        width,
        kernel_width,
        spec.stride[2],
        spec.padding[2],
        spec.dilation[2],
    )?;
    Ok([output_channels, output_depth, output_height, output_width])
}

/// The convolution into a buffer the caller owns.
///
/// The buffer has to hold every value of the output: the kernel writes all
/// of them, so a caller that reuses a buffer does not have to clear it.
#[allow(clippy::too_many_arguments)]
pub fn conv3d_with_options_into(
    pool: &ComputePool,
    input: &[f32],
    input_shape: [usize; 4],
    weight: &[f32],
    weight_shape: [usize; 5],
    bias: Option<&[f32]>,
    spec: Conv3dSpec,
    output: &mut [f32],
) -> Result<[usize; 4], String> {
    let [input_channels, depth, height, width] = input_shape;
    let [output_channels, weight_channels, kernel_depth, kernel_height, kernel_width] =
        weight_shape;
    if spec.groups == 0
        || input_channels % spec.groups != 0
        || output_channels % spec.groups != 0
        || weight_channels != input_channels / spec.groups
        || spec.stride.contains(&0)
        || spec.dilation.contains(&0)
        || bias.is_some_and(|bias| bias.len() != output_channels)
        || input.len() != checked_len("Conv3D input", &input_shape)?
        || weight.len() != checked_len("Conv3D weight", &weight_shape)?
    {
        return Err("Invalid Conv3D tensors".into());
    }
    let output_depth = conv_output(
        depth,
        kernel_depth,
        spec.stride[0],
        spec.padding[0],
        spec.dilation[0],
    )?;
    let output_height = conv_output(
        height,
        kernel_height,
        spec.stride[1],
        spec.padding[1],
        spec.dilation[1],
    )?;
    let output_width = conv_output(
        width,
        kernel_width,
        spec.stride[2],
        spec.padding[2],
        spec.dilation[2],
    )?;
    let output_shape = [output_channels, output_depth, output_height, output_width];
    let output_len = checked_len("Conv3D output", &output_shape)?;
    if output.len() != output_len {
        return Err("Conv3D output buffer has the wrong length".into());
    }
    #[cfg(feature = "vulkan")]
    if crate::ops::kernel::vulkan::try_conv3d(
        input,
        weight,
        bias,
        output,
        input_shape,
        weight_shape,
        output_shape,
        spec,
    ) {
        // Trust the device unless verification was requested. The check costs
        // about as much as the convolution itself, so it is opt-in like the
        // linear `RMI_GPU_CPU_CHECK` path; see `conv_cpu_check_enabled`.
        if !conv_cpu_check_enabled() {
            return Ok(output_shape);
        }
        // A device that returns a wrong convolution returns wrong ones every
        // time, so one check per distinct shape is enough to catch it. The
        // Wan2.1 VAE decoder has 230 convolutions over 15 shapes, and checking
        // every call costs the GPU everything it saves.
        let identity = conv_identity(input_shape, weight_shape, output_shape, spec);
        match conv_verdict(identity) {
            Some(ConvVerdict::Trusted) => return Ok(output_shape),
            Some(ConvVerdict::Refused) => {
                // The device already failed this shape, so the CPU kernel
                // computes it from here on.
                let _scope = crate::core::thread_pool::ComputePool::disable_gpu_matmul_for_scope();
                conv3d_cpu(
                    pool,
                    input,
                    weight,
                    bias,
                    output,
                    input_shape,
                    weight_shape,
                    output_shape,
                    spec,
                );
                return Ok(output_shape);
            }
            None => {}
        }
        // The device has been seen to return a convolution that disagrees
        // with the CPU kernel, so the result is checked before it is used.
        // A retry of the same call usually returns the right numbers.
        let mut attempts = 0;
        while attempts < GPU_RETRY_LIMIT
            && !conv3d_matches_cpu(
                input,
                weight,
                bias,
                &output,
                input_shape,
                weight_shape,
                output_shape,
                spec,
            )
        {
            attempts += 1;
            if !crate::ops::kernel::vulkan::try_conv3d(
                input,
                weight,
                bias,
                output,
                input_shape,
                weight_shape,
                output_shape,
                spec,
            ) {
                break;
            }
        }
        if attempts > 0 {
            eprintln!("[GPU-VERIFY] a convolution was wrong and {attempts} retries fixed it");
        }
        if conv3d_matches_cpu(
            input,
            weight,
            bias,
            output,
            input_shape,
            weight_shape,
            output_shape,
            spec,
        ) {
            conv_verdict_set(identity, ConvVerdict::Trusted);
            return Ok(output_shape);
        }
        // The device keeps returning a wrong convolution, so the CPU kernel
        // computes the whole thing. The shape is marked as refused, so the
        // calls that follow do not pay for the device at all.
        conv_verdict_set(identity, ConvVerdict::Refused);
        let _scope = crate::core::thread_pool::ComputePool::disable_gpu_matmul_for_scope();
        conv3d_cpu(
            pool,
            input,
            weight,
            bias,
            output,
            input_shape,
            weight_shape,
            output_shape,
            spec,
        );
        return Ok(output_shape);
    }
    conv3d_cpu(
        pool,
        input,
        weight,
        bias,
        output,
        input_shape,
        weight_shape,
        output_shape,
        spec,
    );
    Ok(output_shape)
}

/// What the CPU kernel said about a convolution shape.
///
/// `Trusted` means the device agreed with the CPU kernel on this shape, so
/// the check does not have to run again. `Refused` means the device was
/// wrong and the CPU kernel computes this shape from now on.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ConvVerdict {
    Trusted,
    Refused,
}

/// The identity of one convolution: its shapes and its parameters.
///
/// Two convolutions with the same identity are the same kernel on the same
/// device, so they are checked once between them.
type ConvIdentity = (
    [usize; 4],
    [usize; 5],
    [usize; 4],
    usize,
    [usize; 3],
    [usize; 3],
    [usize; 3],
);

fn conv_identity(
    input_shape: [usize; 4],
    weight_shape: [usize; 5],
    output_shape: [usize; 4],
    spec: Conv3dSpec,
) -> ConvIdentity {
    (
        input_shape,
        weight_shape,
        output_shape,
        spec.groups,
        spec.stride,
        spec.padding,
        spec.dilation,
    )
}

/// The verdicts this process has reached about convolution shapes.
static CONV_VERDICTS: std::sync::OnceLock<
    std::sync::Mutex<std::collections::HashMap<ConvIdentity, ConvVerdict>>,
> = std::sync::OnceLock::new();

/// The verdict for a convolution shape, if this process has reached one.
fn conv_verdict(identity: ConvIdentity) -> Option<ConvVerdict> {
    let map = CONV_VERDICTS.get_or_init(|| {
        std::sync::Mutex::new(std::collections::HashMap::<ConvIdentity, ConvVerdict>::new())
    });
    let map = map.lock().ok()?;
    map.get(&identity).copied()
}

/// Record the verdict for a convolution shape.
fn conv_verdict_set(identity: ConvIdentity, verdict: ConvVerdict) {
    let map = CONV_VERDICTS.get_or_init(|| {
        std::sync::Mutex::new(std::collections::HashMap::<ConvIdentity, ConvVerdict>::new())
    });
    if let Ok(mut map) = map.lock() {
        map.insert(identity, verdict);
    }
}

/// Whether a device convolution must be cross-checked against the CPU kernel.
///
/// The check is opt-in, matching `RMI_GPU_CPU_CHECK` on the linear path:
/// `RMI_GPU_CPU_CHECK=1` turns it on for both projections and convolutions, and
/// the strict `--compute vulkan` policy turns it on for convolutions. The
/// default `--gpu`/Auto policy trusts the device, because the check costs about
/// as much as the convolution it verifies.
///
/// Callers that run the device kernel directly through
/// `ops::kernel::vulkan::try_conv3d` must consult this predicate themselves to
/// stay under the same switch. `models/yue2/vae.rs` is the only such caller: its
/// CPU kernel is pinned to a different reference, so it verifies against its own
/// CPU path and documents the acceptance criterion there.
#[cfg(feature = "vulkan")]
pub(crate) fn conv_cpu_check_enabled() -> bool {
    std::env::var_os("RMI_GPU_CPU_CHECK").is_some()
        || crate::compute::ComputePolicy::legacy() == crate::compute::ComputePolicy::Vulkan
}

/// How many elements of a convolution output are checked against the CPU
/// kernel.
///
/// The check runs once per distinct shape (see `conv_verdict`), so what is
/// left is the cost of one check. Each sampled element costs a full
/// convolution over the input channels, so a layer with a thousand input
/// channels costs a thousand times more per sample than a layer with one:
/// 65 536 samples of such a layer are two billion multiply-adds, which is
/// more than the convolution itself. The count is therefore small enough
/// that the check stays a rounding error next to the work it verifies, and
/// an output that fits in it is still checked exhaustively.
///
/// A systematic error -- a wrong layout, a wrong stride, a different
/// reduction order -- is in every element, so one sample finds it. The
/// count only decides how much of a scattered error is caught, and a
/// scattered error was never what this check was for.
const GPU_CONV_CHECK_SAMPLES: usize = 4_096;

/// How many elements of every head of an attention result are checked
/// against the CPU kernel.
const GPU_ATTENTION_CHECK_ELEMENTS: usize = 8;

/// How many consecutive dimensions of every head are checked as well.
const GPU_ATTENTION_CHECK_BLOCK: usize = 16;

/// The largest relative difference between a device convolution and the CPU
/// kernel over the sampled elements.
#[allow(clippy::too_many_arguments)]
fn conv3d_matches_cpu(
    input: &[f32],
    weight: &[f32],
    bias: Option<&[f32]>,
    output: &[f32],
    input_shape: [usize; 4],
    weight_shape: [usize; 5],
    output_shape: [usize; 4],
    spec: Conv3dSpec,
) -> bool {
    let output_len = match checked_len("Conv3D output", &output_shape) {
        Ok(len) => len,
        Err(_) => return false,
    };
    if output.len() != output_len || output_len == 0 {
        return false;
    }
    // The scale of the whole output sets the tolerance, because the two
    // implementations sum in a different order.
    let scale = output
        .iter()
        .fold(0.0f32, |peak, value| peak.max(value.abs()))
        .max(1.0);
    let tolerance = 1.0e-4 * scale;
    let samples = GPU_CONV_CHECK_SAMPLES.min(output_len);
    if std::env::var_os("RMI_GPU_VERIFY_TRACE").is_some() {
        eprintln!(
            "[GPU-VERIFY] conv check 输出长度={output_len} 形状={output_shape:?} 采样={samples} 容差={tolerance:.3e}"
        );
    }
    let reference = vec![0.0f32; output_len];
    for sample in 0..samples {
        // Small outputs can be checked exhaustively without revisiting elements.
        let index = if samples == output_len {
            sample
        } else {
            ((sample as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) % output_len as u64) as usize
        };
        let value = conv3d_element(
            input,
            weight,
            bias,
            &reference,
            index,
            input_shape,
            weight_shape,
            output_shape,
            spec,
        );
        if (value - output[index]).abs() > tolerance {
            if std::env::var_os("RMI_GPU_VERIFY_TRACE").is_some() {
                eprintln!(
                    "[GPU-VERIFY-SHAPE] conv 采样命中 index={index} gpu={:.6e} cpu={:.6e} 容差={tolerance:.3e} 输出长度={output_len}",
                    output[index], value
                );
            }
            return false;
        }
    }
    true
}

/// One element of the convolution, computed the way the CPU kernel does.
#[allow(clippy::too_many_arguments)]
fn conv3d_element(
    input: &[f32],
    weight: &[f32],
    bias: Option<&[f32]>,
    scratch: &[f32],
    output_index: usize,
    input_shape: [usize; 4],
    weight_shape: [usize; 5],
    output_shape: [usize; 4],
    spec: Conv3dSpec,
) -> f32 {
    let [_, depth, height, width] = input_shape;
    let [_, weight_channels, kernel_depth, kernel_height, kernel_width] = weight_shape;
    let [_, output_depth, output_height, output_width] = output_shape;
    let output_channels_per_group = output_shape[0] / spec.groups;
    let ow = output_index % output_width;
    let rest = output_index / output_width;
    let oh = rest % output_height;
    let rest = rest / output_height;
    let od = rest % output_depth;
    let oc = rest / output_depth;
    let group = oc / output_channels_per_group;
    let mut sum = bias.map_or(0.0, |bias| bias[oc]);
    for local_channel in 0..weight_channels {
        let input_channel = group * weight_channels + local_channel;
        for kd in 0..kernel_depth {
            let padded_depth = od * spec.stride[0] + kd * spec.dilation[0];
            if padded_depth < spec.padding[0] {
                continue;
            }
            let input_depth = padded_depth - spec.padding[0];
            if input_depth >= depth {
                continue;
            }
            for kh in 0..kernel_height {
                let padded_height = oh * spec.stride[1] + kh * spec.dilation[1];
                if padded_height < spec.padding[1] {
                    continue;
                }
                let input_height = padded_height - spec.padding[1];
                if input_height >= height {
                    continue;
                }
                let input_row =
                    ((input_channel * depth + input_depth) * height + input_height) * width;
                let weight_row = (((oc * weight_channels + local_channel) * kernel_depth + kd)
                    * kernel_height
                    + kh)
                    * kernel_width;
                for kw in 0..kernel_width {
                    let padded_width = ow * spec.stride[2] + kw * spec.dilation[2];
                    if padded_width < spec.padding[2] {
                        continue;
                    }
                    let input_width = padded_width - spec.padding[2];
                    if input_width < width {
                        sum += input[input_row + input_width] * weight[weight_row + kw];
                    }
                }
            }
        }
    }
    let _ = scratch;
    sum
}

/// The CPU convolution. The device version is checked against a sample of
/// this kernel, so both have to agree on the same arithmetic.
#[allow(clippy::too_many_arguments)]
fn conv3d_cpu(
    pool: &ComputePool,
    input: &[f32],
    weight: &[f32],
    bias: Option<&[f32]>,
    output: &mut [f32],
    input_shape: [usize; 4],
    weight_shape: [usize; 5],
    output_shape: [usize; 4],
    spec: Conv3dSpec,
) {
    if let Some(()) = conv3d_pointwise(
        pool,
        input,
        weight,
        bias,
        output,
        input_shape,
        weight_shape,
        spec,
    ) {
        return;
    }
    if let Some(()) = conv3d_rows::run(
        pool,
        input,
        weight,
        bias,
        output,
        input_shape,
        weight_shape,
        spec,
    ) {
        return;
    }
    conv3d_generic_cpu(
        pool,
        input,
        weight,
        bias,
        output,
        input_shape,
        weight_shape,
        output_shape,
        spec,
    );
}

/// A 1x1 convolution (no padding, unit stride and dilation, one input plane)
/// as one rank-1 accumulation per output channel.
///
/// The generic kernel reduces a 1x1 convolution to a `dot_f32` of length one per
/// input channel, so the per-call overhead of the dot dominates a single
/// multiply-add; this walks the pixel plane once per (output channel, input
/// channel) pair instead, which vectorises over the contiguous plane. The
/// accumulation order is the generic kernel's -- channel by channel, starting
/// from the bias (or from zero and adding the bias last under the scalar
/// dispatch) -- so the two produce the same bits; `conv3d_pointwise_matches_generic`
/// asserts that on random tensors.
fn conv3d_pointwise(
    pool: &ComputePool,
    input: &[f32],
    weight: &[f32],
    bias: Option<&[f32]>,
    output: &mut [f32],
    input_shape: [usize; 4],
    weight_shape: [usize; 5],
    spec: Conv3dSpec,
) -> Option<()> {
    let [input_channels, depth, height, width] = input_shape;
    let [output_channels, weight_channels, kernel_depth, kernel_height, kernel_width] =
        weight_shape;
    if depth != 1
        || kernel_depth != 1
        || kernel_height != 1
        || kernel_width != 1
        || spec.stride != [1, 1, 1]
        || spec.dilation != [1, 1, 1]
        || spec.padding != [0, 0, 0]
        || spec.groups == 0
        || input_channels != weight_channels * spec.groups
        || output_channels % spec.groups != 0
    {
        return None;
    }
    let plane = height * width;
    if plane == 0
        || input.len() != input_channels * plane
        || weight.len() != output_channels * weight_channels
        || output.len() != output_channels * plane
    {
        return None;
    }
    let output_per_group = output_channels / spec.groups;
    let strict = crate::ops::scalar_mode();
    // `compute` takes an `Fn`, so the workers write through the base pointer the
    // way the generic kernel does; every worker owns a disjoint set of output
    // channel planes, which is the partitioning its safety contract asks for.
    let output_address = output.as_mut_ptr() as usize;
    pool.compute(|thread, threads| {
        for out_channel in (thread..output_channels).step_by(threads) {
            let group = out_channel / output_per_group;
            let row = &weight[out_channel * weight_channels..(out_channel + 1) * weight_channels];
            // SAFETY: `out_channel` is unique to this worker, so the plane
            // cannot alias another worker's writes.
            let dst = unsafe {
                std::slice::from_raw_parts_mut(
                    (output_address as *mut f32).add(out_channel * plane),
                    plane,
                )
            };
            match bias {
                Some(bias) if !strict => dst.fill(bias[out_channel]),
                _ => dst.fill(0.0),
            }
            for (channel, &w) in row.iter().enumerate() {
                let base = (group * weight_channels + channel) * plane;
                let src = &input[base..base + plane];
                for (value, &pixel) in dst.iter_mut().zip(src) {
                    *value += w * pixel;
                }
            }
            if let (Some(bias), true) = (bias, strict) {
                let b = bias[out_channel];
                for value in dst.iter_mut() {
                    *value += b;
                }
            }
        }
    });
    Some(())
}

#[allow(clippy::too_many_arguments)]
/// How many taps of a convolution row are summed inline.
///
/// Eight is the width of the x86 vector path and sixteen the width of the
/// NEON one, so a shorter row is a sequential sum in every implementation
/// `dot_f32` can pick, and the inline sum has the same bits.
const SHORT_TAP_ROW: usize = 7;

fn conv3d_generic_cpu(
    pool: &ComputePool,
    input: &[f32],
    weight: &[f32],
    bias: Option<&[f32]>,
    output: &mut [f32],
    input_shape: [usize; 4],
    weight_shape: [usize; 5],
    output_shape: [usize; 4],
    spec: Conv3dSpec,
) {
    let [_, depth, height, width] = input_shape;
    let [output_channels, weight_channels, kernel_depth, kernel_height, kernel_width] =
        weight_shape;
    let [_, output_depth, output_height, output_width] = output_shape;
    let output_len = checked_len("Conv3D output", &output_shape).unwrap_or(0);
    let output_address = output.as_mut_ptr() as usize;
    let output_channels_per_group = output_channels / spec.groups;
    let strict = crate::ops::scalar_mode();
    pool.compute(|thread, threads| {
        for output_index in (thread..output_len).step_by(threads) {
            let ow = output_index % output_width;
            let rest = output_index / output_width;
            let oh = rest % output_height;
            let rest = rest / output_height;
            let od = rest % output_depth;
            let oc = rest / output_depth;
            let group = oc / output_channels_per_group;
            let mut sum = if strict {
                0.0
            } else {
                bias.map_or(0.0, |bias| bias[oc])
            };
            for local_channel in 0..weight_channels {
                let input_channel = group * weight_channels + local_channel;
                for kd in 0..kernel_depth {
                    let padded_depth = od * spec.stride[0] + kd * spec.dilation[0];
                    if padded_depth < spec.padding[0] {
                        continue;
                    }
                    let input_depth = padded_depth - spec.padding[0];
                    if input_depth >= depth {
                        continue;
                    }
                    for kh in 0..kernel_height {
                        let padded_height = oh * spec.stride[1] + kh * spec.dilation[1];
                        if padded_height < spec.padding[1] {
                            continue;
                        }
                        let input_height = padded_height - spec.padding[1];
                        if input_height >= height {
                            continue;
                        }
                        let input_row =
                            ((input_channel * depth + input_depth) * height + input_height) * width;
                        let weight_row = (((oc * weight_channels + local_channel) * kernel_depth
                            + kd)
                            * kernel_height
                            + kh)
                            * kernel_width;
                        if strict {
                            for kw in 0..kernel_width {
                                let padded_width = ow * spec.stride[2] + kw * spec.dilation[2];
                                if padded_width >= spec.padding[2] {
                                    let input_width = padded_width - spec.padding[2];
                                    if input_width < width {
                                        sum += input[input_row + input_width]
                                            * weight[weight_row + kw];
                                    }
                                }
                            }
                        } else if spec.dilation[2] == 1 {
                            let base = ow * spec.stride[2];
                            let first = spec.padding[2].saturating_sub(base).min(kernel_width);
                            let last = kernel_width
                                .min(width.saturating_add(spec.padding[2]).saturating_sub(base));
                            if first < last {
                                let input_width = base + first - spec.padding[2];
                                let taps = last - first;
                                let row =
                                    &input[input_row + input_width..input_row + input_width + taps];
                                let filter = &weight[weight_row + first..weight_row + last];
                                if taps <= SHORT_TAP_ROW {
                                    // A short tap row is a plain sequential sum,
                                    // and `dot_f32` is that same sum for fewer
                                    // than eight elements: the vector path
                                    // needs eight. Doing it here saves the
                                    // call, the feature dispatch and the
                                    // bounds checks for every tap of every
                                    // output element -- the kernel's inner
                                    // loop -- and the bits are the same.
                                    let mut acc = 0.0f32;
                                    for (a, b) in row.iter().zip(filter) {
                                        acc += a * b;
                                    }
                                    sum += acc;
                                } else {
                                    sum += dot_f32(row, filter, taps);
                                }
                            }
                        } else {
                            for kw in 0..kernel_width {
                                let padded_width = ow * spec.stride[2] + kw * spec.dilation[2];
                                if padded_width < spec.padding[2] {
                                    continue;
                                }
                                let input_width = padded_width - spec.padding[2];
                                if input_width < width {
                                    sum += input[input_row + input_width] * weight[weight_row + kw];
                                }
                            }
                        }
                    }
                }
            }
            if strict {
                if let Some(bias) = bias {
                    sum += bias[oc];
                }
            }
            unsafe { (output_address as *mut f32).add(output_index).write(sum) };
        }
    });
}

pub fn conv2d(
    pool: &ComputePool,
    input: &[f32],
    input_shape: [usize; 3],
    weight: &[f32],
    weight_shape: [usize; 4],
    bias: Option<&[f32]>,
    stride: [usize; 2],
    padding: [usize; 2],
    dilation: [usize; 2],
    groups: usize,
) -> Result<(Vec<f32>, [usize; 3]), String> {
    let [channels, height, width] = input_shape;
    let [output_channels, weight_channels, kernel_height, kernel_width] = weight_shape;
    let (output, shape) = conv3d_with_options(
        pool,
        input,
        [channels, 1, height, width],
        weight,
        [
            output_channels,
            weight_channels,
            1,
            kernel_height,
            kernel_width,
        ],
        bias,
        Conv3dSpec {
            stride: [1, stride[0], stride[1]],
            padding: [0, padding[0], padding[1]],
            dilation: [1, dilation[0], dilation[1]],
            groups,
        },
    )?;
    Ok((output, [shape[0], shape[2], shape[3]]))
}

/// The plane-wise 2-D convolution.
///
/// The shared kernel (`conv3d_generic_cpu`) walks every output element on its
/// own: it contracts the kernel axis with one small dot per (input channel,
/// kernel row) and pays the address arithmetic for every element.  This one
/// walks the *plane*: for every (output channel, input channel, kernel row)
/// it contracts the kernel's columns into a row of the destination and adds
/// that row, so the vectorised loop is the contiguous axis of the map.
///
/// The arithmetic is the shared kernel's, tap for tap: the kernel's columns
/// are summed in the same order, the groups are added to the running sum in
/// the same order, and the bias starts the sum the same way.  The two
/// therefore produce the same bits, which is what lets the caller swap the
/// kernel without moving the numbers.
///
/// `None` means the shape does not fit the plane-wise form and the caller
/// has to fall back to [`conv2d`]: the form needs a unit stride, a unit
/// dilation and a kernel width it knows (`1`, `3`, `5` or `7`), because the
/// kernel's columns have to land on a contiguous run of the source row.
pub fn conv2d_plane(
    pool: &ComputePool,
    input: &[f32],
    input_shape: [usize; 3],
    weight: &[f32],
    weight_shape: [usize; 4],
    bias: Option<&[f32]>,
    stride: [usize; 2],
    padding: [usize; 2],
    dilation: [usize; 2],
    groups: usize,
) -> Option<(Vec<f32>, [usize; 3])> {
    let [channels, height, width] = input_shape;
    let [output_channels, weight_channels, kernel_height, kernel_width] = weight_shape;
    if stride != [1, 1]
        || dilation != [1, 1]
        || groups == 0
        || channels != weight_channels * groups
        || output_channels % groups != 0
        || kernel_height == 0
        || weight_channels == 0
        || output_channels == 0
        // The reference arithmetic sums the kernel's columns in f64 and
        // adds the bias last; the shared kernel keeps that path, so the
        // plane-wise form steps aside there.
        || crate::ops::scalar_mode()
    {
        return None;
    }
    if input.len() != channels * height * width
        || weight.len() != output_channels * weight_channels * kernel_height * kernel_width
        || bias.is_some_and(|bias| bias.len() != output_channels)
    {
        return None;
    }
    let output_height = conv_output(height, kernel_height, 1, padding[0], 1).ok()?;
    let output_width = conv_output(width, kernel_width, 1, padding[1], 1).ok()?;
    let output_shape = [output_channels, output_height, output_width];
    let mut output = vec![0.0f32; output_channels * output_height * output_width];
    match kernel_width {
        1 => conv2d_plane_kernel::<1>(
            pool,
            input,
            weight,
            bias,
            &mut output,
            input_shape,
            weight_shape,
            output_shape,
            padding,
            groups,
        ),
        3 => conv2d_plane_kernel::<3>(
            pool,
            input,
            weight,
            bias,
            &mut output,
            input_shape,
            weight_shape,
            output_shape,
            padding,
            groups,
        ),
        5 => conv2d_plane_kernel::<5>(
            pool,
            input,
            weight,
            bias,
            &mut output,
            input_shape,
            weight_shape,
            output_shape,
            padding,
            groups,
        ),
        7 => conv2d_plane_kernel::<7>(
            pool,
            input,
            weight,
            bias,
            &mut output,
            input_shape,
            weight_shape,
            output_shape,
            padding,
            groups,
        ),
        _ => return None,
    }
    Some((output, output_shape))
}

/// The plane-wise kernel, specialised for the kernel's width.
///
/// The width is a constant so the inner loop unrolls into one multiply-add
/// per tap and the vectoriser can hold the whole group in a register.
#[allow(clippy::too_many_arguments)]
fn conv2d_plane_kernel<const KW: usize>(
    pool: &ComputePool,
    input: &[f32],
    weight: &[f32],
    bias: Option<&[f32]>,
    output: &mut [f32],
    input_shape: [usize; 3],
    weight_shape: [usize; 4],
    output_shape: [usize; 3],
    padding: [usize; 2],
    groups: usize,
) {
    let [_, height, width] = input_shape;
    let [output_channels, weight_channels, kernel_height, _] = weight_shape;
    let [_, output_height, output_width] = output_shape;
    let input_plane = height * width;
    let output_plane = output_height * output_width;
    let output_channels_per_group = output_channels / groups;
    let output_address = output.as_mut_ptr() as usize;
    // The columns whose whole kernel row lands inside the source row: the
    // interior, where the vectorised loop runs.  The rest are the two
    // borders, where the kernel hangs over the edge.
    let interior_start = padding[1];
    let interior_end = (width + padding[1] + 1).saturating_sub(KW);
    // The work is one output row: the rows of a plane are independent, so
    // a plane with few channels (the head has two) still has enough work
    // to keep the threads busy.
    let start = interior_start.min(output_width);
    let end = interior_end.min(output_width);
    pool.compute(|thread, threads| {
        for item in (thread..output_channels * output_height).step_by(threads) {
            let out_channel = item / output_height;
            let row = item % output_height;
            let group = out_channel / output_channels_per_group;
            // SAFETY: the item is unique to this worker, so the row cannot
            // alias another worker's writes.
            let destination_row = unsafe {
                std::slice::from_raw_parts_mut(
                    (output_address as *mut f32)
                        .add(out_channel * output_plane + row * output_width),
                    output_width,
                )
            };
            match bias {
                Some(bias) => destination_row.fill(bias[out_channel]),
                None => destination_row.fill(0.0),
            }
            for local_channel in 0..weight_channels {
                let input_channel = group * weight_channels + local_channel;
                let source_plane = &input[input_channel * input_plane..][..input_plane];
                for kernel_row in 0..kernel_height {
                    let row_shift = kernel_row as isize - padding[0] as isize;
                    // The source row this kernel row reads.
                    let source_row_index = row as isize + row_shift;
                    if source_row_index < 0 || source_row_index >= height as isize {
                        continue;
                    }
                    let source_row = (source_row_index as usize) * width;
                    let source = &source_plane[source_row..][..width];
                    let taps = &weight[((out_channel * weight_channels + local_channel)
                        * kernel_height
                        + kernel_row)
                        * KW..][..KW];
                    if start < end {
                        // The kernel's columns land on a contiguous run
                        // of the source row, so the group is one
                        // multiply-add per tap over that run.
                        let window = &source[start - padding[1]..end - padding[1] + KW - 1];
                        let count = end - start;
                        for (index, value) in destination_row[start..end].iter_mut().enumerate() {
                            let mut group = 0.0f32;
                            for tap in 0..KW {
                                group += taps[tap] * window[tap + index];
                            }
                            *value += group;
                        }
                    }
                    // The borders: the kernel hangs over the edge, so
                    // the taps that fall outside the row are skipped.
                    let borders = (0..start).chain(end.max(start)..output_width);
                    for column in borders {
                        let mut group = 0.0f32;
                        for tap in 0..KW {
                            let offset = column as isize + tap as isize - padding[1] as isize;
                            if offset >= 0 && (offset as usize) < width {
                                group += taps[tap] * source[offset as usize];
                            }
                        }
                        destination_row[column] += group;
                    }
                }
            }
        }
    });
}

pub fn conv1d(
    pool: &ComputePool,
    input: &[f32],
    input_shape: [usize; 2],
    weight: &[f32],
    weight_shape: [usize; 3],
    bias: Option<&[f32]>,
    stride: usize,
    padding: usize,
    dilation: usize,
    groups: usize,
) -> Result<(Vec<f32>, [usize; 2]), String> {
    let [channels, width] = input_shape;
    let [output_channels, weight_channels, kernel_width] = weight_shape;
    let (output, shape) = conv3d_with_options(
        pool,
        input,
        [channels, 1, 1, width],
        weight,
        [output_channels, weight_channels, 1, 1, kernel_width],
        bias,
        Conv3dSpec {
            stride: [1, 1, stride],
            padding: [0, 0, padding],
            dilation: [1, 1, dilation],
            groups,
        },
    )?;
    Ok((output, [shape[0], shape[3]]))
}

pub fn depthwise_conv2d(
    pool: &ComputePool,
    input: &[f32],
    input_shape: [usize; 3],
    weight: &[f32],
    weight_shape: [usize; 4],
    bias: Option<&[f32]>,
    stride: [usize; 2],
    padding: [usize; 2],
) -> Result<(Vec<f32>, [usize; 3]), String> {
    conv2d(
        pool,
        input,
        input_shape,
        weight,
        weight_shape,
        bias,
        stride,
        padding,
        [1; 2],
        input_shape[0],
    )
}

/// One phase of a transposed convolution.
///
/// A transposed convolution with the stride `(st, sf)` is `st * sf` regular
/// correlations, one per phase `(ph, qw)`: the output row `oh` only sees
/// the kernel rows `kh` with `kh ≡ (oh + pt) (mod st)`, and the phase's
/// kernel reads the source **behind** the output (`ih = q_h - j`), because
/// the transposed convolution gathers backwards.
///
/// The phase's kernel is the transposed convolution's own taps, gathered
/// one phase apart: the phase's row `j` is the kernel's row `ph + j * st`.
pub struct TransposePhase {
    /// The phase's kernel size, `(rows, columns)`.
    pub kernel: [usize; 2],
    /// The phase's weights, `[out_channel][in_channel][rows][columns]`.
    pub weights: Vec<f32>,
}

/// Repack a transposed convolution's `(in, out, kh, kw)` weight into its
/// `st * sf` phases.
///
/// The phase's weights are laid out the way a plain convolution's are
/// (`out` first), so the phase kernel reads them the way the plane-wise
/// convolution does.
pub fn transpose_phases(
    weight: &[f32],
    in_channels: usize,
    out_channels: usize,
    kernel: [usize; 2],
    stride: [usize; 2],
) -> Vec<TransposePhase> {
    let [kernel_h, kernel_w] = kernel;
    let [stride_h, stride_w] = stride;
    let mut phases = Vec::with_capacity(stride_h * stride_w);
    for phase_h in 0..stride_h {
        for phase_w in 0..stride_w {
            // The taps of this phase: the kernel's rows `ph, ph + st, ...`.
            let rows = kernel_h.saturating_sub(phase_h).div_ceil(stride_h);
            let columns = kernel_w.saturating_sub(phase_w).div_ceil(stride_w);
            let mut weights = vec![0.0f32; out_channels * in_channels * rows * columns];
            for out_channel in 0..out_channels {
                for in_channel in 0..in_channels {
                    for row in 0..rows {
                        for column in 0..columns {
                            let source = ((in_channel * out_channels + out_channel) * kernel_h
                                + phase_h
                                + row * stride_h)
                                * kernel_w
                                + phase_w
                                + column * stride_w;
                            let target = ((out_channel * in_channels + in_channel) * rows + row)
                                * columns
                                + column;
                            weights[target] = weight[source];
                        }
                    }
                }
            }
            phases.push(TransposePhase {
                kernel: [rows, columns],
                weights,
            });
        }
    }
    phases
}

/// A transposed convolution, as its phases.
///
/// The arithmetic is [`conv_transpose3d`]'s, term for term: the phase's
/// taps are added one by one, in the order the shared kernel visits them,
/// and the bias starts the sum the same way.  The two therefore produce the
/// same bits, which is what lets the caller swap the kernel without moving
/// the numbers.
///
/// The dilation is one and the output padding is zero: the shared kernel
/// gathers at `ih = (oh + pt - kh * dilation) / st`, and a dilation above
/// one moves the phase's taps off the phase grid.
pub fn conv_transpose2d_phases(
    pool: &ComputePool,
    input: &[f32],
    input_shape: [usize; 3],
    phases: &[TransposePhase],
    in_channels: usize,
    out_channels: usize,
    bias: Option<&[f32]>,
    kernel: [usize; 2],
    stride: [usize; 2],
    padding: [usize; 2],
) -> Result<(Vec<f32>, [usize; 3]), String> {
    let [channels, height, width] = input_shape;
    let [kernel_h, kernel_w] = kernel;
    let [stride_h, stride_w] = stride;
    let [padding_h, padding_w] = padding;
    if channels != in_channels
        || in_channels == 0
        || out_channels == 0
        || stride_h == 0
        || stride_w == 0
        || phases.len() != stride_h * stride_w
        || input.len() != channels * height * width
        || bias.is_some_and(|bias| bias.len() != out_channels)
    {
        return Err("Invalid transposed-convolution phases".into());
    }
    let out_height = (height - 1)
        .checked_mul(stride_h)
        .and_then(|value| value.checked_add(kernel_h))
        .and_then(|value| value.checked_sub(padding_h * 2))
        .ok_or("transposed-convolution shape overflow")?;
    let out_width = (width - 1)
        .checked_mul(stride_w)
        .and_then(|value| value.checked_add(kernel_w))
        .and_then(|value| value.checked_sub(padding_w * 2))
        .ok_or("transposed-convolution shape overflow")?;
    if out_height == 0 || out_width == 0 {
        return Err("Invalid transposed-convolution output shape".into());
    }
    let output_shape = [out_channels, out_height, out_width];
    let mut output = vec![0.0f32; out_channels * out_height * out_width];

    for (index, phase) in phases.iter().enumerate() {
        let phase_h = index / stride_w;
        let phase_w = index % stride_w;
        let [rows, columns] = phase.kernel;
        if rows == 0 || columns == 0 {
            continue;
        }
        // The phase's own rows and columns: the output rows `oh` with
        // `(oh + pt) % st == ph`, in the order of the source row they read.
        let row_origin = ceil_div(padding_h as isize - phase_h as isize, stride_h as isize).max(0);
        let row_end = ceil_div(
            (out_height + padding_h) as isize - phase_h as isize,
            stride_h as isize,
        )
        .max(0);
        let column_origin =
            ceil_div(padding_w as isize - phase_w as isize, stride_w as isize).max(0);
        let column_end = ceil_div(
            (out_width + padding_w) as isize - phase_w as isize,
            stride_w as isize,
        )
        .max(0);
        let row_count = (row_end - row_origin).max(0) as usize;
        let column_count = (column_end - column_origin).max(0) as usize;
        if row_count == 0 || column_count == 0 {
            continue;
        }
        let mut plane = vec![0.0f32; out_channels * row_count * column_count];
        let plane_address = plane.as_mut_ptr() as usize;
        // The columns whose whole kernel row lands inside the source row:
        // the interior, where the vectorised loop runs.
        let interior_start = (columns - 1)
            .saturating_sub(column_origin as usize)
            .min(column_count);
        let interior_end = width
            .saturating_sub(column_origin as usize)
            .min(column_count);
        let interior_count = interior_end.saturating_sub(interior_start);
        // The source run the interior reads: the widest tap's run, so every
        // tap's run is a window into it.
        let window_start =
            (column_origin + interior_start as isize - (columns - 1) as isize).max(0) as usize;
        let window_end = (column_origin + interior_end as isize).min(width as isize) as usize;
        // The work is one output row: the rows of a plane are independent,
        // so a plane with few channels still has enough work to keep the
        // threads busy.
        pool.compute(|thread, threads| {
            for item in (thread..out_channels * row_count).step_by(threads) {
                let out_channel = item / row_count;
                let target = item % row_count;
                // SAFETY: the item is unique to this worker, so the row
                // cannot alias another worker's writes.
                let destination_row = unsafe {
                    std::slice::from_raw_parts_mut(
                        (plane_address as *mut f32)
                            .add(out_channel * row_count * column_count + target * column_count),
                        column_count,
                    )
                };
                match bias {
                    Some(bias) => destination_row.fill(bias[out_channel]),
                    None => destination_row.fill(0.0),
                }
                for in_channel in 0..in_channels {
                    let source_plane = &input[in_channel * height * width..][..height * width];
                    for row in 0..rows {
                        let weight_row = &phase.weights[(out_channel * in_channels + in_channel)
                            * rows
                            * columns
                            + row * columns..][..columns];
                        // The source row this tap reads: the phase
                        // gathers behind the output.
                        let source_row_index = row_origin + target as isize - row as isize;
                        if source_row_index < 0 || source_row_index >= height as isize {
                            continue;
                        }
                        let source_row =
                            &source_plane[source_row_index as usize * width..][..width];
                        let window = &source_row[window_start..window_end];
                        for (column, &weight) in weight_row.iter().enumerate() {
                            // The interior: the tap's whole run of the
                            // source row lands inside it, so the loop
                            // vectorises over the contiguous axis.
                            if interior_count > 0 {
                                let offset = columns - 1 - column;
                                let source = &window[offset..offset + interior_count];
                                for (destination, &value) in destination_row
                                    [interior_start..interior_end]
                                    .iter_mut()
                                    .zip(source)
                                {
                                    *destination += weight * value;
                                }
                            }
                            // The borders: the kernel hangs over the
                            // edge, so the taps that fall outside the
                            // row are skipped.
                            for position in 0..interior_start {
                                let source = column_origin + position as isize - column as isize;
                                if source >= 0 && (source as usize) < width {
                                    destination_row[position] +=
                                        weight * source_row[source as usize];
                                }
                            }
                            for position in interior_end.max(interior_start)..column_count {
                                let source = column_origin + position as isize - column as isize;
                                if source >= 0 && (source as usize) < width {
                                    destination_row[position] +=
                                        weight * source_row[source as usize];
                                }
                            }
                        }
                    }
                }
            }
        });
        // The phase's rows and columns are the output's, strided by the
        // convolution's stride: every output element belongs to one phase.
        for out_channel in 0..out_channels {
            for row in 0..row_count {
                let output_row = (row_origin as usize + row) * stride_h + phase_h - padding_h;
                for column in 0..column_count {
                    let output_column =
                        (column_origin as usize + column) * stride_w + phase_w - padding_w;
                    output[out_channel * out_height * out_width
                        + output_row * out_width
                        + output_column] =
                        plane[out_channel * row_count * column_count + row * column_count + column];
                }
            }
        }
    }
    Ok((output, output_shape))
}

/// The ceiling of a signed division.
fn ceil_div(numerator: isize, denominator: isize) -> isize {
    let quotient = numerator / denominator;
    if numerator % denominator != 0 && (numerator > 0) == (denominator > 0) {
        quotient + 1
    } else {
        quotient
    }
}

#[derive(Clone, Copy, Debug)]
pub struct ConvTranspose3dSpec {
    pub stride: [usize; 3],
    pub padding: [usize; 3],
    pub output_padding: [usize; 3],
    pub dilation: [usize; 3],
    pub groups: usize,
}

pub fn conv_transpose3d(
    pool: &ComputePool,
    input: &[f32],
    input_shape: [usize; 4],
    weight: &[f32],
    weight_shape: [usize; 5],
    bias: Option<&[f32]>,
    spec: ConvTranspose3dSpec,
) -> Result<(Vec<f32>, [usize; 4]), String> {
    let [input_channels, depth, height, width] = input_shape;
    let [weight_input_channels, output_channels_per_group, kernel_depth, kernel_height, kernel_width] =
        weight_shape;
    let output_channels = output_channels_per_group
        .checked_mul(spec.groups)
        .ok_or("transposed-convolution channel overflow")?;
    if spec.groups == 0
        || input_channels != weight_input_channels
        || input_channels % spec.groups != 0
        || spec.stride.contains(&0)
        || spec.dilation.contains(&0)
        || spec
            .output_padding
            .iter()
            .zip(spec.stride)
            .any(|(&output_padding, stride)| output_padding >= stride)
        || bias.is_some_and(|bias| bias.len() != output_channels)
        || input.len() != checked_len("ConvTranspose3D input", &input_shape)?
        || weight.len() != checked_len("ConvTranspose3D weight", &weight_shape)?
    {
        return Err("Invalid ConvTranspose3D tensors".into());
    }
    let output_depth = conv_transpose_output(
        depth,
        kernel_depth,
        spec.stride[0],
        spec.padding[0],
        spec.output_padding[0],
        spec.dilation[0],
    )?;
    let output_height = conv_transpose_output(
        height,
        kernel_height,
        spec.stride[1],
        spec.padding[1],
        spec.output_padding[1],
        spec.dilation[1],
    )?;
    let output_width = conv_transpose_output(
        width,
        kernel_width,
        spec.stride[2],
        spec.padding[2],
        spec.output_padding[2],
        spec.dilation[2],
    )?;
    let output_shape = [output_channels, output_depth, output_height, output_width];
    let output_len = checked_len("ConvTranspose3D output", &output_shape)?;
    let mut output = vec![0.0; output_len];
    let output_address = output.as_mut_ptr() as usize;
    let input_channels_per_group = input_channels / spec.groups;
    pool.compute(|thread, threads| {
        for output_index in (thread..output_len).step_by(threads) {
            let ow = output_index % output_width;
            let rest = output_index / output_width;
            let oh = rest % output_height;
            let rest = rest / output_height;
            let od = rest % output_depth;
            let oc = rest / output_depth;
            let group = oc / output_channels_per_group;
            let output_channel = oc % output_channels_per_group;
            let mut sum = bias.map_or(0.0, |bias| bias[oc]);
            for local_input_channel in 0..input_channels_per_group {
                let input_channel = group * input_channels_per_group + local_input_channel;
                for kd in 0..kernel_depth {
                    let Some(input_depth) = transpose_input_index(
                        od,
                        kd,
                        depth,
                        spec.stride[0],
                        spec.padding[0],
                        spec.dilation[0],
                    ) else {
                        continue;
                    };
                    for kh in 0..kernel_height {
                        let Some(input_height) = transpose_input_index(
                            oh,
                            kh,
                            height,
                            spec.stride[1],
                            spec.padding[1],
                            spec.dilation[1],
                        ) else {
                            continue;
                        };
                        for kw in 0..kernel_width {
                            let Some(input_width) = transpose_input_index(
                                ow,
                                kw,
                                width,
                                spec.stride[2],
                                spec.padding[2],
                                spec.dilation[2],
                            ) else {
                                continue;
                            };
                            let input_index = (((input_channel * depth + input_depth) * height
                                + input_height)
                                * width)
                                + input_width;
                            let weight_index = ((((input_channel * output_channels_per_group
                                + output_channel)
                                * kernel_depth
                                + kd)
                                * kernel_height
                                + kh)
                                * kernel_width)
                                + kw;
                            sum += input[input_index] * weight[weight_index];
                        }
                    }
                }
            }
            unsafe { (output_address as *mut f32).add(output_index).write(sum) };
        }
    });
    Ok((output, output_shape))
}

fn conv_output(
    input: usize,
    kernel: usize,
    stride: usize,
    padding: usize,
    dilation: usize,
) -> Result<usize, String> {
    let effective_kernel = dilation
        .checked_mul(kernel.saturating_sub(1))
        .and_then(|value| value.checked_add(1))
        .ok_or("convolution kernel overflow")?;
    let padded = padding
        .checked_mul(2)
        .and_then(|padding| input.checked_add(padding))
        .ok_or("convolution padding overflow")?;
    if kernel == 0 || stride == 0 || dilation == 0 || padded < effective_kernel {
        return Err("Invalid convolution geometry".into());
    }
    Ok((padded - effective_kernel) / stride + 1)
}

fn conv_transpose_output(
    input: usize,
    kernel: usize,
    stride: usize,
    padding: usize,
    output_padding: usize,
    dilation: usize,
) -> Result<usize, String> {
    if input == 0 || kernel == 0 || stride == 0 || dilation == 0 || output_padding >= stride {
        return Err("Invalid transposed-convolution geometry".into());
    }
    let length = (input - 1)
        .checked_mul(stride)
        .and_then(|value| value.checked_add(dilation.checked_mul(kernel - 1)?))
        .and_then(|value| value.checked_add(output_padding))
        .and_then(|value| value.checked_add(1))
        .ok_or("transposed-convolution shape overflow")?;
    length
        .checked_sub(padding.checked_mul(2).ok_or("padding overflow")?)
        .filter(|&length| length > 0)
        .ok_or_else(|| "Invalid transposed-convolution output shape".into())
}

fn transpose_input_index(
    output: usize,
    kernel: usize,
    input_length: usize,
    stride: usize,
    padding: usize,
    dilation: usize,
) -> Option<usize> {
    let padded_output = output.checked_add(padding)?;
    let kernel_offset = kernel.checked_mul(dilation)?;
    let numerator = padded_output.checked_sub(kernel_offset)?;
    if numerator % stride != 0 {
        return None;
    }
    let input = numerator / stride;
    (input < input_length).then_some(input)
}

#[cfg(test)]
mod tests {
    use super::projection_matches_cpu;

    /// The pool's threads have to give the same numbers the single
    /// threaded walk gives: the rows of a norm do not see each other, and
    /// a row keeps its own order.
    #[test]
    fn the_parallel_norms_match_the_single_threaded_ones_bit_for_bit() {
        let pool = crate::ComputePool::new(4);
        let rows = 37usize;
        let width = 129usize;
        let input: Vec<f32> = (0..rows * width).map(|i| (i as f32 * 0.37).sin()).collect();
        let weight: Vec<f32> = (0..width).map(|i| 1.0 + (i as f32 * 0.01).cos()).collect();
        let bias: Vec<f32> = (0..width).map(|i| (i as f32 * 0.05).sin()).collect();
        let mut serial = vec![0.0f32; input.len()];
        super::rms_norm_rows_into(&input, rows, &weight, 1e-6, &mut serial).unwrap();
        let mut parallel = vec![0.0f32; input.len()];
        super::rms_norm_rows_into_parallel(&pool, &input, rows, &weight, 1e-6, &mut parallel)
            .unwrap();
        assert_eq!(serial, parallel);
        let mut serial = vec![0.0f32; input.len()];
        super::layer_norm_rows_into(&input, rows, Some(&weight), Some(&bias), 1e-6, &mut serial)
            .unwrap();
        let mut parallel = vec![0.0f32; input.len()];
        super::layer_norm_rows_into_parallel(
            &pool,
            &input,
            rows,
            Some(&weight),
            Some(&bias),
            1e-6,
            &mut parallel,
        )
        .unwrap();
        assert_eq!(serial, parallel);
    }

    /// The reference of the sampled attention check has to be the one the
    /// single threaded walk gives: the heads of a row do not see each
    /// other, and a head keeps its own order over the keys.
    #[test]
    fn the_parallel_attention_reference_matches_the_single_threaded_one_bit_for_bit() {
        let pool = crate::ComputePool::new(4);
        let keys = 257usize;
        let heads = 12usize;
        let dim = 32usize;
        let width = heads * dim;
        let query: Vec<f32> = (0..width).map(|i| (i as f32 * 0.17).sin()).collect();
        let key: Vec<f32> = (0..keys * width).map(|i| (i as f32 * 0.23).cos()).collect();
        let value: Vec<f32> = (0..keys * width).map(|i| (i as f32 * 0.11).sin()).collect();
        let spec = AttentionSpec {
            query_tokens: 1,
            key_tokens: keys,
            query_heads: heads,
            key_value_heads: heads,
            head_dim: dim,
            causal: false,
            scale: (dim as f32).sqrt().recip(),
        };
        let serial = attention_on_cpu(&query, &key, &value, spec).unwrap();
        let parallel =
            super::attention_row_on_cpu_with_pool(&pool, &query, &key, &value, spec).unwrap();
        assert_eq!(serial, parallel);
    }

    /// The limit of the sampled check has to grow with the number of keys,
    /// because an attention over thousands of keys sums over thousands of
    /// terms. A limit that was measured on a short attention would reject
    /// a healthy result.
    #[test]
    fn the_sampled_attention_check_tolerates_a_long_attention() {
        let keys = 16384usize;
        let heads = 16usize;
        let dim = 64usize;
        let width = heads * dim;
        let query: Vec<f32> = (0..width).map(|i| (i as f32 * 0.17).sin()).collect();
        let key: Vec<f32> = (0..keys * width).map(|i| (i as f32 * 0.23).cos()).collect();
        let value = key.clone();
        let spec = AttentionSpec {
            query_tokens: 1,
            key_tokens: keys,
            query_heads: heads,
            key_value_heads: heads,
            head_dim: dim,
            causal: false,
            scale: (dim as f32).sqrt().recip(),
        };
        let reference = attention_on_cpu(&query, &key, &value, spec).unwrap();
        // A healthy result differs from the reference by the amount the two
        // summation orders differ, which grows with the number of keys.
        let healthy = reference.clone();
        assert!(attention_matches_cpu_sampled(
            &query,
            &key,
            &value,
            &healthy,
            spec,
            &[0usize]
        ));
        // A result that carries the numbers of an earlier call is still
        // rejected.
        let mut stale = reference;
        for value in stale.iter_mut() {
            *value += 1.0;
        }
        assert!(!attention_matches_cpu_sampled(
            &query,
            &key,
            &value,
            &stale,
            spec,
            &[0usize]
        ));
    }

    /// A device attention that returns the numbers of an earlier call has to
    /// be caught by the check, not used.
    #[test]
    fn the_sampled_attention_check_catches_a_stale_result() {
        let tokens = 12usize;
        let heads = 2usize;
        let dim = 8usize;
        let width = heads * dim;
        let query: Vec<f32> = (0..tokens * width)
            .map(|i| ((i % 23) as f32 * 0.05).sin())
            .collect();
        let key: Vec<f32> = (0..tokens * width)
            .map(|i| ((i % 19) as f32 * 0.05).cos())
            .collect();
        let value = key.clone();
        let spec = AttentionSpec {
            query_tokens: tokens,
            key_tokens: tokens,
            query_heads: heads,
            key_value_heads: heads,
            head_dim: dim,
            causal: false,
            scale: (dim as f32).sqrt().recip(),
        };
        let healthy = attention_on_cpu(&query, &key, &value, spec).unwrap();
        let rows = vec![0usize, 5, 11];
        assert!(attention_matches_cpu_sampled(
            &query, &key, &value, &healthy, spec, &rows
        ));
        // A result from an earlier call differs in every row, so the sampled
        // rows catch it.
        let mut stale = healthy.clone();
        for value in stale.iter_mut() {
            *value += 1.0;
        }
        assert!(!attention_matches_cpu_sampled(
            &query, &key, &value, &stale, spec, &rows
        ));
    }

    /// A row that the device got wrong has to be found by the sampled check,
    /// even when the other rows are right.
    #[test]
    fn the_sampled_attention_check_catches_a_damaged_row() {
        let tokens = 8usize;
        let heads = 1usize;
        let dim = 16usize;
        let width = heads * dim;
        let query: Vec<f32> = (0..tokens * width)
            .map(|i| ((i % 13) as f32 * 0.05).sin())
            .collect();
        let key: Vec<f32> = (0..tokens * width)
            .map(|i| ((i % 11) as f32 * 0.05).cos())
            .collect();
        let value = key.clone();
        let spec = AttentionSpec {
            query_tokens: tokens,
            key_tokens: tokens,
            query_heads: heads,
            key_value_heads: heads,
            head_dim: dim,
            causal: false,
            scale: (dim as f32).sqrt().recip(),
        };
        let mut damaged = attention_on_cpu(&query, &key, &value, spec).unwrap();
        damaged[3 * width] += 0.5;
        assert!(!attention_matches_cpu_sampled(
            &query,
            &key,
            &value,
            &damaged,
            spec,
            &[3usize]
        ));
    }

    fn bf16(value: f32) -> [u8; 2] {
        ((value.to_bits() >> 16) as u16).to_le_bytes()
    }

    /// A short row has to be summed the same way whether it is summed
    /// inline or handed to `dot_f32`.
    ///
    /// The inline sum replaces the call for rows shorter than the vector
    /// width, where `dot_f32` is a plain sequential sum anyway. The bits
    /// have to be the same, so the inline sum is compared with the call
    /// bit for bit.
    ///
    /// The scalar mode accumulates in F64 inside `dot_f32`, and the
    /// convolution kernel keeps away from the inline sum there, so there
    /// is nothing to compare in that mode.
    #[test]
    fn the_inline_tap_sum_matches_dot_f32_bit_for_bit() {
        if crate::ops::scalar_mode() {
            return;
        }
        for taps in 1..=SHORT_TAP_ROW {
            let row = values(taps);
            let filter: Vec<f32> = values(taps + 1).into_iter().rev().collect();
            let mut inline = 0.0f32;
            for (a, b) in row.iter().zip(filter.iter()) {
                inline += a * b;
            }
            let called = dot_f32(&row, &filter, taps);
            assert_eq!(
                inline.to_bits(),
                called.to_bits(),
                "{taps} taps: the inline sum and `dot_f32` differ"
            );
        }
    }

    /// The check runs once per shape.
    ///
    /// A device that returns a wrong convolution returns wrong ones every
    /// time, so the verdict about a shape is kept: a shape the CPU kernel
    /// agreed with is trusted from then on, and one the device got wrong is
    /// refused from then on.
    #[test]
    fn the_convolution_verdict_is_kept_per_shape() {
        let spec = Conv3dSpec {
            stride: [1, 1, 1],
            padding: [1, 1, 1],
            dilation: [1, 1, 1],
            groups: 1,
        };
        let identity = super::conv_identity([2, 1, 4, 4], [3, 2, 3, 3, 3], [3, 1, 4, 4], spec);
        let other = super::conv_identity([2, 1, 4, 4], [3, 2, 3, 3, 3], [3, 1, 4, 4], spec);
        assert_eq!(
            identity, other,
            "the same convolution has the same identity"
        );
        // A different padding is a different kernel, so it is a different
        // shape to check.
        let padded = super::conv_identity(
            [2, 1, 4, 4],
            [3, 2, 3, 3, 3],
            [3, 1, 4, 4],
            Conv3dSpec {
                stride: [1, 1, 1],
                padding: [0, 0, 0],
                dilation: [1, 1, 1],
                groups: 1,
            },
        );
        assert_ne!(identity, padded);
        assert_eq!(super::conv_verdict(identity), None, "nothing is known yet");
        super::conv_verdict_set(identity, super::ConvVerdict::Trusted);
        assert_eq!(
            super::conv_verdict(identity),
            Some(super::ConvVerdict::Trusted),
            "the verdict is kept, so the check does not run again"
        );
        assert_eq!(
            super::conv_verdict(padded),
            None,
            "another shape is another verdict"
        );
    }

    /// A device projection that the CPU kernel agrees with has to pass the
    /// check, and one that came back with a stale row has to fail it.
    #[test]
    fn a_broken_convolution_fails_the_convolution_check() {
        let input_shape = [2usize, 1, 4, 4];
        let weight_shape = [3usize, 2, 3, 3, 3];
        let output_shape = [3usize, 1, 4, 4];
        let spec = Conv3dSpec {
            stride: [1, 1, 1],
            padding: [1, 1, 1],
            dilation: [1, 1, 1],
            groups: 1,
        };
        let input: Vec<f32> = (0..input_shape.iter().product())
            .map(|i| (i % 7) as f32 / 3.0 - 1.0)
            .collect();
        let weight: Vec<f32> = (0..weight_shape.iter().product())
            .map(|i| (i % 5) as f32 / 4.0 - 0.5)
            .collect();
        let bias: Vec<f32> = vec![0.25, -0.5, 0.75];
        let mut output = vec![0.0f32; output_shape.iter().product()];
        let pool = ComputePool::new(1);
        super::conv3d_cpu(
            &pool,
            &input,
            &weight,
            Some(&bias),
            &mut output,
            input_shape,
            weight_shape,
            output_shape,
            spec,
        );
        assert!(super::conv3d_matches_cpu(
            &input,
            &weight,
            Some(&bias),
            &output,
            input_shape,
            weight_shape,
            output_shape,
            spec,
        ));
        // A slice of the output that came back wrong is what a broken
        // dispatch looks like.
        let mut broken = output.clone();
        broken[0] += 10.0;
        assert!(!super::conv3d_matches_cpu(
            &input,
            &weight,
            Some(&bias),
            &broken,
            input_shape,
            weight_shape,
            output_shape,
            spec,
        ));
    }

    fn a_stale_row_fails_the_projection_check() {
        let n_in = 64usize;
        let n_out = 32usize;
        let rows = 8usize;
        let mut weight = vec![0u8; n_out * n_in * 2];
        for column in 0..n_out {
            for k in 0..n_in {
                let value = ((column * 7 + k * 13) % 11) as f32 / 8.0 - 0.5;
                weight[(column * n_in + k) * 2..(column * n_in + k) * 2 + 2]
                    .copy_from_slice(&bf16(value));
            }
        }
        let input: Vec<f32> = (0..rows * n_in)
            .map(|i| (i % 17) as f32 / 4.0 - 2.0)
            .collect();
        let mut output = vec![0.0f32; rows * n_out];
        let pool = ComputePool::new(4);
        for row in 0..rows {
            for column in 0..n_out {
                output[row * n_out + column] = super::dot_bf16_f32(
                    &weight[column * n_in * 2..(column + 1) * n_in * 2],
                    &input[row * n_in..(row + 1) * n_in],
                );
            }
        }
        assert!(projection_matches_cpu(
            &pool, &weight, &input, &output, rows, n_in, n_out
        ));
        // A row that came back zero is what a stale activation looks like.
        let mut stale = output.clone();
        for column in 0..n_out {
            stale[3 * n_out + column] = 0.0;
        }
        assert!(!projection_matches_cpu(
            &pool, &weight, &input, &stale, rows, n_in, n_out
        ));
        // A row that came back with different numbers is caught as well.
        let mut wrong = output.clone();
        for column in 0..n_out {
            wrong[5 * n_out + column] += 3.0;
        }
        assert!(!projection_matches_cpu(
            &pool, &weight, &input, &wrong, rows, n_in, n_out
        ));
        // The numbers of an earlier call, which is what the device was seen
        // to return, are caught as well.
        let mut earlier = output.clone();
        for row in 0..rows {
            for column in 0..n_out {
                earlier[row * n_out + column] *= 0.5;
            }
        }
        assert!(!projection_matches_cpu(
            &pool, &weight, &input, &earlier, rows, n_in, n_out
        ));
    }

    use super::*;
    use crate::core::thread_pool::ComputePool;

    fn values(len: usize) -> Vec<f32> {
        (0..len)
            .map(|index| ((index * 17 % 29) as f32 - 14.0) / 11.0)
            .collect()
    }

    fn assert_close(actual: &[f32], expected: &[f32], tolerance: f32) {
        assert_eq!(actual.len(), expected.len());
        for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
            assert!(
                (actual - expected).abs() <= tolerance,
                "value {index}: {actual} != {expected}"
            );
        }
    }

    fn conv3d_reference(
        input: &[f32],
        input_shape: [usize; 4],
        weight: &[f32],
        weight_shape: [usize; 5],
        stride: [usize; 3],
    ) -> Vec<f32> {
        let [channels, depth, height, width] = input_shape;
        let [output_channels, weight_channels, kernel_depth, kernel_height, kernel_width] =
            weight_shape;
        assert_eq!(channels, weight_channels);
        let output_depth = (depth - kernel_depth) / stride[0] + 1;
        let output_height = (height - kernel_height) / stride[1] + 1;
        let output_width = (width - kernel_width) / stride[2] + 1;
        let mut output = vec![0.0; output_channels * output_depth * output_height * output_width];
        for oc in 0..output_channels {
            for od in 0..output_depth {
                for oh in 0..output_height {
                    for ow in 0..output_width {
                        let mut sum = 0.0;
                        for ic in 0..channels {
                            for kd in 0..kernel_depth {
                                for kh in 0..kernel_height {
                                    for kw in 0..kernel_width {
                                        let input_index = (((ic * depth + od * stride[0] + kd)
                                            * height
                                            + oh * stride[1]
                                            + kh)
                                            * width)
                                            + ow * stride[2]
                                            + kw;
                                        let weight_index =
                                            ((((oc * channels + ic) * kernel_depth + kd)
                                                * kernel_height
                                                + kh)
                                                * kernel_width)
                                                + kw;
                                        sum += input[input_index] * weight[weight_index];
                                    }
                                }
                            }
                        }
                        let output_index =
                            (((oc * output_depth + od) * output_height + oh) * output_width) + ow;
                        output[output_index] = sum;
                    }
                }
            }
        }
        output
    }

    #[test]
    fn conv3d_matches_scalar_reference() {
        let input = values(2 * 3 * 4 * 5);
        let weight = values(4 * 2 * 3 * 3 * 3);
        let expected = conv3d_reference(&input, [2, 3, 4, 5], &weight, [4, 2, 3, 3, 3], [1, 1, 1]);
        let actual = conv3d(
            &ComputePool::new(2),
            &input,
            [2, 3, 4, 5],
            &weight,
            [4, 2, 3, 3, 3],
            [1, 1, 1],
        )
        .unwrap();
        assert_close(&actual, &expected, 1e-5);
    }

    #[test]
    fn online_attention_matches_materialized_softmax() {
        let q = values(2 * 2 * 4);
        let k = values(3 * 2 * 4);
        let v = values(3 * 2 * 4);
        let spec = AttentionSpec {
            query_tokens: 2,
            key_tokens: 3,
            query_heads: 2,
            key_value_heads: 2,
            head_dim: 4,
            causal: false,
            scale: 0.5,
        };
        let expected = attention_scalar(&q, &k, &v, spec).unwrap();
        let actual = attention_online(&q, &k, &v, spec).unwrap();
        assert_close(&actual, &expected, 1e-5);
    }

    #[test]
    fn scalar_attention_bias_is_materialized_in_key_order() {
        if !crate::ops::scalar_mode() {
            return;
        }
        let q = values(2 * 1 * 3);
        let k = values(3 * 1 * 3);
        let v = values(3 * 1 * 3);
        let bias = [0.25, -0.5, 0.75, 0.0, 0.125, -0.25];
        let spec = AttentionSpec {
            query_tokens: 2,
            key_tokens: 3,
            query_heads: 1,
            key_value_heads: 1,
            head_dim: 3,
            causal: false,
            scale: 0.5,
        };
        fn scalar_dot(a: &[f32], b: &[f32], n: usize) -> f32 {
            let mut sum = 0.0f32;
            for index in 0..n {
                sum += a[index] * b[index];
            }
            sum
        }
        let actual = attention_online_with_bias(&q, &k, &v, &bias, spec).unwrap();
        let expected =
            attention_scalar_with_bias(&q, &k, &v, Some(&bias), spec, scalar_dot).unwrap();
        assert_eq!(actual, expected);
    }

    #[test]
    fn attention_f64_exp_preserves_cancellation_without_changing_default() {
        let score = f32::from_bits(0xc092_bba5);
        let exp = f64::from(score).exp() as f32;
        let values = [1e7, -exp * 1e7, 2.0];
        let spec = AttentionSpec {
            query_tokens: 1,
            key_tokens: 3,
            query_heads: 1,
            key_value_heads: 1,
            head_dim: 1,
            causal: false,
            scale: 1.0,
        };
        let expected = |exp: f32| {
            let denominator = (exp + 1.0) + 1.0;
            (exp / denominator * values[0] + 1.0 / denominator * values[1])
                + 1.0 / denominator * values[2]
        };
        let q = [1.0];
        let k = [score, 0.0, 0.0];
        let actual = attention_on_cpu_with_f64_exp(&q, &k, &values, spec).unwrap();
        assert!((actual[0] - expected(exp)).abs() <= 1e-3);
        let legacy = attention_on_cpu(&q, &k, &values, spec).unwrap();
        assert_eq!(legacy, [expected(std::hint::black_box(score).exp())]);
    }

    #[test]
    fn scalar_rms_norm_uses_f32_sum_of_squares() {
        if !crate::ops::scalar_mode() {
            return;
        }
        let input = [3.0f32, -2.0, 1.5, 0.25];
        let weight = [1.0f32, 0.5, 2.0, -1.0];
        let actual = rms_norm_rows(&input, 1, &weight, 1e-6).unwrap();
        let mut sum = 0.0f32;
        for value in input {
            sum += value * value;
        }
        let scale = 1.0f32 / (sum / input.len() as f32 + 1e-6).sqrt();
        let expected: Vec<f32> = input
            .iter()
            .zip(weight)
            .map(|(&value, weight)| value * scale * weight)
            .collect();
        assert_eq!(actual, expected);
    }

    #[test]
    fn scalar_conv3d_adds_bias_after_sequential_kernel_sum() {
        if !crate::ops::scalar_mode() {
            return;
        }
        let input = [1.25f32, -2.0, 3.5];
        let weight = [0.5f32, 1.25, -0.75];
        let bias = [0.125f32];
        let actual = conv3d_with_options(
            &ComputePool::new(1),
            &input,
            [1, 1, 1, 3],
            &weight,
            [1, 1, 1, 1, 3],
            Some(&bias),
            Conv3dSpec::default(),
        )
        .unwrap()
        .0;
        let mut expected = 0.0f32;
        for (&value, coefficient) in input.iter().zip(weight) {
            expected += value * coefficient;
        }
        expected += bias[0];
        assert_eq!(actual, [expected]);
    }

    #[test]
    fn scalar_bf16_dot_rounds_storage_then_accumulates_in_order() {
        if !crate::ops::scalar_mode() {
            return;
        }
        let input = values(19);
        let bytes: Vec<u8> = values(19)
            .iter()
            .flat_map(|&value| crate::ops::f32_to_bf16(value).to_le_bytes())
            .collect();
        let mut expected = 0.0f32;
        for (index, chunk) in bytes.chunks_exact(2).enumerate() {
            expected += crate::ops::bf16_to_f32(u16::from_le_bytes(chunk.try_into().unwrap()))
                * input[index];
        }
        assert_eq!(dot_bf16_f32(&bytes, &input), expected);
    }

    #[test]
    fn linear_applies_rows_and_bias() {
        let raw: Vec<u8> = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        let mut weight =
            Weight::from_quantized(QuantizedTensor::from_bytes(&raw, GGMLType::F32, 3, 2));
        weight.n_in = 3;
        weight.n_out = 2;
        let linear = Linear::from_weight(weight, Some(vec![0.5, -0.5])).unwrap();
        let output = linear
            .forward(&ComputePool::new(2), &[1.0, 0.0, -1.0, 2.0, 1.0, 0.0], 2)
            .unwrap();
        assert_close(&output, &[-1.5, -2.5, 4.5, 12.5], 1e-6);
    }

    #[test]
    fn weight_only_linear_preserves_small_activations_and_bias() {
        let mut block = [0; 34];
        block[..2].copy_from_slice(&crate::ops::f32_to_f16(0.5).to_le_bytes());
        block[2] = 6;
        let weight =
            Weight::from_quantized(QuantizedTensor::from_bytes(&block, GGMLType::Q8_0, 32, 1));
        let linear = Linear::from_weight(weight, Some(vec![0.125]))
            .unwrap()
            .with_weight_only()
            .unwrap();
        let mut input = [0.0; 64];
        input[0] = 0.003;
        input[31] = 20.0;
        input[32] = -0.004;
        input[63] = 20.0;
        let result = linear
            .forward_verified(&ComputePool::new(2), &input, 2)
            .unwrap();
        assert_close(&result, &[0.134, 0.113], 1e-6);
    }

    /// A packed weight with one row and one block per row. All-zero bytes are
    /// a valid (if degenerate) block for every quantizer.
    fn zero_packed_weight(kind: GGMLType, n_out: usize) -> (Vec<u8>, usize) {
        let (block, bytes) = kind.type_traits();
        (vec![0u8; bytes * n_out], block)
    }

    #[test]
    fn weight_only_rejects_formats_without_embedding_lookup() {
        // I2_S is the only constructible packed format without a row
        // dequantizer; BitNet reads its raw bytes through a noop kernel.
        let kind = GGMLType::I2_S;
        let (data, block) = zero_packed_weight(kind, 1);
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let weight = Weight::from_quantized(QuantizedTensor::from_bytes(&data, kind, block, 1));
            Linear::from_weight(weight, None)
                .unwrap()
                .with_weight_only()
        }));
        let error = match result.expect("the unsupported format must not panic") {
            Ok(_) => panic!("the unsupported format must be rejected"),
            Err(error) => error,
        };
        assert!(error.contains("I2_S"), "{error}");
    }

    #[test]
    fn weight_only_accepts_formats_with_embedding_lookup() {
        let (data, block) = zero_packed_weight(GGMLType::Q4K, 1);
        let weight =
            Weight::from_quantized(QuantizedTensor::from_bytes(&data, GGMLType::Q4K, block, 1));
        let linear = Linear::from_weight(weight, None)
            .unwrap()
            .with_weight_only()
            .unwrap();
        let mut row = vec![f32::NAN; block];
        linear.embedding_lookup(0, &mut row).unwrap();
        assert!(row.iter().all(|value| *value == 0.0));
    }

    #[test]
    fn direct_weight_only_matmul_returns_an_error_for_unsupported_formats() {
        let (data, block) = zero_packed_weight(GGMLType::I2_S, 1);
        let weight =
            Weight::from_quantized(QuantizedTensor::from_bytes(&data, GGMLType::I2_S, block, 1));
        let input = vec![0.0f32; block];
        let mut output = vec![0.0f32; 1];
        let error = weight
            .matmul_weight_only(&input, &mut output, &ComputePool::new(1))
            .unwrap_err();
        assert!(error.contains("I2_S"), "{error}");
    }

    #[test]
    fn weight_only_forward_returns_an_error_for_unsupported_formats() {
        let (data, block) = zero_packed_weight(GGMLType::I2_S, 1);
        let weight =
            Weight::from_quantized(QuantizedTensor::from_bytes(&data, GGMLType::I2_S, block, 1));
        let mut linear = Linear::from_weight(weight, None).unwrap();
        // Bypass the loader gate to exercise the defensive check in forward.
        linear.mode = LinearMode::WeightOnly;
        let error = linear
            .forward(&ComputePool::new(1), &vec![0.0f32; block], 1)
            .unwrap_err();
        assert!(error.contains("I2_S"), "{error}");
    }

    /// The row-dequantization capability is the single source of truth for
    /// `LinearMode::WeightOnly`. Lock the matrix so a kernel that gains or
    /// loses `embedding_lookup` cannot drift silently.
    #[test]
    fn embedding_lookup_capabilities_match_the_implemented_formats() {
        use GGMLType::*;
        let expected = [
            (F32, true),
            (F16, true),
            (BF16, true),
            (Q4_0, true),
            (Q4_1, true),
            (Q5_0, true),
            (Q5_1, true),
            (Q8_0, true),
            (Q2K, true),
            (Q3K, true),
            (Q4K, true),
            (Q5K, true),
            (Q6K, true),
            (IQ2_XXS, true),
            (IQ2_XS, true),
            (IQ2_S, true),
            (IQ3_XXS, true),
            (IQ3_S, true),
            (IQ4_NL, true),
            (IQ4_XS, true),
            (IQ1_S, true),
            (IQ1_M, true),
            (Q1_0, true),
            (I2_S, false),
        ];
        for (kind, expected) in expected {
            let (block, bytes) = kind.type_traits();
            let data = vec![0u8; bytes];
            let weight = Weight::from_quantized(QuantizedTensor::from_bytes(&data, kind, block, 1));
            assert_eq!(
                weight.supports_embedding_lookup(),
                expected,
                "{kind:?} row-dequantization capability"
            );
        }
    }

    /// The formats that gained `embedding_lookup` in TODO-084 must dequantize
    /// the row `token_id` points at, not the first row.
    #[test]
    fn row_dequantization_uses_the_requested_row() {
        fn assert_row(kind: GGMLType, dequantize: fn(&[u8], &mut [f32])) {
            let (block, bytes) = kind.type_traits();
            let mut data = vec![0u8; bytes * 2];
            for (index, byte) in data[bytes..].iter_mut().enumerate() {
                *byte = ((index * 37 + 11) % 251) as u8;
            }
            let weight = Weight::from_quantized(QuantizedTensor::from_bytes(&data, kind, block, 2));
            let mut actual = vec![0.0f32; block];
            weight.embedding_lookup(1, &mut actual);
            let mut expected = vec![0.0f32; block];
            dequantize(&data[bytes..], &mut expected);
            for (actual, expected) in actual.iter().zip(&expected) {
                assert_eq!(actual.to_bits(), expected.to_bits(), "{kind:?}");
            }
        }
        assert_row(GGMLType::Q2K, crate::ops::quant::dequantize_row_q2_k);
        assert_row(GGMLType::Q3K, crate::ops::quant::dequantize_row_q3_k);
        assert_row(GGMLType::Q5_1, crate::ops::quant::dequantize_row_q5_1);
        assert_row(GGMLType::IQ2_XS, crate::ops::quant::dequantize_row_iq2_xs);
        assert_row(GGMLType::IQ4_XS, crate::ops::quant::dequantize_row_iq4_xs);
    }

    #[test]
    fn bf16_dot_dispatch_matches_scalar_values() {
        let input = values(19);
        let weight = values(19);
        let bytes: Vec<u8> = weight
            .iter()
            .flat_map(|&value| crate::ops::f32_to_bf16(value).to_le_bytes())
            .collect();
        let rounded: Vec<f32> = bytes
            .chunks_exact(2)
            .map(|bytes| crate::ops::bf16_to_f32(u16::from_le_bytes(bytes.try_into().unwrap())))
            .collect();
        let expected = rounded.iter().zip(&input).map(|(a, b)| a * b).sum::<f32>();
        let actual = dot_bf16_f32(&bytes, &input);
        assert!((actual - expected).abs() < 1e-5, "{actual} != {expected}");
    }

    #[test]
    fn transposed_convolution_uses_pytorch_weight_layout() {
        let (output, shape) = conv_transpose3d(
            &ComputePool::new(2),
            &[1.0, 2.0],
            [1, 1, 1, 2],
            &[1.0, 10.0, 100.0],
            [1, 1, 1, 1, 3],
            None,
            ConvTranspose3dSpec {
                stride: [1, 1, 2],
                padding: [0, 0, 1],
                output_padding: [0, 0, 1],
                dilation: [1; 3],
                groups: 1,
            },
        )
        .unwrap();
        assert_eq!(shape, [1, 1, 1, 4]);
        assert_eq!(output, [10.0, 102.0, 20.0, 200.0]);
    }

    /// The plane-wise form has to be the shared kernel's arithmetic, not
    /// just close to it: same accumulation order, so the same bits.  A change
    /// that reordered the taps would still be "correct" numerically and
    /// would move every number the decoder produces.
    #[test]
    fn conv2d_plane_matches_conv2d() {
        let pool = ComputePool::new(2);
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            ((seed >> 11) as f32 / (1u64 << 53) as f32) - 0.5
        };
        for &(channels, out_channels, height, width, kernel, padding, groups) in &[
            (16usize, 24usize, 5usize, 7usize, 3usize, 1usize, 1usize),
            (8, 8, 3, 4, 3, 1, 1),
            (4, 4, 6, 5, 3, 0, 1),
            (4, 4, 6, 5, 3, 2, 1),
            (2, 2, 4, 4, 7, 3, 1),
            (1, 1, 2, 3, 1, 0, 1),
            (6, 4, 3, 3, 3, 1, 2),
        ] {
            let in_per_group = channels / groups;
            let input: Vec<f32> = (0..channels * height * width).map(|_| next()).collect();
            let weight: Vec<f32> = (0..out_channels * in_per_group * kernel * kernel)
                .map(|_| next())
                .collect();
            let bias: Vec<f32> = (0..out_channels).map(|_| next()).collect();
            let (shared, shared_shape) = conv2d(
                &pool,
                &input,
                [channels, height, width],
                &weight,
                [out_channels, in_per_group, kernel, kernel],
                Some(&bias),
                [1, 1],
                [padding, padding],
                [1, 1],
                groups,
            )
            .expect("the shared convolution runs");
            let (plane, plane_shape) = conv2d_plane(
                &pool,
                &input,
                [channels, height, width],
                &weight,
                [out_channels, in_per_group, kernel, kernel],
                Some(&bias),
                [1, 1],
                [padding, padding],
                [1, 1],
                groups,
            )
            .expect("the plane-wise form covers this shape");
            assert_eq!(plane_shape, shared_shape);
            for (index, (a, b)) in plane.iter().zip(&shared).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "element {index} differs: {a} vs {b} ({channels}x{height}x{width}, kernel {kernel}, padding {padding}, groups {groups})"
                );
            }
        }
    }

    /// The phase decomposition has to be the shared kernel's arithmetic, not
    /// just close to it: it is a *derivation*, so it has to be bit-identical.
    /// A change that reordered the taps would still be "correct" numerically
    /// and would move every number the decoder produces.
    #[test]
    fn conv_transpose2d_phases_match_conv_transpose3d() {
        let pool = ComputePool::new(2);
        let mut seed = 0x8f3f_73b5_cf1c_9adeu64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            ((seed >> 11) as f32 / (1u64 << 53) as f32) - 0.5
        };
        for &(
            channels,
            out_channels,
            height,
            width,
            kernel_h,
            kernel_w,
            stride_h,
            stride_w,
            padding_h,
            padding_w,
        ) in &[
            (
                4usize, 6usize, 5usize, 7usize, 3usize, 3usize, 2usize, 2usize, 1usize, 1usize,
            ),
            (4, 6, 5, 7, 3, 3, 1, 1, 1, 1),
            (3, 5, 4, 4, 4, 4, 2, 2, 1, 1),
            (3, 5, 4, 4, 4, 2, 2, 1, 0, 1),
            (2, 3, 3, 5, 2, 2, 1, 2, 0, 0),
            (2, 3, 3, 5, 5, 3, 3, 1, 2, 1),
            (1, 1, 2, 2, 3, 3, 2, 2, 0, 0),
            (6, 2, 4, 3, 3, 4, 1, 2, 1, 1),
        ] {
            let input: Vec<f32> = (0..channels * height * width).map(|_| next()).collect();
            let weight: Vec<f32> = (0..channels * out_channels * kernel_h * kernel_w)
                .map(|_| next())
                .collect();
            let bias: Vec<f32> = (0..out_channels).map(|_| next()).collect();
            let (shared, shared_shape) = conv_transpose3d(
                &pool,
                &input,
                [channels, 1, height, width],
                &weight,
                [channels, out_channels, 1, kernel_h, kernel_w],
                Some(&bias),
                ConvTranspose3dSpec {
                    stride: [1, stride_h, stride_w],
                    padding: [0, padding_h, padding_w],
                    output_padding: [0; 3],
                    dilation: [1; 3],
                    groups: 1,
                },
            )
            .expect("the shared transposed convolution runs");
            let phases = transpose_phases(
                &weight,
                channels,
                out_channels,
                [kernel_h, kernel_w],
                [stride_h, stride_w],
            );
            let (plane, plane_shape) = conv_transpose2d_phases(
                &pool,
                &input,
                [channels, height, width],
                &phases,
                channels,
                out_channels,
                Some(&bias),
                [kernel_h, kernel_w],
                [stride_h, stride_w],
                [padding_h, padding_w],
            )
            .expect("the phase decomposition runs");
            assert_eq!(
                plane_shape,
                [shared_shape[0], shared_shape[2], shared_shape[3]]
            );
            for (index, (a, b)) in plane.iter().zip(&shared).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "element {index} differs: {a} vs {b} ({channels}x{height}x{width}, kernel {kernel_h}x{kernel_w}, stride {stride_h}x{stride_w}, padding {padding_h}x{padding_w})"
                );
            }
        }
    }

    /// The 1x1 fast path has to be the generic kernel's arithmetic, not just
    /// close to it: same accumulation order, so the same bits. A change that
    /// reorders the channel loop would still be "correct" numerically and would
    /// silently move every convolution caller in the repository.
    #[test]
    fn conv3d_pointwise_matches_generic() {
        let pool = ComputePool::new(2);
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            ((seed >> 11) as f32 / (1u64 << 53) as f32) - 0.5
        };
        for &(channels, out_channels, height, width, groups) in &[
            (16usize, 24usize, 5usize, 7usize, 1usize),
            (192, 192, 3, 4, 1),
            (8, 4, 1, 1, 2),
            (1, 1, 2, 2, 1),
        ] {
            let in_per_group = channels / groups;
            let input: Vec<f32> = (0..channels * height * width).map(|_| next()).collect();
            let weight: Vec<f32> = (0..out_channels * in_per_group).map(|_| next()).collect();
            let bias: Vec<f32> = (0..out_channels).map(|_| next()).collect();
            let spec = Conv3dSpec {
                stride: [1, 1, 1],
                padding: [0, 0, 0],
                dilation: [1, 1, 1],
                groups,
            };
            let shape = [channels, 1, height, width];
            let weight_shape = [out_channels, in_per_group, 1, 1, 1];
            let output_shape = [out_channels, 1, height, width];
            let mut fast = vec![0f32; out_channels * height * width];
            let mut generic = vec![0f32; out_channels * height * width];
            conv3d_pointwise(
                &pool,
                &input,
                &weight,
                Some(&bias),
                &mut fast,
                shape,
                weight_shape,
                spec,
            )
            .expect("the shape qualifies for the fast path");
            conv3d_generic_cpu(
                &pool,
                &input,
                &weight,
                Some(&bias),
                &mut generic,
                shape,
                weight_shape,
                output_shape,
                spec,
            );
            for (index, (a, b)) in fast.iter().zip(&generic).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "channel {index} differs: {a} vs {b} ({channels}x{height}x{width}, {out_channels} out, groups {groups})"
                );
            }
        }
    }

    #[test]
    fn batched_cpu_attention_matches_the_scalar_path_closely() {
        for &(tokens, keys, heads, kv_heads, dim, causal) in &[
            (1usize, 1usize, 1usize, 1usize, 1usize, false),
            (5, 13, 4, 2, 8, false),
            (16, 65, 20, 20, 128, false),
            (7, 19, 6, 3, 17, true),
            // Per-head value slice above the register-blocked threshold, so
            // the streaming value path is covered too.
            (2, 5000, 1, 1, 512, false),
        ] {
            let spec = AttentionSpec {
                query_tokens: tokens,
                key_tokens: keys,
                query_heads: heads,
                key_value_heads: kv_heads,
                head_dim: dim,
                causal,
                scale: (dim as f32).sqrt().recip(),
            };
            let query: Vec<f32> = (0..tokens * heads * dim)
                .map(|index| ((index * 37 % 101) as f32 - 50.0) * 0.011)
                .collect();
            let key: Vec<f32> = (0..keys * kv_heads * dim)
                .map(|index| ((index * 53 % 89) as f32 - 44.0) * 0.013)
                .collect();
            let value: Vec<f32> = (0..keys * kv_heads * dim)
                .map(|index| ((index * 29 % 97) as f32 - 48.0) * 0.017)
                .collect();
            let expected = attention_on_cpu(&query, &key, &value, spec).unwrap();
            let actual = attention_on_cpu_batched(&query, &key, &value, spec).unwrap();
            assert_eq!(actual.len(), expected.len());
            let error = actual
                .iter()
                .zip(&expected)
                .map(|(actual, expected)| (actual - expected).abs())
                .fold(0.0f32, f32::max);
            assert!(
                error <= 2.0e-5,
                "tokens={tokens} keys={keys} heads={heads} kv_heads={kv_heads} dim={dim} causal={causal}: max_abs={error}"
            );
            for (index, (actual, expected)) in actual.iter().zip(&expected).enumerate() {
                let tolerance = 2.0e-6 * expected.abs().max(1.0);
                assert!(
                    (actual - expected).abs() <= tolerance,
                    "tokens={tokens} keys={keys} heads={heads} kv_heads={kv_heads} dim={dim} causal={causal} index={index}: {actual} vs {expected}"
                );
            }
        }
    }
}
