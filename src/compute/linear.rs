//! Validated, model-borrowed linear execution with shared CPU activation preparation.
use super::{ComputeError, ComputePolicy, UsedBackend};
use crate::core::thread_pool::ComputePool;
use crate::ops::kernel::{PreparedRows, Weight};
#[cfg(feature = "vulkan")]
use crate::vulkan::ops::GpuMatmulMode;
use std::sync::{
    atomic::{AtomicU64, Ordering},
    Arc,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum LinearMode {
    Prepared,
    /// Decode stored weights while keeping the incoming activations in F32.
    WeightOnly,
    Forward,
    F16Strict,
    /// Preserve strict F16 activation rounding on CPU, with F32 activations on Vulkan.
    F16StrictDeviceWeightOnly,
}

#[derive(Clone, Copy)]
pub(crate) struct LinearBinding<'model, 'weights> {
    pub weight: &'model Weight<'weights>,
    pub mode: LinearMode,
}

impl<'model, 'weights> LinearBinding<'model, 'weights> {
    pub(crate) fn forward_projection(weight: &'model Weight<'weights>) -> Self {
        let mode = if weight.ggml_type == crate::GGMLType::F16 {
            LinearMode::WeightOnly
        } else {
            LinearMode::Prepared
        };
        Self { weight, mode }
    }

    /// Device graphs use the same prepared or weight-only kernel as an
    /// ordinary projection, independent of the number of rows in a tile.
    #[cfg(feature = "vulkan")]
    pub(crate) fn graph_spec(self) -> Result<crate::vulkan::ops::GpuMatmulSpec, ComputeError> {
        // The graph path has no opt-in channel: it only carries the float
        // weights the device graph supports.
        gpu_compatible(self, false)?;
        gpu_spec(self, GpuMatmulMode::Prepared)
    }

    /// Keep the strict F16 activation rounding on the host while the device
    /// consumes the same projection with F32 activations.
    pub(crate) fn forward_preserving_f16(weight: &'model Weight<'weights>) -> Self {
        let mode = if weight.kernel.supports_f16_strict() {
            LinearMode::F16StrictDeviceWeightOnly
        } else {
            LinearMode::Forward
        };
        Self { weight, mode }
    }

    pub(crate) fn weight_only(weight: &'model Weight<'weights>) -> Self {
        let mode = if weight.ggml_type.type_traits().0 > 1 {
            LinearMode::WeightOnly
        } else {
            LinearMode::Prepared
        };
        Self { weight, mode }
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct LinearId {
    owner: u64,
    slot: usize,
}

pub(crate) struct LinearExecutor<'model, 'weights> {
    bindings: Vec<LinearBinding<'model, 'weights>>,
    owner: u64,
    policy: ComputePolicy,
    max_rows: usize,
    pool: Arc<ComputePool>,
    prepared: PreparedRows,
    tiled_weight_only: bool,
    /// Run prepared Q1_0, Q2_K, Q3_K and IQ projections on the device.
    #[cfg(feature = "vulkan")]
    prepared_lowbit_device: bool,
    #[cfg(feature = "vulkan")]
    runtime: Option<crate::vulkan::ops::BatchedLinearRuntime>,
    #[cfg(feature = "vulkan")]
    bf16_mode: GpuMatmulMode,
    /// Cross-check a device projection against the CPU kernel before the
    /// caller uses it. Some devices hand back the numbers of an earlier call
    /// (TODO-044), and the host-driven group path has no per-projection
    /// repair of its own.
    #[cfg(feature = "vulkan")]
    device_check: bool,
}

impl<'model, 'weights> LinearExecutor<'model, 'weights> {
    /// Opt in to device execution for prepared Q1_0, Q2_K, Q3_K and IQ
    /// projections. The device decodes the packed row itself; the CPU
    /// contract is the same prepared Q8_K dot the row shaders transcribe
    /// (`src/vulkan/kquant_parity.rs`), and the device path is checked by
    /// `linear_executor_dispatches_prepared_lowbit_weights`.
    pub(crate) fn new_with_prepared_lowbit_device(
        policy: ComputePolicy,
        bindings: Vec<LinearBinding<'model, 'weights>>,
        max_rows: usize,
        pool: Arc<ComputePool>,
    ) -> Result<Self, ComputeError> {
        Self::new_inner(policy, bindings, max_rows, pool, true)
    }

    pub(crate) fn enable_blockwise_k(&mut self) {
        self.prepared.blockwise_k = true;
        #[cfg(feature = "vulkan")]
        if let Some(runtime) = self.runtime.as_mut() {
            runtime.enable_blockwise_k();
        }
    }

    pub(crate) fn policy(&self) -> ComputePolicy {
        self.policy
    }

    pub(crate) fn max_rows(&self) -> usize {
        self.max_rows
    }

    /// The pool the executor's threads come from.
    pub(crate) fn pool(&self) -> &ComputePool {
        &self.pool
    }

    pub(crate) fn uses_vulkan(&self) -> bool {
        #[cfg(feature = "vulkan")]
        {
            self.runtime.is_some()
        }
        #[cfg(not(feature = "vulkan"))]
        {
            false
        }
    }

    /// Access the Vulkan context, if running on GPU.
    #[cfg(feature = "vulkan")]
    pub(crate) fn vulkan_context(&self) -> Option<&'static crate::vulkan::VulkanContext> {
        self.runtime.as_ref().map(|r| r.ops_context().unwrap())
    }

    pub(crate) fn new(
        policy: ComputePolicy,
        bindings: Vec<LinearBinding<'model, 'weights>>,
        max_rows: usize,
        pool: Arc<ComputePool>,
    ) -> Result<Self, ComputeError> {
        Self::new_inner(policy, bindings, max_rows, pool, false)
    }

    fn new_inner(
        policy: ComputePolicy,
        bindings: Vec<LinearBinding<'model, 'weights>>,
        max_rows: usize,
        pool: Arc<ComputePool>,
        prepared_lowbit_device: bool,
    ) -> Result<Self, ComputeError> {
        #[cfg(not(feature = "vulkan"))]
        let _ = prepared_lowbit_device;
        #[cfg(feature = "vulkan")]
        let device_check = false;
        let policy = if crate::ops::scalar_mode() {
            ComputePolicy::Cpu
        } else {
            policy
        };
        if max_rows == 0 || bindings.is_empty() {
            return Err(invalid("linear requires bindings and nonzero rows"));
        }
        let mut max_n_in = 0;
        let mut max_n_out = 0;
        for binding in &bindings {
            let w = binding.weight;
            if w.n_in == 0 || w.n_out == 0 {
                return Err(invalid("linear dimensions must be nonzero"));
            }
            for width in [w.n_in, w.n_out] {
                checked_elements(max_rows, width)?;
            }
            let (block, bytes) = w.ggml_type.type_traits();
            if !w.n_in.is_multiple_of(block) {
                return Err(invalid("weight width is not block aligned"));
            }
            let len = w
                .n_in
                .checked_div(block)
                .and_then(|n| n.checked_mul(w.n_out))
                .and_then(|n| n.checked_mul(bytes))
                .ok_or_else(|| invalid("weight size overflow"))?;
            if w.kernel
                .weight_bytes()
                .is_some_and(|data| data.len() != len)
            {
                return Err(invalid("weight storage length mismatch"));
            }
            if matches!(
                binding.mode,
                LinearMode::F16Strict | LinearMode::F16StrictDeviceWeightOnly
            ) && !w.kernel.supports_f16_strict()
            {
                return Err(ComputeError::Unsupported(
                    "kernel does not implement F16Strict".into(),
                ));
            }
            if binding.mode == LinearMode::WeightOnly {
                // The executor serves the formats with a device weight-only
                // decoder. Trellis has its own band path and I2_S is
                // BitNet-specific. The model-side `Linear::with_weight_only`
                // gate is broader: every packed format except I2_S.
                use crate::GGMLType::{
                    F16, IQ1_M, IQ1_S, IQ2_S, IQ2_XS, IQ2_XXS, IQ3_S, IQ3_XXS, IQ4_NL, IQ4_XS,
                    NVFP4, Q1_0, Q2K, Q3K, Q4K, Q4_0, Q4_1, Q5K, Q5_0, Q5_1, Q6K, Q8_0,
                };
                if !matches!(
                    w.ggml_type,
                    F16 | Q8_0
                        | Q4_0
                        | Q4_1
                        | Q5_0
                        | Q5_1
                        | Q1_0
                        | NVFP4
                        | Q4K
                        | Q5K
                        | Q6K
                        | Q2K
                        | Q3K
                        | IQ2_XXS
                        | IQ3_XXS
                        | IQ2_XS
                        | IQ2_S
                        | IQ3_S
                        | IQ1_S
                        | IQ1_M
                        | IQ4_NL
                        | IQ4_XS
                ) || w.n_out > u32::MAX as usize
                {
                    return Err(ComputeError::Unsupported(
                        "unsupported weight-only projection format".into(),
                    ));
                }
            }
            if policy == ComputePolicy::Vulkan {
                gpu_compatible(*binding, prepared_lowbit_device)?;
            }
            max_n_in = max_n_in.max(w.n_in);
            max_n_out = max_n_out.max(w.n_out);
        }
        static NEXT_OWNER: AtomicU64 = AtomicU64::new(1);
        let owner = NEXT_OWNER
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_add(1))
            .map_err(|_| ComputeError::State("linear executor identity exhausted".into()))?;
        #[cfg(feature = "vulkan")]
        let runtime = if use_vulkan_for_outputs(policy, max_rows * max_n_out)
            && bindings
                .iter()
                .any(|b| gpu_compatible(*b, prepared_lowbit_device).is_ok())
        {
            match policy.context()? {
                Some(context) => {
                    match crate::vulkan::ops::BatchedLinearRuntime::with_output_slots(
                        context,
                        max_rows,
                        max_n_in,
                        max_n_out,
                        // Single weights stay resident; grouped sets use a bounded, recycled cache.
                        bindings
                            .len()
                            .checked_add(bindings.len().div_ceil(2))
                            .and_then(|n| n.checked_add(1))
                            .ok_or_else(|| invalid("binding count overflow"))?,
                        8,
                    ) {
                        Ok(runtime) => Some(runtime),
                        Err(error) if policy == ComputePolicy::Auto => {
                            log::info!("compute linear: CPU fallback: {error}");
                            None
                        }
                        Err(error) => return Err(error.into()),
                    }
                }
                None => None,
            }
        } else {
            None
        };
        #[cfg(not(feature = "vulkan"))]
        if policy == ComputePolicy::Vulkan {
            return Err(ComputeError::Unsupported(
                "build with --features vulkan".into(),
            ));
        }
        Ok(Self {
            bindings,
            owner,
            policy,
            max_rows,
            pool,
            prepared: PreparedRows::new(max_rows, max_n_in),
            tiled_weight_only: false,
            #[cfg(feature = "vulkan")]
            prepared_lowbit_device,
            #[cfg(feature = "vulkan")]
            runtime,
            #[cfg(feature = "vulkan")]
            bf16_mode: GpuMatmulMode::Prepared,
            #[cfg(feature = "vulkan")]
            device_check,
        })
    }

    /// Match the CPU's BF16 dot reduction on the device.
    ///
    /// The prepared kernel accumulates in a different order: it is faster but
    /// not bit-identical to the CPU. Callers whose device result feeds an
    /// autoregressive or diffusion decision that is compared against the CPU
    /// reference opt in here. See `models/yue2/nar.rs`, where the batched
    /// q/k/v projections use this to keep the NAR latents bit-identical.
    /// Cross-check every device projection against the CPU kernel and repair
    /// a result the device got wrong.
    ///
    /// A device that intermittently returns the numbers of an earlier call
    /// (TODO-044) makes the whole rollout wrong from that projection on. The
    /// check samples the output, a retry usually returns the right numbers,
    /// and a group that stays wrong is recomputed on the CPU, so the caller
    /// always gets the numbers the CPU would have produced.
    #[cfg(feature = "vulkan")]
    pub(crate) fn enable_device_check(&mut self) {
        self.device_check = true;
    }

    #[cfg(feature = "vulkan")]
    pub(crate) fn with_cpu_dot_contract(mut self) -> Self {
        self.bf16_mode = GpuMatmulMode::Dot;
        self
    }

    pub(crate) fn enable_tiled_q8_0_weight_only(&mut self) {
        #[cfg(feature = "vulkan")]
        if let Some(runtime) = &mut self.runtime {
            runtime.enable_tiled_q8_0_weight_only();
        }
    }

    /// Use a tree reduction on native BF16 weights and F32 activations.
    #[cfg(feature = "vulkan")]
    pub(crate) fn with_parallel_bf16(mut self) -> Self {
        self.bf16_mode = GpuMatmulMode::F32Activation;
        self
    }

    /// Opt in to Q4_0/F32 panel reuse on both backends. The CPU kernel widens
    /// block sums, so callers requiring the original product order stay off.
    pub(crate) fn with_tiled_weight_only(mut self) -> Self {
        self.tiled_weight_only = true;
        #[cfg(feature = "vulkan")]
        if self.bindings.iter().any(|binding| {
            binding.mode == LinearMode::WeightOnly
                && binding.weight.ggml_type == crate::GGMLType::Q4_0
        }) {
            if let Some(runtime) = &mut self.runtime {
                runtime.prefer_tiled_q4_0_weight_only();
            }
        }
        self
    }

    /// Allow ordinary F32 dot products in place of compensated accumulation
    /// for large weight-only batches. Other executors keep their original sums.
    #[cfg(feature = "vulkan")]
    pub(crate) fn enable_tiled_weight_only(&mut self, rows: usize) {
        if let Some(runtime) = self.runtime.as_mut() {
            if self.bindings.iter().any(|b| {
                b.mode == LinearMode::WeightOnly && b.weight.ggml_type == crate::GGMLType::Q4K
            }) {
                runtime.enable_tiled_weight_only(rows.min(self.max_rows));
            }
        }
    }

    #[cfg(feature = "vulkan")]
    pub(crate) fn enable_tiled_q8_and_k(&mut self, rows: usize) {
        if let Some(runtime) = self.runtime.as_mut() {
            if self.bindings.iter().any(|b| {
                b.mode == LinearMode::WeightOnly
                    && matches!(
                        b.weight.ggml_type,
                        crate::GGMLType::Q4K
                            | crate::GGMLType::Q5K
                            | crate::GGMLType::Q6K
                            | crate::GGMLType::Q8_0
                    )
            }) {
                runtime.enable_tiled_q8_and_k(rows.min(self.max_rows));
            }
        }
    }

    pub(crate) fn id(&self, index: usize) -> Result<LinearId, ComputeError> {
        if index >= self.bindings.len() {
            return Err(invalid("linear binding index out of range"));
        }
        Ok(LinearId {
            owner: self.owner,
            slot: index,
        })
    }

    pub(crate) fn id_for(&self, weight: &Weight<'_>) -> Result<LinearId, ComputeError> {
        let slot = self
            .bindings
            .iter()
            .position(|b| std::ptr::eq(b.weight, weight))
            .ok_or_else(|| invalid("unbound linear weight"))?;
        self.id(slot)
    }

    pub(crate) fn run(
        &mut self,
        id: LinearId,
        input: &[f32],
        rows: usize,
        output: &mut [f32],
    ) -> Result<UsedBackend, ComputeError> {
        self.run_group([id], input, rows, [output])
            .map(|backends| backends[0])
    }

    /// The binding a handle names.
    fn binding(&self, id: LinearId) -> Result<LinearBinding<'model, 'weights>, ComputeError> {
        if id.owner != self.owner || id.slot >= self.bindings.len() {
            return Err(invalid("linear ID belongs to another executor"));
        }
        Ok(self.bindings[id.slot])
    }

    /// Run a feed-forward layer, with the intermediate staying on the device.
    ///
    /// The device holds the intermediate tensor: the projection up writes it,
    /// the activation rewrites it, and the projection down reads it. The host
    /// sees the input and the result, and nothing in between.
    ///
    /// The answer says whether the device ran the layer: a caller that gets
    /// `false` runs it itself.
    pub(crate) fn feed_forward(
        &mut self,
        up: LinearId,
        down: LinearId,
        up_bias: Option<&[f32]>,
        down_bias: Option<&[f32]>,
        input: &[f32],
        rows: usize,
        output: &mut [f32],
    ) -> Result<bool, ComputeError> {
        let up_binding = self.binding(up)?;
        let down_binding = self.binding(down)?;
        if rows == 0 || rows > self.max_rows {
            return Err(invalid("feed-forward rows exceed capacity"));
        }
        let up_width = up_binding.weight.n_in;
        let up_rows = rows
            .checked_mul(up_width)
            .ok_or_else(|| invalid("linear shape overflow"))?;
        if input.len() != up_rows {
            return Err(invalid("feed-forward input length mismatch"));
        }
        if up_binding.weight.n_out != down_binding.weight.n_in {
            return Err(invalid("feed-forward projections do not meet"));
        }
        let result = rows
            .checked_mul(down_binding.weight.n_out)
            .ok_or_else(|| invalid("linear shape overflow"))?;
        if output.len() != result {
            return Err(invalid("feed-forward output length mismatch"));
        }
        for (binding, bias) in [(up_binding, up_bias), (down_binding, down_bias)] {
            if bias.is_some_and(|bias| bias.len() != binding.weight.n_out) {
                return Err(invalid("feed-forward bias length mismatch"));
            }
        }
        #[cfg(not(feature = "vulkan"))]
        {
            let _ = (up_bias, down_bias, output);
            Ok(false)
        }
        #[cfg(feature = "vulkan")]
        {
            // Without FP64 the caller can still run both projections on the GPU
            // and apply the exact GELU between them on the host.
            if self
                .vulkan_context()
                .is_none_or(|context| !context.supports_shader_float64())
                || crate::core::thread_pool::gpu_matmul_disabled()
                || !use_vulkan_for_outputs(self.policy, output.len())
            {
                return Ok(false);
            }
            if !crate::ops::float::all_finite_parallel(&self.pool, input) {
                return Err(invalid("feed-forward input contains non-finite values"));
            }
            // The intermediate stays F32 on the device, so both projections
            // have to read F32 activations.
            if up_binding.mode != LinearMode::WeightOnly
                || down_binding.mode != LinearMode::WeightOnly
            {
                return Ok(false);
            }
            let up_spec = gpu_spec(up_binding, self.bf16_mode)?;
            let down_spec = gpu_spec(down_binding, self.bf16_mode)?;
            let up = crate::vulkan::ops::FeedForwardProjection {
                weight: up_binding.weight.kernel.weight_bytes().ok_or_else(|| {
                    ComputeError::Unsupported("kernel has no immutable storage view".into())
                })?,
                spec: up_spec,
                n_in: up_binding.weight.n_in,
                n_out: up_binding.weight.n_out,
                bias: up_bias,
            };
            let down = crate::vulkan::ops::FeedForwardProjection {
                weight: down_binding.weight.kernel.weight_bytes().ok_or_else(|| {
                    ComputeError::Unsupported("kernel has no immutable storage view".into())
                })?,
                spec: down_spec,
                n_in: down_binding.weight.n_in,
                n_out: down_binding.weight.n_out,
                bias: down_bias,
            };
            let runtime = self.runtime.as_mut().unwrap();
            let attempt =
                runtime.feed_forward(up, down, input, rows, output, Some(self.pool.as_ref()));
            match attempt {
                Ok(()) => {
                    if crate::ops::float::all_finite_parallel(&self.pool, output) {
                        return Ok(true);
                    }
                    // The device's numbers are not usable. The host's path
                    // runs instead, as it does for an ordinary projection.
                    self.fallback(ComputeError::Device(
                        "feed-forward produced non-finite output".into(),
                    ))?;
                    Ok(false)
                }
                Err(error) => {
                    self.fallback(error.into())?;
                    Ok(false)
                }
            }
        }
    }

    /// Give up on the device for the rest of the executor's life.
    ///
    /// A request the device cannot serve is not a failure: the caller's own
    /// path takes over. A device that answers with numbers that are not
    /// usable is a different matter, so the device is dropped and the rest
    /// of the run goes to the host.
    #[cfg(feature = "vulkan")]
    fn fallback(&mut self, error: ComputeError) -> Result<(), ComputeError> {
        if self.policy == ComputePolicy::Vulkan {
            return Err(error);
        }
        log::info!("compute feed-forward: CPU fallback: {error}");
        if !matches!(error, ComputeError::Unsupported(_)) {
            self.runtime = None;
        }
        Ok(())
    }

    /// Two projections with a bias and ReLU between them. The device can
    /// consume the intermediate directly when both projections qualify.
    pub(crate) fn run_relu_pair(
        &mut self,
        ids: [LinearId; 2],
        input: &[f32],
        bias: &[f32],
        rows: usize,
        output: &mut [f32],
    ) -> Result<(), ComputeError> {
        if rows == 0
            || rows > self.max_rows
            || ids
                .iter()
                .any(|id| id.owner != self.owner || id.slot >= self.bindings.len())
        {
            return Err(invalid("invalid ReLU projection IDs or row count"));
        }
        let bindings = ids.map(|id| self.bindings[id.slot]);
        let [first, second] = bindings.map(|binding| binding.weight);
        let hidden_count = checked_elements(rows, first.n_out)?;
        if input.len() != checked_elements(rows, first.n_in)?
            || bias.len() != first.n_out
            || first.n_out != second.n_in
            || output.len() != checked_elements(rows, second.n_out)?
            || input.iter().chain(bias).any(|v| !v.is_finite())
        {
            return Err(invalid("invalid ReLU projection shape or values"));
        }
        #[cfg(feature = "vulkan")]
        if self.runtime.is_some()
            && !self.device_check
            && !crate::core::thread_pool::gpu_matmul_disabled()
            && self.policy.shape_pays_for_dispatch(hidden_count)
            && self.policy.shape_pays_for_dispatch(output.len())
        {
            let result = (|| {
                let [first_spec, second_spec] = bindings.map(|binding| {
                    gpu_compatible(binding, self.prepared_lowbit_device)?;
                    let weight = binding.weight;
                    Ok::<_, ComputeError>((
                        weight.kernel.weight_bytes().unwrap(),
                        gpu_spec(binding, self.bf16_mode)?,
                        weight.n_in,
                        weight.n_out,
                    ))
                });
                self.runtime.as_mut().unwrap().matmul_relu_pair(
                    [first_spec?, second_spec?],
                    input,
                    bias,
                    rows,
                    output,
                    Some(&self.pool),
                )?;
                Ok::<_, ComputeError>(())
            })();
            match result {
                Ok(()) => {
                    for _ in ids {
                        self.policy.trace("host_linear", UsedBackend::Vulkan, rows);
                    }
                    return Ok(());
                }
                Err(ComputeError::Unsupported(_)) => (),
                Err(error) if self.policy == ComputePolicy::Vulkan => return Err(error),
                Err(error) => {
                    log::info!("compute ReLU pair: CPU fallback: {error}");
                    self.runtime = None;
                }
            }
        }
        let mut hidden = vec![0.0; hidden_count];
        self.run(ids[0], input, rows, &mut hidden)?;
        for row in hidden.chunks_exact_mut(first.n_out) {
            crate::ops::vec_add_into(bias, row);
        }
        crate::ops::relu_inplace(&mut hidden);
        self.run(ids[1], &hidden, rows, output)?;
        Ok(())
    }

    /// Run a group of projections into buffers the caller hands over.
    ///
    /// The buffers are written in full: every element of every buffer comes
    /// back from the projection, so a caller may hand over room it has not
    /// filled yet.
    ///
    /// A caller that is done with the buffers hands them over like this. A
    /// caller that wants to keep them -- to add a bias to them afterwards,
    /// or to write the next call into them -- uses `run_group_into`, which
    /// borrows them instead of taking them.
    #[cfg(feature = "vulkan")]
    pub(crate) fn try_packed_swiglu(
        &mut self,
        ids: [LinearId; 2],
        input: &[f32],
        rows: usize,
        bias: Option<&[f32]>,
    ) -> Result<Option<Vec<f32>>, ComputeError> {
        if self.runtime.is_none()
            || self.device_check
            || crate::core::thread_pool::gpu_matmul_disabled()
        {
            return Ok(None);
        }
        if rows == 0
            || rows > self.max_rows
            || ids
                .iter()
                .any(|id| id.owner != self.owner || id.slot >= self.bindings.len())
        {
            return Err(invalid("packed SwiGLU rows or binding IDs are invalid"));
        }
        let [first, second] = ids.map(|id| self.bindings[id.slot]);
        let n_in = first.weight.n_in;
        let hidden = second.weight.n_in;
        let n_out = second.weight.n_out;
        if hidden.checked_mul(2) != Some(first.weight.n_out)
            || input.len() != checked_elements(rows, n_in)?
            || bias.is_some_and(|b| b.len() != first.weight.n_out)
        {
            return Err(invalid("packed SwiGLU shape mismatch"));
        }
        let output_len = checked_elements(rows, n_out)?;
        if !self.policy.shape_pays_for_dispatch(output_len) {
            return Ok(None);
        }
        if !crate::ops::float::all_finite_parallel(&self.pool, input) {
            return Err(invalid("packed SwiGLU input contains non-finite values"));
        }
        let attempt = (|| {
            let spec = |binding: LinearBinding<'model, 'weights>| -> Result<_, ComputeError> {
                gpu_compatible(binding, self.prepared_lowbit_device)?;
                Ok((
                    binding
                        .weight
                        .kernel
                        .weight_bytes()
                        .ok_or_else(|| invalid("packed SwiGLU weight bytes unavailable"))?,
                    gpu_spec(binding, self.bf16_mode)?,
                ))
            };
            let weights = [spec(first)?, spec(second)?];
            let mut output = vec![0.; output_len];
            self.runtime.as_mut().unwrap().packed_swiglu(
                weights,
                input,
                rows,
                [n_in, hidden, n_out],
                bias,
                &mut output,
                &self.pool,
            )?;
            Ok::<_, ComputeError>(output)
        })();
        match attempt {
            Ok(output) => {
                if std::env::var_os("RMI_COMPUTE_TRACE").is_some() {
                    eprintln!("compute scope=packed_swiglu rows={rows} width={hidden}");
                }
                for _ in ids {
                    self.policy.trace("host_linear", UsedBackend::Vulkan, rows);
                }
                Ok(Some(output))
            }
            Err(error @ ComputeError::Unsupported(_)) => {
                log::info!("compute packed SwiGLU: using separate projections: {error}");
                Ok(None)
            }
            Err(error) if self.policy == ComputePolicy::Auto => {
                log::info!("compute packed SwiGLU: CPU fallback: {error}");
                self.runtime = None;
                Ok(None)
            }
            Err(error) => Err(error),
        }
    }

    pub(crate) fn run_group<const N: usize>(
        &mut self,
        ids: [LinearId; N],
        input: &[f32],
        rows: usize,
        mut outputs: [&mut [f32]; N],
    ) -> Result<[UsedBackend; N], ComputeError> {
        self.run_group_into(ids, input, rows, &mut outputs)
    }

    /// Run a group of projections into buffers the caller keeps.
    ///
    /// The buffers are written in full: every element of every buffer comes
    /// back from the projection, so a caller may hand over room it has not
    /// filled yet.
    ///
    /// The buffers are borrowed rather than taken, so the caller still owns
    /// them afterwards and can use them again -- to add a bias, or to let
    /// the next call write into the same memory.
    pub(crate) fn run_group_into<const N: usize>(
        &mut self,
        ids: [LinearId; N],
        input: &[f32],
        rows: usize,
        outputs: &mut [&mut [f32]; N],
    ) -> Result<[UsedBackend; N], ComputeError> {
        if N == 0 || rows == 0 || rows > self.max_rows {
            return Err(invalid("linear rows exceed capacity or group is empty"));
        }
        for (id, output) in ids.iter().zip(&*outputs) {
            if id.owner != self.owner || id.slot >= self.bindings.len() {
                return Err(invalid("linear ID belongs to another executor"));
            }
            let weight = self.bindings[id.slot].weight;
            if input.len() != checked_elements(rows, weight.n_in)?
                || output.len() != checked_elements(rows, weight.n_out)?
            {
                return Err(invalid("linear input/output length mismatch"));
            }
        }
        let check_started = std::time::Instant::now();
        if !crate::ops::float::all_finite_parallel(&self.pool, input) {
            return Err(invalid("linear input contains non-finite values"));
        }
        super::profile::add_check(
            super::profile::CHECK_INPUT,
            check_started.elapsed().as_nanos() as u64,
        );
        let bindings = ids.map(|id| self.bindings[id.slot]);
        if std::env::var_os("RMI_COMPUTE_TRACE").is_some() {
            for binding in &bindings {
                eprintln!(
                    "compute scope=host_linear mode={:?} format={:?} shape={}x{} rows={rows}",
                    binding.mode,
                    binding.weight.ggml_type,
                    binding.weight.n_out,
                    binding.weight.n_in
                );
            }
        }
        #[cfg(feature = "vulkan")]
        if self.runtime.is_some()
            && !crate::core::thread_pool::gpu_matmul_disabled()
            && use_vulkan_for_outputs(
                self.policy,
                outputs.iter().map(|output| output.len()).max().unwrap_or(0),
            )
        {
            let attempt = self.run_gpu(&bindings, input, rows, outputs);
            match attempt {
                Ok(()) => {
                    if self.device_check && !self.group_matches_cpu(&bindings, input, rows, outputs)
                    {
                        let retry = self.run_gpu(&bindings, input, rows, outputs);
                        if retry.is_err()
                            || !self.group_matches_cpu(&bindings, input, rows, outputs)
                        {
                            self.recompute_group_on_cpu(&bindings, input, rows, outputs)?;
                        }
                    }
                    self.policy.trace("host_linear", UsedBackend::Vulkan, rows);
                    return Ok([UsedBackend::Vulkan; N]);
                }
                Err(error) if self.policy == ComputePolicy::Vulkan => return Err(error),
                Err(error) => {
                    log::info!("compute linear: CPU fallback: {error}");
                    if !matches!(error, ComputeError::Unsupported(_)) {
                        self.runtime = None;
                    }
                }
            }
        }
        if self.policy == ComputePolicy::Vulkan {
            return Err(ComputeError::Unsupported(
                "Vulkan execution is unavailable in this scope".into(),
            ));
        }
        // The legacy Q8 kernel must not dispatch GPU again from a CPU fallback.
        let _scope = ComputePolicy::Cpu.cpu_scope();
        let prepared = bindings.iter().filter(|b| b.mode == LinearMode::Prepared);
        let need_q8 = prepared.clone().any(|b| b.weight.needs_q8_0_activation());
        let need_q8k = prepared.clone().any(|b| b.weight.uses_q8_k());
        if prepared.count() != 0 {
            self.prepared
                .prepare(input, rows, bindings[0].weight.n_in, need_q8, need_q8k)
                .map_err(ComputeError::InvalidInput)?;
        }
        if bindings.iter().all(|b| b.mode == LinearMode::Prepared) {
            let mut slots = outputs.iter_mut().map(|output| &mut **output);
            self.prepared
                .matmul_group(
                    input,
                    bindings.map(|b| (b.weight, slots.next().unwrap())),
                    &self.pool,
                )
                .map_err(ComputeError::InvalidInput)?;
        } else {
            for (binding, output) in bindings.into_iter().zip(outputs.iter_mut()) {
                let output = &mut **output;
                let weight = binding.weight;
                match binding.mode {
                    LinearMode::Prepared => self
                        .prepared
                        .matmul(weight, input, output, &self.pool)
                        .map_err(ComputeError::InvalidInput)?,
                    LinearMode::WeightOnly if self.tiled_weight_only => weight
                        .matmul_weight_only_tiled(input, output, &self.pool)
                        .map_err(ComputeError::Unsupported)?,
                    LinearMode::WeightOnly => weight
                        .matmul_weight_only(input, output, &self.pool)
                        .map_err(ComputeError::Unsupported)?,
                    mode => forward_rows(weight, mode, input, output, rows, &self.pool)?,
                }
            }
        }
        self.policy.trace("host_linear", UsedBackend::Cpu, rows);
        Ok([UsedBackend::Cpu; N])
    }

    /// Whether every device projection in the group agrees with the CPU
    /// kernel. Only BF16 weights can be checked this way; the others are
    /// compared by the caller's own contract.
    #[cfg(feature = "vulkan")]
    fn group_matches_cpu<const N: usize>(
        &self,
        bindings: &[LinearBinding<'model, 'weights>; N],
        input: &[f32],
        rows: usize,
        outputs: &[&mut [f32]; N],
    ) -> bool {
        for (binding, output) in bindings.iter().zip(outputs.iter()) {
            let Some(weight) = binding.weight.kernel.bf16_bytes() else {
                continue;
            };
            if !crate::ops::nn::projection_matches_cpu(
                &self.pool,
                weight,
                input,
                output,
                rows,
                binding.weight.n_in,
                binding.weight.n_out,
            ) {
                return false;
            }
        }
        true
    }

    /// Recompute a group on the CPU, so a device result that stayed wrong
    /// after a retry never reaches the caller.
    #[cfg(feature = "vulkan")]
    fn recompute_group_on_cpu<const N: usize>(
        &mut self,
        bindings: &[LinearBinding<'model, 'weights>; N],
        input: &[f32],
        rows: usize,
        outputs: &mut [&mut [f32]; N],
    ) -> Result<(), ComputeError> {
        let _scope = ComputePolicy::Cpu.cpu_scope();
        let pool = self.pool.clone();
        for (binding, output) in bindings.iter().zip(outputs.iter_mut()) {
            let weight = binding.weight;
            match binding.mode {
                LinearMode::WeightOnly => weight
                    .matmul_weight_only(input, output, &pool)
                    .map_err(ComputeError::Unsupported)?,
                LinearMode::Prepared => self
                    .prepared
                    .matmul(weight, input, output, &pool)
                    .map_err(ComputeError::InvalidInput)?,
                mode => forward_rows(weight, mode, input, output, rows, &pool)?,
            }
        }
        Ok(())
    }

    #[cfg(feature = "vulkan")]
    fn run_gpu<const N: usize>(
        &mut self,
        bindings: &[LinearBinding<'model, 'weights>; N],
        input: &[f32],
        rows: usize,
        outputs: &mut [&mut [f32]; N],
    ) -> Result<(), ComputeError> {
        let runtime = self.runtime.as_mut().unwrap();
        let mut total = 0usize;
        // Validate the entire group before the first upload or output write.
        for (index, (binding, output)) in bindings.iter().zip(outputs.iter()).enumerate() {
            gpu_compatible(*binding, self.prepared_lowbit_device)?;
            let w = binding.weight;
            let bytes = w.kernel.weight_bytes().unwrap();
            for previous in &bindings[..index] {
                if previous
                    .weight
                    .kernel
                    .weight_bytes()
                    .is_some_and(|other| std::ptr::eq(other, bytes))
                    && previous.weight.ggml_type != w.ggml_type
                {
                    return Err(ComputeError::Unsupported(
                        "aliased weights have different Vulkan formats".into(),
                    ));
                }
            }
            runtime.validate(
                bytes,
                gpu_spec(*binding, self.bf16_mode)?,
                input.len(),
                rows,
                w.n_in,
                w.n_out,
                output.len(),
            )?;
            total = total
                .checked_add(output.len())
                .ok_or_else(|| invalid("group output size overflow"))?;
        }
        // The grouped shader accepts at most three weights with one numerical contract.
        if (2..=3).contains(&N) {
            let specs: Vec<_> = bindings
                .iter()
                .map(|binding| {
                    Ok((
                        binding.weight.kernel.weight_bytes().ok_or_else(|| {
                            ComputeError::Unsupported("kernel has no immutable storage view".into())
                        })?,
                        gpu_spec(*binding, self.bf16_mode)?,
                        binding.weight.n_in,
                        binding.weight.n_out,
                    ))
                })
                .collect::<Result<_, ComputeError>>()?;
            if specs.iter().all(|(_, spec, _, _)| *spec == specs[0].1) {
                let profile = crate::vulkan::ops::linear_profile_enabled();
                let started = profile.then(std::time::Instant::now);
                runtime.matmul_rows_group(
                    &specs,
                    input,
                    rows,
                    &mut outputs[..],
                    Some(self.pool.as_ref()),
                )?;
                if let Some(started) = started {
                    crate::vulkan::ops::record_linear_profile(
                        0,
                        started.elapsed().as_nanos() as u64,
                        0,
                    );
                }
                if outputs
                    .iter()
                    .any(|output| !crate::ops::float::all_finite_parallel(&self.pool, output))
                {
                    return Err(ComputeError::Device(
                        "linear produced non-finite output".into(),
                    ));
                }
                return Ok(());
            }
        }

        // Build the group spec for batched recording.
        // Each binding becomes (weight_bytes, spec, rows, n_out).
        // All bindings share the same input activation (written once).
        let mut group = Vec::with_capacity(N);
        for binding in bindings.iter() {
            let w = binding.weight;
            group.push((
                w.kernel.weight_bytes().unwrap(),
                gpu_spec(*binding, self.bf16_mode)?,
                rows,
                w.n_out,
            ));
        }

        // Write input activation once, then record all dispatches into one
        // command buffer and submit once. This eliminates N-1 submit+wait
        // round-trips per group.
        let profile = crate::vulkan::ops::linear_profile_enabled();
        let t_write = std::time::Instant::now();
        runtime.write_input(input)?;
        let write_ns = if profile {
            t_write.elapsed().as_nanos() as u64
        } else {
            0
        };
        let n_in = bindings[0].weight.n_in;
        let mut record_ns = 0;
        let mut read_ns = 0;
        // Reuse the eight slots for larger groups, including repeated IDs.
        for (batch, batch_outputs) in group.chunks(8).zip(outputs[..].chunks_mut(8)) {
            let t_record = std::time::Instant::now();
            let output_regions =
                runtime.record_group_matmul(batch, n_in, Some(self.pool.as_ref()))?;
            if profile {
                record_ns += t_record.elapsed().as_nanos() as u64;
            }
            let t_read = std::time::Instant::now();
            for (region, output) in output_regions.into_iter().zip(batch_outputs.iter_mut()) {
                let count = output.len();
                let data = runtime.read_output(region, count)?;
                // The device's numbers go straight into the caller's buffer:
                // a staging buffer would only add a copy of them.
                crate::vulkan::ops::copy_f32_into(output, data);
            }
            if profile {
                read_ns += t_read.elapsed().as_nanos() as u64;
            }
        }
        #[cfg(feature = "vulkan")]
        if profile {
            crate::vulkan::ops::record_linear_profile(write_ns, record_ns, read_ns);
        }

        if outputs
            .iter()
            .any(|output| !crate::ops::float::all_finite_parallel(&self.pool, output))
        {
            return Err(ComputeError::Device(
                "linear produced non-finite output".into(),
            ));
        }
        Ok(())
    }
}

#[cfg(feature = "vulkan")]
pub(crate) fn gpu_spec(
    binding: LinearBinding<'_, '_>,
    bf16_mode: GpuMatmulMode,
) -> Result<crate::vulkan::ops::GpuMatmulSpec, ComputeError> {
    use crate::vulkan::ops::{GpuMatmulSpec, GpuWeightFormat};
    let weight = binding.weight;
    if matches!(
        binding.mode,
        LinearMode::WeightOnly | LinearMode::F16StrictDeviceWeightOnly
    ) {
        let format = GpuWeightFormat::from_ggml_type(weight.ggml_type)?;
        return Ok(format.with_mode(GpuMatmulMode::WeightOnly));
    }
    if weight.ggml_type == crate::GGMLType::BF16 {
        match bf16_mode {
            GpuMatmulMode::Dot
                if (crate::ops::has_avx2_fma() && weight.n_in >= 8)
                    || (crate::ops::has_neon() && weight.n_in >= 4) =>
            {
                return Ok(GpuWeightFormat::BF16.with_mode(bf16_mode));
            }
            GpuMatmulMode::F32Activation if !weight.kernel.rounds_bf16_input() => {
                return Ok(GpuWeightFormat::BF16.with_mode(bf16_mode));
            }
            _ => {}
        }
    }
    Ok(GpuMatmulSpec::prepared(weight)?)
}

#[cfg(feature = "vulkan")]
fn use_vulkan_for_outputs(policy: ComputePolicy, outputs: usize) -> bool {
    match policy {
        ComputePolicy::Cpu => false,
        ComputePolicy::Auto => outputs >= crate::ops::kernel::vulkan::min_gpu_matmul_outputs(),
        ComputePolicy::Vulkan => true,
    }
}

fn invalid(message: &str) -> ComputeError {
    ComputeError::InvalidInput(message.into())
}

fn forward_rows(
    weight: &Weight<'_>,
    mode: LinearMode,
    input: &[f32],
    output: &mut [f32],
    rows: usize,
    pool: &ComputePool,
) -> Result<(), ComputeError> {
    let output_ptr = output.as_mut_ptr();
    let failed = std::sync::atomic::AtomicBool::new(false);
    pool.compute(|thread, threads| {
        let per = rows.div_ceil(threads);
        for row in thread * per..((thread + 1) * per).min(rows) {
            let x = &input[row * weight.n_in..(row + 1) * weight.n_in];
            let y = unsafe {
                // Each worker owns disjoint output rows for the duration of the dispatch.
                std::slice::from_raw_parts_mut(output_ptr.add(row * weight.n_out), weight.n_out)
            };
            match mode {
                LinearMode::Forward => weight.kernel.forward(x, y, weight.n_in, weight.n_out),
                LinearMode::F16Strict | LinearMode::F16StrictDeviceWeightOnly => {
                    if !weight
                        .kernel
                        .forward_f16_strict(x, y, weight.n_in, weight.n_out)
                    {
                        failed.store(true, Ordering::Relaxed);
                    }
                }
                LinearMode::Prepared | LinearMode::WeightOnly => unreachable!(),
            }
        }
    });
    if failed.load(Ordering::Relaxed) {
        return Err(ComputeError::State(
            "kernel revoked F16Strict support".into(),
        ));
    }
    Ok(())
}
fn checked_elements(rows: usize, width: usize) -> Result<usize, ComputeError> {
    let count = rows
        .checked_mul(width)
        .ok_or_else(|| invalid("linear shape overflow"))?;
    if count > isize::MAX as usize / std::mem::size_of::<f32>() {
        return Err(invalid("linear allocation size overflow"));
    }
    Ok(count)
}
pub(crate) fn gpu_compatible(
    binding: LinearBinding<'_, '_>,
    prepared_lowbit_device: bool,
) -> Result<(), ComputeError> {
    use crate::GGMLType;
    if binding.weight.ggml_type == GGMLType::F16
        && !matches!(
            binding.mode,
            LinearMode::WeightOnly | LinearMode::F16StrictDeviceWeightOnly
        )
        && crate::ops::f16_uses_neon_accumulators(binding.weight.n_in)
        && !binding.weight.n_in.is_multiple_of(32)
    {
        return Err(ComputeError::Unsupported(
            "F16 NEON reduction with an F64 tail requires CPU".into(),
        ));
    }
    if binding.mode == LinearMode::F16Strict
        || (binding.mode == LinearMode::Forward && binding.weight.ggml_type == GGMLType::F16)
    {
        return Err(ComputeError::Unsupported(
            "Vulkan has no matching F16 activation/reduction contract".into(),
        ));
    }
    if binding.weight.kernel.weight_bytes().is_none() {
        return Err(ComputeError::Unsupported(
            "kernel has no immutable storage view".into(),
        ));
    }
    // Q1_0 consumes four Q8_0 sub-blocks. The K and IQ formats share the
    // Q8_K preparation with Q4_K. Their row shaders transcribe the CPU
    // prepared kernel (`src/vulkan/kquant_parity.rs`), so the device may run
    // them in prepared mode once the caller opts in; the weight-only
    // decoders stay available for the callers that ask for them.
    let lowbit_contract = match binding.weight.ggml_type {
        GGMLType::Q1_0
        | GGMLType::Q2K
        | GGMLType::Q3K
        | GGMLType::IQ2_XXS
        | GGMLType::IQ3_XXS
        | GGMLType::IQ2_XS
        | GGMLType::IQ2_S
        | GGMLType::IQ3_S
        | GGMLType::IQ1_S
        | GGMLType::IQ1_M
        | GGMLType::IQ4_NL
        | GGMLType::IQ4_XS => {
            binding.mode == LinearMode::WeightOnly
                || (binding.mode == LinearMode::Prepared && prepared_lowbit_device)
        }
        GGMLType::NVFP4 => binding.mode == LinearMode::WeightOnly,
        _ => false,
    };
    if !lowbit_contract
        && !matches!(
            binding.weight.ggml_type,
            GGMLType::F32
                | GGMLType::F16
                | GGMLType::BF16
                | GGMLType::Q8_0
                | GGMLType::Q4_0
                | GGMLType::Q4_1
                | GGMLType::Q5_0
                | GGMLType::Q5_1
                | GGMLType::Q4K
                | GGMLType::Q5K
                | GGMLType::Q6K
        )
    {
        return Err(ComputeError::Unsupported(
            "weight format has no Vulkan kernel".into(),
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::kernel::{BF16Weight, F16Weight, QuantizedTensor};

    fn pool() -> Arc<ComputePool> {
        Arc::new(ComputePool::new(2))
    }

    #[cfg(feature = "vulkan")]
    #[test]
    #[ignore = "requires a Vulkan device and independent submission count; run alone"]
    fn packed_swiglu_matches_separate_projections_in_one_submission() {
        let weight = |n_in, n_out, phase: f32| {
            Weight::from_quantized(QuantizedTensor::F32 {
                data: (0..n_in * n_out)
                    .map(|i| (phase * i as f32).sin() * 0.25)
                    .collect(),
                n_in,
                n_out,
            })
        };
        let up = weight(8, 10, 0.09);
        let down = weight(5, 7, 0.17);
        let policy = ComputePolicy::Cpu;
        let mut executor = LinearExecutor::new(
            policy,
            [&up, &down].map(LinearBinding::weight_only).into(),
            7,
            pool(),
        )
        .unwrap();
        // Use the test context directly so Lavapipe can exercise the shader
        // and submission path. Production `ComputePolicy::Vulkan` keeps its
        // accelerator-only device gate in `configure_cli`.
        let context = crate::vulkan::leaked_test_context();
        executor.policy = ComputePolicy::Vulkan;
        executor.runtime = Some(
            crate::vulkan::ops::BatchedLinearRuntime::with_output_slots(context, 7, 8, 10, 4, 3)
                .unwrap(),
        );
        let ids = [executor.id(0).unwrap(), executor.id(1).unwrap()];
        let bias = (0..10).map(|i| i as f32 * 0.02 - 0.1).collect::<Vec<_>>();
        for (rows, bias) in [(7, Some(bias.as_slice())), (3, None)] {
            let input = (0..rows * 8)
                .map(|i| (i as f32 * 0.31).cos())
                .collect::<Vec<_>>();
            let mut packed = vec![0.; rows * 10];
            executor.run(ids[0], &input, rows, &mut packed).unwrap();
            let mut gated = Vec::new();
            for row in packed.chunks_exact_mut(10) {
                if let Some(bias) = bias {
                    for (value, offset) in row.iter_mut().zip(bias) {
                        *value += offset;
                    }
                }
                let (gate, up) = row.split_at_mut(5);
                crate::ops::silu_mul_inplace(gate, up);
                gated.extend_from_slice(up);
            }
            let mut expected = vec![0.; rows * 7];
            executor.run(ids[1], &gated, rows, &mut expected).unwrap();
            let before = context.submission_count();
            let actual = executor
                .try_packed_swiglu(ids, &input, rows, bias)
                .unwrap()
                .unwrap();
            assert_eq!(context.submission_count() - before, 1);
            for (actual, expected) in actual.into_iter().zip(expected) {
                assert!((actual - expected).abs() < 2e-6, "{actual} vs {expected}");
            }
        }
    }

    fn weight_for<'a>(kind: crate::GGMLType, block: usize, data: &'a [u8]) -> Weight<'a> {
        if kind == crate::GGMLType::NVFP4 {
            Weight {
                kernel: Box::new(crate::ops::kernel::nvfp4::Nvfp4(data)),
                ggml_type: kind,
                n_in: block,
                n_out: 1,
            }
        } else {
            Weight::from_quantized(QuantizedTensor::from_bytes(data, kind, block, 1))
        }
    }

    #[test]
    fn gpu_compatible_allows_opted_in_lowbit_prepared_activations() {
        use crate::GGMLType;
        for kind in [
            GGMLType::Q2K,
            GGMLType::Q3K,
            GGMLType::IQ2_XXS,
            GGMLType::IQ3_XXS,
            GGMLType::IQ2_XS,
            GGMLType::IQ2_S,
            GGMLType::IQ3_S,
            GGMLType::IQ1_S,
            GGMLType::IQ1_M,
            GGMLType::Q1_0,
            GGMLType::NVFP4,
            GGMLType::IQ4_NL,
            GGMLType::IQ4_XS,
        ] {
            let (block, bytes) = kind.type_traits();
            let data = vec![0u8; bytes];
            let weight = weight_for(kind, block, &data);
            let eligible = |mode, opt_in| {
                gpu_compatible(
                    LinearBinding {
                        weight: &weight,
                        mode,
                    },
                    opt_in,
                )
                .is_ok()
            };
            assert!(
                eligible(LinearMode::WeightOnly, false),
                "{kind:?} weight-only"
            );
            assert!(
                !eligible(LinearMode::Prepared, false),
                "{kind:?} default prepared"
            );
            assert_eq!(
                eligible(LinearMode::Prepared, true),
                weight.uses_q8_k() || kind == crate::GGMLType::Q1_0,
                "{kind:?} opt-in prepared"
            );
            assert!(!eligible(LinearMode::Forward, true), "{kind:?} forward");
        }
    }

    #[test]
    fn weight_only_executor_accepts_device_decoder_formats() {
        use crate::GGMLType;
        for kind in [
            GGMLType::Q5_0,
            GGMLType::Q5_1,
            GGMLType::Q2K,
            GGMLType::Q3K,
            GGMLType::IQ2_XXS,
            GGMLType::IQ3_XXS,
            GGMLType::IQ2_XS,
            GGMLType::IQ2_S,
            GGMLType::IQ3_S,
            GGMLType::IQ1_S,
            GGMLType::IQ1_M,
            GGMLType::Q1_0,
            GGMLType::NVFP4,
            GGMLType::IQ4_NL,
            GGMLType::IQ4_XS,
        ] {
            let (block, bytes) = kind.type_traits();
            let data = vec![0u8; bytes];
            let weight = weight_for(kind, block, &data);
            let binding = LinearBinding {
                weight: &weight,
                mode: LinearMode::WeightOnly,
            };
            let executor = LinearExecutor::new(ComputePolicy::Cpu, vec![binding], 1, pool());
            assert!(executor.is_ok(), "{kind:?}: {:?}", executor.err());
        }

        let data = vec![0u8; 32];
        let weight =
            Weight::from_quantized(QuantizedTensor::from_bytes(&data, GGMLType::I2_S, 128, 1));
        let binding = LinearBinding {
            weight: &weight,
            mode: LinearMode::WeightOnly,
        };
        assert!(LinearExecutor::new(ComputePolicy::Cpu, vec![binding], 1, pool()).is_err());
    }

    /// The device check has to see a projection the device got wrong, and the
    /// CPU repair has to turn it into the numbers the CPU would have produced.
    #[cfg(feature = "vulkan")]
    #[test]
    fn the_device_check_catches_a_wrong_projection_and_the_cpu_repair_fixes_it() {
        // A 2x2 BF16 identity, so the projection of (1, 2) is (1, 2).
        let mut bytes = Vec::new();
        for value in [1.0f32, 0.0, 0.0, 1.0] {
            bytes.extend_from_slice(&crate::ops::f32_to_bf16(value).to_le_bytes());
        }
        let weight = Weight::from_quantized(QuantizedTensor::BF16(BF16Weight {
            bytes: &bytes,
            n_in: 2,
            n_out: 2,
        }));
        // BF16 is a prepared format, the way the Iris DiT binds it.
        let binding = LinearBinding {
            weight: &weight,
            mode: LinearMode::Prepared,
        };
        let mut executor =
            LinearExecutor::new(ComputePolicy::Cpu, vec![binding], 2, pool()).unwrap();
        let input = [1.0f32, 2.0];
        let mut good = vec![0.0f32; 2];
        executor
            .run_group([executor.id(0).unwrap()], &input, 1, [&mut good])
            .unwrap();
        assert_eq!(good, vec![1.0, 2.0]);

        // A device that hands back the numbers of an earlier call.
        let mut wrong = vec![9.0f32, 9.0];
        assert!(!executor.group_matches_cpu(&[binding], &input, 1, &[&mut wrong]));
        // The CPU recomputation turns it into the right numbers.
        executor
            .recompute_group_on_cpu(&[binding], &input, 1, &mut [&mut wrong])
            .unwrap();
        assert_eq!(wrong, good);
    }

    #[test]
    fn tiny_auto_executor_stays_cpu_across_row_sizes() {
        #[cfg(feature = "vulkan")]
        if crate::ops::kernel::vulkan::min_gpu_matmul_outputs() <= 6 {
            return;
        }
        let a = Weight::from_quantized(QuantizedTensor::F32 {
            data: vec![2.0, 3.0],
            n_in: 2,
            n_out: 1,
        });
        let b = Weight::from_quantized(QuantizedTensor::F32 {
            data: vec![1.0, -1.0, 4.0, 0.5],
            n_in: 2,
            n_out: 2,
        });
        let mut executor = LinearExecutor::new(
            ComputePolicy::Auto,
            [&a, &b]
                .map(|weight| LinearBinding {
                    weight,
                    mode: LinearMode::Prepared,
                })
                .to_vec(),
            3,
            pool(),
        )
        .unwrap();
        assert!(!executor.uses_vulkan());
        let ids = [executor.id(0).unwrap(), executor.id(1).unwrap()];
        let input = [4.0, 5.0, 1.0, 2.0, -2.0, 1.0];
        for rows in [1, 3, 2, 1] {
            let mut out_a = vec![f32::NAN; rows];
            let mut out_b = vec![f32::NAN; rows * 2];
            assert_eq!(
                executor
                    .run_group(ids, &input[..rows * 2], rows, [&mut out_a, &mut out_b])
                    .unwrap(),
                [UsedBackend::Cpu; 2],
            );
            assert_eq!(out_a, [23.0, 8.0, -1.0][..rows]);
            assert_eq!(out_b, [-1.0, 18.5, -1.0, 5.0, -3.0, -7.5][..rows * 2]);
        }
    }

    #[cfg(feature = "vulkan")]
    #[test]
    fn auto_gpu_threshold_preserves_forced_vulkan_and_configured_boundary() {
        let minimum = crate::ops::kernel::vulkan::min_gpu_matmul_outputs();
        assert!(!use_vulkan_for_outputs(ComputePolicy::Cpu, usize::MAX));
        assert!(use_vulkan_for_outputs(ComputePolicy::Vulkan, 1));
        assert!(use_vulkan_for_outputs(ComputePolicy::Auto, minimum));
        if minimum > 0 {
            assert!(!use_vulkan_for_outputs(ComputePolicy::Auto, minimum - 1));
        }
    }

    #[cfg(feature = "vulkan")]
    #[test]
    #[ignore = "requires a Vulkan device"]
    fn auto_gpu_threshold_interleaves_rows_and_mixed_group_sizes() {
        let minimum = crate::ops::kernel::vulkan::min_gpu_matmul_outputs();
        if minimum <= 128 || crate::ops::scalar_mode() {
            return;
        }
        let rows = minimum.div_ceil(128);
        let big = Weight::from_quantized(QuantizedTensor::F32 {
            data: [1.0, 2.0, 3.0, 4.0].repeat(128),
            n_in: 4,
            n_out: 128,
        });
        let small = Weight::from_quantized(QuantizedTensor::F32 {
            data: vec![1.0, 0.0, 0.0, 1.0],
            n_in: 4,
            n_out: 1,
        });
        let mut executor = LinearExecutor::new(
            ComputePolicy::Auto,
            [&big, &small]
                .map(|weight| LinearBinding {
                    weight,
                    mode: LinearMode::Prepared,
                })
                .to_vec(),
            rows,
            pool(),
        )
        .unwrap();
        assert!(executor.uses_vulkan());
        let context = crate::ops::float::shared_vulkan_context().unwrap();
        let ids = [executor.id(0).unwrap(), executor.id(1).unwrap()];
        for actual_rows in [1, rows, 1, rows] {
            let before = context.submission_count();
            let mut out_big = vec![f32::NAN; actual_rows * 128];
            let mut out_small = vec![f32::NAN; actual_rows];
            let expected = if actual_rows == rows {
                UsedBackend::Vulkan
            } else {
                UsedBackend::Cpu
            };
            assert_eq!(
                executor
                    .run_group(
                        ids,
                        &vec![1.0; actual_rows * 4],
                        actual_rows,
                        [&mut out_big, &mut out_small],
                    )
                    .unwrap(),
                [expected; 2]
            );
            assert_eq!(out_big, vec![10.0; actual_rows * 128]);
            assert_eq!(out_small, vec![2.0; actual_rows]);
            if expected == UsedBackend::Cpu {
                assert_eq!(context.submission_count(), before);
            } else {
                assert!(context.submission_count() > before);
            }
            assert!(executor.uses_vulkan());
        }
        let before = context.submission_count();
        let mut output = vec![f32::NAN; rows];
        assert_eq!(
            executor
                .run(ids[1], &vec![1.0; rows * 4], rows, &mut output)
                .unwrap(),
            UsedBackend::Cpu
        );
        assert_eq!(output, vec![2.0; rows]);
        assert_eq!(context.submission_count(), before);
    }

    #[cfg(feature = "vulkan")]
    #[test]
    #[ignore = "requires a Vulkan device"]
    fn linear_gpu_group_preserves_mixed_formats_across_batches() {
        fn check<const N: usize>(
            executor: &mut LinearExecutor<'_, '_>,
            ids: [LinearId; 2],
            input: &[f32],
            rows: usize,
        ) {
            let mut outputs: [Vec<f32>; N] = std::array::from_fn(|_| vec![f32::NAN; rows * 128]);
            let backends = executor
                .run_group(
                    std::array::from_fn(|i| ids[i % 2]),
                    input,
                    rows,
                    outputs.each_mut().map(|output| output.as_mut_slice()),
                )
                .unwrap();
            assert_eq!(backends, [UsedBackend::Vulkan; N]);
            for (index, output) in outputs.iter().enumerate() {
                let expected = if index % 2 == 0 { 30.0 } else { 70.0 };
                assert!(output.iter().all(|&v| (v - expected).abs() < 1e-5));
            }
        }

        let a = Weight::from_quantized(QuantizedTensor::F32 {
            data: [1.0, 2.0, 3.0, 4.0].repeat(128),
            n_in: 4,
            n_out: 128,
        });
        let bytes: Vec<_> = [5.0, 6.0, 7.0, 8.0]
            .repeat(128)
            .into_iter()
            .flat_map(|v| crate::ops::f32_to_bf16(v).to_le_bytes())
            .collect();
        let b = Weight::from_quantized(QuantizedTensor::from_bytes(
            &bytes,
            crate::GGMLType::BF16,
            4,
            128,
        ));
        let rows = crate::ops::kernel::vulkan::min_gpu_matmul_outputs()
            .div_ceil(128)
            .max(1);
        for policy in [ComputePolicy::Auto, ComputePolicy::Vulkan] {
            let mut executor = LinearExecutor::new(
                policy,
                [&a, &b]
                    .map(|weight| LinearBinding {
                        weight,
                        mode: LinearMode::Prepared,
                    })
                    .to_vec(),
                rows,
                pool(),
            )
            .unwrap();
            let ids = [executor.id(0).unwrap(), executor.id(1).unwrap()];
            let input = [1.0, 2.0, 3.0, 4.0].repeat(rows);
            check::<4>(&mut executor, ids, &input, rows);
            check::<7>(&mut executor, ids, &input, rows);
            check::<9>(&mut executor, ids, &input, rows);
            check::<2>(&mut executor, ids, &input, rows);
        }
    }

    #[cfg(feature = "vulkan")]
    #[test]
    #[ignore = "requires a Vulkan device"]
    fn linear_gpu_group_computes_outputs_wider_than_the_first_projection() {
        let widths = [1, 65, 129];
        let rows = crate::ops::kernel::vulkan::min_gpu_matmul_outputs()
            .div_ceil(129)
            .max(1);
        for format in [
            crate::GGMLType::F32,
            crate::GGMLType::BF16,
            crate::GGMLType::F16,
        ] {
            let storage: Vec<Vec<u8>> = widths
                .iter()
                .map(|&width| match format {
                    crate::GGMLType::F32 => 1.0f32.to_le_bytes().repeat(4 * width),
                    crate::GGMLType::BF16 => {
                        crate::ops::f32_to_bf16(1.0).to_le_bytes().repeat(4 * width)
                    }
                    crate::GGMLType::F16 => {
                        crate::ops::f32_to_f16(1.0).to_le_bytes().repeat(4 * width)
                    }
                    _ => unreachable!(),
                })
                .collect();
            let weights: Vec<_> = storage
                .iter()
                .zip(widths)
                .map(|(bytes, width)| {
                    Weight::from_quantized(QuantizedTensor::from_bytes(bytes, format, 4, width))
                })
                .collect();
            for policy in [ComputePolicy::Auto, ComputePolicy::Vulkan] {
                let mut executor = LinearExecutor::new(
                    policy,
                    weights
                        .iter()
                        .map(|weight| LinearBinding {
                            weight,
                            mode: LinearMode::Prepared,
                        })
                        .collect(),
                    rows,
                    pool(),
                )
                .unwrap();
                let ids = std::array::from_fn(|i| executor.id(i).unwrap());
                for count in [rows, 1, rows] {
                    let mut outputs = widths.map(|width| vec![f32::NAN; count * width]);
                    let expected = if use_vulkan_for_outputs(policy, count * 129) {
                        UsedBackend::Vulkan
                    } else {
                        UsedBackend::Cpu
                    };
                    assert_eq!(
                        executor
                            .run_group(
                                ids,
                                &vec![1.0; count * 4],
                                count,
                                outputs.each_mut().map(|output| output.as_mut_slice()),
                            )
                            .unwrap(),
                        [expected; 3]
                    );
                    for (width, output) in widths.iter().zip(&outputs) {
                        for (index, &value) in output.iter().enumerate() {
                            assert!(
                                (value - 4.0).abs() < 1e-5,
                                "{format:?} {policy:?} rows={count} width={width} index={index}: {value}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[cfg(feature = "vulkan")]
    #[test]
    #[ignore = "requires a Vulkan device: checks the CPU BF16 dot contract of the grouped executor"]
    fn grouped_bf16_dot_contract_matches_the_cpu_kernel_bit_for_bit() {
        crate::ops::enable_gpu();
        assert!(
            crate::ops::get_vulkan_context().is_some(),
            "Vulkan device required"
        );
        let n_in = 256usize;
        let widths = [1024usize, 256, 256];
        let rows = 40usize;
        // Deterministic BF16 weights with a few mantissa bits set.
        let mut state = 0x9e37_79b9u32;
        let mut storages = Vec::new();
        for width in widths {
            let mut bytes = vec![0u8; n_in * width * 2];
            for chunk in bytes.chunks_exact_mut(2) {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let bits = ((state >> 17) & 0x3f) | 0x3c00;
                chunk[0] = (bits & 0xff) as u8;
                chunk[1] = (bits >> 8) as u8;
            }
            storages.push(Box::leak(bytes.into_boxed_slice()) as &'static [u8]);
        }
        let weights: Vec<_> = storages
            .iter()
            .zip(widths)
            .map(|(bytes, width)| {
                Weight::from_quantized(QuantizedTensor::from_bytes(
                    bytes,
                    crate::GGMLType::BF16,
                    n_in,
                    width,
                ))
            })
            .collect();
        let input: Vec<f32> = (0..rows * n_in)
            .map(|index| ((index % 29) as f32 - 14.0) / 32.0)
            .collect();
        let mut executor = LinearExecutor::new(
            ComputePolicy::Auto,
            weights
                .iter()
                .map(|weight| LinearBinding {
                    weight,
                    mode: LinearMode::Prepared,
                })
                .collect(),
            rows,
            pool(),
        )
        .unwrap()
        .with_cpu_dot_contract();
        assert!(executor.uses_vulkan());
        let ids = std::array::from_fn(|i| executor.id(i).unwrap());
        let mut outputs = widths.map(|width| vec![f32::NAN; rows * width]);
        assert_eq!(
            executor
                .run_group(
                    ids,
                    &input,
                    rows,
                    outputs.each_mut().map(|output| output.as_mut_slice()),
                )
                .unwrap(),
            [UsedBackend::Vulkan; 3]
        );
        // The CPU kernel `YuE2Weight::matmul_bf16_cpu` reduces four rows at a
        // time against one weight load. The dot contract exists so the device
        // reproduces that F32 reduction exactly; the caller rounds the result
        // back to BF16 afterwards, as the CPU path does.
        for ((output, bytes), width) in outputs.iter().zip(&storages).zip(widths) {
            for row in (0..rows).step_by(4) {
                let row_input = &input[row * n_in..(row + 4) * n_in];
                for column in 0..width {
                    let weight = &bytes[column * n_in * 2..(column + 1) * n_in * 2];
                    let sums = crate::ops::dot_bf16_f32_4(row_input, weight, n_in);
                    for (offset, sum) in sums.into_iter().enumerate() {
                        let actual = output[(row + offset) * width + column];
                        assert_eq!(
                            sum.to_bits(),
                            actual.to_bits(),
                            "width={width} row={} column={column}",
                            row + offset
                        );
                    }
                }
            }
        }
    }

    #[test]
    #[ignore = "run in a fresh process with RMI_SCALAR=1"]
    fn scalar_linear_selection_does_not_initialize_a_device() {
        assert!(crate::ops::scalar_mode());
        let weight = Weight::from_quantized(QuantizedTensor::F32 {
            data: vec![2.0, 3.0],
            n_in: 2,
            n_out: 1,
        });
        for policy in [ComputePolicy::Auto, ComputePolicy::Vulkan] {
            let mut executor = LinearExecutor::new(
                policy,
                vec![LinearBinding {
                    weight: &weight,
                    mode: LinearMode::Prepared,
                }],
                1,
                pool(),
            )
            .unwrap();
            assert!(!executor.uses_vulkan());
            let mut output = [f32::NAN];
            assert_eq!(
                executor
                    .run(executor.id(0).unwrap(), &[4.0, 5.0], 1, &mut output)
                    .unwrap(),
                UsedBackend::Cpu
            );
            assert_eq!(output, [23.0]);
        }
    }

    #[cfg(feature = "vulkan")]
    #[test]
    #[ignore = "requires a Vulkan device"]
    fn rounded_bf16_prepared_linear_matches_cpu_with_tails() {
        const WIDTH: usize = 261;
        const OUTPUTS: usize = 65;
        const ROWS: usize = 3;
        let bytes: Vec<u8> = (0..WIDTH * OUTPUTS)
            .flat_map(|index| {
                crate::ops::f32_to_bf16(((index * 17 % 97) as f32 - 48.0) / 19.0).to_le_bytes()
            })
            .collect();
        let rounded = Weight {
            kernel: Box::new(crate::ops::kernel::bf16::BF16Kernel::with_bf16_input(
                &bytes,
            )),
            ggml_type: crate::GGMLType::BF16,
            n_in: WIDTH,
            n_out: OUTPUTS,
        };
        let input: Vec<_> = (0..ROWS * WIDTH)
            .map(|index| ((index * 43 % 191) as f32 - 95.0) / 37.0)
            .collect();
        let run = |policy| {
            let mut executor = LinearExecutor::new(
                policy,
                vec![LinearBinding {
                    weight: &rounded,
                    mode: LinearMode::Prepared,
                }],
                ROWS,
                pool(),
            )
            .unwrap();
            let mut output = vec![0.0; ROWS * OUTPUTS];
            let backend = executor
                .run(executor.id(0).unwrap(), &input, ROWS, &mut output)
                .unwrap();
            (backend, output)
        };
        let (cpu_backend, expected) = run(ComputePolicy::Cpu);
        let (gpu_backend, actual) = run(ComputePolicy::Vulkan);
        assert_eq!(cpu_backend, UsedBackend::Cpu);
        assert_eq!(gpu_backend, UsedBackend::Vulkan);
        assert_eq!(
            actual.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        let raw = crate::ops::kernel::bf16::BF16Kernel::new(&bytes);
        let mut unrounded = vec![0.0; OUTPUTS];
        crate::ops::kernel::Kernel::forward(&raw, &input[..WIDTH], &mut unrounded, WIDTH, OUTPUTS);
        assert!(unrounded
            .iter()
            .zip(&expected)
            .any(|(a, b)| a.to_bits() != b.to_bits()));
    }

    #[cfg(feature = "vulkan")]
    #[test]
    #[ignore = "requires a Vulkan device"]
    fn parallel_bf16_projections_cover_uneven_groups_and_tails() {
        crate::ops::enable_gpu();
        let widths = [3, 7, 4];
        let k = 67;
        let storage = widths.map(|n| {
            (0..n * k)
                .flat_map(|i| {
                    let w = ((i * 79 + n) % 173) as f32 / 64.0 - 1.0;
                    crate::ops::f32_to_bf16(w).to_le_bytes()
                })
                .collect::<Vec<_>>()
        });
        let weights = [0, 1, 2].map(|i| {
            Weight::from_quantized(QuantizedTensor::from_bytes(
                &storage[i],
                crate::GGMLType::BF16,
                k,
                widths[i],
            ))
        });
        let bindings = weights.each_ref().map(LinearBinding::weight_only).to_vec();
        let mut gpu = LinearExecutor::new(ComputePolicy::Vulkan, bindings, 9, pool())
            .unwrap()
            .with_parallel_bf16();
        let ids = std::array::from_fn(|i| gpu.id(i).unwrap());
        for rows in [1, 3, 4, 5, 9] {
            let input: Vec<_> = (0..rows * k).map(|i| (i as f32 * 0.137).sin()).collect();
            let mut group = widths.map(|n| vec![f32::NAN; n * rows]);
            assert_eq!(
                gpu.run_group(ids, &input, rows, group.each_mut().map(Vec::as_mut_slice))
                    .unwrap(),
                [UsedBackend::Vulkan; 3]
            );
            for (i, n) in widths.into_iter().enumerate() {
                let mut single = vec![f32::NAN; n * rows];
                assert_eq!(
                    gpu.run(ids[i], &input, rows, &mut single).unwrap(),
                    UsedBackend::Vulkan
                );
                for (row, x) in input.chunks_exact(k).enumerate() {
                    for (col, w) in storage[i].chunks_exact(2 * k).enumerate() {
                        let expected: f64 = x
                            .iter()
                            .zip(w.chunks_exact(2))
                            .map(|(&v, bytes)| {
                                let bits = u16::from_le_bytes([bytes[0], bytes[1]]);
                                f64::from(v) * f64::from(f32::from_bits(u32::from(bits) << 16))
                            })
                            .sum();
                        let index = row * n + col;
                        for value in [group[i][index], single[index]] {
                            assert!(
                                (f64::from(value) - expected).abs() < 1e-4,
                                "{value} vs {expected}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[cfg(feature = "vulkan")]
    #[test]
    #[ignore = "requires a Vulkan device"]
    fn tiled_q4_0_weight_only_handles_grouped_and_partial_tiles() {
        const WIDTH: usize = 96;
        let columns = [67, 79];
        let bytes = columns.map(|count| {
            let mut data = Vec::new();
            for block in 0..count * (WIDTH / 32) {
                let scale = (block % 11 + 1) as f32 / 128.0;
                data.extend(crate::ops::f32_to_f16(scale).to_le_bytes());
                data.extend((0..16).map(|i| (block * 43 + i * 23) as u8));
            }
            data
        });
        let weights = [0, 1].map(|i| {
            Weight::from_quantized(QuantizedTensor::from_bytes(
                &bytes[i],
                crate::GGMLType::Q4_0,
                WIDTH,
                columns[i],
            ))
        });
        let bindings = weights.each_ref().map(LinearBinding::weight_only).to_vec();
        let mut cpu =
            LinearExecutor::new(ComputePolicy::Cpu, bindings.clone(), 64, pool()).unwrap();
        let mut gpu = LinearExecutor::new(ComputePolicy::Vulkan, bindings, 64, pool())
            .unwrap()
            .with_tiled_weight_only();
        let ids = [gpu.id(0).unwrap(), gpu.id(1).unwrap()];
        for rows in [1, 6, 8, 9, 31, 32, 39, 64] {
            let input: Vec<_> = (0..rows * WIDTH)
                .map(|i| ((i * 137 % 263) as f32 - 130.0) / 83.0)
                .collect();
            let mut grouped = columns.map(|cols| vec![f32::NAN; rows * cols]);
            let used = gpu
                .run_group(ids, &input, rows, grouped.each_mut().map(Vec::as_mut_slice))
                .unwrap();
            assert_eq!(used, [UsedBackend::Vulkan; 2]);
            for (i, group) in grouped.iter().enumerate() {
                let mut expected = vec![0.0; group.len()];
                let mut single = vec![f32::NAN; group.len()];
                cpu.run(cpu.id(i).unwrap(), &input, rows, &mut expected)
                    .unwrap();
                assert_eq!(
                    gpu.run(ids[i], &input, rows, &mut single).unwrap(),
                    UsedBackend::Vulkan
                );
                for (index, &reference) in expected.iter().enumerate() {
                    for actual in [single[index], group[index]] {
                        assert!(
                            (actual - reference).abs() <= 2e-5,
                            "rows={rows} weight={i} index={index}: {actual} vs {reference}"
                        );
                    }
                }
            }
        }
        // With RUST_GPU_DISPATCH_TRACE=1 and this test run in isolation, two
        // sizes of tile cover three short batches and five longer ones.
        // Each batch records one grouped and two single projections.
        crate::vulkan::dump_dispatch_trace();
    }

    #[test]
    fn f16_weight_only_linear_preserves_wide_activations() {
        let bytes: Vec<_> = [0.5, -0.25]
            .into_iter()
            .flat_map(|value| crate::ops::f32_to_f16(value).to_le_bytes())
            .collect();
        let weight = Weight::from_quantized(QuantizedTensor::F16(F16Weight {
            bytes: &bytes,
            n_in: 2,
            n_out: 1,
        }));
        let mut executor = LinearExecutor::new(
            ComputePolicy::Cpu,
            vec![LinearBinding {
                weight: &weight,
                mode: LinearMode::WeightOnly,
            }],
            1,
            pool(),
        )
        .unwrap();
        let mut output = [f32::NAN];
        executor
            .run(executor.id(0).unwrap(), &[131_072.0, 4.0], 1, &mut output)
            .unwrap();
        assert!((output[0] - 65_535.0).abs() <= 1e-3, "{output:?}");
    }

    #[cfg(feature = "vulkan")]
    #[test]
    #[ignore = "requires a Vulkan device"]
    fn weight_only_projections_remain_available_without_fused_gelu() {
        let bytes = crate::ops::f32_to_f16(0.25).to_le_bytes().repeat(16);
        let weight = Weight::from_quantized(QuantizedTensor::F16(F16Weight {
            bytes: &bytes,
            n_in: 4,
            n_out: 4,
        }));
        let mut gpu = LinearExecutor::new(
            ComputePolicy::Vulkan,
            vec![LinearBinding {
                weight: &weight,
                mode: LinearMode::WeightOnly,
            }],
            1,
            pool(),
        )
        .unwrap();
        let id = gpu.id(0).unwrap();
        let mut output = [f32::NAN; 4];
        assert!(matches!(
            gpu.run(id, &[1.0, f32::NAN, 1.0, 1.0], 1, &mut output),
            Err(ComputeError::InvalidInput(_))
        ));
        let fused = gpu
            .feed_forward(id, id, None, None, &[1.0; 4], 1, &mut output)
            .unwrap();
        assert_eq!(
            fused,
            gpu.vulkan_context().unwrap().supports_shader_float64()
        );
        if fused {
            let expected = crate::ops::gelu(1.0);
            assert!(output.iter().all(|v| (v - expected).abs() < 1e-5));
        } else {
            assert!(output.iter().all(|v| v.is_nan()));
        }
        let backend = gpu.run(id, &[1.0; 4], 1, &mut output).unwrap();
        assert_eq!(backend, UsedBackend::Vulkan);
        assert!(output.iter().all(|v| (v - 1.0).abs() < 1e-6));
    }

    #[test]
    fn f16_linear_modes_preserve_existing_rounding() {
        let bytes: Vec<_> = (0..64)
            .flat_map(|i| crate::ops::f32_to_f16((i as f32 - 31.0) / 17.0).to_le_bytes())
            .collect();
        let weight = Weight::from_quantized(QuantizedTensor::F16(F16Weight {
            bytes: &bytes,
            n_in: 32,
            n_out: 2,
        }));
        let input: Vec<_> = (0..96).map(|i| 1.0 + (i as f32 - 47.0) / 65536.0).collect();
        for mode in [
            LinearMode::Prepared,
            LinearMode::Forward,
            LinearMode::F16Strict,
            LinearMode::F16StrictDeviceWeightOnly,
        ] {
            let mut executor = LinearExecutor::new(
                ComputePolicy::Cpu,
                vec![LinearBinding {
                    weight: &weight,
                    mode,
                }],
                3,
                pool(),
            )
            .unwrap();
            let mut actual = [f32::NAN; 6];
            let mut expected = [0.0; 6];
            for (input, output) in input.chunks_exact(32).zip(expected.chunks_exact_mut(2)) {
                match mode {
                    LinearMode::Prepared => {
                        weight
                            .kernel
                            .forward_prepared(input, &[], &[], None, output, 32, 2, 0, 1)
                    }
                    LinearMode::Forward => weight.kernel.forward(input, output, 32, 2),
                    LinearMode::WeightOnly => unreachable!(),
                    LinearMode::F16Strict | LinearMode::F16StrictDeviceWeightOnly => {
                        assert!(weight.kernel.forward_f16_strict(input, output, 32, 2))
                    }
                }
            }
            assert_eq!(
                executor
                    .run(executor.id(0).unwrap(), &input, 3, &mut actual)
                    .unwrap(),
                UsedBackend::Cpu
            );
            assert_eq!(
                actual.map(f32::to_bits),
                expected.map(f32::to_bits),
                "{mode:?}"
            );
        }
    }

    #[test]
    fn f16_weight_only_keeps_f32_activations() {
        let (width, rows) = (32, 3);
        let bytes = [crate::ops::f32_to_f16(1.0).to_le_bytes(); 32].concat();
        let weight = Weight::from_quantized(QuantizedTensor::F16(F16Weight {
            bytes: &bytes,
            n_in: width,
            n_out: 1,
        }));
        let linear = crate::ops::nn::Linear::from_weight(weight, None).unwrap();
        let mut executor = LinearExecutor::new(
            ComputePolicy::Cpu,
            vec![linear.weight_only_binding()],
            rows,
            pool(),
        )
        .unwrap();
        let value = 1.0 + 1.0 / 4096.0;
        let input = vec![value; width * rows];
        let mut output = [0.0; 3];
        executor
            .run(executor.id(0).unwrap(), &input, rows, &mut output)
            .unwrap();
        let expected = value * width as f32;
        assert!(
            output.iter().all(|&v| (v - expected).abs() < 1e-6),
            "{output:?}"
        );
    }

    #[test]
    fn linear_executor_rejects_invalid_shape_before_dispatch() {
        let weight = Weight::from_quantized(QuantizedTensor::F32 {
            data: vec![2.0; 6],
            n_in: 3,
            n_out: 2,
        });
        let bindings = || {
            vec![LinearBinding {
                weight: &weight,
                mode: LinearMode::Prepared,
            }]
        };
        let mut executor = LinearExecutor::new(ComputePolicy::Cpu, bindings(), 3, pool()).unwrap();
        let other = LinearExecutor::new(ComputePolicy::Cpu, bindings(), 3, pool()).unwrap();
        let id = executor.id(0).unwrap();
        let mut output = [123.0; 2];
        for (id, rows, input) in [
            (id, 0, &[][..]),
            (id, usize::MAX, &[][..]),
            (id, 1, &[1.0][..]),
            (other.id(0).unwrap(), 1, &[1.0; 3][..]),
        ] {
            assert!(executor.run(id, input, rows, &mut output).is_err());
            assert_eq!(output, [123.0; 2]);
        }
        let mut short = [456.0];
        assert!(executor
            .run_group([id, id], &[1.0; 3], 1, [&mut output, &mut short])
            .is_err());
        assert_eq!(output, [123.0; 2]);
        assert_eq!(short, [456.0]);
        assert!(executor.id(1).is_err());
        assert!(LinearExecutor::new(ComputePolicy::Cpu, bindings(), usize::MAX, pool()).is_err());
        executor.run(id, &[1.0; 3], 1, &mut output).unwrap();
        assert_eq!(output, [6.0; 2]);
    }

    #[test]
    fn linear_executor_preserves_cpu_modes_and_grouped_quantization() {
        use crate::ops::kernel::Kernel;
        use std::sync::Mutex;
        struct Observed(Arc<Mutex<Vec<usize>>>);
        impl Kernel for Observed {
            fn forward_prequantized(
                &self,
                q8: &[u8],
                _: &[f32],
                out: &mut [f32],
                _: usize,
                _: usize,
                ith: usize,
                _: usize,
            ) {
                if ith == 0 {
                    self.0.lock().unwrap().push(q8.as_ptr() as usize);
                    out[0] = q8[0] as i8 as f32;
                }
            }
        }
        let seen = Arc::new(Mutex::new(Vec::new()));
        let weight = Weight {
            kernel: Box::new(Observed(seen.clone())),
            ggml_type: crate::GGMLType::Q8_0,
            n_in: 32,
            n_out: 1,
        };
        let mut executor = LinearExecutor::new(
            ComputePolicy::Cpu,
            vec![LinearBinding {
                weight: &weight,
                mode: LinearMode::Prepared,
            }],
            3,
            pool(),
        )
        .unwrap();
        let id = executor.id(0).unwrap();
        let (mut a, mut b) = ([0.0; 3], [0.0; 3]);
        executor
            .run_group([id, id], &[1.0; 96], 3, [&mut a, &mut b])
            .unwrap();
        assert_eq!(a, [127.0; 3]);
        assert_eq!(a, b);
        let seen = seen.lock().unwrap();
        assert_eq!(seen.len(), 6);
        for pair in seen.chunks_exact(2) {
            assert_eq!(pair[0], pair[1]);
        }
    }

    #[test]
    fn linear_executor_auto_falls_back_without_partial_output() {
        let weight = Weight::from_quantized(QuantizedTensor::F32 {
            data: vec![2.0, 3.0],
            n_in: 2,
            n_out: 1,
        });
        let mut executor = LinearExecutor::new(
            ComputePolicy::Auto,
            vec![LinearBinding {
                weight: &weight,
                mode: LinearMode::Forward,
            }],
            1,
            pool(),
        )
        .unwrap();
        let mut out = [123.0];
        executor
            .run(executor.id(0).unwrap(), &[4.0, 5.0], 1, &mut out)
            .unwrap();
        assert_eq!(out, [23.0]);
        assert!(LinearExecutor::new(
            ComputePolicy::Cpu,
            vec![LinearBinding {
                weight: &weight,
                mode: LinearMode::F16Strict
            }],
            1,
            pool()
        )
        .is_err());
    }

    #[cfg(feature = "vulkan")]
    #[test]
    #[ignore = "requires a Vulkan device"]
    fn f16_prepared_device_preserves_half_accumulation_bits() {
        if !crate::ops::has_neon() {
            return;
        }
        for n_in in [32, 256, 512, 2048] {
            let bytes: Vec<_> = (0..n_in * 9)
                .flat_map(|i| {
                    crate::ops::f32_to_f16(((i * 17 % 101) as f32 - 50.0) / 47.0).to_le_bytes()
                })
                .collect();
            let weight = Weight::from_quantized(QuantizedTensor::F16(F16Weight {
                bytes: &bytes,
                n_in,
                n_out: 9,
            }));
            let bindings = vec![LinearBinding {
                weight: &weight,
                mode: LinearMode::Prepared,
            }];
            let mut cpu =
                LinearExecutor::new(ComputePolicy::Cpu, bindings.clone(), 64, pool()).unwrap();
            let mut gpu = LinearExecutor::new(ComputePolicy::Vulkan, bindings, 64, pool()).unwrap();
            for rows in [1, 3, 64] {
                let input: Vec<_> = (0..rows * n_in)
                    .map(|i| ((i * 29 % 251) as f32 - 125.0) / 97.0)
                    .collect();
                let mut expected = vec![0.0; rows * 9];
                let mut actual = expected.clone();
                cpu.run(cpu.id(0).unwrap(), &input, rows, &mut expected)
                    .unwrap();
                assert_eq!(
                    gpu.run(gpu.id(0).unwrap(), &input, rows, &mut actual)
                        .unwrap(),
                    UsedBackend::Vulkan
                );
                for (i, (&a, &b)) in actual.iter().zip(&expected).enumerate() {
                    assert_eq!(
                        a.to_bits(),
                        b.to_bits(),
                        "n_in={n_in} rows={rows} index={i}: {a} vs {b}"
                    );
                }
            }
        }
    }

    #[cfg(feature = "vulkan")]
    #[test]
    #[ignore = "requires a Vulkan device"]
    fn linear_device_failure_falls_back_only_for_auto() {
        let n_out = crate::ops::kernel::vulkan::min_gpu_matmul_outputs().max(1);
        let weight = Weight::from_quantized(QuantizedTensor::F32 {
            data: [2.0, 3.0].repeat(n_out),
            n_in: 2,
            n_out,
        });
        let context = crate::vulkan::leaked_test_context();
        for policy in [ComputePolicy::Auto, ComputePolicy::Vulkan] {
            let mut executor = LinearExecutor::new(
                ComputePolicy::Cpu,
                vec![LinearBinding {
                    weight: &weight,
                    mode: LinearMode::Prepared,
                }],
                1,
                pool(),
            )
            .unwrap();
            executor.policy = policy;
            let mut runtime =
                crate::vulkan::ops::BatchedLinearRuntime::new(context, 1, 2, n_out, 2).unwrap();
            runtime.begin_commands = |_| Err(crate::vulkan::VulkanError::Timeout);
            executor.runtime = Some(runtime);
            let mut out = vec![123.0; n_out];
            let before = context.submission_count();
            let result = executor.run(executor.id(0).unwrap(), &[4.0, 5.0], 1, &mut out);
            if policy == ComputePolicy::Auto {
                assert_eq!(result.unwrap(), UsedBackend::Cpu);
                assert_eq!(out, vec![23.0; n_out]);
                assert!(executor.runtime.is_none());
            } else {
                assert!(matches!(result, Err(ComputeError::Device(_))));
                assert_eq!(out, vec![123.0; n_out]);
            }
            assert_eq!(context.submission_count(), before);
        }
    }
    fn check_relu_projection_pair(policy: ComputePolicy) {
        let first = Weight::from_quantized(QuantizedTensor::F32 {
            data: vec![1.0, 0.0, 0.0, 1.0, 1.0, 1.0],
            n_in: 2,
            n_out: 3,
        });
        let second = Weight::from_quantized(QuantizedTensor::F32 {
            data: vec![1.0, -1.0, 2.0],
            n_in: 3,
            n_out: 1,
        });
        let mut executor = LinearExecutor::new(
            policy,
            [&first, &second]
                .map(|weight| LinearBinding {
                    weight,
                    mode: LinearMode::Forward,
                })
                .to_vec(),
            2,
            pool(),
        )
        .unwrap();
        let ids = [executor.id(0).unwrap(), executor.id(1).unwrap()];
        #[cfg(feature = "vulkan")]
        let context = executor.vulkan_context();
        #[cfg(feature = "vulkan")]
        let before = context.map(|context| context.compute_stats());
        let mut output = [f32::NAN; 2];
        executor
            .run_relu_pair(
                ids,
                &[-2.0, 1.0, 2.0, -1.0],
                &[1.0, -2.0, 3.0],
                2,
                &mut output,
            )
            .unwrap();
        assert_eq!(output, [4.0, 11.0]);
        #[cfg(feature = "vulkan")]
        if policy == ComputePolicy::Vulkan {
            let before = before.unwrap();
            let after = context.unwrap().compute_stats();
            assert_eq!(
                after.submissions
                    - before.submissions
                    - (after.transfer_submissions - before.transfer_submissions),
                1
            );
        }
    }

    #[test]
    fn relu_projection_pair_matches_cpu() {
        check_relu_projection_pair(ComputePolicy::Cpu);
        check_relu_projection_pair(ComputePolicy::Auto);
    }

    #[cfg(feature = "vulkan")]
    #[test]
    #[ignore = "requires a Vulkan device"]
    fn relu_projection_pair_submits_once() {
        check_relu_projection_pair(ComputePolicy::Vulkan);
    }
}
