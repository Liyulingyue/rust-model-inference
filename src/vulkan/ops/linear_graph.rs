//! Record many F32-activation projections in one command buffer. Matrices
//! borrow immutable model storage at stable addresses for the graph's life.
//! Bind a stage before acquiring TokenCommands, copy and compute together,
//! then release its streaming descriptors only after the completion fence.
mod uploads;

use super::{
    ArenaRegion, BatchedLinearLayout, BatchedLinearRuntime, GpuMatmulSpec, Qwen3Ops, TokenCommands,
    VulkanContext, VulkanError, WeightCacheKey,
};
use crate::core::thread_pool::ComputePool;
use crate::ops::kernel::Weight;
use std::collections::HashMap;

#[derive(Clone, Copy, Default)]
pub(crate) struct GraphStats {
    pub resident_bytes: u64,
    pub hits: usize,
    pub uploads: usize,
    pub streamed: usize,
    pub copies: usize,
}

pub(crate) struct LinearGraph {
    runtime: BatchedLinearRuntime,
    uploads: uploads::Uploads,
    active: HashMap<usize, (WeightCacheKey, GpuMatmulSpec)>,
    pinned: Vec<WeightCacheKey>,
    transient: Vec<WeightCacheKey>,
    budget: u64,
    pub stats: GraphStats,
}

impl LinearGraph {
    pub(crate) fn new(
        context: &'static VulkanContext,
        arena_bytes: usize,
        capacity: usize,
        max_input: usize,
        max_output: usize,
    ) -> Result<Self, VulkanError> {
        // These projections take F32 regions supplied by the caller. They
        // never use the regular runtime's host I/O or quantization scratch.
        let layout = BatchedLinearLayout::new(32, max_input, max_output)?;
        let descriptors = capacity.checked_add(1).ok_or(VulkanError::OutOfMemory)?;
        let ops = Qwen3Ops::new_device_local_with_size(context, arena_bytes, descriptors)?;
        let mut runtime = BatchedLinearRuntime::from_ops(ops, layout, descriptors);
        runtime.prefer_tiled_q4_0_weight_only();
        Ok(Self {
            runtime,
            uploads: uploads::Uploads::new(context),
            active: HashMap::new(),
            pinned: Vec::new(),
            transient: Vec::new(),
            budget: 0,
            stats: GraphStats::default(),
        })
    }

    pub(crate) fn ops(&self) -> &Qwen3Ops<'static> {
        &self.runtime.ops
    }

    /// Called between passes only. Release the newest admissions first so
    /// the start of the scan stays warm as the driver's budget fluctuates.
    pub(crate) fn set_budget(&mut self, bytes: u64) -> Result<(), VulkanError> {
        if !self.active.is_empty() {
            return Err(VulkanError::UnsupportedShape(
                "cannot resize a graph cache during an active recording".into(),
            ));
        }
        self.budget = bytes;
        while self.stats.resident_bytes > bytes {
            let key = self
                .pinned
                .pop()
                .expect("a nonempty cache has a pinned matrix");
            self.stats.resident_bytes -= self.runtime.weights[&key].0.allocation_bytes;
            self.transient.push(key);
        }
        self.finish_stage()?;
        self.release_spare();
        Ok(())
    }

    pub(crate) fn release_spare(&mut self) {
        self.uploads.clear_spare();
    }

    pub(crate) fn reused_buffers(&self) -> usize {
        self.uploads.reused
    }

    pub(crate) fn needs_fence(&self) -> bool {
        !self.transient.is_empty() || self.uploads.pending() != 0
    }

    pub(crate) fn begin(&self) -> Result<TokenCommands<'static>, VulkanError> {
        let commands = TokenCommands::begin(self.runtime.ops.context)?;
        self.uploads.record(&commands);
        Ok(commands)
    }

    pub(crate) fn add_shader(&mut self, shader: &[u8]) -> Result<usize, VulkanError> {
        self.runtime.ops.add_shader(shader)
    }

    pub(crate) fn enable_sequential_online_sum(&mut self) -> Result<(), VulkanError> {
        self.runtime.ops.enable_sequential_online_sum()
    }

    pub(crate) fn dispatch(
        &self,
        commands: &TokenCommands<'_>,
        pipeline: usize,
        push: &[u32],
        groups: usize,
    ) -> Result<(), VulkanError> {
        let grid = super::row_dispatch(groups, 1, &self.runtime.ops.context.limits)?;
        self.ops()
            .record_custom(commands, pipeline, None, push, grid)
    }

    pub(crate) fn bind(
        &mut self,
        weight: &Weight<'_>,
        spec: GpuMatmulSpec,
        pool: &ComputePool,
        retain: bool,
    ) -> Result<(), VulkanError> {
        let bytes = weight.kernel.weight_bytes().ok_or_else(|| {
            VulkanError::UnsupportedShape("projection has no stored weight bytes".into())
        })?;
        let (n_in, n_out) = (weight.n_in, weight.n_out);
        let (block, size) = weight.ggml_type.type_traits();
        if spec.format != super::GpuWeightFormat::from_ggml_type(weight.ggml_type)?
            || !spec.uses_f32_input()
            || !n_in.is_multiple_of(block)
            || (n_in / block)
                .checked_mul(size)
                .and_then(|n| n.checked_mul(n_out))
                != Some(bytes.len())
        {
            return Err(VulkanError::UnsupportedShape(
                "invalid graph projection storage".into(),
            ));
        }
        let id = weight as *const _ as usize;
        if self.active.contains_key(&id) {
            return Err(VulkanError::UnsupportedShape(
                "duplicate stage projection".into(),
            ));
        }
        self.runtime.layout.validate(
            &self.runtime.ops.context.limits,
            bytes.len(),
            spec,
            n_in,
            1,
            n_in,
            n_out,
            n_out,
        )?;
        let (key, layout, cached) = self.runtime.weight_slot(bytes, spec, n_in, n_out)?;
        if cached.is_some() {
            self.stats.hits += 1;
        } else {
            if layout != super::GpuWeightLayout::Native {
                return Err(VulkanError::UnsupportedShape(
                    "graph requires F32 activations".into(),
                ));
            }
            let (buffer, source) = self.uploads.prepare(bytes, spec, n_in, n_out, pool)?;
            if let Err(e) = self.runtime.install_weight(key, buffer, spec, layout) {
                if let Some(src) = source {
                    unsafe { self.ops().context.destroy_buffer(&src) };
                }
                return Err(e);
            }
            if let Some(src) = source {
                self.uploads.enqueue(src, buffer);
                self.stats.copies += 1;
            }
            self.stats.uploads += 1;
            // A discrete device may have run out of local memory and be
            // consuming the host staging buffer directly for this stage.
            // Do not pin that allocation against a different heap's budget.
            if retain
                && (!self.uploads.device_copy || source.is_some())
                && buffer.allocation_bytes <= self.budget.saturating_sub(self.stats.resident_bytes)
            {
                self.stats.resident_bytes += buffer.allocation_bytes;
                self.pinned.push(key);
            } else {
                self.transient.push(key);
                self.stats.streamed += 1;
            }
        }
        self.active.insert(id, (key, spec));
        Ok(())
    }

    pub(crate) fn project(
        &self,
        commands: &TokenCommands<'_>,
        weight: &Weight<'_>,
        input: ArenaRegion,
        output: ArenaRegion,
        rows: usize,
    ) -> Result<(), VulkanError> {
        let id = weight as *const _ as usize;
        let &(key, spec) = self
            .active
            .get(&id)
            .ok_or_else(|| VulkanError::UnsupportedShape("unbound graph projection".into()))?;
        let (_, bindings) = self.runtime.weights[&key];
        self.runtime.record_projection(
            commands,
            bindings,
            spec,
            input,
            output,
            rows,
            weight.n_in,
            weight.n_out,
        )
    }

    /// A sequential scan that is just larger than the cache would evict
    /// every matrix on each pass with LRU. Keep a stable subset pinned and
    /// recycle only the overflow between fenced stages.
    pub(crate) fn finish_stage(&mut self) -> Result<(), VulkanError> {
        self.active.clear();
        if !self.needs_fence() {
            return Ok(());
        }
        let context = self.runtime.ops.context;
        let mut submission = context
            .mutex
            .lock()
            .map_err(|_| VulkanError::InitFailed("Vulkan command mutex poisoned".into()))?;
        context.recover_commands(&mut submission)?;
        self.uploads.complete();
        if self.transient.is_empty() {
            return Ok(());
        }
        let sets: Vec<_> = self
            .transient
            .iter()
            .map(|key| self.runtime.weights[key].1.descriptor_set)
            .collect();
        unsafe {
            context
                .device
                .free_descriptor_sets(self.runtime.ops.descriptor_pool, &sets)
        }
        .map_err(|e| VulkanError::InitFailed(e.to_string()))?;
        for key in self.transient.drain(..) {
            if let Some((buffer, _)) = self.runtime.weights.remove(&key) {
                self.uploads.recycle(buffer);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compute::ComputePolicy;
    use crate::ops::kernel::QuantizedTensor;
    use crate::vulkan::ops::{GpuMatmulMode, GpuWeightFormat};
    use crate::GGMLType;

    #[test]
    #[ignore = "requires hardware Vulkan"]
    fn two_device_projections_share_a_fence_and_recycle_full_descriptors() {
        let context = ComputePolicy::Vulkan.context().unwrap().unwrap();
        let make = |width: usize, value: f32| {
            let mut block = [0x99u8; 18];
            block[..2].copy_from_slice(&crate::ops::f32_to_f16(value).to_le_bytes());
            block.repeat(width / 32 * 64)
        };
        let a = make(32, 0.125);
        let b = make(64, 0.25);
        let a = Weight::from_quantized(QuantizedTensor::from_bytes(&a, GGMLType::Q4_0, 32, 64));
        let b = Weight::from_quantized(QuantizedTensor::from_bytes(&b, GGMLType::Q4_0, 64, 64));
        let spec = GpuWeightFormat::Q4_0.with_mode(GpuMatmulMode::WeightOnly);
        let pool = ComputePool::new(2);
        let x = ArenaRegion {
            offset: 0,
            size: 4 * 32 * 4,
        };
        let y = ArenaRegion {
            offset: x.end(),
            size: 4 * 64 * 4,
        };
        let z = ArenaRegion {
            offset: y.end(),
            size: y.size,
        };
        let mut graph = LinearGraph::new(context, z.end(), 2, 64, 64).unwrap();
        for (i, budget) in [u64::MAX, u64::MAX, 0, 0, u64::MAX].into_iter().enumerate() {
            graph.set_budget(budget).unwrap();
            assert!(graph.stats.resident_bytes <= budget);
            graph.bind(&a, spec, &pool, true).unwrap();
            assert!(graph.set_budget(0).is_err());
            graph.bind(&b, spec, &pool, true).unwrap();
            let value = (i + 1) as f32;
            graph.ops().write_f32(x, &[value; 4 * 32]).unwrap();
            let commands = graph.begin().unwrap();
            graph.project(&commands, &a, x, y, 4).unwrap();
            graph.project(&commands, &b, y, z, 4).unwrap();
            commands.submit_and_wait().unwrap();
            graph.finish_stage().unwrap();
            let mut result = [f32::NAN; 4 * 64];
            graph.ops().read_f32_into(z, &mut result).unwrap();
            assert!(result.iter().all(|&x| (x - 64.0 * value).abs() < 1e-5));
        }
        assert_eq!(graph.stats.hits, 2);
        assert_eq!(graph.stats.uploads, 8);
        assert_eq!(graph.stats.streamed, 4);
    }

    #[test]
    #[ignore = "requires hardware Vulkan"]
    fn streaming_rewrites_mapped_buffers_and_batches_device_copies() {
        let context = ComputePolicy::Vulkan.context().unwrap().unwrap();
        let pool = ComputePool::new(2);
        let (n, rows) = (64, 6);
        let spec = GpuWeightFormat::F32.with_mode(GpuMatmulMode::Prepared);
        let region = |i: usize| ArenaRegion {
            offset: i * rows * n * 4,
            size: rows * n * 4,
        };
        let weight = |scale: f32| {
            (0..n * n)
                .flat_map(|i| {
                    let value = if (i / n + 1) % n == i % n { scale } else { 0.0 };
                    value.to_le_bytes()
                })
                .collect::<Vec<_>>()
        };
        let bytes = [weight(2.0), weight(3.0), weight(-1.0), weight(4.0)];
        let weights = bytes
            .each_ref()
            .map(|b| Weight::from_quantized(QuantizedTensor::from_bytes(b, GGMLType::F32, n, n)));
        // Exercise the transfer path on a unified-memory test device too.
        for staged in [false, true] {
            let mut graph = LinearGraph::new(context, region(2).end(), 2, n, n).unwrap();
            graph.uploads.device_copy = staged;
            for pair in weights.chunks_exact(2) {
                for w in pair {
                    graph.bind(w, spec, &pool, false).unwrap();
                }
                let input: Vec<_> = (0..n * rows).map(|x| x as f32 * 0.125).collect();
                graph.ops().write_f32(region(0), &input).unwrap();
                let commands = graph.begin().unwrap();
                for (i, w) in pair.iter().enumerate() {
                    graph
                        .project(&commands, w, region(i), region(i + 1), rows)
                        .unwrap();
                }
                commands.submit_and_wait().unwrap();
                graph.finish_stage().unwrap();
                let mut result = vec![0.0; n * rows];
                graph.ops().read_f32_into(region(2), &mut result).unwrap();
                let scale = if graph.stats.uploads == 2 { 6.0 } else { -4.0 };
                for (i, &y) in result.iter().enumerate() {
                    let x = input[(i / n) * n + (i + 2) % n];
                    assert!((y - scale * x).abs() < 1e-5);
                }
            }
            assert_eq!(graph.stats.uploads, 4);
            assert_eq!(graph.stats.copies, if staged { 4 } else { 0 });
            assert_eq!(graph.reused_buffers(), 2);
        }
    }
}
