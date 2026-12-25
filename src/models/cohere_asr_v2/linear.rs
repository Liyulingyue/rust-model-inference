//! Shared projection registry for the Cohere ASR v2 encoder and decoder.
//!
//! Every projection is bound once at load time and executed through the
//! repository's `LinearExecutor`, so the CPU kernels, the quantized formats
//! and the Vulkan path are the shared implementations rather than a
//! model-local copy. Encoder prefill can be wider than the executor's
//! per-call row budget, so [`LinearSet::run`] splits rows into executor-sized
//! batches while keeping one weight binding.

use crate::compute::linear::{LinearBinding, LinearExecutor, LinearId, LinearMode};
use crate::compute::ComputePolicy;
use crate::core::tensor::{require_tensor_type, GGMLType, TensorSource};
use crate::core::thread_pool::ComputePool;
use crate::ops::kernel::{QuantizedTensor, Weight};
use std::sync::{Arc, Mutex};

pub(crate) const SUPPORTED_WEIGHT_TYPES: &[GGMLType] = &[
    GGMLType::F32,
    GGMLType::F16,
    GGMLType::BF16,
    GGMLType::Q8_0,
    GGMLType::Q4_0,
    GGMLType::Q4_1,
    GGMLType::Q4K,
    GGMLType::Q5K,
    GGMLType::Q6K,
];

pub(crate) struct LinearSpec {
    pub(crate) name: String,
    pub(crate) n_in: usize,
    pub(crate) n_out: usize,
    pub(crate) dims: Vec<u64>,
}

impl LinearSpec {
    pub(crate) fn new(name: impl Into<String>, n_in: usize, n_out: usize) -> Self {
        Self {
            name: name.into(),
            n_in,
            n_out,
            dims: vec![n_in as u64, n_out as u64],
        }
    }

    pub(crate) fn pointwise(name: impl Into<String>, n_in: usize, n_out: usize) -> Self {
        Self {
            name: name.into(),
            n_in,
            n_out,
            dims: vec![1, n_in as u64, n_out as u64],
        }
    }

    /// A PyTorch `1x1` convolution stored as `[1, 1, in, out]` in GGUF
    /// (the reverse of the source `[out, in, 1, 1]`).
    pub(crate) fn pointwise_4d(name: impl Into<String>, n_in: usize, n_out: usize) -> Self {
        Self {
            name: name.into(),
            n_in,
            n_out,
            dims: vec![1, 1, n_in as u64, n_out as u64],
        }
    }
}

pub(crate) fn weight(
    source: &dyn TensorSource,
    spec: &LinearSpec,
) -> Result<Weight<'static>, String> {
    require_tensor_type(source, &spec.name, &spec.dims, SUPPORTED_WEIGHT_TYPES)?;
    let bytes = source
        .tensor_slice(&spec.name)
        .ok_or_else(|| format!("Missing tensor data: {}", spec.name))?;
    // SAFETY: see `matrix_from_unit_tail`.
    let bytes: &'static [u8] = unsafe { std::mem::transmute(bytes) };
    Ok(Weight::from_quantized(QuantizedTensor::from_bytes(
        bytes,
        source.tensor_info(&spec.name).unwrap().ggml_type,
        spec.n_in,
        spec.n_out,
    )))
}

pub(crate) struct LinearSet {
    executor: Mutex<LinearExecutor<'static, 'static>>,
    ids: Vec<LinearId>,
    n_in: Vec<usize>,
    n_out: Vec<usize>,
    max_rows: usize,
}

impl LinearSet {
    pub(crate) fn load(
        source: &dyn TensorSource,
        specs: &[LinearSpec],
        policy: ComputePolicy,
        pool: Arc<ComputePool>,
        max_rows: usize,
    ) -> Result<Self, String> {
        if specs.is_empty() || max_rows == 0 {
            return Err("Cohere ASR v2 needs at least one projection".into());
        }
        let weights: Vec<&'static Weight<'static>> = specs
            .iter()
            .map(|spec| weight(source, spec).map(|value| &*Box::leak(Box::new(value))))
            .collect::<Result<_, _>>()?;
        let bindings = weights
            .iter()
            .map(|weight| LinearBinding {
                weight,
                mode: LinearMode::Prepared,
            })
            .collect();
        let executor =
            LinearExecutor::new(policy, bindings, max_rows, pool).map_err(|e| e.to_string())?;
        let ids = (0..specs.len())
            .map(|index| executor.id(index).map_err(|e| e.to_string()))
            .collect::<Result<Vec<_>, _>>()?;
        let n_in = specs.iter().map(|spec| spec.n_in).collect();
        let n_out = specs.iter().map(|spec| spec.n_out).collect();
        Ok(Self {
            executor: Mutex::new(executor),
            ids,
            n_in,
            n_out,
            max_rows,
        })
    }

    pub(crate) fn run(&self, index: usize, input: &[f32], rows: usize) -> Result<Vec<f32>, String> {
        if rows == 0 {
            return Ok(Vec::new());
        }
        let n_in = self.n_in[index];
        let n_out = self.n_out[index];
        if input.len() != rows * n_in {
            return Err("Cohere ASR v2 projection input is not row-aligned".into());
        }
        let mut output = vec![0.0; rows * n_out];
        let mut executor = self
            .executor
            .lock()
            .map_err(|_| "Cohere ASR v2 projection lock poisoned".to_string())?;
        let mut start = 0;
        while start < rows {
            let count = (rows - start).min(self.max_rows);
            let input = &input[start * n_in..(start + count) * n_in];
            let output = &mut output[start * n_out..(start + count) * n_out];
            executor
                .run(self.ids[index], input, count, output)
                .map_err(|e| e.to_string())?;
            start += count;
        }
        Ok(output)
    }

    /// Run projections that share one input as a single group.
    ///
    /// The device backend records a group in one command buffer and submits
    /// it once, so the projections of one layer cost one submission instead
    /// of one per projection.
    pub(crate) fn run_group<const N: usize>(
        &self,
        indices: [usize; N],
        input: &[f32],
        rows: usize,
        mut outputs: [&mut [f32]; N],
    ) -> Result<(), String> {
        if rows == 0 {
            return Ok(());
        }
        let n_in = self.n_in[indices[0]];
        if input.len() != rows * n_in {
            return Err("Cohere ASR v2 projection input is not row-aligned".into());
        }
        let mut executor = self
            .executor
            .lock()
            .map_err(|_| "Cohere ASR v2 projection lock poisoned".to_string())?;
        let mut start = 0;
        while start < rows {
            let count = (rows - start).min(self.max_rows);
            let input = &input[start * n_in..(start + count) * n_in];
            let ids = std::array::from_fn(|slot| self.ids[indices[slot]]);
            let mut chunk: Vec<&mut [f32]> = Vec::with_capacity(N);
            for (slot, output) in outputs.iter_mut().enumerate() {
                let n_out = self.n_out[indices[slot]];
                chunk.push(&mut output[start * n_out..(start + count) * n_out]);
            }
            let mut chunk: [&mut [f32]; N] = chunk
                .try_into()
                .map_err(|_| "Cohere ASR v2 projection group size mismatch".to_string())?;
            executor
                .run_group(ids, input, count, &mut chunk)
                .map_err(|e| e.to_string())?;
            start += count;
        }
        Ok(())
    }
}

pub(crate) struct OutputHead {
    executor: Mutex<LinearExecutor<'static, 'static>>,
    id: LinearId,
    n_out: usize,
}

impl OutputHead {
    pub(crate) fn load(
        source: &dyn TensorSource,
        spec: &LinearSpec,
        policy: ComputePolicy,
        pool: Arc<ComputePool>,
    ) -> Result<Self, String> {
        let weight: &'static Weight<'static> = &*Box::leak(Box::new(weight(source, spec)?));
        let executor = LinearExecutor::new(
            policy,
            vec![LinearBinding {
                weight,
                mode: LinearMode::Prepared,
            }],
            1,
            pool,
        )
        .map_err(|e| e.to_string())?;
        let id = executor.id(0).map_err(|e| e.to_string())?;
        Ok(Self {
            executor: Mutex::new(executor),
            id,
            n_out: spec.n_out,
        })
    }

    pub(crate) fn run(&self, input: &[f32]) -> Result<Vec<f32>, String> {
        let mut output = vec![0.0; self.n_out];
        self.executor
            .lock()
            .map_err(|_| "Cohere ASR v2 output head lock poisoned".to_string())?
            .run(self.id, input, 1, &mut output)
            .map_err(|e| e.to_string())?;
        Ok(output)
    }
}
