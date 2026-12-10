use super::weights::Matrix;
use super::PredictError;
use crate::compute::linear::LinearExecutor;
use crate::compute::{ComputePolicy, UsedBackend};
use crate::core::thread_pool::ComputePool;
use crate::ops::nn::{attention_online, AttentionSpec};
use crate::ops::vec_add_into;
use rayon::prelude::*;
use std::sync::Arc;

const LINEAR_TILE: usize = 64;

pub(super) struct Execution<'a> {
    policy: ComputePolicy,
    pool: Arc<ComputePool>,
    attention_pool: &'a rayon::ThreadPool,
    #[cfg(feature = "vulkan")]
    attention: Option<crate::vulkan::ops::AttentionRuntime>,
    pub device_linears: usize,
    pub device_attention: usize,
}

impl<'a> Execution<'a> {
    pub fn new(
        policy: ComputePolicy,
        pool: Arc<ComputePool>,
        attention_pool: &'a rayon::ThreadPool,
        width: usize,
        query_rows: usize,
        key_rows: usize,
    ) -> Result<Self, PredictError> {
        let policy = if crate::ops::scalar_mode() || !cfg!(feature = "vulkan") {
            ComputePolicy::Cpu
        } else {
            policy
        };
        #[cfg(not(feature = "vulkan"))]
        let _ = (width, query_rows, key_rows);
        #[cfg(feature = "vulkan")]
        let (policy, attention) = match policy
            .context()
            .map_err(|e| PredictError::Execution(e.to_string()))?
        {
            Some(context) => {
                let q = query_rows.min(256) * width;
                let kv = key_rows * width;
                // The shared arena places Q, K, V and output at 16-byte boundaries.
                let required =
                    (q.next_multiple_of(4) + 2 * kv.next_multiple_of(4) + q) * size_of::<f32>();
                let available = context.max_storage_buffer_range();
                if required > available {
                    let error = format!(
                        "Motubrain Vulkan needs a {required}-byte attention buffer for this request, but {} supports {available} bytes (maxStorageBufferRange)",
                        context.device_name(),
                    );
                    if policy == ComputePolicy::Vulkan {
                        return Err(PredictError::Input(error));
                    }
                    log::info!("Motubrain attention on CPU: {error}");
                    (policy, None)
                } else {
                    match crate::vulkan::ops::AttentionRuntime::new(context, (q, kv)) {
                        Ok(runtime) => (policy, Some(runtime)),
                        Err(error) if policy == ComputePolicy::Auto => {
                            log::info!("Motubrain attention on CPU: {error}");
                            (policy, None)
                        }
                        Err(error) => {
                            return Err(PredictError::Execution(format!(
                                "Motubrain Vulkan attention: {error}"
                            )));
                        }
                    }
                }
            }
            None => (ComputePolicy::Cpu, None),
        };
        Ok(Self {
            policy,
            pool,
            attention_pool,
            #[cfg(feature = "vulkan")]
            attention,
            device_linears: 0,
            device_attention: 0,
        })
    }

    pub fn projections<'m, 'w>(
        &self,
        matrices: impl IntoIterator<Item = &'m Matrix<'w>>,
    ) -> Result<Projections<'m, 'w>, String>
    where
        'w: 'm,
    {
        // Keep only the projections for this stage resident. The BF16 bundle
        // by itself is 39 GB. A new runtime per block also bounds staging on
        // shared-memory devices and ties the device cache to the mapped weights.
        let bindings = matrices.into_iter().map(Matrix::binding).collect();
        let executor = LinearExecutor::new(self.policy, bindings, LINEAR_TILE, self.pool.clone())
            .map_err(|e| format!("Motubrain projections: {e}"))?;
        Ok(Projections {
            executor,
            device_calls: 0,
        })
    }

    pub fn attend(
        &mut self,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        spec: AttentionSpec,
    ) -> Result<Vec<f32>, String> {
        #[cfg(feature = "vulkan")]
        if let Some(runtime) = &mut self.attention {
            let mut output = vec![0.0; q.len()];
            let check_rows = [0, spec.query_tokens / 2, spec.query_tokens - 1];
            let run = runtime
                .forward_noncausal_tiled(q, k, v, &mut output, spec)
                .and_then(|()| {
                    if output.iter().all(|x| x.is_finite())
                        && crate::ops::nn::attention_matches_cpu_sampled(
                            q,
                            k,
                            v,
                            &output,
                            spec,
                            &check_rows,
                        )
                    {
                        Ok(())
                    } else {
                        Err(crate::vulkan::VulkanError::InitFailed(
                            "attention output failed CPU sample check".into(),
                        ))
                    }
                });
            match run {
                Ok(()) => {
                    self.device_attention += 1;
                    return Ok(output);
                }
                Err(e) if self.policy == ComputePolicy::Vulkan => {
                    return Err(format!("Motubrain Vulkan attention: {e}"));
                }
                Err(e) => {
                    log::info!("Motubrain attention on CPU: {e}");
                    self.attention = None;
                }
            }
        }
        let scalar = crate::ops::scalar_mode();
        let width = spec.query_heads * spec.head_dim;
        let tile_rows = spec
            .query_tokens
            .div_ceil(self.attention_pool.current_num_threads());
        let mut output = vec![0.0; q.len()];
        self.attention_pool.install(|| {
            output
                .par_chunks_mut(tile_rows * width)
                .zip(q.par_chunks(tile_rows * width))
                .try_for_each(|(out, query)| {
                    let _numerics = crate::ops::ScalarDispatchScope::new(scalar);
                    let _scope = ComputePolicy::Cpu.cpu_scope();
                    let values = attention_online(
                        query,
                        k,
                        v,
                        AttentionSpec {
                            query_tokens: query.len() / width,
                            ..spec
                        },
                    )?;
                    out.copy_from_slice(&values);
                    Ok::<(), String>(())
                })
        })?;
        Ok(output)
    }
}

pub(super) struct Projections<'m, 'w> {
    executor: LinearExecutor<'m, 'w>,
    pub device_calls: usize,
}

impl<'m, 'w> Projections<'m, 'w> {
    pub fn run(&mut self, matrix: &Matrix<'w>, input: &[f32]) -> Result<Vec<f32>, String> {
        let layer = &matrix.linear;
        let columns = layer.n_out();
        let width = layer.n_in();
        let id = self
            .executor
            .id_for(matrix.binding().weight)
            .map_err(|e| e.to_string())?;
        debug_assert!(input.len().is_multiple_of(width));
        let mut output = vec![0.0; input.len() / width * columns];
        for (input, output) in input
            .chunks(LINEAR_TILE * width)
            .zip(output.chunks_mut(LINEAR_TILE * columns))
        {
            let backend = self
                .executor
                .run(id, input, input.len() / width, output)
                .map_err(|e| e.to_string())?;
            if backend == UsedBackend::Vulkan {
                self.device_calls += 1;
            }
            if let Some(bias) = layer.bias() {
                for row in output.chunks_exact_mut(columns) {
                    vec_add_into(bias, row);
                }
            }
        }
        Ok(output)
    }
}

#[cfg(all(test, feature = "vulkan"))]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires a Vulkan device"]
    fn strict_attention_capacity_error_identifies_required_and_available_bytes() {
        let policy = ComputePolicy::Vulkan;
        let context = policy.context().unwrap().unwrap();
        let available = context.max_storage_buffer_range();
        let width = 4096;
        let bytes_per_row = width * size_of::<f32>();
        let key_rows = available / (2 * bytes_per_row) + 1;
        let required = 2 * (1 + key_rows) * bytes_per_row;
        let pool = Arc::new(ComputePool::new(1));
        let attention_pool = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();

        let error = match Execution::new(policy, pool, &attention_pool, width, 1, key_rows) {
            Err(PredictError::Input(error)) => error,
            Err(error) => panic!("unexpected error: {error}"),
            Ok(_) => panic!("strict Vulkan accepted an oversized attention arena"),
        };
        assert!(
            error.contains(&format!("{required}-byte attention buffer")),
            "{error}"
        );
        assert!(
            error.contains(&format!("supports {available} bytes")),
            "{error}"
        );
    }
}
